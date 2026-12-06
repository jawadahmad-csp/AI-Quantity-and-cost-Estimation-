"""Computer-generated QTO-style floor-plan generator — labels by construction.

Generates NEW room/floor plans in the style of the 44-image QTO dataset
(the 100-plan verified base, scaled up to 1000 across 9 plan types)
(white background, PROJECT LEGEND, ft-in dimensions) plus a dark AutoCAD-style
render of each plan. Every wall, column, door and window is placed by the
generator, so the YOLO label file is exact by construction — no manual
labelling, no auto-labelling correction.

RENDERING (style-matched to the 44 QTO drawings, Jawad 2026-12-05 01:02 PKT):
  - Walls: two thin 1px parallel lines (the wall faces), hollow between —
    NOT solid bars. QTO walls are ~2px lines on 1920-wide images; 1px on
    our 640 canvas is the matching weight. Wall segments stop at columns.
  - Columns: HOLLOW outline squares (1px border, white inside) — NOT solid
    filled. QTO columns are hollow outline squares, ~20% dark inside the
    box (~16x17px on 1920-wide). This is what makes a column readable as a
    column and not a short wall segment.
  - Doors: gap in the wall + leaf line + swing arc (same as QTO).
  - Windows: gap in the wall + single thin line (same as QTO).
  - Same overall design: dimension strings, PROJECT LEGEND, layout.
  - Images are grayscale (0% colour), same as the QTO drawings. The colours
    seen on the 44 are the Roboflow annotation overlay colours (a viewer
    display), not image data — they do NOT affect training.

Classes (YOLO ids, matches the 4-class QTO dataset):
    0 Column, 1 Door, 2 Wall, 3 Window   (NO Beam — dropped, it confused the model)

Annotation convention (measured from the QTO labels):
  - Wall: one box per wall segment; segments split at COLUMN positions only
    (never at doors/windows); box = segment length x wall thickness (0.75 ft).
  - Column: 1 ft x 1 ft square centred on a corner / junction / grid point.
  - Door: box = 3 ft (along wall) x 3.2 ft (swing depth into the room),
    from the wall outer face into the interior.
  - Window: box = 4 ft (along wall) x 0.75 ft (wall thickness), centred on wall.

Outputs (per plan SYN_001..SYN_1000):
    images/white/SYN_NNN.png, images/dark/SYN_NNN.png   (640x640 PNG)
    labels/SYN_NNN.txt                                  (YOLO, shared by both styles)
    dxf/SYN_NNN.dxf                                     (minimal R12 DXF, opens in AutoCAD)
    manifest.json                                         (plan type, sizes, dim strings, counts)
    data.yaml                                             (white set, 4 classes)

Usage: python3 synth_gen.py --n 1000 --seed 42 --out <dir>
Pure stdlib + Pillow. No ezdxf needed (minimal DXF writer included).
"""
import argparse
import json
import math
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

CLS = {'Column': 0, 'Door': 1, 'Wall': 2, 'Window': 3}
NAMES = ['Column', 'Door', 'Wall', 'Window']
WALL_T = 0.75          # ft, standard wall thickness (legend: 9")
COL = 1.0              # ft, column 12" x 12"
DOOR_W = 3.0           # ft, door 3' x 7'
DOOR_DEPTH = 3.2       # ft, swing depth into the room
WIN_W = 4.0            # ft, window 4' x 4'
CANVAS = 640
LEGEND = ["PROJECT LEGEND",
          "Wall Height: 10'-0\"",
          "Standard Wall: 9\"",
          "Slab Thickness: 6\"",
          "D: 3'x7'",
          "W: 4'x4' (Sill: 3')",
          "C: 12\"x12\""]


def ft_in(feet):
    """20.25 -> "20' - 3\""; 10.0 -> "10' - 0\""."""
    f = int(math.floor(feet + 1e-9))
    inch = int(round((feet - f) * 12))
    if inch == 12:
        f += 1
        inch = 0
    return "%d' - %d\"" % (f, inch)


def font(size):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
              '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


class Plan:
    """A plan in feet. Walls are centreline segments; columns are points."""

    def __init__(self, pid, ptype):
        self.pid = pid
        self.ptype = ptype
        self.walls = []      # (x0, y0, x1, y1) centreline, axis-aligned
        self.columns = []    # (x, y)
        self.doors = []      # (x, y, orient 'H'|'V', swing) gap centre, wall it sits in
        self.windows = []    # (x, y, orient 'H'|'V')
        self.dim_h = 0.0     # overall width ft (for the dim string)
        self.dim_v = 0.0     # overall depth ft
        self.labels = []     # (text, x_ft, y_ft) in plan coords (for C/D/W letters)

    def bbox(self):
        xs = [c[0] for c in self.columns] + [w[0] for w in self.walls] + [w[2] for w in self.walls]
        ys = [c[1] for c in self.columns] + [w[1] for w in self.walls] + [w[3] for w in self.walls]
        return min(xs), min(ys), max(xs), max(ys)


def _rect_walls(plan, x0, y0, x1, y1):
    """Outer rectangle walls (centrelines) + corner columns."""
    plan.walls += [(x0, y0, x1, y0), (x0, y1, x1, y1),
                   (x0, y0, x0, y1), (x1, y0, x1, y1)]
    for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        plan.columns.append((cx, cy))
    plan.dim_h = x1 - x0
    plan.dim_v = y1 - y0


def _mid_columns(plan, x0, y0, x1, y1, rng):
    """Extra columns at the mid-point of any side longer than 20 ft."""
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x0, y1, x1, y1),
                             (x0, y0, x0, y1), (x1, y0, x1, y1)):
        if math.hypot(bx - ax, by - ay) > 20:
            plan.columns.append(((ax + bx) / 2, (ay + by) / 2))


def _place_openings(plan, rng, n_doors, n_windows):
    """Doors/windows on the outer walls. Returns nothing; appends to plan.
    A door/window sits on a wall side; its centre stays >=2 ft from corners
    and >=2 ft from any other opening on the same side."""
    sides = []  # (orient, fixed_coord, lo, hi, outward_sign) outward = away from interior
    x0, y0, x1, y1 = plan.bbox()
    sides.append(('H', y0, x0, x1, -1))   # bottom
    sides.append(('H', y1, x0, x1, +1))   # top
    sides.append(('V', x0, y0, y1, -1))   # left
    sides.append(('V', x1, y0, y1, +1))   # right
    used = {i: [] for i in range(4)}      # occupied intervals per side
    def free(side_i, centre, half):
        for (a, b) in used[side_i]:
            if centre - half < b + 2 and centre + half > a - 2:
                return False
        return True
    def put(kind, half):
        order = list(range(4))
        rng.shuffle(order)
        # entrance door prefers the bottom side
        if kind == 'Door' and not plan.doors:
            order = [0] + [i for i in order if i != 0]
        for si in order:
            orient, fixed, lo, hi, _ = sides[si]
            for _ in range(12):
                c = rng.uniform(lo + 2 + half, hi - 2 - half)
                if free(si, c, half):
                    used[si].append((c - half, c + half))
                    if orient == 'H':
                        (plan.doors if kind == 'Door' else plan.windows).append((c, fixed, 'H'))
                    else:
                        (plan.doors if kind == 'Door' else plan.windows).append((fixed, c, 'V'))
                    return True
        return False
    for _ in range(n_doors):
        put('Door', DOOR_W / 2)
    for _ in range(n_windows):
        put('Window', WIN_W / 2)


def gen_single(pid, rng):
    p = Plan(pid, 'single_rect')
    w = rng.uniform(8, 40)
    d = rng.uniform(8, 40)
    _rect_walls(p, 0, 0, w, d)
    _mid_columns(p, 0, 0, w, d, rng)
    _place_openings(p, rng, rng.randint(1, 2), rng.randint(1, 3))
    return p


def gen_lshape(pid, rng):
    p = Plan(pid, 'L_shape')
    # vertical bar + horizontal bar, like QTO Rooms 16/25/26
    bw = rng.uniform(12, 16)      # bar width
    bh = rng.uniform(30, 40)      # bar height (vertical bar)
    hw = rng.uniform(28, 40)      # horizontal bar length
    # outline vertices (counter-clockwise from origin): the L occupies
    # x in [0, hw], y in [0, bh], minus the top-right block.
    x0, y0 = 0.0, 0.0
    # outline: (0,0)->(hw,0)->(hw,bw)->(bw,bw)->(bw,bh)->(0,bh)->close
    outline = [(x0, y0), (hw, y0), (hw, bw), (bw, bw), (bw, bh), (x0, bh)]
    for i in range(len(outline)):
        ax, ay = outline[i]
        bx, by = outline[(i + 1) % len(outline)]
        p.walls.append((ax, ay, bx, by))
        p.columns.append((ax, ay))
    p.dim_h = hw
    p.dim_v = bh
    _place_openings(p, rng, rng.randint(2, 3), rng.randint(2, 4))
    return p


def gen_multi(pid, rng):
    p = Plan(pid, 'multi_room')
    cols = rng.choice([2, 2, 3, 3, 4])
    rows = rng.choice([2, 2, 3, 3])
    cw = rng.uniform(9, 18)       # room width (varied)
    ch = rng.uniform(9, 18)       # room depth (varied)
    W, H = cols * cw, rows * ch
    _rect_walls(p, 0, 0, W, H)
    # internal walls (full grid lines) with columns at every intersection
    for i in range(1, cols):
        x = i * cw
        p.walls.append((x, 0, x, H))
        for j in range(rows + 1):
            p.columns.append((x, j * ch))
    for j in range(1, rows):
        y = j * ch
        p.walls.append((0, y, W, y))
        for i in range(cols + 1):
            p.columns.append((i * cw, y))
    _mid_columns(p, 0, 0, W, H, rng)
    # doors: one entrance (bottom) + one per internal wall line
    _place_openings(p, rng, 1, rng.randint(2, 4))
    # internal doors on the grid lines
    for i in range(1, cols):
        x = i * cw
        y = rng.uniform(ch * 0.5, H - ch * 0.5)
        p.doors.append((x, y, 'V'))
    for j in range(1, rows):
        y = j * ch
        x = rng.uniform(cw * 0.5, W - cw * 0.5)
        p.doors.append((x, y, 'H'))
    return p


def gen_hall(pid, rng):
    p = Plan(pid, 'commercial_hall')
    w = rng.uniform(25, 50)
    d = rng.uniform(18, 35)
    _rect_walls(p, 0, 0, w, d)
    # interior column grid (2x2 or 3x2)
    nx = rng.choice([2, 3])
    ny = 2
    for i in range(1, nx + 1):
        for j in range(1, ny + 1):
            p.columns.append((w * i / (nx + 1), d * j / (ny + 1)))
    _mid_columns(p, 0, 0, w, d, rng)
    _place_openings(p, rng, rng.randint(1, 2), rng.randint(2, 4))
    return p




def gen_ushape(pid, rng):
    """U-shaped plan: a rectangle with a rectangular notch cut from the top.
    Outline vertices (counter-clockwise from origin)."""
    p = Plan(pid, 'U_shape')
    W = rng.uniform(28, 40)
    H = rng.uniform(24, 36)
    nw = rng.uniform(10, 16)      # notch width
    nd = rng.uniform(8, 14)       # notch depth
    x0 = (W - nw) / 2
    x1 = (W + nw) / 2
    outline = [(0, 0), (W, 0), (W, H), (x1, H), (x1, H - nd),
               (x0, H - nd), (x0, H), (0, H)]
    for i in range(len(outline)):
        ax, ay = outline[i]
        bx, by = outline[(i + 1) % len(outline)]
        p.walls.append((ax, ay, bx, by))
        p.columns.append((ax, ay))
    p.dim_h = W
    p.dim_v = H
    _place_openings(p, rng, rng.randint(2, 3), rng.randint(2, 4))
    return p


def gen_tshape(pid, rng):
    """T-shaped plan: a crossbar on top of a centred stem."""
    p = Plan(pid, 'T_shape')
    cw = rng.uniform(28, 40)      # crossbar width
    ch = rng.uniform(10, 16)      # crossbar height
    sw = rng.uniform(12, 18)      # stem width
    sh = rng.uniform(18, 28)      # stem height
    x0 = (cw - sw) / 2
    x1 = (cw + sw) / 2
    H = sh + ch
    outline = [(x0, 0), (x1, 0), (x1, sh), (cw, sh), (cw, H),
               (0, H), (0, sh), (x0, sh)]
    for i in range(len(outline)):
        ax, ay = outline[i]
        bx, by = outline[(i + 1) % len(outline)]
        p.walls.append((ax, ay, bx, by))
        p.columns.append((ax, ay))
    p.dim_h = cw
    p.dim_v = H
    _place_openings(p, rng, rng.randint(2, 3), rng.randint(2, 4))
    return p


def gen_floor(pid, rng):
    """Full floor plan (apartment / house): a corridor strip across the
    middle with varied rooms above and below it. Rooms have varied sizes
    (each divider position is random), doors from every room into the
    corridor, an entrance on the outer wall, windows on the outer walls."""
    p = Plan(pid, 'floor_plan')
    W = rng.uniform(35, 50)
    H = rng.uniform(25, 40)
    ch = 4.0                       # corridor width (ft)
    cy0 = rng.uniform(H * 0.35, H * 0.55)
    cy1 = cy0 + ch
    # --- outer rectangle ---
    _rect_walls(p, 0, 0, W, H)
    # --- corridor walls (full width) ---
    p.walls.append((0, cy0, W, cy0))
    p.walls.append((0, cy1, W, cy1))
    for cx, cy in ((0, cy0), (W, cy0), (0, cy1), (W, cy1)):
        p.columns.append((cx, cy))
    # --- room dividers, varied sizes ---
    def _dividers(lo, hi, y0, y1):
        """Vertical divider walls between x=lo and x=hi, spanning y0..y1.
        Returns the list of room x-intervals."""
        n = rng.randint(2, 3)      # rooms in this zone
        # random split points, at least 8 ft apart, >=8 ft from the ends
        cuts = sorted(rng.uniform(lo + 8, hi - 8) for _ in range(n - 1))
        # enforce a minimum 8 ft room width by re-spacing if too close
        pts = [lo] + cuts + [hi]
        ok = all(pts[i + 1] - pts[i] >= 8 for i in range(len(pts) - 1))
        if not ok:
            step = (hi - lo) / n
            pts = [lo + i * step for i in range(n + 1)]
        for x in pts[1:-1]:
            p.walls.append((x, y0, x, y1))
            p.columns.append((x, y0))
            p.columns.append((x, y1))
        return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    up_rooms = _dividers(0, W, cy1, H)
    lo_rooms = _dividers(0, W, 0, cy0)
    _mid_columns(p, 0, 0, W, H, rng)
    # --- doors: one per room into the corridor + one entrance ---
    for (a, b) in up_rooms:
        c = rng.uniform(a + 2.5, b - 2.5)
        p.doors.append((c, cy1, 'H'))
    for (a, b) in lo_rooms:
        c = rng.uniform(a + 2.5, b - 2.5)
        p.doors.append((c, cy0, 'H'))
    # entrance + windows on the outer walls
    _place_openings(p, rng, 1, rng.randint(3, 5))
    return p


def gen_courtyard(pid, rng):
    """Rooms around a central open courtyard: an outer rectangle, an inner
    courtyard rectangle, and four connector walls dividing the ring into
    four zones (top, bottom, left, right). Doors face the courtyard and
    the outside; windows on the outer walls."""
    p = Plan(pid, 'courtyard')
    W = rng.uniform(36, 48)
    H = rng.uniform(30, 42)
    cw = rng.uniform(12, 18)       # courtyard width
    cd = rng.uniform(10, 16)       # courtyard depth
    cx0 = (W - cw) / 2
    cx1 = (W + cw) / 2
    cy0 = (H - cd) / 2
    cy1 = (H + cd) / 2
    _rect_walls(p, 0, 0, W, H)
    # courtyard walls (the inner rectangle)
    for (ax, ay, bx, by) in ((cx0, cy0, cx1, cy0), (cx0, cy1, cx1, cy1),
                             (cx0, cy0, cx0, cy1), (cx1, cy0, cx1, cy1)):
        p.walls.append((ax, ay, bx, by))
    for cx, cy in ((cx0, cy0), (cx1, cy0), (cx0, cy1), (cx1, cy1)):
        p.columns.append((cx, cy))
    # connector walls: outer -> courtyard at the four midpoints
    for (ax, ay, bx, by) in (((W / 2), 0, (W / 2), cy0),
                             ((W / 2), cy1, (W / 2), H),
                             (0, (H / 2), cx0, (H / 2)),
                             (cx1, (H / 2), W, (H / 2))):
        p.walls.append((ax, ay, bx, by))
        p.columns.append((ax, ay))
        p.columns.append((bx, by))
    _mid_columns(p, 0, 0, W, H, rng)
    # doors: one per zone facing the courtyard + one entrance outside
    p.doors.append(((cx0 + cx1) / 2, cy0, 'H'))   # bottom zone -> courtyard
    p.doors.append(((cx0 + cx1) / 2, cy1, 'H'))   # top zone -> courtyard
    p.doors.append((cx0, (cy0 + cy1) / 2, 'V'))   # left zone -> courtyard
    p.doors.append((cx1, (cy0 + cy1) / 2, 'V'))   # right zone -> courtyard
    _place_openings(p, rng, 1, rng.randint(3, 5))
    return p


def gen_irregular(pid, rng):
    """Complex / irregular plan: a rectangle with a stepped bay — the
    outline has 10 vertices (a notch on one side and a protrusion on
    another), giving an irregular orthogonal footprint."""
    p = Plan(pid, 'irregular')
    W = rng.uniform(30, 42)
    H = rng.uniform(26, 38)
    # step on the right side: a rectangular bay protruding outward
    bay_w = rng.uniform(6, 10)
    bay_h = rng.uniform(10, 16)
    bay_y0 = rng.uniform(4, H - bay_h - 4)
    bay_y1 = bay_y0 + bay_h
    # notch on the top side: a rectangular recess
    n_w = rng.uniform(8, 12)
    n_x0 = rng.uniform(6, W - n_w - 6)
    n_x1 = n_x0 + n_w
    n_d = rng.uniform(5, 8)
    # outline counter-clockwise from (0,0): bottom -> right side up to the
    # bay -> around the bay -> up to the top -> across with the notch ->
    # down the left side.
    outline = [(0, 0), (W, 0), (W, bay_y0), (W + bay_w, bay_y0),
               (W + bay_w, bay_y1), (W, bay_y1), (W, H), (n_x1, H),
               (n_x1, H - n_d), (n_x0, H - n_d), (n_x0, H), (0, H)]
    for i in range(len(outline)):
        ax, ay = outline[i]
        bx, by = outline[(i + 1) % len(outline)]
        p.walls.append((ax, ay, bx, by))
        p.columns.append((ax, ay))
    p.dim_h = W + bay_w
    p.dim_v = H
    _place_openings(p, rng, rng.randint(2, 3), rng.randint(2, 4))
    return p


# Scaled-up set (Jawad, 2026-12-05 02:42 PKT): 1000 computer-generated
# drawings across 9 plan types — the 100 verified base types plus floor
# plans and complex/irregular plans, with wider size/layout variation.
# Counts: single_rect 120, L_shape 100, U_shape 100, T_shape 80,
# multi_room 120, commercial_hall 80, floor_plan 200, courtyard 100,
# irregular 100 = 1000.
GENS = [('single_rect', gen_single, 120),
        ('L_shape', gen_lshape, 100),
        ('U_shape', gen_ushape, 100),
        ('T_shape', gen_tshape, 80),
        ('multi_room', gen_multi, 120),
        ('commercial_hall', gen_hall, 80),
        ('floor_plan', gen_floor, 200),
        ('courtyard', gen_courtyard, 100),
        ('irregular', gen_irregular, 100)]


# ---------------------------------------------------------------- render
class Renderer:
    def __init__(self, plan, style):
        self.plan = plan
        self.style = style
        dark = (style == 'dark')
        self.bg = (12, 12, 20) if dark else (255, 255, 255)
        self.ink = (225, 225, 225) if dark else (0, 0, 0)
        self.dim_ink = (180, 180, 180) if dark else (60, 60, 60)
        x0, y0, x1, y1 = plan.bbox()
        self.pw = x1 - x0
        self.ph = y1 - y0
        # plan area: x 90..420, y 70..580 (legend on the right; left margin
        # leaves room for the vertical dimension line + its text)
        ax0, ay0, ax1, ay1 = 90, 70, 420, 580
        s = min((ax1 - ax0) / self.pw, (ay1 - ay0) / self.ph)
        self.s = s
        self.ox = ax0 + ((ax1 - ax0) - self.pw * s) / 2 - x0 * s
        self.oy = ay1 - ((ay1 - ay0) - self.ph * s) / 2 + y0 * s  # py = oy - y*s

    def X(self, x):
        return self.ox + x * self.s

    def Y(self, y):
        return self.oy - y * self.s

    def box_px(self, x0, y0, x1, y1):
        """ft bbox (x0,y0 lower-left, x1,y1 upper-right) -> px (left, top, right, bottom)."""
        return (self.X(min(x0, x1)), self.Y(max(y0, y1)),
                self.X(max(x0, x1)), self.Y(min(y0, y1)))

    def wall_segments_ft(self):
        """Wall segments split at columns, shrunk by half a column at ends
        touching a column (the same segments as the YOLO wall labels).
        Segments shorter than 0.5 ft are dropped (same as the labels)."""
        segs = []
        for (ax, ay, bx, by) in self.plan.walls:
            # split points along this wall: column centres lying on it
            pts = [(ax, ay), (bx, by)]
            for (cx, cy) in self.plan.columns:
                if ay == by:  # horizontal wall
                    if cy == ay and min(ax, bx) < cx < max(ax, bx):
                        pts.append((cx, cy))
                else:         # vertical wall
                    if cx == ax and min(ay, by) < cy < max(ay, by):
                        pts.append((cx, cy))
            pts.sort()
            for i in range(len(pts) - 1):
                (px0, py0), (px1, py1) = pts[i], pts[i + 1]
                # shrink by half a column at each end that touches a column
                if ay == by:
                    lo = px0 + (COL / 2 if any(abs(c[0] - px0) < 1e-9 and abs(c[1] - ay) < 1e-9
                                               for c in self.plan.columns) else 0)
                    hi = px1 - (COL / 2 if any(abs(c[0] - px1) < 1e-9 and abs(c[1] - ay) < 1e-9
                                               for c in self.plan.columns) else 0)
                    if hi - lo < 0.5:
                        continue
                    segs.append((lo, ay, hi, ay))
                else:
                    lo = py0 + (COL / 2 if any(abs(c[1] - py0) < 1e-9 and abs(c[0] - ax) < 1e-9
                                               for c in self.plan.columns) else 0)
                    hi = py1 - (COL / 2 if any(abs(c[1] - py1) < 1e-9 and abs(c[0] - ax) < 1e-9
                                               for c in self.plan.columns) else 0)
                    if hi - lo < 0.5:
                        continue
                    segs.append((ax, lo, ax, hi))
        return segs

    def wall_boxes(self):
        """YOLO wall boxes: wall segments split at columns, never at openings."""
        t = WALL_T / 2
        boxes = []
        for (ax, ay, bx, by) in self.wall_segments_ft():
            if ay == by:
                boxes.append(self.box_px(ax, ay - t, bx, ay + t))
            else:
                boxes.append(self.box_px(ax - t, ay, ax + t, by))
        return boxes

    def draw(self):
        img = Image.new('RGB', (CANVAS, CANVAS), self.bg)
        dr = ImageDraw.Draw(img)
        f_lab = font(15)
        f_leg = font(13)
        f_dim = font(14)
        plan = self.plan
        # --- walls (QTO style: two thin 1px parallel lines = the wall faces,
        # hollow between — NOT a solid bar. Segments stop at the columns so
        # no wall line crosses a column's hollow interior.) ---
        t = WALL_T / 2
        for (ax, ay, bx, by) in self.wall_segments_ft():
            if ay == by:
                dr.line([self.X(ax), self.Y(ay - t), self.X(bx), self.Y(ay - t)],
                        fill=self.ink, width=1)
                dr.line([self.X(ax), self.Y(ay + t), self.X(bx), self.Y(ay + t)],
                        fill=self.ink, width=1)
            else:
                # Vertical wall: two VERTICAL parallel lines (the wall faces)
                # at x = ax - t and x = ax + t, running the full wall length.
                dr.line([self.X(ax - t), self.Y(ay), self.X(ax - t), self.Y(by)],
                        fill=self.ink, width=1)
                dr.line([self.X(ax + t), self.Y(ay), self.X(ax + t), self.Y(by)],
                        fill=self.ink, width=1)
        # --- columns (QTO style: HOLLOW outline squares, 1px border, white
        # inside — NOT solid filled. This is what makes a column readable
        # as a column and not a short wall.) ---
        _cx0, _cy0, _cx1, _cy1 = plan.bbox()
        for (cx, cy) in plan.columns:
            dr.rectangle(self.box_px(cx - COL / 2, cy - COL / 2, cx + COL / 2, cy + COL / 2),
                         outline=self.ink, width=1)
            lx, ly = self.X(cx), self.Y(cy)
            if abs(cy - _cy1) < 0.01:
                tx, ty = lx - 5, ly - 26
            elif abs(cy - _cy0) < 0.01:
                tx, ty = lx - 5, ly + 10
            elif abs(cx - _cx0) < 0.01:
                tx, ty = lx - 22, ly - 8
            elif abs(cx - _cx1) < 0.01:
                tx, ty = lx + 8, ly - 8
            else:
                tx, ty = lx - 22, ly - 8
            dr.text((tx, ty), 'C', font=f_lab, fill=self.ink)
        # --- windows ---
        _wx0, _wy0, _wx1, _wy1 = plan.bbox()
        for (x, y, o) in plan.windows:
            if o == 'H':
                dr.rectangle(self.box_px(x - WIN_W / 2, y - t, x + WIN_W / 2, y + t),
                             fill=self.bg)
                dr.line([self.X(x - WIN_W / 2), self.Y(y), self.X(x + WIN_W / 2), self.Y(y)],
                        fill=self.ink, width=1)
                wy = self.Y(y) - 26 if y >= (_wy0 + _wy1) / 2 else self.Y(y) + 8
                dr.text((self.X(x) - 5, wy), 'W', font=f_lab, fill=self.ink)
            else:
                dr.rectangle(self.box_px(x - t, y - WIN_W / 2, x + t, y + WIN_W / 2),
                             fill=self.bg)
                dr.line([self.X(x), self.Y(y - WIN_W / 2), self.X(x), self.Y(y + WIN_W / 2)],
                        fill=self.ink, width=1)
                wx = self.X(x) - 26 if x <= (_wx0 + _wx1) / 2 else self.X(x) + 8
                dr.text((wx, self.Y(y) - 8), 'W', font=f_lab, fill=self.ink)
        # --- doors (gap + leaf + swing arc + D label) ---
        for (x, y, o) in plan.doors:
            x0, y0, x1, y1 = plan.bbox()
            if o == 'H':
                # gap: clear the wall bar, draw leaf + arc inside the room
                dr.rectangle(self.box_px(x - DOOR_W / 2, y - t, x + DOOR_W / 2, y + t),
                             fill=self.bg)
                inside = +1 if y <= (y0 + y1) / 2 else -1   # swing toward plan centre
                ly0 = self.Y(y)
                ly1 = self.Y(y + inside * DOOR_W)
                lx = self.X(x - DOOR_W / 2)
                dr.line([lx, ly0, lx, ly1], fill=self.ink, width=2)
                dr.arc([lx, min(ly0, ly1), lx + DOOR_W * self.s, max(ly0, ly1)],
                       start=270 if inside > 0 else 0, end=360 if inside > 0 else 90,
                       fill=self.ink, width=1)
                dr.text((self.X(x) - 5, self.Y(y) + (18 if inside > 0 else -30)),
                        'D', font=f_lab, fill=self.ink)
            else:
                dr.rectangle(self.box_px(x - t, y - DOOR_W / 2, x + t, y + DOOR_W / 2),
                             fill=self.bg)
                inside = +1 if x <= (x0 + x1) / 2 else -1
                lx0 = self.X(x)
                lx1 = self.X(x + inside * DOOR_W)
                ly = self.Y(y - DOOR_W / 2)
                dr.line([lx0, ly, lx1, ly], fill=self.ink, width=2)
                _r = DOOR_W * self.s
                _bx0 = lx0 if inside > 0 else lx0 - _r
                dr.arc([_bx0, ly - _r, _bx0 + _r, ly],
                       start=270 if inside > 0 else 180, end=360 if inside > 0 else 270,
                       fill=self.ink, width=1)
                dr.text((self.X(x) + (18 if inside < 0 else -30), self.Y(y) - 8),
                        'D', font=f_lab, fill=self.ink)
        # --- dimension lines (overall width + depth, ft-in) ---
        x0, y0, x1, y1 = plan.bbox()
        # horizontal dim above the plan
        dy = self.Y(y1) - 34
        dr.line([self.X(x0), dy, self.X(x1), dy], fill=self.dim_ink, width=1)
        for xx in (self.X(x0), self.X(x1)):
            dr.line([xx - 4, dy - 4, xx + 4, dy + 4], fill=self.dim_ink, width=1)
        dr.text(((self.X(x0) + self.X(x1)) / 2 - 30, dy - 22),
                ft_in(plan.dim_h), font=f_dim, fill=self.ink)
        # vertical dim left of the plan
        dx = self.X(x0) - 30
        dr.line([dx, self.Y(y0), dx, self.Y(y1)], fill=self.dim_ink, width=1)
        for yy in (self.Y(y0), self.Y(y1)):
            dr.line([dx - 4, yy - 4, dx + 4, yy + 4], fill=self.dim_ink, width=1)
        # vertical text: draw horizontally (rotated text is an OCR edge case; keep it simple)
        dr.text((dx - 58, (self.Y(y0) + self.Y(y1)) / 2 - 8),
                ft_in(plan.dim_v), font=f_dim, fill=self.ink)
        # --- legend (right side) ---
        lx = 455
        ly = 300
        for i, line in enumerate(LEGEND):
            dr.text((lx, ly + i * 20), line, font=f_leg, fill=self.ink)
        return img

    def labels(self):
        """YOLO label lines (class cx cy w h, normalised) for this plan."""
        W = H = CANVAS
        lines = []

        def add(cls, l, t, r, b):
            l = max(0.0, min(l, W - 1))
            t = max(0.0, min(t, H - 1))
            r = max(0.0, min(r, W - 1))
            b = max(0.0, min(b, H - 1))
            if r - l < 1 or b - t < 1:
                return
            lines.append("%d %.6f %.6f %.6f %.6f" % (
                CLS[cls], ((l + r) / 2) / W, ((t + b) / 2) / H,
                (r - l) / W, (b - t) / H))

        for b in self.wall_boxes():
            add('Wall', *b)
        for (cx, cy) in self.plan.columns:
            add('Column', *self.box_px(cx - COL / 2, cy - COL / 2, cx + COL / 2, cy + COL / 2))
        x0, y0, x1, y1 = self.plan.bbox()
        for (x, y, o) in self.plan.doors:
            if o == 'H':
                inside = +1 if y <= (y0 + y1) / 2 else -1
                outer = -inside
                add('Door', *self.box_px(x - DOOR_W / 2,
                                         y + outer * WALL_T / 2,
                                         x + DOOR_W / 2,
                                         y + inside * DOOR_DEPTH))
            else:
                inside = +1 if x <= (x0 + x1) / 2 else -1
                outer = -inside
                add('Door', *self.box_px(x + outer * WALL_T / 2,
                                         y - DOOR_W / 2,
                                         x + inside * DOOR_DEPTH,
                                         y + DOOR_W / 2))
        for (x, y, o) in self.plan.windows:
            if o == 'H':
                add('Window', *self.box_px(x - WIN_W / 2, y - WALL_T / 2,
                                           x + WIN_W / 2, y + WALL_T / 2))
            else:
                add('Window', *self.box_px(x - WALL_T / 2, y - WIN_W / 2,
                                           x + WALL_T / 2, y + WIN_W / 2))
        return lines


# ---------------------------------------------------------------- DXF
def write_dxf(path, plan):
    """Minimal R12 DXF (LINE / LWPOLYLINE / ARC / TEXT), opens in AutoCAD."""
    def pt(x, y):
        return "%.3f\n%.3f" % (x, y)
    L = []

    def ent(code_pairs):
        for c, v in code_pairs:
            L.append(str(c))
            L.append(str(v))
    L += ['0', 'SECTION', '2', 'HEADER', '9', '$ACADVER', '1', 'AC1009',
          '0', 'ENDSEC',
          '0', 'SECTION', '2', 'TABLES',
          '0', 'TABLE', '2', 'LTYPE', '70', '1',
          '0', 'LTYPE', '2', 'Continuous', '70', '0', '3', '', '72', '65', '73', '0', '40', '0.0',
          '0', 'ENDTAB',
          '0', 'TABLE', '2', 'STYLE', '70', '1',
          '0', 'STYLE', '2', 'Standard', '70', '0', '40', '0.0', '41', '1.0', '50', '0.0',
          '71', '0', '42', '2.5', '3', 'txt', '4', '',
          '0', 'ENDTAB',
          '0', 'ENDSEC',
          '0', 'SECTION', '2', 'BLOCKS', '0', 'ENDSEC',
          '0', 'SECTION', '2', 'ENTITIES']
    t = WALL_T / 2

    def line(x0, y0, x1, y1):
        ent([('0', 'LINE'), ('8', '0'), ('100', 'AcDbEntity'), ('100', 'AcDbLine'),
             ('10', '%.3f' % x0), ('20', '%.3f' % y0), ('30', '0.0'),
             ('11', '%.3f' % x1), ('21', '%.3f' % y1), ('31', '0.0')])

    def rect_poly(x0, y0, x1, y1):
        ent([('0', 'LWPOLYLINE'), ('8', '0'), ('100', 'AcDbEntity'),
             ('100', 'AcDbPolyline'), ('90', '4'), ('70', '1'),
             ('10', '%.3f' % x0), ('20', '%.3f' % y0),
             ('10', '%.3f' % x1), ('20', '%.3f' % y0),
             ('10', '%.3f' % x1), ('20', '%.3f' % y1),
             ('10', '%.3f' % x0), ('20', '%.3f' % y1)])

    def text(x, y, s, h=0.5):
        ent([('0', 'TEXT'), ('8', '0'), ('100', 'AcDbEntity'), ('100', 'AcDbText'),
             ('10', '%.3f' % x), ('20', '%.3f' % y), ('30', '0.0'),
             ('40', '%.3f' % h), ('1', s), ('50', '0.0')])

    def arc(cx, cy, r, a0, a1):
        ent([('0', 'ARC'), ('8', '0'), ('100', 'AcDbEntity'),
             ('100', 'AcDbCircle'), ('100', 'AcDbArc'),
             ('10', '%.3f' % cx), ('20', '%.3f' % cy), ('30', '0.0'),
             ('40', '%.3f' % r), ('50', '%.1f' % a0), ('51', '%.1f' % a1)])

    for (ax, ay, bx, by) in plan.walls:
        if ay == by:
            rect_poly(ax, ay - t, bx, ay + t)
        else:
            rect_poly(ax - t, ay, ax + t, by)
    for (cx, cy) in plan.columns:
        rect_poly(cx - COL / 2, cy - COL / 2, cx + COL / 2, cy + COL / 2)
    x0, y0, x1, y1 = plan.bbox()
    for (x, y, o) in plan.doors:
        if o == 'H':
            inside = +1 if y <= (y0 + y1) / 2 else -1
            line(x - DOOR_W / 2, y, x - DOOR_W / 2, y + inside * DOOR_W)
            arc(x - DOOR_W / 2, y, DOOR_W, 0 if inside > 0 else 270,
                90 if inside > 0 else 0)
            text(x, y + inside * (DOOR_W + 0.5), 'D')
        else:
            inside = +1 if x <= (x0 + x1) / 2 else -1
            line(x, y - DOOR_W / 2, x + inside * DOOR_W, y - DOOR_W / 2)
            arc(x, y - DOOR_W / 2, DOOR_W, 90 if inside > 0 else 0,
                180 if inside > 0 else 90)
            text(x + inside * (DOOR_W + 0.5), y, 'D')
    for (x, y, o) in plan.windows:
        if o == 'H':
            line(x - WIN_W / 2, y, x + WIN_W / 2, y)
            text(x, y + 1.0, 'W')
        else:
            line(x, y - WIN_W / 2, x, y + WIN_W / 2)
            text(x + 1.0, y, 'W')
    for i, ln in enumerate(LEGEND):
        text(x1 + 2.0, y1 - i * 1.2, ln, h=0.6)
    L += ['0', 'ENDSEC', '0', 'EOF']
    with open(path, 'w', encoding='ascii') as f:
        f.write('\n'.join(L) + '\n')


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', required=True)
    ap.add_argument('--styles', default='white,dark')
    ap.add_argument('--preset', default='scaleup',
                    choices=['scaleup', 'v2'],
                    help="v2: the original 100-plan composition (single_rect 30, "
                         "L_shape 25, multi_room 30, commercial_hall 15) — "
                         "regenerates the verified base with the fixed renderer. "
                         "scaleup: the 1000-plan 9-type composition (default).")
    args = ap.parse_args()
    gens = GENS
    if args.preset == 'v2':
        gens = [('single_rect', gen_single, 30),
                ('L_shape', gen_lshape, 25),
                ('multi_room', gen_multi, 30),
                ('commercial_hall', gen_hall, 15)]
    out = args.out
    styles = [s.strip() for s in args.styles.split(',') if s.strip()]
    for d in ('images/white', 'images/dark', 'labels', 'dxf'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    # deterministic plan-type sequence: shuffled mix of the target counts
    types = []
    for name, _, count in gens:
        types += [name] * count
    while len(types) < args.n:
        types.append('single_rect')
    random.Random(args.seed).shuffle(types)
    types = types[:args.n]
    genmap = {name: g for name, g, _ in gens}
    manifest = []
    counts = {n: 0 for n in NAMES}
    for i, tname in enumerate(types, start=1):
        pid = 'SYN_%03d' % i
        rng = random.Random(args.seed * 1000 + i)
        plan = genmap[tname](pid, rng)
        # render both styles (same geometry, same labels)
        for style in styles:
            r = Renderer(plan, style)
            img = r.draw()
            img.save(os.path.join(out, 'images', style, pid + '.png'))
        r = Renderer(plan, 'white')
        lines = r.labels()
        with open(os.path.join(out, 'labels', pid + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
        write_dxf(os.path.join(out, 'dxf', pid + '.dxf'), plan)
        per = {n: 0 for n in NAMES}
        for ln in lines:
            per[NAMES[int(ln.split()[0])]] += 1
            counts[NAMES[int(ln.split()[0])]] += 1
        manifest.append({'plan_id': pid, 'type': tname,
                         'size_ft': [round(plan.dim_h, 2), round(plan.dim_v, 2)],
                         'dim_h': ft_in(plan.dim_h), 'dim_v': ft_in(plan.dim_v),
                         'counts': per, 'labels': len(lines)})
    with open(os.path.join(out, 'manifest.json'), 'w') as f:
        json.dump({'seed': args.seed, 'n_plans': args.n, 'styles': styles,
                   'classes': NAMES, 'total_labels': sum(counts.values()),
                   'per_class': counts, 'plans': manifest}, f, indent=2)
    with open(os.path.join(out, 'data.yaml'), 'w') as f:
        f.write("path: .\ntrain: images/white\nval: images/white\n"
                "nc: 4\nnames: ['Column', 'Door', 'Wall', 'Window']\n")
    print('generated %d plans (%s)' % (args.n, ', '.join(types[i] for i in (0,))))
    print('per-class labels:', counts, 'total:', sum(counts.values()))
    print('types:', {t: types.count(t) for t in sorted(set(types))})


if __name__ == '__main__':
    main()
