"""Wall post-processing for the pipeline — the SINGLE shared copy.

`merge_walls` is copied (logic unchanged) from redo_boq.py's
`_merge_walls`. It is copied here (not imported) so the pipeline is
self-contained. Audit finding F: this logic was duplicated in three
scripts (redo_boq.py, redo_boq_rcnn.py, redo_time.py); a fix in one copy
never reached the others. From now on there is exactly one copy, here.

`group_wall_counts` is the wall1/wall2 grouping (largest-gap split),
also previously copy-pasted in three places. It is now one function.

Method: the model detects wall SEGMENTS (split at doors/windows/columns
and occasional duplicates). The BOQ needs whole walls (a rectangular room
has 2 long + 2 short). Merge collinear adjacent segments and drop boxes
contained inside another wall box. This uses only the detections
themselves — it is standard post-processing (line merging), not a
ground-truth correction. Without it, Room 2 gives 6 walls (bottom split
by the door + a duplicate short segment) instead of 4.
"""


def merge_walls(walls, line_tol=10.0, gap_tol=120.0):
    """Merge wall-segment detections into whole walls.

    `walls`: list of dicts with 'box' [x1, y1, x2, y2] and
    'long_px'/'short_px'. Returns a new list. Steps: (1) drop any box
    whose area is >70% inside another wall box (duplicate); (2)
    repeatedly merge two walls that are collinear (same orientation,
    same line within `line_tol` px) and whose projections along the line
    overlap or are within `gap_tol` px (a door/window gap). The merged
    box is the union. Long/short lengths are recomputed. Finally, drop
    short false-positive fragments (a real room wall is long; a 35 px
    segment below the room is a dimension line, not a wall) — any wall
    shorter than 30% of the longest is dropped.
    """
    def _area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def _overlap(a, b):
        x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return x * y

    kept = []
    for w in sorted(walls, key=lambda d: _area(d['box']), reverse=True):
        b = w['box']
        if any(_overlap(b, k['box']) > 0.70 * _area(b) for k in kept):
            continue
        kept.append(w)
    walls = kept

    def _horiz(w):
        return (w['box'][2] - w['box'][0]) >= (w['box'][3] - w['box'][1])

    def _can_merge(a, b):
        if _horiz(a) != _horiz(b):
            return False
        if _horiz(a):
            cy_a = (a['box'][1] + a['box'][3]) / 2
            cy_b = (b['box'][1] + b['box'][3]) / 2
            if abs(cy_a - cy_b) > line_tol:
                return False
            gap = max(a['box'][0], b['box'][0]) - min(a['box'][2], b['box'][2])
            return gap <= gap_tol
        cy_a = (a['box'][0] + a['box'][2]) / 2
        cy_b = (b['box'][0] + b['box'][2]) / 2
        if abs(cy_a - cy_b) > line_tol:
            return False
        gap = max(a['box'][1], b['box'][1]) - min(a['box'][3], b['box'][3])
        return gap <= gap_tol

    def _union(a, b):
        x1 = min(a['box'][0], b['box'][0])
        y1 = min(a['box'][1], b['box'][1])
        x2 = max(a['box'][2], b['box'][2])
        y2 = max(a['box'][3], b['box'][3])
        w = dict(a)
        w['box'] = [x1, y1, x2, y2]
        w['long_px'] = max(x2 - x1, y2 - y1)
        w['short_px'] = min(x2 - x1, y2 - y1)
        w['score'] = max(a['score'], b['score'])
        return w

    changed = True
    while changed:
        changed = False
        for i in range(len(walls)):
            for j in range(i + 1, len(walls)):
                if _can_merge(walls[i], walls[j]):
                    walls[i] = _union(walls[i], walls[j])
                    del walls[j]
                    changed = True
                    break
            if changed:
                break
    if walls:
        longest = max(w['long_px'] for w in walls)
        walls = [w for w in walls if w['long_px'] >= 0.30 * longest]
    return walls


def group_wall_counts(walls):
    """Group merged walls into Wall1 (long) / Wall2 (short) counts.

    Split at the largest gap in the sorted-by-length list (rectangular
    rooms: 2 long + 2 short; L-shaped rooms: the split falls where the
    lengths change). Returns (n_wall1, n_wall2). With 0 or 1 walls the
    split is trivial. This is the same rule redo_boq.py used, now in one
    place.
    """
    if not walls:
        return 0, 0
    ls = sorted([d['long_px'] for d in walls], reverse=True)
    if len(ls) < 2:
        return len(ls), 0
    gaps = [(ls[i] - ls[i + 1], i) for i in range(len(ls) - 1)]
    _, split = max(gaps)
    return split + 1, len(ls) - split - 1


def wall_bbox(walls):
    """Bounding box of all merged walls: [x1, y1, x2, y2] in pixels.

    Used by the BOQ generator (fix F2) to derive the room's footprint
    from the detected geometry and cross-check the OCR floor dims.
    Returns None when there are no walls.
    """
    if not walls:
        return None
    return [min(w['box'][0] for w in walls), min(w['box'][1] for w in walls),
            max(w['box'][2] for w in walls), max(w['box'][3] for w in walls)]
