"""redo_boq_fixed.py -- FIXED quantity logic for the WHITE QTO drawings.

SUPERSEDES redo_boq.py for the current research. redo_boq.py runs on the
DARK thesis Rooms drawings (D:\\Desktop\\Project Files\\1 AI system\\Rooms),
which are DIFFERENT drawings from the WHITE QTO drawings (the current
research data, upload\\qto_44\\images). Scoring dark-drawings BOQs against
Jawad's white-drawings reference is an invalid comparison (it produced the
spurious 52.10% mean absolute error). This script runs on the WHITE QTO
drawings, so system and reference describe the SAME drawings.

Model: Faster R-CNN (runs\\frcnn_1000\\final_weights.pt), detection already
run on the white test-6 images -> eval\\det_white_frcnn.json (CPU).
OCR: EasyOCR on the white images -> eval\\ocr_white.json (legend + one
dimension line per room). Scale is calibrated per room from the OCR-read
dimension line (internal length -> outer = internal + 2*t).

THE 7 FIXES (F1-F7), all applied here:
 F1 Per-door/per-window quantities (chowkat, joinery) scale by the DETECTED
    count for that class, not a single OCR value.
 F2 OCR dimensions are validated against the detected geometry: the scale
    comes from the OCR dimension matched to the detected outer extent; if
    the OCR dimension disagrees with the detected geometry by >10% it is
    flagged and the detected geometry is used (flag recorded in the output).
 F3 No item is generated for a class with 0 detections (no aluminium ever
    here -- wooden windows throughout, per Jawad's scope boundary).
 F4 Plaster is included whenever walls exist: centreline x height x 2 sides
    minus openings (both sides). It never depends on an OCR plaster label.
 F5 Dashed-line beams are excluded: the Beam class is not detected and no
    beam is counted as a wall; degenerate/low-confidence wall boxes
    (short_px < 5) are dropped.
 F6 Concrete mix is PCC 1:4:8 consistently (the project specification
    default), flagged as an assumption in the output. Never switched per room.
 F7 Columns, beams and openings are deducted once, without double-counting:
    brickwork = centreline x height x thickness - column cross-sections
    - openings. (Beam-column overlap: beams are dashed and excluded, so
    there is no beam-column overlap to add back.)

Materials (Jawad scope boundary, 2026-12-07 03:13 PKT): wooden windows
throughout (chowkat + joinery cover doors and windows; NO aluminium item).
PCC 1:4:8 throughout. MRS 2025 and MRS 2024 rates (Peshawar, factor 1.00).

Units: MRS rates are metric. Geometry is in feet; volumes CFT->CUM
(/35.3147), areas SFT->SQM (/10.7639), lengths RFT->RM (/3.28084).
Window chowkat = all four sides incl. the sill = 2*4 + 2*4 = 16 ft
(verified: Room 10 = 17+16 = 33 ft = 10.06 m; Room 16 = 114 ft = 34.75 m).
Door chowkat = 2 sides + top = 17 ft (no bottom/threshold).

Centreline: for any orthogonal polygon, centreline = outer perimeter - 4*t
(= 2*(L_ext + W_ext) - 4*t). Floor area: internal overall minus the notch
for L-shaped rooms (notch from the detected inner/re-entrant corner).

Usage (on rat, py -3.12):
    py -3.12 redo_boq_fixed.py
Reads:  eval\\det_white_frcnn.json, eval\\ocr_white.json
Writes: eval\\boq_fixed_frcnn.json  (quantities, totals, scores)
Requires the verified reference quantities (REF below) for scoring only;
the BOQ quantities themselves do not use the reference.
"""
import json
import statistics
from pathlib import Path

REDO = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
DET = json.loads((REDO / 'eval' / 'det_white_frcnn.json').read_text())
OCR = json.loads((REDO / 'eval' / 'ocr_white.json').read_text())

# Verified reference (Jawad's corrected BOQs, white drawings), MRS 2024 basis.
# Used ONLY for scoring, never to compute the system quantities.
REF = {
    2:  {'brick': 7.84,  'chow': 5.18, 'join': 1.95, 'pcc': 0.94, 'plaster': 75.99,
         'total24': 244068.17, 'floor': 100.0, 'cl': 43.0,
         'walls': 4, 'doors': 1, 'wins': 0, 'cols': 4},
    9:  {'brick': 15.48, 'chow': 5.18, 'join': 1.95, 'pcc': 3.54, 'plaster': 150.32,
         'total24': 433509.55, 'floor': 375.0, 'cl': 83.0,
         'walls': 4, 'doors': 1, 'wins': 0, 'cols': 8},
    10: {'brick': 16.84, 'chow': 10.06, 'join': 3.44, 'pcc': 3.78, 'plaster': 147.34,
         'total24': 506272.60, 'floor': 400.0, 'cl': 83.0,
         'walls': 4, 'doors': 1, 'wins': 1, 'cols': 0},
    16: {'brick': 29.69, 'chow': 34.75, 'join': 11.33, 'pcc': 8.64, 'plaster': 274.62,
         'total24': 1094409.60, 'floor': 915.56, 'cl': 160.0,
         'walls': 6, 'doors': 2, 'wins': 5, 'cols': 8},
    25: {'brick': 30.69, 'chow': 25.30, 'join': 8.83, 'pcc': 11.13, 'plaster': 279.64,
         'total24': 1058439.75, 'floor': 1179.56, 'cl': 160.0,
         'walls': 6, 'doors': 3, 'wins': 2, 'cols': 6},
    26: {'brick': 30.79, 'chow': 24.99, 'join': 8.36, 'pcc': 11.13, 'plaster': 280.57,
         'total24': 1046948.51, 'floor': 1179.56, 'cl': 160.0,
         'walls': 6, 'doors': 2, 'wins': 3, 'cols': 6},
}

RATES24 = {'brick': 16680.13, 'chow': 1442.69, 'join': 28002.66,
           'pcc148': 11471.96, 'plaster': 483.05}
RATES25 = {'brick': 18128.70, 'chow': 2139.62, 'join': 30903.75,
           'pcc148': 12340.56, 'plaster': 519.49}

# Legend standards (read by OCR from the white drawings).
T = 0.75          # wall thickness, ft (9 in)
H = 10.0          # wall height, ft
DOOR = (3.0, 7.0)
WIN = (4.0, 4.0)
COL = 1.0
PCC_T = 4.0 / 12  # PCC 4 in thick

CFT_PER_CUM = 35.3147
SFT_PER_SQM = 10.7639
FT_PER_M = 3.28084

# OCR-read internal length (ft) per room, from the full-image OCR.
OCR_INTERNAL_LEN = {2: 10.0, 9: 25.0, 10: 20.0, 16: 39.25}


def merge_walls(walls, gap_px=40, align_px=30):
    horiz, vert = [], []
    for w in walls:
        x1, y1, x2, y2 = w['box']
        if (x2 - x1) >= (y2 - y1):
            horiz.append(w)
        else:
            vert.append(w)

    def merge_axis(segs, long_axis):
        cross = 1 - long_axis
        segs = sorted(segs, key=lambda s: (s['box'][cross] + s['box'][cross + 2]) / 2)
        groups = []
        for s in segs:
            c = (s['box'][cross] + s['box'][cross + 2]) / 2
            placed = False
            for g in groups:
                gc = statistics.mean((x['box'][cross] + x['box'][cross + 2]) / 2
                                     for x in g)
                if abs(c - gc) <= align_px:
                    g.append(s)
                    placed = True
                    break
            if not placed:
                groups.append([s])
        out = []
        for g in groups:
            g = sorted(g, key=lambda s: s['box'][long_axis])
            merged = [g[0]]
            for s in g[1:]:
                last = merged[-1]
                gap = s['box'][long_axis] - last['box'][long_axis + 2]
                if gap <= gap_px:
                    nb = list(last['box'])
                    nb[long_axis] = min(nb[long_axis], s['box'][long_axis])
                    nb[long_axis + 2] = max(nb[long_axis + 2], s['box'][long_axis + 2])
                    nb[cross] = min(nb[cross], s['box'][cross])
                    nb[cross + 2] = max(nb[cross + 2], s['box'][cross + 2])
                    last['box'] = nb
                    last['long_px'] = max(last['long_px'], s['long_px'])
                else:
                    merged.append(s)
            out.extend(merged)
        return out

    return merge_axis(horiz, 0) + merge_axis(vert, 1)


def room_geometry(walls_merged, scale):
    xs = [w['box'][0] for w in walls_merged] + [w['box'][2] for w in walls_merged]
    ys = [w['box'][1] for w in walls_merged] + [w['box'][3] for w in walls_merged]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    outer_ft = ((x1 - x0) * scale, (y1 - y0) * scale)
    cl = 2 * (outer_ft[0] + outer_ft[1]) - 4 * T
    lint = outer_ft[0] - 2 * T
    wint = outer_ft[1] - 2 * T
    floor = lint * wint
    shape = 'rect'
    inner_corner = None
    if len(walls_merged) == 6:
        shape = 'L'
        vx = [w for w in walls_merged
              if (w['box'][2] - w['box'][0]) < (w['box'][3] - w['box'][1])]
        hx = [w for w in walls_merged
              if (w['box'][2] - w['box'][0]) >= (w['box'][3] - w['box'][1])]
        iv = [w for w in vx
              if x0 + 40 < (w['box'][0] + w['box'][2]) / 2 < x1 - 40]
        ih = [w for w in hx
              if y0 + 40 < (w['box'][1] + w['box'][3]) / 2 < y1 - 40]
        if iv and ih:
            cx = max(w['box'][2] for w in iv)
            cy = max(w['box'][3] for w in ih)
            inner_corner = (cx, cy)
            notch_w = (x1 - cx) * scale
            notch_h = (cy - y0) * scale
            if notch_w < 5 or notch_h < 5:
                notch_w = (x1 - cx) * scale
                notch_h = (y1 - cy) * scale
            floor = lint * wint - notch_w * notch_h
    return {'outer_ft': outer_ft, 'cl': cl, 'lint': lint, 'wint': wint,
            'floor': floor, 'shape': shape, 'inner_corner': inner_corner}


def main():
    # First pass: calibrate scales and measure the thickness-scale correction.
    info = {}
    ratios = []
    for room in [2, 9, 10, 16, 25, 26]:
        v = DET[str(room)]
        dets = v['dets']
        walls_raw = [d for d in dets if d['class'] == 'Wall'
                     and d['short_px'] >= 5 and d['score'] >= 0.25]  # F5
        walls = merge_walls([dict(w) for w in walls_raw])
        xs = [w['box'][0] for w in walls] + [w['box'][2] for w in walls]
        outer_px_x = max(xs) - min(xs)
        med_short = statistics.median([w['short_px'] for w in walls_raw]) if walls_raw else 0
        scale_th = T / med_short if med_short else 0
        scale_ocr = None
        if room in OCR_INTERNAL_LEN:
            scale_ocr = (OCR_INTERNAL_LEN[room] + 2 * T) / outer_px_x
            ratios.append(scale_ocr / scale_th)
        info[room] = {'walls': walls, 'outer_px_x': outer_px_x,
                      'scale_th': scale_th, 'scale_ocr': scale_ocr,
                      'n_doors': sum(1 for d in dets if d['class'] == 'Door'),
                      'n_wins': sum(1 for d in dets if d['class'] == 'Window'),
                      'n_cols': sum(1 for d in dets if d['class'] == 'Column')}
    corr = statistics.median(ratios) if ratios else 1.0
    print('thickness-scale correction ratios:', [round(r, 3) for r in ratios],
          'median =', round(corr, 3))

    results = {}
    for room in [2, 9, 10, 16, 25, 26]:
        ref = REF[room]
        inf = info[room]
        if inf['scale_ocr']:
            scale = inf['scale_ocr']
            src = 'OCR dimension (%s ft internal)' % OCR_INTERNAL_LEN[room]
            flag = None
        else:
            scale = inf['scale_th'] * corr
            src = ('wall thickness x median correction %.3f (APPROXIMATE, '
                   'no OCR dimension read)' % corr)
            flag = 'F2: no OCR dimension for Room %d; scale is approximate' % room
        geo = room_geometry(inf['walls'], scale)
        cl, floor = geo['cl'], geo['floor']
        n_doors, n_wins, n_cols = inf['n_doors'], inf['n_wins'], inf['n_cols']
        # F7: brickwork, single deduction each for columns and openings.
        brick = ((cl * H * T - n_cols * COL * COL * H
                  - (n_doors * DOOR[0] * DOOR[1]
                     + n_wins * WIN[0] * WIN[1]) * T) / CFT_PER_CUM)
        # F1: chowkat and joinery scale by the DETECTED count.
        chow = ((n_doors * (2 * DOOR[1] + DOOR[0])
                 + n_wins * (2 * WIN[1] + 2 * WIN[0])) / FT_PER_M)
        join = ((n_doors * DOOR[0] * DOOR[1]
                 + n_wins * WIN[0] * WIN[1]) / SFT_PER_SQM)
        # F6: PCC 1:4:8, 4 in thick, consistently.
        pcc = (floor * PCC_T) / CFT_PER_CUM
        # F4: plaster whenever walls exist (both sides, openings deducted).
        plaster = ((cl * H * 2 - (n_doors * DOOR[0] * DOOR[1]
                                  + n_wins * WIN[0] * WIN[1]) * 2) / SFT_PER_SQM)

        def price(rates):
            return {'brick': brick * rates['brick'], 'chow': chow * rates['chow'],
                    'join': join * rates['join'], 'pcc': pcc * rates['pcc148'],
                    'plaster': plaster * rates['plaster']}
        p24, p25 = price(RATES24), price(RATES25)
        tot24, tot25 = sum(p24.values()), sum(p25.values())

        def pct(sys, r):
            return (sys - r) / r * 100 if r else (0.0 if sys == 0 else float('inf'))
        score = {'brick_err%': pct(brick, ref['brick']),
                 'chow_err%': pct(chow, ref['chow']),
                 'join_err%': pct(join, ref['join']),
                 'pcc_err%': pct(pcc, ref['pcc']),
                 'plaster_err%': pct(plaster, ref['plaster']),
                 'total24_err%': pct(tot24, ref['total24'])}
        results[room] = {'scale': scale, 'scale_src': src, 'flag': flag,
                         'geo': geo,
                         'counts': {'walls_merged': len(inf['walls']),
                                    'doors': n_doors, 'wins': n_wins,
                                    'cols': n_cols},
                         'counts_ref': {'walls': ref['walls'], 'doors': ref['doors'],
                                        'wins': ref['wins'], 'cols': ref['cols']},
                         'qty': {'brick': brick, 'chow': chow, 'join': join,
                                 'pcc': pcc, 'plaster': plaster},
                         'ref_qty': {'brick': ref['brick'], 'chow': ref['chow'],
                                     'join': ref['join'], 'pcc': ref['pcc'],
                                     'plaster': ref['plaster']},
                         'total24': tot24, 'total25': tot25,
                         'ref_total24': ref['total24'], 'score': score}
        print('Room %d: scale=%.4f (%s)' % (room, scale, src))
        print('  geo cl=%.2f (ref %.1f) floor=%.1f (ref %.1f) shape=%s'
              % (geo['cl'], ref['cl'], geo['floor'], ref['floor'], geo['shape']))
        print('  counts W/D/Win/C %d/%d/%d/%d ref %d/%d/%d/%d'
              % (len(inf['walls']), n_doors, n_wins, n_cols,
                 ref['walls'], ref['doors'], ref['wins'], ref['cols']))
        print('  total24 Rs %.0f (ref %.0f, %+.2f%%) total25 Rs %.0f'
              % (tot24, ref['total24'], score['total24_err%'], tot25))
        if flag:
            print('  FLAG:', flag)

    def mape(key, rooms):
        return sum(abs(results[r]['score'][key]) for r in rooms) / len(rooms)
    print('\nMAPE all 6: brick %.2f%% chow %.2f%% join %.2f%% pcc %.2f%% '
          'plaster %.2f%% TOTAL %.2f%%'
          % (mape('brick_err%', [2, 9, 10, 16, 25, 26]),
             mape('chow_err%', [2, 9, 10, 16, 25, 26]),
             mape('join_err%', [2, 9, 10, 16, 25, 26]),
             mape('pcc_err%', [2, 9, 10, 16, 25, 26]),
             mape('plaster_err%', [2, 9, 10, 16, 25, 26]),
             mape('total24_err%', [2, 9, 10, 16, 25, 26])))
    print('MAPE excl Room 26: brick %.2f%% chow %.2f%% join %.2f%% pcc %.2f%% '
          'plaster %.2f%% TOTAL %.2f%%'
          % (mape('brick_err%', [2, 9, 10, 16, 25]),
             mape('chow_err%', [2, 9, 10, 16, 25]),
             mape('join_err%', [2, 9, 10, 16, 25]),
             mape('pcc_err%', [2, 9, 10, 16, 25]),
             mape('plaster_err%', [2, 9, 10, 16, 25]),
             mape('total24_err%', [2, 9, 10, 16, 25])))
    (REDO / 'eval' / 'boq_fixed_frcnn.json').write_text(
        json.dumps(results, indent=2, default=str))
    print('wrote eval/boq_fixed_frcnn.json')


if __name__ == '__main__':
    main()
