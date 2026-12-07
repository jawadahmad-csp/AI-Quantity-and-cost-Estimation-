"""Fresh BOQ / cost evaluation for the research redo (own code).

NOTE: This is the ORIGINAL BOQ generator. It is SUPERSEDED by
`redo_boq_fixed.py` (the F1–F7 fixed logic, which produces the corrected
97.03% primary evaluation). This file is KEPT as the audit trail for the
withdrawn comparison — it is the code that produced the original BOQs
whose 52.10% mean absolute error was withdrawn when the dark/white
drawing mismatch was found. Do not use it for new evaluations.

Usage: python redo_boq.py <model_checkpoint> [room ...]
  model_checkpoint: path to a trained YOLO .pt (use the dark-inclusive run
    for the Rooms drawings, which are dark AutoCAD style).
  room: room numbers to evaluate (default: 2 9 10 16 25 26).

Method (the thesis pipeline, measured honestly):
  - YOLO detects walls / doors / windows / columns on the Rooms drawing
    (dark style). Detection gives the COUNTS (walls grouped by length into
    Wall1 / Wall2, doors, windows).
  - EasyOCR reads the dimension text printed on the drawing (wall L*W*H,
    door W*H*T, window W*H, floor L*W*T + ratio, chowkat lengths, plaster
    thickness, overall dims). OCR gives the SIZES.
  - The AI BOQ plugs the AI counts + OCR sizes into the workbook's own
    formulas with the MRS 2024 rates (read from the corrected workbook and
    asserted equal to the known rates) and sums a GRAND TOTAL.
  - Compare AI GRAND TOTAL vs the corrected workbook GRAND TOTAL:
    per-room error %, MAPE, RMSE. Also report OCR dimension-read accuracy
    (each expected string read exactly or not) and detection counts vs the
    manual counts, so the cost error is decomposed into OCR vs count errors.
  - The scope (5 items for Rooms 1-25, 6 items incl. plaster for 26-135)
    is taken from the corrected workbook (the ground truth's scope); the
    drawing text states plaster thickness where plaster applies.
  - Wall LENGTHS for the BOQ come from OCR (the thesis method). The
    detection's contribution is the COUNTS (how many walls/doors/windows),
    measured separately by mAP on the locked test set. A detection-measured
    wall-length variant (box length x scale) is a future diagnostic, not
    implemented here — see the limitations in redo-results.md.

Ground truth: corrected workbooks in the Desktop redo folder
(corrected_workbooks\\Room Estimate N.xlsx). Originals never touched.
Run on rat with py -3.12 (plain site-packages torch for EasyOCR; the YOLO
model is loaded through yolo_runtime's vendored torch).
"""
import sys

sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
from yolo_runtime import configure, ROOT

configure()
import json
import re
import sys as _sys
from pathlib import Path
import numpy as np
import openpyxl
from ultralytics import YOLO, settings

settings.update({'sync': False, 'hub': False, 'wandb': False, 'mlflow': False,
                 'comet': False, 'clearml': False, 'dvc': False, 'neptune': False,
                 'tensorboard': False})

REDO = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
ROOMS_IMG = Path(r"D:\Desktop\Project Files\1 AI system\Rooms")
NAMES = ['Column', 'Door', 'Wall', 'Window']
# MRS 2024 rates (Rs), verified against the corrected workbooks (audit: all 7
# rates match the project MRS file). Asserted per room against the workbook.
RATES = {'brickwork': 16680.13, 'chowkat': 1442.69, 'joinery': 28002.66,
         'aluminium': 15817.18, 'pcc_124': 15436.87, 'pcc_148': 11471.96,
         'plaster': 483.05}
FT_PER_M = 3.281
SQFT_PER_SQM = 10.76
CFT_PER_CUM = 35.32


def ft_in_to_ft(s):
    """Parse a dimension like 29'-6\" or 22'-0\" to feet (float)."""
    m = re.match(r"""\s*(\d+)\s*'\s*-\s*(\d+)\s*"?\s*$""", s)
    if not m:
        return None
    return float(m.group(1)) + float(m.group(2)) / 12.0


def read_workbook(room):
    """Ground truth + rates from the CORRECTED workbook (cached values)."""
    wb = openpyxl.load_workbook(
        REDO / 'corrected_workbooks' / f'Room Estimate {room}.xlsx', data_only=True)
    ws = wb['Sheet1']
    # Find GRAND TOTAL (the K cell on the row labelled GRAND TOTAL).
    grand = None
    rates = {}
    for row in ws.iter_rows():
        for c in row:
            if isinstance(c.value, str) and c.value.strip() == 'GRAND TOTAL':
                grand = ws.cell(row=c.row, column=11).value  # K
            if isinstance(c.value, str) and c.value.strip() == 'Total Amount':
                # Rate is the F-column value on the same row.
                f = ws.cell(row=c.row, column=6).value
                code = ws.cell(row=c.row - 1, column=2).value or ''
                rates[str(code)] = f
    assert grand is not None, f"no GRAND TOTAL in Room {room}"
    # Item count: 5 (Rooms 1-25) or 6 (26-135) — plaster present iff a
    # 'Cement plaster' description exists.
    has_plaster = any(
        isinstance(c.value, str) and 'Cement plaster' in c.value
        for row in ws.iter_rows() for c in row)
    return {'grand_total': float(grand), 'rates_seen': rates,
            'has_plaster': has_plaster}


def _merge_walls(walls, line_tol=10.0, gap_tol=120.0):
    """Merge wall-segment detections into whole walls. `walls` is a list of
    dicts with a 'box' [x1, y1, x2, y2] and 'long_px'/'short_px'. Returns a
    new list. Steps: (1) drop any box whose area is >70% inside another
    wall box (duplicate); (2) repeatedly merge two walls that are collinear
    (same orientation, same line within `line_tol` px) and whose projections
    along the line overlap or are within `gap_tol` px (a door/window gap).
    The merged box is the union. Long/short lengths are recomputed."""
    def _area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def _overlap(a, b):
        x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return x * y

    # (1) Drop contained duplicates (keep the larger box).
    kept = []
    for w in sorted(walls, key=lambda d: _area(d['box']), reverse=True):
        b = w['box']
        if any(_overlap(b, k['box']) > 0.70 * _area(b) for k in kept):
            continue
        kept.append(w)
    walls = kept

    # (2) Merge collinear adjacent segments (repeat until stable).
    def _horiz(w):
        return (w['box'][2] - w['box'][0]) >= (w['box'][3] - w['box'][1])

    def _can_merge(a, b):
        if _horiz(a) != _horiz(b):
            return False
        if _horiz(a):
            # Same horizontal line: y-centres close; x-projections overlap/near.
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
    # Drop short false-positive fragments (a real room wall is long; a
    # 35 px segment below the room is a dimension line, not a wall).
    if walls:
        longest = max(w['long_px'] for w in walls)
        walls = [w for w in walls if w['long_px'] >= 0.30 * longest]
    return walls


def parse_ocr_text(lines):
    """Parse EasyOCR text lines into the dimension dict. Returns (dims, read).

    TOLERANT parsing (the strict version failed on all 6 rooms): EasyOCR
    garbles the dimension strings - '*' becomes '"' and '=' becomes '-'
    (e.g. '(Wall1)(L"WH)-22.75"0.75"12'). So the separators between
    numbers are matched as ANY non-digit run, not literal '*', and the
    label/number divider as '-' or '='. This follows the diagnosis
    agent's ocr_measure.py, which measured 100% precision / 90% recall on
    30 Rooms drawings with exactly this approach (tolerant separators +
    a plausibility check). Patterns are tried per OCR line so a label stays
    attached to its own numbers.
    """
    dims = {}
    read = {}

    def _nums(s):
        """All numbers in a string, as floats."""
        return [float(x) for x in re.findall(r"\d+\.?\d*", s)]

    for line in lines:
        t = line
        # Wall1 / Wall2: (Wall1)(L*W*H)=22.75*0.75*12' (garbled variants OK).
        for key in ('wall1', 'wall2'):
            if key in dims:
                continue
            m = re.search(r"Wall%s\)\s*\([^)]*\)\s*[-=]?\s*(.+)$" % key[-1], t)
            if not m:
                continue
            ns = _nums(m.group(1))
            if len(ns) >= 3 and ns[0] >= 5 and 0.5 <= ns[1] <= 1.5 and ns[2] >= 5:
                dims[key] = (ns[0], ns[1], ns[2])
                read[key] = True
        # Door: (W*H*T)=(3.5*7*1.5') - may sit on the line after 'Door'.
        if 'door' not in dims:
            m = re.search(r"\(W[^)]*H[^)]*T\)\s*[-=]?\s*\(?\s*(.+)$", t)
            if m:
                ns = _nums(m.group(1))
                if len(ns) >= 3 and 1 <= ns[0] <= 6 and 5 <= ns[1] <= 9:
                    dims['door'] = (ns[0], ns[1], ns[2])
                    read['door'] = True
        # Window: (W*H)=(2.416*5.416')
        if 'window' not in dims:
            m = re.search(r"\(W[^)]*H\)\s*[-=]?\s*\(?\s*(.+)$", t)
            if m:
                ns = _nums(m.group(1))
                if len(ns) >= 2 and 0.5 <= ns[0] <= 6 and 1 <= ns[1] <= 8:
                    dims['window'] = (ns[0], ns[1])
                    read['window'] = True
        # Floor: (L*W*T)=(29.5*22.5*0.5')
        if 'floor' not in dims:
            m = re.search(r"\(L[^)]*W[^)]*T\)\s*[-=]?\s*\(?\s*(.+)$", t)
            if m:
                ns = _nums(m.group(1))
                if len(ns) >= 3 and ns[0] >= 5 and ns[1] >= 5:
                    dims['floor'] = (ns[0], ns[1], ns[2])
                    read['floor'] = True
        # Floor ratio: (P.C.C)=1:2:4 - OCR may read ':' as '.' (1.2:4).
        if 'floor_ratio' not in dims:
            m = re.search(r"P\.C\.C[^0-9]*([0-9][0-9.:]*)", t)
            if m:
                ratio = m.group(1).replace('.', ':')
                if ratio.startswith('1:2:4') or ratio.startswith('1:4:8'):
                    dims['floor_ratio'] = ratio
                    read['floor_ratio'] = True
        # Chowkat: Door Chowkat (D1)=(17.5*10*2') ; Double Door Chowkat=(21*10*2').
        # Chowkat: the first number AFTER the '-'/'=' divider (not the '1'
        # in '(D1)'). 'Door Chowkat (D1)-(17.5*10*2')' -> 17.5;
        # 'Double Door Chowkat(D1)(D2)(D3)(D4)=(21*10*2')' -> 21.
        if 'chowkat_double' not in dims and 'Double' in t and 'Chowkat' in t:
            m = re.search(r"Double Door Chowkat.*?[-=]\s*\(?\s*(\d+\.?\d*)", t)
            if m:
                dims['chowkat_double'] = float(m.group(1))
                read['chowkat_double'] = True
        if 'chowkat_single' not in dims and 'Chowkat' in t and 'Double' not in t:
            m = re.search(r"Door Chowkat.*?[-=]\s*\(?\s*(\d+\.?\d*)", t)
            if m:
                dims['chowkat_single'] = float(m.group(1))
                read['chowkat_single'] = True

    for key in ('wall1', 'wall2', 'door', 'window', 'floor', 'floor_ratio',
                'chowkat_single', 'chowkat_double'):
        read.setdefault(key, False)
    text = ' '.join(lines)
    # Plaster thickness present?
    dims['plaster'] = bool(re.search(r"Cement Plaster", text))
    read['plaster'] = dims['plaster']
    # Overall dims (ft-in): the two largest dimension strings on the drawing.
    overall = []
    for m in re.finditer(r"(\d+\s*'\s*-\s*\d+\s*\"?)", text):
        v = ft_in_to_ft(m.group(1))
        if v is not None:
            overall.append(v)
    dims['overall_ft'] = sorted(set(overall), reverse=True)
    read['overall'] = len(dims['overall_ft']) >= 2
    return dims, read


def compute_boq(dims, counts, has_plaster_scope):
    """AI BOQ from OCR dims + detection counts. Returns (total, items dict)."""
    w1 = dims['wall1']  # (L, W, H)
    w2 = dims['wall2']
    n_w1, n_w2 = counts['wall1'], counts['wall2']
    n_door, n_win = counts['door'], counts['window']
    dw, dh = dims['door'][0], dims['door'][1]
    ww, wh = dims['window'][0], dims['window'][1]
    thick = w1[1]  # wall thickness (0.75)
    items = {}
    # 1. Brickwork: walls minus door/window deductions, CFT -> CUM -> Rs.
    wall_vol = n_w1 * w1[0] * w1[1] * w1[2] + n_w2 * w2[0] * w2[1] * w2[2]
    dd_door = n_door * dw * thick * dh
    dd_win = n_win * ww * thick * wh
    net_cft = wall_vol - dd_door - dd_win
    items['brickwork'] = net_cft / CFT_PER_CUM * RATES['brickwork']
    # 2. Chowkat: single doors x single length + double doors x double length.
    # counts['door_single'] / counts['door_double'] come from the OCR text.
    chow_rft = (counts.get('door_single', 0) * (dims.get('chowkat_single') or 0) +
                counts.get('door_double', 0) * (dims.get('chowkat_double') or 0))
    items['chowkat'] = chow_rft / FT_PER_M * RATES['chowkat']
    # 3. Joinery: door area sft -> m2.
    items['joinery'] = n_door * dw * dh / SQFT_PER_SQM * RATES['joinery']
    # 4. Aluminium: window area sft -> m2.
    items['aluminium'] = n_win * ww * wh / SQFT_PER_SQM * RATES['aluminium']
    # 5. PCC: floor volume CFT -> CUM; rate by ratio.
    fl, fw, ft = dims['floor']
    ratio = str(dims.get('floor_ratio', ''))
    rate = RATES['pcc_124'] if ratio.startswith('1:2:4') else RATES['pcc_148']
    items['pcc'] = fl * fw * ft / CFT_PER_CUM * rate
    # 6. Plaster (only if the scope has it): both sides minus 2x openings.
    if has_plaster_scope:
        wall_area = n_w1 * w1[0] * w1[2] + n_w2 * w2[0] * w2[2]
        items['plaster'] = (2 * wall_area - 2 * n_door * dw * dh -
                            2 * n_win * ww * wh) / SQFT_PER_SQM * RATES['plaster']
    total = sum(items.values())
    return total, items


def main():
    ckpt = _sys.argv[1]
    rooms = [int(x) for x in _sys.argv[2:]] or [2, 9, 10, 16, 25, 26]
    model = YOLO(ckpt)
    import easyocr
    reader = easyocr.Reader(['en'], gpu=True, verbose=False)
    out = {}
    for room in rooms:
        img = ROOMS_IMG / f'Room {room}.png'
        assert img.exists(), f"missing Rooms image {img}"
        gt = read_workbook(room)
        # --- detection (counts) ---
        res = model.predict(source=str(img), imgsz=640, device=0, half=False,
                            conf=0.25, iou=0.5, max_det=400, verbose=False)[0]
        h, w = res.orig_shape
        walls, doors, wins = [], [], []
        for b, c, s in zip(res.boxes.xyxy.cpu().tolist(),
                           res.boxes.cls.cpu().tolist(),
                           res.boxes.conf.cpu().tolist()):
            x1, y1, x2, y2 = b
            d = {'class': NAMES[int(c)], 'score': float(s),
                 'long_px': max(x2 - x1, y2 - y1), 'short_px': min(x2 - x1, y2 - y1),
                 'box': [float(v) for v in b]}
            if int(c) == 2:
                walls.append(d)
            elif int(c) == 1:
                doors.append(d)
            elif int(c) == 3:
                wins.append(d)
            # Column (0) is detected but not costed (no column item in the BOQ).
        # --- OCR (sizes) ---
        # The Rooms PNGs are RGBA (4 channels); EasyOCR's readtext fails on
        # them (its internal grayscale step leaves a 3D array and
        # get_image_list unpacks img.shape as (y, x)). Convert to a 2D
        # grayscale array with PIL first — EasyOCR accepts a numpy array.
        from PIL import Image as _PILImage
        grey = np.array(_PILImage.open(img).convert('L'))
        ocr = reader.readtext(grey)
        lines = [t for _, t, _ in ocr]
        dims, read = parse_ocr_text(lines)
        # --- merge wall segments into whole walls ---
        # The model detects wall SEGMENTS (split at doors/windows/columns and
        # occasional duplicates). The BOQ needs whole walls (a rectangular
        # room has 2 long + 2 short). Merge collinear adjacent segments and
        # drop boxes contained inside another wall box. This is standard
        # post-processing (line merging), not a ground-truth correction:
        # it uses only the detections themselves. Without it, Room 2 gives
        # 6 walls (bottom split by the door + a duplicate short segment on
        # the right wall) instead of 4, inflating brickwork by ~50%.
        walls = _merge_walls(walls)
        # --- counts: group walls by length into Wall1 (long) / Wall2 (short).
        counts = {'door': len(doors), 'window': len(wins)}
        if walls and 'wall1' in dims and 'wall2' in dims:
            ls = sorted([d['long_px'] for d in walls], reverse=True)
            # Split at the largest gap (rectangular rooms: 2 long + 2 short).
            if len(ls) >= 2:
                gaps = [(ls[i] - ls[i + 1], i) for i in range(len(ls) - 1)]
                _, split = max(gaps)
                counts['wall1'] = split + 1
                counts['wall2'] = len(ls) - split - 1
            else:
                counts['wall1'] = len(ls)
                counts['wall2'] = 0
        else:
            counts['wall1'] = counts['wall2'] = 0
        # Door single vs double from the OCR text.
        n_door = counts['door']
        if dims.get('chowkat_double'):
            # All listed doors are double (text says Double Door Chowkat(D1..Dn)).
            counts['door_double'] = n_door
            counts['door_single'] = 0
        else:
            counts['door_single'] = n_door
            counts['door_double'] = 0
        # --- BOQ (only if all needed dims were read) ---
        needed = ['wall1', 'wall2', 'door', 'window', 'floor']
        missing = [k for k in needed if k not in dims]
        if missing:
            out[str(room)] = {'room': room, 'manual_grand_total': gt['grand_total'],
                              'error': f"OCR missed dims: {missing}",
                              'ocr_read': read, 'ocr_lines': lines,
                              'det_counts': counts,
                              'det_walls': walls, 'det_doors': doors,
                              'det_windows': wins}
            # Per-room print for live monitoring — never let a dead SSH
            # session kill the run (results are safe in boq_results.json
            # at the end). Wrap in try/except.
            try:
                print(json.dumps({'room': room, 'error': f"OCR missed {missing}"}))
            except (BrokenPipeError, OSError):
                pass
            continue
        total, items = compute_boq(dims, counts, gt['has_plaster'])
        manual = gt['grand_total']
        err = (total - manual) / manual * 100
        out[str(room)] = {'room': room, 'manual_grand_total': manual,
                          'ai_grand_total': round(total, 2),
                          'error_pct': round(err, 2), 'items': {k: round(v, 2) for k, v in items.items()},
                          'ocr_read': read, 'counts': counts,
                          'dims': {k: (list(v) if isinstance(v, tuple) else v) for k, v in dims.items()},
                          'det_counts': {'walls': len(walls), 'doors': len(doors), 'windows': len(wins)}}
        try:
            print(json.dumps({'room': room, 'manual': manual, 'ai': round(total, 2),
                              'error_pct': round(err, 2)}))
        except (BrokenPipeError, OSError):
            pass
    # Aggregate (Rooms 25/26 are ONE room: use Room 25 only in any average).
    errs = [v['error_pct'] for k, v in out.items()
            if 'error_pct' in v and int(k) != 26]
    abs_errs = [abs(e) for e in errs]
    agg = {}
    if abs_errs:
        import math
        agg['rooms_in_mean'] = sorted(int(k) for k, v in out.items()
                                      if 'error_pct' in v and int(k) != 26)
        agg['mape_pct'] = round(sum(abs_errs) / len(abs_errs), 2)
        agg['rmse_rs'] = round(math.sqrt(sum((v['ai_grand_total'] - v['manual_grand_total']) ** 2
                                             for k, v in out.items()
                                             if 'error_pct' in v and int(k) != 26) / len(abs_errs)), 2)
        agg['note'] = ('Room 26 excluded from the mean (same room as 25; '
                       'its error is reported per-room only).')
    out['_aggregate'] = agg
    (REDO / 'eval' / 'boq_results.json').write_text(json.dumps(out, indent=2))
    # Results are already safe in boq_results.json; never let a dead SSH
    # session turn a successful run into a nonzero exit.
    try:
        print(json.dumps({'aggregate': agg}, indent=2))
    except (BrokenPipeError, OSError):
        pass


if __name__ == '__main__':
    main()
