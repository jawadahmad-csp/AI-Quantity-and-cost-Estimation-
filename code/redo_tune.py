"""Improvement-round tuning for the research redo (own code).

Usage: python redo_tune.py [checkpoint]
  checkpoint: path to a trained YOLO .pt (default: the Run 2 best.pt).
  Run on rat with py -3.12, ONLY when the GPU is free (no training running).

Part A — wall-merging grid search (for the BOQ cost accuracy).
  The Run 2 model over/under-counts walls on the Rooms dark drawings
  (Room 9: 5 walls, Room 25: 3 walls, Room 26: 5 walls; a rectangular room
  has 4). The merging parameters were tuned for Run 1b's detection pattern.
  This script re-tunes them WITHOUT touching the locked test-6:
    * Tuning set: the 8 real-valid-8 images (QTO, white) + 6 non-test
      Rooms drawings (Rooms 1, 3, 5, 7, 11, 13 — dark, same style as the
      test rooms, but NOT in the test set).
    * Ground truth: valid-8 label files (Wall instances per image);
      for the Rooms tuning images the expected merged wall count is 4
      (2 long + 2 short, a single rectangular room).
    * Grid: gap_tol, line_tol, short-wall fraction, contained-duplicate
      threshold. Detections are run ONCE per image (conf 0.10 to keep
      low-confidence boxes); every parameter combo is applied in-memory.
    * Score: primary = the 3 single-rectangle valid images (Room_1,
      Room_11, Room_3) must merge to exactly 4 walls (2 long + 2 short);
      secondary = the 6 non-test Rooms drawings must merge to 4 walls;
      tertiary = multi-room valid images must not over-merge (merged count
      stays close to the GT count). The current defaults are preferred on
      a tie (do not over-tune).
  Writes eval/merge_tuning.json with the full grid + the recommendation.
  It does NOT edit redo_boq.py — the recommended parameters are applied
  separately, then the BOQ is re-run ONCE on the locked test-6.

Part B — window confidence-threshold sweep (the window fix, option (b)).
  Windows are the weakest class (test-6 F1 0.588, recall 45.5%; 0 detected
  on the dark Rooms drawings, so the BOQ misses the aluminium cost).
  Instead of a fine-tune (option (a) — slower, risk of forgetting), this
  sweeps a LOWER confidence threshold for the Window class only
  (0.10 / 0.15 / 0.20, others stay at 0.25) on valid-8 and reports
  per-class P/R/F1 by greedy matching. A threshold is adopted ONLY if
  window recall rises WITHOUT dropping Wall/Column/Door F1 by more than
  0.02 vs the 0.25 baseline and without lowering overall mAP50 (mAP50 is
  threshold-independent, so it cannot drop; the check is the per-class F1).
  If no threshold helps, record that and move on — do not keep iterating.
  Writes eval/window_thresh.json.
"""
import sys

sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
from yolo_runtime import configure, ROOT

configure()
import json
import sys as _sys
from pathlib import Path
import numpy as np
from ultralytics import YOLO, settings

settings.update({'sync': False, 'hub': False, 'wandb': False, 'mlflow': False,
                 'comet': False, 'clearml': False, 'dvc': False, 'neptune': False,
                 'tensorboard': False})

REDO = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
ROOMS_IMG = Path(r"D:\Desktop\Project Files\1 AI system\Rooms")
NAMES = ['Column', 'Door', 'Wall', 'Window']
# Class ids: 0 Column, 1 Door, 2 Wall, 3 Window.
SINGLE_RECT_VALID = ['Room_1', 'Room_11', 'Room_3']  # GT wall count = 4
ROOMS_TUNE = [1, 3, 5, 7, 11, 13]  # non-test Rooms drawings (rectangular)


def read_gt(label_path):
    out = []
    for line in label_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        p = line.split()
        out.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    return out


def iou_xywh(a, b):
    ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2
    ax2, ay2 = a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2
    bx2, by2 = b[1] + b[3] / 2, b[2] + b[4] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    au = (ax2 - ax1) * (ay2 - ay1)
    bu = (bx2 - bx1) * (by2 - by1)
    return inter / (au + bu - inter) if (au + bu - inter) > 0 else 0.0


def merge_walls(walls, line_tol=10.0, gap_tol=120.0, short_frac=0.30,
                contained_thresh=0.70):
    """Copy of redo_boq._merge_walls with all four parameters exposed."""
    def _area(b):
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def _overlap(a, b):
        x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return x * y

    kept = []
    for w in sorted(walls, key=lambda d: _area(d['box']), reverse=True):
        b = w['box']
        if any(_overlap(b, k['box']) > contained_thresh * _area(b) for k in kept):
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
        walls = [w for w in walls if w['long_px'] >= short_frac * longest]
    return walls


def split_long_short(walls):
    """Group merged walls into long/short by the largest length gap."""
    if not walls:
        return 0, 0
    ls = sorted([d['long_px'] for d in walls], reverse=True)
    if len(ls) < 2:
        return len(ls), 0
    gaps = [(ls[i] - ls[i + 1], i) for i in range(len(ls) - 1)]
    _, split = max(gaps)
    return split + 1, len(ls) - split - 1


def greedy_pr(items, gt):
    """Greedy matching (highest score first, same class, IoU>=0.5).
    items: list of dicts with class/name/score/box_xywh_norm.
    Returns per-class {tp, fp, fn}."""
    per = {n: {'tp': 0, 'fp': 0, 'fn': 0} for n in NAMES}
    matched = [False] * len(gt)
    for it in sorted(items, key=lambda d: -d['score']):
        pred = (it['class'], *it['box_xywh_norm'])
        best_i, best_iou = -1, 0.5
        for gi, g in enumerate(gt):
            if matched[gi] or g[0] != it['class']:
                continue
            v = iou_xywh(pred, g)
            if v >= best_iou:
                best_iou, best_i = v, gi
        if best_i >= 0:
            matched[best_i] = True
            per[it['name']]['tp'] += 1
        else:
            per[it['name']]['fp'] += 1
    for gi, g in enumerate(gt):
        if not matched[gi]:
            per[NAMES[g[0]]]['fn'] += 1
    return per


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def main():
    ckpt = _sys.argv[1] if len(_sys.argv) > 1 else str(
        REDO / 'runs' / 'yolov8s_1000' / 'training' / 'weights' / 'best.pt')
    model = YOLO(ckpt)
    outdir = REDO / 'eval'
    outdir.mkdir(exist_ok=True)

    # --- Run detection ONCE per image at conf 0.10 (keep low-conf boxes) ---
    valid_imgs = sorted((REDO / 'train_data_1000' / 'images' / 'valid').glob('*.png'))
    assert len(valid_imgs) == 8, f"expected 8 valid images, got {len(valid_imgs)}"
    all_boxes = {}  # stem -> list of item dicts (all classes, conf>=0.10)
    all_gt = {}
    for img in valid_imgs:
        res = model.predict(source=str(img), imgsz=640, device=0, half=False,
                            conf=0.10, iou=0.5, max_det=400, verbose=False)[0]
        h, w = res.orig_shape
        items = []
        for b, c, s in zip(res.boxes.xyxy.cpu().tolist(),
                           res.boxes.cls.cpu().tolist(),
                           res.boxes.conf.cpu().tolist()):
            x1, y1, x2, y2 = b
            items.append({'class': int(c), 'name': NAMES[int(c)], 'score': float(s),
                          'box_xywh_norm': [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                                            (x2 - x1) / w, (y2 - y1) / h],
                          'box': [float(v) for v in b],
                          'long_px': max(x2 - x1, y2 - y1),
                          'short_px': min(x2 - x1, y2 - y1)})
        all_boxes[img.stem] = items
        all_gt[img.stem] = read_gt(REDO / 'train_data_1000' / 'labels' / 'valid' / (img.stem + '.txt'))
    rooms_boxes = {}
    for n in ROOMS_TUNE:
        img = ROOMS_IMG / f'Room {n}.png'
        assert img.exists(), f"missing Rooms image {img}"
        res = model.predict(source=str(img), imgsz=640, device=0, half=False,
                            conf=0.10, iou=0.5, max_det=400, verbose=False)[0]
        items = []
        for b, c, s in zip(res.boxes.xyxy.cpu().tolist(),
                           res.boxes.cls.cpu().tolist(),
                           res.boxes.conf.cpu().tolist()):
            x1, y1, x2, y2 = b
            items.append({'class': int(c), 'name': NAMES[int(c)], 'score': float(s),
                          'box': [float(v) for v in b],
                          'long_px': max(x2 - x1, y2 - y1),
                          'short_px': min(x2 - x1, y2 - y1)})
        rooms_boxes[n] = items
    print(f"detections done: {len(all_boxes)} valid + {len(rooms_boxes)} Rooms images", flush=True)

    # --- Part A: wall-merging grid search ---
    grid = []
    for gap_tol in (60.0, 120.0, 200.0, 300.0):
        for line_tol in (5.0, 10.0, 20.0):
            for short_frac in (0.20, 0.30, 0.40):
                for contained in (0.70, 0.85):
                    grid.append({'gap_tol': gap_tol, 'line_tol': line_tol,
                                 'short_frac': short_frac, 'contained': contained})
    results_a = []
    for params in grid:
        # Valid single-rectangle images: must merge to 4 (2 long + 2 short).
        single_ok = 0
        single_detail = {}
        for stem in SINGLE_RECT_VALID:
            walls = [dict(d) for d in all_boxes[stem] if d['class'] == 2 and d['score'] >= 0.25]
            merged = merge_walls(walls, line_tol=params['line_tol'], gap_tol=params['gap_tol'],
                                 short_frac=params['short_frac'], contained_thresh=params['contained'])
            n1, n2 = split_long_short(merged)
            single_detail[stem] = {'merged': len(merged), 'long': n1, 'short': n2,
                                   'raw': len(walls)}
            if len(merged) == 4 and n1 == 2 and n2 == 2:
                single_ok += 1
        # Non-test Rooms drawings: must merge to 4 walls.
        rooms_ok = 0
        rooms_detail = {}
        for n, items in rooms_boxes.items():
            walls = [dict(d) for d in items if d['class'] == 2 and d['score'] >= 0.25]
            merged = merge_walls(walls, line_tol=params['line_tol'], gap_tol=params['gap_tol'],
                                 short_frac=params['short_frac'], contained_thresh=params['contained'])
            n1, n2 = split_long_short(merged)
            rooms_detail[str(n)] = {'merged': len(merged), 'long': n1, 'short': n2,
                                    'raw': len(walls)}
            if len(merged) == 4:
                rooms_ok += 1
        # Multi-room valid images: guardrail — merged count vs GT count.
        multi_err = 0
        multi_detail = {}
        for stem in all_boxes:
            if stem in SINGLE_RECT_VALID:
                continue
            gt_walls = sum(1 for g in all_gt[stem] if g[0] == 2)
            walls = [dict(d) for d in all_boxes[stem] if d['class'] == 2 and d['score'] >= 0.25]
            merged = merge_walls(walls, line_tol=params['line_tol'], gap_tol=params['gap_tol'],
                                 short_frac=params['short_frac'], contained_thresh=params['contained'])
            multi_detail[stem] = {'merged': len(merged), 'gt': gt_walls, 'raw': len(walls)}
            multi_err += abs(len(merged) - gt_walls)
        results_a.append({**params, 'single_rect_ok_3': single_ok,
                          'rooms_ok_6': rooms_ok, 'multi_abs_err': multi_err,
                          'single_detail': single_detail, 'rooms_detail': rooms_detail,
                          'multi_detail': multi_detail})
    # Rank: single_rect_ok desc, rooms_ok desc, multi_abs_err asc, then
    # prefer the current defaults (gap 120, line 10, short 0.30, contained 0.70).
    def _rank_key(r):
        is_default = (r['gap_tol'] == 120.0 and r['line_tol'] == 10.0
                      and r['short_frac'] == 0.30 and r['contained'] == 0.70)
        return (-r['single_rect_ok_3'], -r['rooms_ok_6'], r['multi_abs_err'],
                0 if is_default else 1)
    results_a.sort(key=_rank_key)
    best_a = results_a[0]
    (outdir / 'merge_tuning.json').write_text(json.dumps(
        {'checkpoint': ckpt, 'grid_size': len(grid), 'best': best_a,
         'all': results_a}, indent=2))
    try:
        print(json.dumps({'part': 'A wall-merging', 'best': {k: best_a[k] for k in
                          ('gap_tol', 'line_tol', 'short_frac', 'contained',
                           'single_rect_ok_3', 'rooms_ok_6', 'multi_abs_err')}}, indent=2))
    except (BrokenPipeError, OSError):
        pass

    # --- Part B: window confidence-threshold sweep (valid-8, greedy matching) ---
    results_b = []
    for win_conf in (0.10, 0.15, 0.20, 0.25):
        per = {n: {'tp': 0, 'fp': 0, 'fn': 0} for n in NAMES}
        for stem, items in all_boxes.items():
            kept = [d for d in items
                    if d['score'] >= (win_conf if d['class'] == 3 else 0.25)]
            got = greedy_pr(kept, all_gt[stem])
            for n in NAMES:
                for k in ('tp', 'fp', 'fn'):
                    per[n][k] += got[n][k]
        metrics = {}
        for n in NAMES:
            d = per[n]
            p, r, f = prf(d['tp'], d['fp'], d['fn'])
            metrics[n] = {'tp': d['tp'], 'fp': d['fp'], 'fn': d['fn'],
                          'precision': p, 'recall': r, 'f1': f}
        tp = sum(d['tp'] for d in per.values())
        fp = sum(d['fp'] for d in per.values())
        fn = sum(d['fn'] for d in per.values())
        op, orr, of = prf(tp, fp, fn)
        results_b.append({'window_conf': win_conf, 'per_class': metrics,
                          'overall': {'precision': op, 'recall': orr, 'f1': of,
                                      'tp': tp, 'fp': fp, 'fn': fn}})
    (outdir / 'window_thresh.json').write_text(json.dumps(
        {'checkpoint': ckpt, 'sweeps': results_b}, indent=2))
    try:
        print(json.dumps({'part': 'B window threshold',
                          'sweeps': [{s['window_conf']: s['per_class']['Window'],
                                      'overall_f1': s['overall']['f1']}
                                     for s in results_b]}, indent=2))
    except (BrokenPipeError, OSError):
        pass


if __name__ == '__main__':
    main()
