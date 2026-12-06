"""BOQ / cost evaluation with an R-CNN checkpoint (own code).

Usage: python redo_boq_rcnn.py <frcnn|mrcnn> [tag] [room ...]
  tag: default '1000' (runs/<kind>_1000/final_weights.pt).
  room: room numbers to evaluate (default: 2 9 10 16 25 26).
  Run on rat with py -3.12, ONLY when the GPU is free.

Method: identical to redo_boq.py (the thesis pipeline, measured honestly),
except the DETECTION step uses the trained Faster/Mask R-CNN instead of
YOLO. The R-CNN detects walls / doors / windows / columns on the Rooms
drawing (dark style); EasyOCR reads the dimension text; the AI BOQ plugs
the AI counts + OCR sizes into the workbook's own formulas with the MRS
2024 rates and sums a GRAND TOTAL; compared against the corrected
workbook GRAND TOTAL (MAPE, RMSE). The OCR, wall-merging, count-grouping
and BOQ computation are the SAME code as redo_boq.py (imported), so the
only difference between the YOLO and R-CNN cost numbers is the detector.
Writes eval/boq_results_<kind>_<tag>.json (tagged — it does NOT overwrite
the YOLO boq_results.json).
"""
import sys

sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
from yolo_runtime import configure, ROOT

configure()
sys.path.insert(0, str(ROOT / '10_CODE' / 'vendor_coco'))
import json
import math
import sys as _sys
from pathlib import Path
import numpy as np
import torch
import redo_boq as boq
from redo_rcnn_common import (REDO, PRETRAINED, NAMES, make_model, predict_image)

ROOMS_IMG = Path(r"D:\Desktop\Project Files\1 AI system\Rooms")


def main():
    kind = _sys.argv[1]
    assert kind in ('frcnn', 'mrcnn')
    tag = '1000'
    rest = _sys.argv[2:]
    if rest and not rest[0].isdigit():
        tag = rest[0]
        rest = rest[1:]
    rooms = [int(x) for x in rest] or [2, 9, 10, 16, 25, 26]
    run_dir = REDO / 'runs' / f"{kind}_{tag}"
    ckpt_path = run_dir / 'final_weights.pt'
    assert ckpt_path.exists(), f"missing checkpoint {ckpt_path}"
    device = torch.device('cuda:0')
    weights_file = PRETRAINED / ('fasterrcnn_resnet50_fpn_coco-258fb6c6.pth'
                                 if kind == 'frcnn' else
                                 'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth')
    model = make_model(kind, weights_file, min_size=640, max_size=1024)
    model.load_state_dict(torch.load(str(ckpt_path), map_location='cpu', weights_only=True))
    model.to(device)
    model.eval()
    import easyocr
    reader = easyocr.Reader(['en'], gpu=True, verbose=False)
    out = {}
    for room in rooms:
        img = ROOMS_IMG / f'Room {room}.png'
        assert img.exists(), f"missing Rooms image {img}"
        gt = boq.read_workbook(room)
        # --- detection (counts) via the R-CNN ---
        preds = predict_image(model, str(img), device, score_thresh=0.25)
        walls, doors, wins = [], [], []
        for p in preds:
            d = {'class': p['name'], 'score': p['score'],
                 'long_px': max(p['box_xyxy_px'][2] - p['box_xyxy_px'][0],
                                p['box_xyxy_px'][3] - p['box_xyxy_px'][1]),
                 'short_px': min(p['box_xyxy_px'][2] - p['box_xyxy_px'][0],
                                 p['box_xyxy_px'][3] - p['box_xyxy_px'][1]),
                 'box': p['box_xyxy_px']}
            if p['class'] == 2:
                walls.append(d)
            elif p['class'] == 1:
                doors.append(d)
            elif p['class'] == 3:
                wins.append(d)
        # --- OCR (sizes) — same as redo_boq.py ---
        from PIL import Image as _PILImage
        grey = np.array(_PILImage.open(img).convert('L'))
        ocr = reader.readtext(grey)
        lines = [t for _, t, _ in ocr]
        dims, read = boq.parse_ocr_text(lines)
        walls = boq._merge_walls(walls)
        counts = {'door': len(doors), 'window': len(wins)}
        if walls and 'wall1' in dims and 'wall2' in dims:
            ls = sorted([d['long_px'] for d in walls], reverse=True)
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
        n_door = counts['door']
        if dims.get('chowkat_double'):
            counts['door_double'] = n_door
            counts['door_single'] = 0
        else:
            counts['door_single'] = n_door
            counts['door_double'] = 0
        needed = ['wall1', 'wall2', 'door', 'window', 'floor']
        missing = [k for k in needed if k not in dims]
        if missing:
            out[str(room)] = {'room': room, 'manual_grand_total': gt['grand_total'],
                              'error': f"OCR missed dims: {missing}",
                              'ocr_read': read, 'ocr_lines': lines,
                              'det_counts': counts,
                              'det_walls': walls, 'det_doors': doors,
                              'det_windows': wins}
            try:
                print(json.dumps({'room': room, 'error': f"OCR missed {missing}"}))
            except (BrokenPipeError, OSError):
                pass
            continue
        total, items = boq.compute_boq(dims, counts, gt['has_plaster'])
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
    errs = [v['error_pct'] for k, v in out.items()
            if 'error_pct' in v and int(k) != 26]
    abs_errs = [abs(e) for e in errs]
    agg = {}
    if abs_errs:
        agg['rooms_in_mean'] = sorted(int(k) for k, v in out.items()
                                      if 'error_pct' in v and int(k) != 26)
        agg['mape_pct'] = round(sum(abs_errs) / len(abs_errs), 2)
        agg['rmse_rs'] = round(math.sqrt(sum((v['ai_grand_total'] - v['manual_grand_total']) ** 2
                                             for k, v in out.items()
                                             if 'error_pct' in v and int(k) != 26) / len(abs_errs)), 2)
        agg['note'] = ('Room 26 excluded from the mean (same room as 25; '
                       'its error is reported per-room only).')
    out['_aggregate'] = agg
    (REDO / 'eval' / f'boq_results_{kind}_{tag}.json').write_text(json.dumps(out, indent=2))
    try:
        print(json.dumps({'aggregate': agg}, indent=2))
    except (BrokenPipeError, OSError):
        pass


if __name__ == '__main__':
    main()
