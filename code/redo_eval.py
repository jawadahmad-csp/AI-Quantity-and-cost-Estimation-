"""Fresh detection evaluation for the research redo (own code).

Usage: python redo_eval.py <model> [checkpoint] [tag]
  model: yolov8s | yolov8n | yolo11s
  checkpoint: best | last  (default best)
  tag: optional run/dataset tag (e.g. 'dark' for the dark-inclusive cost
  run). Empty = the main run (runs/<model>, train_data). A tag uses
  runs/<model>_<tag> and train_data_<tag>.

Evaluates ONCE on the LOCKED test set (6 original COCO images: Rooms 2, 9,
10, 16, 25, 26) from the dataset. Never trains, never touches the test
labels for fitting. Reports:
  - Ultralytics val on split='test': mAP@50, mAP@50-95, per-class P/R/AP.
  - Own greedy matching at conf 0.25, IoU 0.5: per-class precision, recall,
    F1, plus TP/FP/FN counts and per-image prediction counts.
  - Predictions JSON (boxes, classes, scores) for the BOQ stage.
Writes eval/<model>_<checkpoint>_results.json in the Desktop redo folder.
Run on rat with py -3.12.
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
NAMES = ['Column', 'Door', 'Wall', 'Window']


def read_gt(label_path):
    """YOLO label file -> list of (cls, x, y, w, h) in normalised xywh."""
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


def main():
    name = _sys.argv[1]
    assert name in ['yolov8n', 'yolov8s', 'yolo11s']
    ckpt = _sys.argv[2] if len(_sys.argv) > 2 else 'best'
    assert ckpt in ['best', 'last']
    tag = _sys.argv[3] if len(_sys.argv) > 3 else ''
    run_name = f"{name}_{tag}" if tag else name
    DATA = REDO / (f"train_data_{tag}" if tag else "train_data")
    ckpt_path = REDO / 'runs' / run_name / 'training' / 'weights' / f'{ckpt}.pt'
    assert ckpt_path.exists(), f"missing checkpoint {ckpt_path}"
    outdir = REDO / 'eval'
    outdir.mkdir(exist_ok=True)

    model = YOLO(str(ckpt_path))
    # Headline mAP on the locked test split (Ultralytics val, full PR curve).
    val = model.val(data=str(DATA / 'data.yaml'), split='test', imgsz=640,
                    batch=1, device=0, workers=0, half=False, max_det=400,
                    plots=False, save_json=False, project=str(outdir),
                    name=f'{run_name}_{ckpt}_val', verbose=False)
    val_dict = {k: float(v) for k, v in val.results_dict.items()}

    # Per-image predictions at the operating threshold (conf 0.25) + greedy
    # matching against ground truth for per-class P/R/F1.
    test_imgs = sorted((DATA / 'images' / 'test').glob('*.png'))
    assert len(test_imgs) == 6, f"expected 6 test images, got {len(test_imgs)}"
    preds = {}
    per_class = {n: {'tp': 0, 'fp': 0, 'fn': 0} for n in NAMES}
    for img in test_imgs:
        res = model.predict(source=str(img), imgsz=640, device=0, half=False,
                            conf=0.25, iou=0.5, max_det=400, verbose=False)[0]
        h, w = res.orig_shape
        items = []
        for b, c, s in zip(res.boxes.xyxy.cpu().tolist(),
                           res.boxes.cls.cpu().tolist(),
                           res.boxes.conf.cpu().tolist()):
            x1, y1, x2, y2 = b
            items.append({'class': int(c), 'name': NAMES[int(c)], 'score': float(s),
                          'box_xywh_norm': [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                                            (x2 - x1) / w, (y2 - y1) / h],
                          'box_xyxy_px': [float(v) for v in b]})
        preds[img.name] = items
        gt = read_gt(DATA / 'labels' / 'test' / (img.stem + '.txt'))
        # Greedy match: highest-score prediction first, same class, IoU>=0.5.
        gt_matched = [False] * len(gt)
        items_sorted = sorted(items, key=lambda d: -d['score'])
        for it in items_sorted:
            pred_box = (it['class'], *it['box_xywh_norm'])
            best_i, best_iou = -1, 0.5
            for gi, g in enumerate(gt):
                if gt_matched[gi] or g[0] != it['class']:
                    continue
                v = iou_xywh(pred_box, g)
                if v >= best_iou:
                    best_iou, best_i = v, gi
            if best_i >= 0:
                gt_matched[best_i] = True
                per_class[it['name']]['tp'] += 1
            else:
                per_class[it['name']]['fp'] += 1
        for gi, g in enumerate(gt):
            if not gt_matched[gi]:
                per_class[NAMES[g[0]]]['fn'] += 1

    per_class_metrics = {}
    for n, d in per_class.items():
        tp, fp, fn = d['tp'], d['fp'], d['fn']
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class_metrics[n] = {'tp': tp, 'fp': fp, 'fn': fn,
                                'precision': round(prec, 4), 'recall': round(rec, 4),
                                'f1': round(f1, 4)}
    totals = {'tp': sum(d['tp'] for d in per_class.values()),
              'fp': sum(d['fp'] for d in per_class.values()),
              'fn': sum(d['fn'] for d in per_class.values())}
    tp, fp, fn = totals['tp'], totals['fp'], totals['fn']
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    overall = {'precision': round(prec, 4), 'recall': round(rec, 4),
               'f1': round(2 * prec * rec / (prec + rec), 4) if (prec + rec) else 0.0,
               **totals}
    result = {'model': name, 'tag': tag, 'run': run_name, 'checkpoint': ckpt,
              'checkpoint_path': str(ckpt_path),
              'test_set': 'LOCKED test-6 (Rooms 2, 9, 10, 16, 25, 26), original '
                          'images only, never augmented',
              'conf_threshold': 0.25, 'iou_threshold': 0.5,
              'ultralytics_val_test': val_dict,
              'per_class_at_conf025': per_class_metrics,
              'overall_at_conf025': overall,
              'predictions': preds}
    (outdir / f'{run_name}_{ckpt}_results.json').write_text(json.dumps(result, indent=2))
    # Results are already safe in the JSON file; never let a dead SSH session
    # turn a successful eval into a nonzero exit.
    try:
        print(json.dumps({'model': name, 'tag': tag, 'run': run_name, 'checkpoint': ckpt,
                          'mAP50': val_dict.get('metrics/mAP50(B)'),
                          'mAP50-95': val_dict.get('metrics/mAP50-95(B)'),
                          'overall_at_conf025': overall,
                          'per_class_at_conf025': per_class_metrics}, indent=2))
    except (BrokenPipeError, OSError):
        pass


if __name__ == '__main__':
    main()
