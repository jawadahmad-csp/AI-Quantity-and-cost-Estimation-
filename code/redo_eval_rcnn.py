"""Evaluate a trained R-CNN checkpoint ONCE on the LOCKED test set (own code).

Usage: python redo_eval_rcnn.py <frcnn|mrcnn> [tag]
  tag: default '1000' (train_data_1000, runs/<kind>_1000).
  Run on rat with py -3.12, ONLY when the GPU is free.

Evaluates ONCE on the LOCKED test set (6 original COCO images: Rooms 2, 9,
10, 16, 25, 26). Never trains, never touches the test labels for fitting.
Reports:
  - Standard COCO mAP@50 and mAP@50-95 (pycocotools, full PR curve) +
    per-class AP50.
  - Own greedy matching at conf 0.25, IoU 0.5: per-class precision, recall,
    F1, plus TP/FP/FN counts (same method as redo_eval.py, so the numbers
    are directly comparable to the YOLO runs).
  - Predictions JSON (boxes, classes, scores) for the BOQ stage.
Writes eval/<kind>_<tag>_results.json in the Desktop redo folder.
"""
import sys

sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
from yolo_runtime import configure, ROOT

configure()
sys.path.insert(0, str(ROOT / '10_CODE' / 'vendor_coco'))
import json
import sys as _sys
from pathlib import Path
import torch
from redo_rcnn_common import (REDO, PRETRAINED, NAMES, make_model, load_split,
                              predict_image, greedy_pr, coco_map, read_yolo_labels)


def main():
    kind = _sys.argv[1]
    assert kind in ('frcnn', 'mrcnn')
    tag = _sys.argv[2] if len(_sys.argv) > 2 else '1000'
    data_dir = REDO / (f"train_data_{tag}" if tag else "train_data")
    run_dir = REDO / 'runs' / f"{kind}_{tag}"
    ckpt_path = run_dir / 'final_weights.pt'
    assert ckpt_path.exists(), f"missing checkpoint {ckpt_path}"
    outdir = REDO / 'eval'
    outdir.mkdir(exist_ok=True)
    device = torch.device('cuda:0')
    weights_file = PRETRAINED / ('fasterrcnn_resnet50_fpn_coco-258fb6c6.pth'
                                 if kind == 'frcnn' else
                                 'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth')
    model = make_model(kind, weights_file, min_size=640, max_size=1024)
    model.load_state_dict(torch.load(str(ckpt_path), map_location='cpu', weights_only=True))
    model.to(device)
    model.eval()
    test_items = load_split(data_dir, 'test')
    assert len(test_items) == 6, f"expected 6 test images, got {len(test_items)}"
    # Full PR curve (score_thresh 0.01) for COCO mAP.
    pred_all = {}
    for it in test_items:
        pred_all[it['name']] = predict_image(model, it['image_path'], device, score_thresh=0.01)
    cmap = coco_map(test_items, pred_all)
    # Operating point (conf 0.25) + greedy matching for per-class P/R/F1.
    preds = {}
    per_class = {n: {'tp': 0, 'fp': 0, 'fn': 0} for n in NAMES}
    for it in test_items:
        items = [p for p in pred_all[it['name']] if p['score'] >= 0.25]
        preds[it['name']] = items
        gt = read_yolo_labels(data_dir / 'labels' / 'test' / (it['name'] + '.txt'))
        got = greedy_pr(items, gt)
        for n in NAMES:
            for k in ('tp', 'fp', 'fn'):
                per_class[n][k] += got[n][k]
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
    result = {'model': kind, 'tag': tag, 'run': f'{kind}_{tag}',
              'checkpoint': 'final_weights.pt',
              'checkpoint_path': str(ckpt_path),
              'test_set': 'LOCKED test-6 (Rooms 2, 9, 10, 16, 25, 26), original '
                          'images only, never augmented',
              'conf_threshold': 0.25, 'iou_threshold': 0.5,
              'coco_map_test': cmap,
              'per_class_at_conf025': per_class_metrics,
              'overall_at_conf025': overall,
              'predictions': preds}
    (outdir / f'{kind}_{tag}_results.json').write_text(json.dumps(result, indent=2))
    try:
        print(json.dumps({'model': kind, 'tag': tag, 'mAP50': cmap['map50'],
                          'mAP50-95': cmap['map50_95'],
                          'overall_at_conf025': overall,
                          'per_class_at_conf025': per_class_metrics}, indent=2))
    except (BrokenPipeError, OSError):
        pass


if __name__ == '__main__':
    main()
