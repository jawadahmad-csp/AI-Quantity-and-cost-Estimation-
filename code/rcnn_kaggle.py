"""R-CNN comparison runs for the research redo — Kaggle-portable version.

Port of the rat code (redo_rcnn_common.py, redo_train_rcnn.py,
redo_eval_rcnn.py, redo_boq_rcnn.py + the pure functions of redo_boq.py).
All rat/EviQTO imports and Windows paths removed; every path is a
function argument. Runs on Kaggle (torch/torchvision/pycocotools from pip,
EasyOCR from pip). No ultralytics import.

Protocol (identical to the rat runs):
- Data: train_data_1000 — 1000 synth-white + 1000 synth-dark + 30 real-train
  (2030 images, 66,754 labels), valid 8 real, test 6 real (LOCKED test-6:
  Rooms 2, 9, 10, 16, 25, 26). Classes (0-indexed): 0 Column, 1 Door,
  2 Wall, 3 Window. Beam dropped. No augmentation.
- Models: Faster R-CNN / Mask R-CNN, ResNet50-FPN, COCO-pretrained weights
  (bundled in the dataset), 91-class predictor replaced with a 5-way
  predictor (background + 4 classes). Backbone NOT frozen (full fine-tune).
- Recipe: SGD lr 0.005, momentum 0.9, weight_decay 0.0005, MultiStepLR
  milestones [8, 11] gamma 0.1, batch 2, seed 42, min_size 640 /
  max_size 1024, 12 epochs (COCO 1x schedule).
- Mask R-CNN: the dataset has NO pixel-level masks, so masks are derived
  from the bounding boxes (the mask is the box interior). Disclosed in the
  paper — the reported metric is BOX mAP; the mask head is not evaluated
  as segmentation.
- Eval: ONCE on the locked test-6. COCO mAP@50 / mAP@50-95 (pycocotools,
  full PR curve) + greedy matching at conf 0.25, IoU 0.5 (per-class P/R/F1,
  TP/FP/FN — same method as the YOLO eval, so numbers are comparable).
- BOQ: same thesis pipeline as redo_boq.py — R-CNN gives the COUNTS,
  EasyOCR reads the dimension text, AI BOQ vs corrected workbook GRAND
  TOTAL (MAPE, RMSE). Room 26 excluded from the mean (same room as 25).
"""
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from PIL import Image

NAMES = ['Column', 'Door', 'Wall', 'Window']
CATS = {1: 'Column', 2: 'Door', 3: 'Wall', 4: 'Window'}
# MRS 2024 rates (Rs), verified against the corrected workbooks.
RATES = {'brickwork': 16680.13, 'chowkat': 1442.69, 'joinery': 28002.66,
         'aluminium': 15817.18, 'pcc_124': 15436.87, 'pcc_148': 11471.96,
         'plaster': 483.05}
FT_PER_M = 3.281
SQFT_PER_SQM = 10.76
CFT_PER_CUM = 35.32
ROOMS = [2, 9, 10, 16, 25, 26]


def read_yolo_labels(label_path):
    """YOLO label file -> list of (cls0, x, y, w, h) normalised xywh."""
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        p = line.split()
        out.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])))
    return out


def load_split(data_dir, split):
    """Load one split (train/valid/test) from a YOLO data dir.
    Returns [{name, image_path, width, height, boxes_xyxy, labels (1-4)}]."""
    data_dir = Path(data_dir)
    imgs = sorted((data_dir / 'images' / split).glob('*.png'))
    items = []
    for img in imgs:
        with Image.open(img) as im:
            w, h = im.size
        labs = read_yolo_labels(data_dir / 'labels' / split / (img.stem + '.txt'))
        boxes, labels = [], []
        for c, x, y, bw, bh in labs:
            x1 = (x - bw / 2) * w
            y1 = (y - bh / 2) * h
            x2 = (x + bw / 2) * w
            y2 = (y + bh / 2) * h
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(c + 1)  # 1-indexed (0 = background)
        items.append({'name': img.stem, 'image_path': str(img), 'width': w, 'height': h,
                      'boxes_xyxy': np.array(boxes, dtype=np.float32).reshape(-1, 4),
                      'labels': np.array(labels, dtype=np.int64)})
    return items


def make_model(kind, weights_path, min_size=640, max_size=1024):
    """Faster/Mask R-CNN (ResNet50-FPN) with a 5-way predictor.
    weights_path: local COCO .pth file. Backbone NOT frozen."""
    assert kind in ('frcnn', 'mrcnn')
    fn = fasterrcnn_resnet50_fpn if kind == 'frcnn' else maskrcnn_resnet50_fpn
    model = fn(weights=None, weights_backbone=None, min_size=min_size,
               max_size=max_size, box_score_thresh=0.01, box_nms_thresh=0.5,
               box_detections_per_img=400)
    state = torch.load(str(weights_path), map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, 5)
    if kind == 'mrcnn':
        in_feat_m = model.roi_heads.mask_predictor.conv5_mask.in_channels
        hidden = model.roi_heads.mask_predictor.conv5_mask.out_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_feat_m, hidden, 5)
    return model


def item_to_target(item, kind, device):
    """One loaded split item -> (image tensor, target dict) for training."""
    img = Image.open(item['image_path']).convert('RGB')
    x = torch.from_numpy(np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    tgt = {'boxes': torch.from_numpy(item['boxes_xyxy']).to(device),
           'labels': torch.from_numpy(item['labels']).to(device)}
    if kind == 'mrcnn':
        h, w = item['height'], item['width']
        masks = np.zeros((len(item['boxes_xyxy']), h, w), dtype=np.uint8)
        for i, (x1, y1, x2, y2) in enumerate(item['boxes_xyxy']):
            # Box-derived mask (no pixel-level masks in the dataset).
            masks[i, int(y1):int(y2), int(x1):int(x2)] = 1
        tgt['masks'] = torch.from_numpy(masks).to(device)
    return x.to(device), tgt


def predict_image(model, image_path, device, score_thresh=0.25):
    """Run a trained R-CNN on one image. Returns [{class, name, score,
    box_xyxy_px, box_xywh_norm}] (classes 0-3)."""
    model.eval()
    img = Image.open(image_path).convert('RGB')
    w, h = img.size
    x = torch.from_numpy(np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0).to(device)
    with torch.no_grad():
        out = model([x])[0]
    preds = []
    for b, c, s in zip(out['boxes'].cpu().tolist(), out['labels'].cpu().tolist(),
                       out['scores'].cpu().tolist()):
        if s < score_thresh:
            continue
        x1, y1, x2, y2 = b
        preds.append({'class': int(c) - 1, 'name': NAMES[int(c) - 1], 'score': float(s),
                      'box_xyxy_px': [float(v) for v in b],
                      'box_xywh_norm': [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                                        (x2 - x1) / w, (y2 - y1) / h]})
    return preds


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


def greedy_pr(items, gt):
    """Greedy matching (highest score first, same class, IoU>=0.5).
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


def coco_map(gt_items, pred_by_name):
    """Standard COCO mAP (bbox) via pycocotools.
    Returns {map50, map50_95, per_class_ap50}."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    images, anns = [], []
    ann_id = 1
    for i, it in enumerate(gt_items):
        images.append({'id': i, 'width': it['width'], 'height': it['height'],
                       'file_name': it['name'] + '.png'})
        for (x1, y1, x2, y2), lab in zip(it['boxes_xyxy'], it['labels']):
            anns.append({'id': ann_id, 'image_id': i, 'category_id': int(lab),
                         'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         'area': float((x2 - x1) * (y2 - y1)), 'iscrowd': 0})
            ann_id += 1
    gt = {'images': images, 'annotations': anns,
          'categories': [{'id': k, 'name': v} for k, v in CATS.items()]}
    coco_gt = COCO()
    coco_gt.dataset = gt
    coco_gt.createIndex()
    dets = []
    for i, it in enumerate(gt_items):
        for p in pred_by_name.get(it['name'], []):
            x1, y1, x2, y2 = p['box_xyxy_px']
            dets.append({'image_id': i, 'category_id': p['class'] + 1,
                         'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                         'score': float(p['score'])})
    coco_dt = coco_gt.loadRes(dets)
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    stats = ev.stats
    per_class = {}
    for cid, name in CATS.items():
        e1 = COCOeval(coco_gt, coco_dt, 'bbox')
        e1.params.catIds = [cid]
        e1.evaluate()
        e1.accumulate()
        e1.summarize()
        # summarize() fills e1.stats; a class with no detections (or no
        # ground truth) leaves stats empty — report 0.0, never crash.
        per_class[name] = round(float(e1.stats[1]), 4) if len(e1.stats) > 1 else 0.0
    return {'map50': round(float(stats[1]), 4), 'map50_95': round(float(stats[0]), 4),
            'per_class_ap50': per_class}


# ---------------------------------------------------------------- train ---

def train(kind, data_dir, weights_dir, out_dir, epochs=12):
    """Train one R-CNN. Checkpoints EVERY epoch (disconnect-safe) and
    resumes from the latest checkpoint. Writes out_dir/ with
    comparison_config.json, training_history.json, progress.json,
    checkpoint-epoch{N}.pt, final_weights.pt, results.json.
    Returns the results dict."""
    assert kind in ('frcnn', 'mrcnn')
    data_dir, weights_dir, out_dir = Path(data_dir), Path(weights_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), 'CUDA required (Kaggle GPU must be on)'
    device = torch.device('cuda:0')
    weights_file = weights_dir / ('fasterrcnn_resnet50_fpn_coco-258fb6c6.pth'
                                  if kind == 'frcnn' else
                                  'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth')
    assert weights_file.exists(), f'missing pretrained weights {weights_file}'
    manifest = json.loads((data_dir / 'build_manifest.json').read_text())
    config = {
        'model': 'fasterrcnn_resnet50_fpn' if kind == 'frcnn' else 'maskrcnn_resnet50_fpn',
        'weights_sha256': hashlib.sha256(weights_file.read_bytes()).hexdigest(),
        'dataset_manifest_sha256': hashlib.sha256(
            (data_dir / 'build_manifest.json').read_bytes()).hexdigest(),
        'dataset': manifest, 'tag': '1000',
        'epochs': epochs, 'batch': 2, 'seed': 42,
        'min_size': 640, 'max_size': 1024,
        'optimizer': 'SGD lr 0.005 momentum 0.9 weight_decay 0.0005',
        'lr_schedule': 'MultiStepLR milestones [8, 11] gamma 0.1',
        'augmentation': 'none',
        'backbone': 'ResNet50-FPN, COCO-pretrained, NOT frozen (full fine-tune)',
        'mask_note': ('Mask R-CNN masks are derived from bounding boxes '
                      '(no pixel-level masks in the dataset); reported metric '
                      'is box mAP.') if kind == 'mrcnn' else None,
        'primary_checkpoint': 'final_weights.pt after fixed epochs',
        'test_used': False,
        'gpu': 'Kaggle T4 (free)',
        'software': {'torch': torch.__version__,
                     'torchvision': torchvision.__version__},
    }
    (out_dir / 'comparison_config.json').write_text(json.dumps(config, indent=2))
    torch.manual_seed(42)
    np.random.seed(42)
    train_items = load_split(data_dir, 'train')
    valid_items = load_split(data_dir, 'valid')
    print(f'train {len(train_items)} images, valid {len(valid_items)} images', flush=True)
    model = make_model(kind, weights_file, min_size=640, max_size=1024)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[8, 11], gamma=0.1)
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f'parameters: total {n_total}, trainable {n_trainable}', flush=True)
    # Resume from the latest per-epoch checkpoint, if any.
    start_epoch, history, updates = 0, [], 0
    ckpts = sorted(out_dir.glob('checkpoint-epoch*.pt'),
                   key=lambda p: int(p.stem.split('epoch')[1]))
    if ckpts:
        ck = torch.load(str(ckpts[-1]), map_location='cpu')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        start_epoch = ck['epoch']
        history = ck['history']
        updates = ck['updates']
        print(f'resumed from {ckpts[-1].name} (epoch {start_epoch} done)', flush=True)
    start = time.time()
    for epoch in range(start_epoch, epochs):
        model.train()
        rng = np.random.default_rng(42 + epoch)
        order = rng.permutation(len(train_items))
        losses = []
        for i in range(0, len(order), 2):
            batch_idx = order[i:i + 2]
            images, targets = [], []
            for j in batch_idx:
                x, t = item_to_target(train_items[int(j)], kind, device)
                images.append(x)
                targets.append(t)
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            assert torch.isfinite(loss), f'non-finite loss: {loss_dict}'
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10)
            opt.step()
            updates += 1
            losses.append(float(loss.detach()))
        sched.step()
        row = {'epoch': epoch + 1, 'updates': updates,
               'seconds': time.time() - start,
               'loss': float(np.mean(losses)),
               'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20}
        history.append(row)
        (out_dir / 'progress.json').write_text(json.dumps(row))
        (out_dir / 'training_history.json').write_text(json.dumps(history, indent=2))
        torch.save({'epoch': epoch + 1, 'model': model.state_dict(),
                    'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(),
                    'history': history, 'updates': updates},
                   out_dir / f'checkpoint-epoch{epoch + 1}.pt')
        print(json.dumps({'model': kind, **row}), flush=True)
    training_seconds = time.time() - start
    torch.save(model.state_dict(), out_dir / 'final_weights.pt')
    (out_dir / 'training_state.json').write_text(json.dumps(
        {'training_seconds': training_seconds, 'updates': updates,
         'trainable_parameters': n_trainable, 'total_parameters': n_total}))
    # Final validation on real-valid-8 (COCO mAP, full PR curve).
    pred_by_name = {}
    for it in valid_items:
        pred_by_name[it['name']] = predict_image(
            model, it['image_path'], device, score_thresh=0.01)
    val = coco_map(valid_items, pred_by_name)
    result = {'model': kind, 'primary_checkpoint': 'final_weights.pt',
              'checkpoint_sha256': hashlib.sha256(
                  (out_dir / 'final_weights.pt').read_bytes()).hexdigest(),
              'training_seconds': training_seconds, 'epochs': epochs,
              'updates': updates,
              'trainable_parameters': n_trainable, 'total_parameters': n_total,
              'coco_final_validation': val, 'test_used': False}
    (out_dir / 'results.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


# ----------------------------------------------------------------- eval ---

def evaluate(kind, data_dir, weights_dir, ckpt_path, out_path):
    """Evaluate a trained checkpoint ONCE on the LOCKED test-6.
    Writes the results JSON. Returns the results dict."""
    assert kind in ('frcnn', 'mrcnn')
    data_dir, weights_dir = Path(data_dir), Path(weights_dir)
    device = torch.device('cuda:0')
    weights_file = weights_dir / ('fasterrcnn_resnet50_fpn_coco-258fb6c6.pth'
                                  if kind == 'frcnn' else
                                  'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth')
    model = make_model(kind, weights_file, min_size=640, max_size=1024)
    model.load_state_dict(torch.load(str(ckpt_path), map_location='cpu', weights_only=True))
    model.to(device)
    model.eval()
    test_items = load_split(data_dir, 'test')
    assert len(test_items) == 6, f'expected 6 test images, got {len(test_items)}'
    pred_all = {}
    for it in test_items:
        pred_all[it['name']] = predict_image(model, it['image_path'], device, score_thresh=0.01)
    cmap = coco_map(test_items, pred_all)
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
    result = {'model': kind, 'tag': '1000', 'run': f'{kind}_1000',
              'checkpoint': 'final_weights.pt',
              'test_set': 'LOCKED test-6 (Rooms 2, 9, 10, 16, 25, 26), original '
                          'images only, never augmented',
              'conf_threshold': 0.25, 'iou_threshold': 0.5,
              'coco_map_test': cmap,
              'per_class_at_conf025': per_class_metrics,
              'overall_at_conf025': overall,
              'predictions': preds}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2))
    print(json.dumps({'model': kind, 'mAP50': cmap['map50'],
                      'mAP50-95': cmap['map50_95'],
                      'overall_at_conf025': overall,
                      'per_class_at_conf025': per_class_metrics}, indent=2))
    return result


# ------------------------------------------------------------------ BOQ ---
# Ported pure functions from redo_boq.py (own code). Only the paths are
# parameterised; the formulas, rates and OCR parsing are unchanged.

def ft_in_to_ft(s):
    """Parse a dimension like 29'-6" or 22'-0" to feet (float)."""
    m = re.match(r"""\s*(\d+)\s*'\s*-\s*(\d+)\s*"?\s*$""", s)
    if not m:
        return None
    return float(m.group(1)) + float(m.group(2)) / 12.0


def read_workbook(workbooks_dir, room):
    """Ground truth + rates from the CORRECTED workbook (cached values)."""
    import openpyxl
    wb = openpyxl.load_workbook(
        Path(workbooks_dir) / f'Room Estimate {room}.xlsx', data_only=True)
    ws = wb['Sheet1']
    grand = None
    rates = {}
    for row in ws.iter_rows():
        for c in row:
            if isinstance(c.value, str) and c.value.strip() == 'GRAND TOTAL':
                grand = ws.cell(row=c.row, column=11).value  # K
            if isinstance(c.value, str) and c.value.strip() == 'Total Amount':
                f = ws.cell(row=c.row, column=6).value
                code = ws.cell(row=c.row - 1, column=2).value or ''
                rates[str(code)] = f
    assert grand is not None, f'no GRAND TOTAL in Room {room}'
    has_plaster = any(
        isinstance(c.value, str) and 'Cement plaster' in c.value
        for row in ws.iter_rows() for c in row)
    return {'grand_total': float(grand), 'rates_seen': rates,
            'has_plaster': has_plaster}


def _merge_walls(walls, line_tol=10.0, gap_tol=120.0):
    """Merge wall-segment detections into whole walls (same as redo_boq)."""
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


def parse_ocr_text(lines):
    """Parse EasyOCR text lines into the dimension dict. Returns (dims, read).
    Tolerant parsing (separators matched as ANY non-digit run) — same as
    redo_boq.py."""
    dims = {}
    read = {}

    def _nums(s):
        return [float(x) for x in re.findall(r"\d+\.?\d*", s)]

    for line in lines:
        t = line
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
        if 'door' not in dims:
            m = re.search(r"\(W[^)]*H[^)]*T\)\s*[-=]?\s*\(?\s*(.+)$", t)
            if m:
                ns = _nums(m.group(1))
                if len(ns) >= 3 and 1 <= ns[0] <= 6 and 5 <= ns[1] <= 9:
                    dims['door'] = (ns[0], ns[1], ns[2])
                    read['door'] = True
        if 'window' not in dims:
            m = re.search(r"\(W[^)]*H\)\s*[-=]?\s*\(?\s*(.+)$", t)
            if m:
                ns = _nums(m.group(1))
                if len(ns) >= 2 and 0.5 <= ns[0] <= 6 and 1 <= ns[1] <= 8:
                    dims['window'] = (ns[0], ns[1])
                    read['window'] = True
        if 'floor' not in dims:
            m = re.search(r"\(L[^)]*W[^)]*T\)\s*[-=]?\s*\(?\s*(.+)$", t)
            if m:
                ns = _nums(m.group(1))
                if len(ns) >= 3 and ns[0] >= 5 and ns[1] >= 5:
                    dims['floor'] = (ns[0], ns[1], ns[2])
                    read['floor'] = True
        if 'floor_ratio' not in dims:
            m = re.search(r"P\.C\.C[^0-9]*([0-9][0-9.:]*)", t)
            if m:
                ratio = m.group(1).replace('.', ':')
                if ratio.startswith('1:2:4') or ratio.startswith('1:4:8'):
                    dims['floor_ratio'] = ratio
                    read['floor_ratio'] = True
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
    dims['plaster'] = bool(re.search(r"Cement Plaster", text))
    read['plaster'] = dims['plaster']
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
    w1 = dims['wall1']
    w2 = dims['wall2']
    n_w1, n_w2 = counts['wall1'], counts['wall2']
    n_door, n_win = counts['door'], counts['window']
    dw, dh = dims['door'][0], dims['door'][1]
    ww, wh = dims['window'][0], dims['window'][1]
    thick = w1[1]
    items = {}
    wall_vol = n_w1 * w1[0] * w1[1] * w1[2] + n_w2 * w2[0] * w2[1] * w2[2]
    dd_door = n_door * dw * thick * dh
    dd_win = n_win * ww * thick * wh
    net_cft = wall_vol - dd_door - dd_win
    items['brickwork'] = net_cft / CFT_PER_CUM * RATES['brickwork']
    chow_rft = (counts.get('door_single', 0) * (dims.get('chowkat_single') or 0) +
                counts.get('door_double', 0) * (dims.get('chowkat_double') or 0))
    items['chowkat'] = chow_rft / FT_PER_M * RATES['chowkat']
    items['joinery'] = n_door * dw * dh / SQFT_PER_SQM * RATES['joinery']
    items['aluminium'] = n_win * ww * wh / SQFT_PER_SQM * RATES['aluminium']
    fl, fw, ft = dims['floor']
    ratio = str(dims.get('floor_ratio', ''))
    rate = RATES['pcc_124'] if ratio.startswith('1:2:4') else RATES['pcc_148']
    items['pcc'] = fl * fw * ft / CFT_PER_CUM * rate
    if has_plaster_scope:
        wall_area = n_w1 * w1[0] * w1[2] + n_w2 * w2[0] * w2[2]
        items['plaster'] = (2 * wall_area - 2 * n_door * dw * dh -
                            2 * n_win * ww * wh) / SQFT_PER_SQM * RATES['plaster']
    total = sum(items.values())
    return total, items


def boq_cost(kind, weights_dir, ckpt_path, rooms_dir, workbooks_dir, out_path,
             rooms=ROOMS):
    """BOQ / cost evaluation with an R-CNN checkpoint (port of redo_boq_rcnn).
    Detection via the R-CNN, sizes via EasyOCR, totals vs the corrected
    workbooks. Writes the results JSON. Returns the results dict."""
    import easyocr
    weights_dir, rooms_dir, workbooks_dir = Path(weights_dir), Path(rooms_dir), Path(workbooks_dir)
    device = torch.device('cuda:0')
    weights_file = weights_dir / ('fasterrcnn_resnet50_fpn_coco-258fb6c6.pth'
                                  if kind == 'frcnn' else
                                  'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth')
    model = make_model(kind, weights_file, min_size=640, max_size=1024)
    model.load_state_dict(torch.load(str(ckpt_path), map_location='cpu', weights_only=True))
    model.to(device)
    model.eval()
    reader = easyocr.Reader(['en'], gpu=True, verbose=False)
    out = {}
    for room in rooms:
        img = rooms_dir / f'Room {room}.png'
        assert img.exists(), f'missing Rooms image {img}'
        gt = read_workbook(workbooks_dir, room)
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
        grey = np.array(Image.open(img).convert('L'))
        ocr = reader.readtext(grey)
        lines = [t for _, t, _ in ocr]
        dims, read = parse_ocr_text(lines)
        walls = _merge_walls(walls)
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
            print(json.dumps({'room': room, 'error': f"OCR missed {missing}"}))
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
        print(json.dumps({'room': room, 'manual': manual, 'ai': round(total, 2),
                          'error_pct': round(err, 2)}))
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
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=2))
    print(json.dumps({'aggregate': agg}, indent=2))
    return out
