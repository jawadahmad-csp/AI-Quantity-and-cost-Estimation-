"""Shared helpers for the R-CNN comparison runs (own code).

Used by redo_train_rcnn.py, redo_eval_rcnn.py and redo_boq_rcnn.py.
Run on rat with py -3.12 (vendored torch + torchvision from yolo_runtime,
pycocotools from vendor_coco).

Classes (1-indexed, 0 = background): 1 Column, 2 Door, 3 Wall, 4 Window.
Data: YOLO-format labels in train_data_1000 (or train_data_<tag>).
"""
import sys

sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
from yolo_runtime import configure, ROOT

configure()
sys.path.insert(0, str(ROOT / '10_CODE' / 'vendor_coco'))
import json
from pathlib import Path
import numpy as np
import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn, maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from PIL import Image

REDO = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
NAMES = ['Column', 'Door', 'Wall', 'Window']
# category_id (COCO, 1-indexed) -> name
CATS = {1: 'Column', 2: 'Door', 3: 'Wall', 4: 'Window'}
PRETRAINED = ROOT / '07_MODELS' / 'pretrained'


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
    Returns a list of dicts: {name, image_path, width, height,
    boxes_xyxy (np float32 [N,4]), labels (np int64 [N], 1-4)}."""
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
            # Clamp to the image (a box must have positive area).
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
    """Build a Faster or Mask R-CNN (ResNet50-FPN, COCO-pretrained backbone).
    kind: 'frcnn' or 'mrcnn'. weights_path: local COCO .pth file.
    The 91-class COCO predictor is loaded, then replaced with a 5-way
    predictor (background + 4 classes). The backbone is NOT frozen —
    the whole model is fine-tuned (unlike EviQTO's frozen-backbone run,
    which crippled it)."""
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
            # Box-derived mask (the dataset has NO pixel-level masks):
            # the mask is the box interior. Disclosed in the paper — the
            # reported metric is box mAP; the mask head is not evaluated
            # as segmentation.
            masks[i, int(y1):int(y2), int(x1):int(x2)] = 1
        tgt['masks'] = torch.from_numpy(masks).to(device)
    return x.to(device), tgt


def predict_image(model, image_path, device, score_thresh=0.25):
    """Run a trained R-CNN on one image. Returns a list of prediction dicts
    {class, name, score, box_xyxy_px, box_xywh_norm} (classes 0-3)."""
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
    items: prediction dicts; gt: list of (cls0, x, y, w, h) normalised xywh.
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
    gt_items: loaded split items (with boxes_xyxy + labels 1-4).
    pred_by_name: {stem: [prediction dicts]} (all scores, unthresholded
    for the PR curve — pass score_thresh=0.01 predictions).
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
    stats = ev.stats  # [AP50-95, AP50, AP75, ...]
    per_class = {}
    for cid, name in CATS.items():
        e1 = COCOeval(coco_gt, coco_dt, 'bbox')
        e1.params.catIds = [cid]
        e1.evaluate()
        e1.accumulate()
        per_class[name] = round(float(e1.stats[1]), 4)  # AP50 for this class
    return {'map50': round(float(stats[1]), 4), 'map50_95': round(float(stats[0]), 4),
            'per_class_ap50': per_class}
