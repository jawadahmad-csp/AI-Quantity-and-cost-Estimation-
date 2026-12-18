# Methodology

The pipeline, in plain words. The code that implements each stage is in
`code/`; the numbers it produced are in `results/`.

## The task

A quantity surveyor reads a floor plan, measures every wall, door and
window, and prices the work against a rate schedule. This system does the
same thing automatically. The input is a drawing (a PNG of a floor plan).
The output is a priced Bill of Quantities (BOQ) — a list of work items
with quantities and rupee amounts, summed into a grand total.

## Stage 1 — Detection (counts)

A model finds the building elements on the drawing and counts them. Four
classes are used: **Column, Door, Wall, Window**. Beam was dropped — dashed
beam lines confused the model with walls.

Two model families are compared, on the same data and the same test set:

- **YOLO** (`code/redo_train.py`, `code/redo_eval.py`): YOLOv8s, YOLOv8n
  and YOLO11s. 60 epochs, seed 42, image size 640, batch 8, AdamW
  (learning rate 0.001, cosine schedule), no frozen backbone, FP32.
  Augmentation in training only (YOLO defaults: mosaic, horizontal flip).
- **R-CNN** (`code/redo_rcnn_common.py`, `code/redo_train_rcnn.py`,
  `code/redo_eval_rcnn.py`): Faster R-CNN and Mask R-CNN, ResNet50-FPN,
  COCO-pretrained, full fine-tune (the backbone is **not** frozen). SGD
  (learning rate 0.005, momentum 0.9, weight decay 0.0005), MultiStepLR
  milestones [8, 11], batch 2, seed 42, 12 epochs (the COCO 1x schedule),
  no augmentation.

Detection is measured with mAP@50 and mAP@50–95 on the locked test set,
plus precision, recall and F1 at confidence 0.25 by greedy matching
(highest-score prediction first, same class, IoU ≥ 0.5). The R-CNN runs
use COCO mAP (pycocotools) and the same greedy matching, so the numbers
are directly comparable.

**Mask R-CNN note.** The dataset has no pixel-level masks, so Mask R-CNN
masks are derived from the bounding boxes (the mask is the box interior).
The reported metric is box mAP; the mask head is not evaluated as
segmentation. This is disclosed, not hidden.

## Stage 2 — Dimension reading (sizes, six-room priced runs only)

EasyOCR 1.7.2 reads labelled dimension lines in the priced six-room
runs (line-by-line parser, tolerant separators, plausibility ranges,
first accepted value per key). PP-OCRv6 via RapidOCR 3.10.0 was
compared separately on CPU and is the candidate next reader with
EasyOCR as fallback; it produced no priced BOQ. The 100 Revit rooms
in the 106-room evaluation carry no printed dimensions: scale there
is the known 229 mm wall thickness divided by the median detected
wall short side, with fixed standard sizes, and no OCR or spec file.

In the six-room dark pipeline a per-room spec.json supplies external
dimensions, expected floor area and counts, and defaults (height,
thickness, PCC thickness, plaster, window material, mix); on
disagreement the spec/detected-geometry value governs and is flagged,
expected counts only flag mismatches. The white verified-quantities
run used no spec file: legend standard sizes fixed in code, OCR
dimension-line scale in Rooms 2/9/10/16, thickness-scale correction
in Rooms 25/26.

## Stage 3 — Quantities

Five architectural items: brickwork, chowkat, joinery, PCC, plaster.
Seven quantity-logic rules (per-count scaling, OCR/geometry
validation, no item at zero detections, plaster with walls, dashed
beams excluded, stated mix, single deductions). Wall boxes are
merged before quantities (106-room rule: same orientation, centre
lines within 30 px, projections overlapping or within 40 px, applied
identically to all models); detection scores use raw boxes.

## Stage 4 — Pricing and comparison

Quantities are priced against MRS 2025 (main) or MRS 2024 where
stated, Peshawar rates. Reference quantities are author-verified
(not independent) and share measurement rules with the system, so
agreement validates counts/geometry/arithmetic, not the rules.
Room 26 is a second drawing of Room 25 (five distinct rooms in
test-6); excluding-Room-26 means are reported beside all-6 means.

## Evaluation protocol

- **106 rooms (headline):** 6 QTO + RT001-RT100, inference only,
  MRS 2025, thickness scale for Revit rooms. Used to compare/select
  detectors, so a selection set, not a confirmatory test.
- **Test-6:** white QTO drawings, held out of training/tuning;
  several models compared on it.
- **Dark stress test:** dark Rooms drawings scored against
  white-drawing quantities; cross-set, not like-for-like accuracy.
- **Validation:** 8 QTO drawings for checkpoint/tuning checks.
- **CV:** YOLOv8s 5-fold over 44 QTO drawings, mean mAP50 0.7497.
- **Timing:** Run 1b, dark drawings, GPU detection+EasyOCR+BOQ,
  1.08 s/room excluding warm-up/loading; not like-for-like with the
  thesis-reported 45 min manual figure. OCR comparison speeds are CPU.

## Archive / not claimed

Thesis-era workbook comparisons, Mask R-CNN test-6 rows and
`code/paper2/` notebooks are archive/future work, not paper results.
Thesis headline figures (92.3% detection, 89.3% cost, etc.) are
unmeasured and are not baselines. `code/pipeline/data-flow-audit.md`
is an internal audit record; removal from the public repository is
proposed pending owner approval (see approval pack), not done here.
