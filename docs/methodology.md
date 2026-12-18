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

## Stage 2 — Dimension reading (sizes)

EasyOCR reads the dimension text printed on the drawing: wall lengths
(L×W×H), door size (W×H×T), window size (W×H), floor size and mix ratio,
chowkat lengths, and whether plaster applies. The sizes come from what
the drawing says — the drawing is the source of truth.

The OCR parser is tolerant: EasyOCR garbles the separators in the
dimension strings (`*` becomes `"` and `=` becomes `-`), so the parser
matches separators as any non-digit run rather than requiring literal
`*` and `=`. This follows the measured baseline (100% precision, 90%
per-wall recall on 30 rooms). On the locked test-6 the OCR read all
needed dimensions in all 6 rooms, with 100% precision on the values read.

## Stage 3 — Quantities

The detected counts and the OCR-read sizes are combined into quantities
using the workbook's own formulas (`code/redo_boq.py`, function
`compute_boq`):

- **Brickwork:** wall volumes (length × thickness × height) minus door
  and window deductions, cubic feet → cubic metres.
- **Chowkat:** single and double door chowkat lengths, running feet → metres.
- **Joinery:** door area, square feet → square metres.
- **Aluminium:** window area, square feet → square metres.
- **PCC:** floor volume, cubic feet → cubic metres (rate by mix ratio).
- **Plaster:** wall area on both sides minus openings (only where the
  workbook scope includes it).

One post-processing step matters: the model detects wall **segments**
(split at doors, windows and columns), but the BOQ needs whole walls (a
rectangular room has 2 long + 2 short). Collinear adjacent segments are
merged into whole walls (`_merge_walls`): boxes contained inside another
wall box are dropped, segments on the same line within a gap tolerance
are merged, and short false-positive fragments (under 30% of the longest
wall) are dropped. This is standard line merging on the detections
themselves — not a correction to the ground truth.

## Stage 4 — Pricing and comparison

Quantities are priced against the Market Rate System (MRS 2024,
Peshawar) and summed into a grand total. The AI grand total is compared
with the **corrected manual workbook** grand total for the same room
(the ground truth — see `docs/dataset.md`). The comparison reports
per-room error %, MAPE and RMSE across the 5 unique test rooms.

MRS 2024 rates used (Rs):

| Item | Rate | Unit |
|---|---|---|
| Brickwork | 16,680.13 | per CUM |
| Chowkat | 1,442.69 | per m |
| Joinery | 28,002.66 | per m² |
| Aluminium | 15,817.18 | per m² |
| PCC 1:2:4 | 15,436.87 | per CUM |
| PCC 1:4:8 | 11,471.96 | per CUM |
| Plaster | 483.05 | per m² |

Room 26 is the same room as Room 25 (two different drawing files of one
room), so it is reported per-room only and **excluded from every mean**.

## Evaluation protocol

- **Test set (locked):** 6 original drawings (Rooms 2, 9, 10, 16, 25, 26),
  89 labels. Never used in training or validation, never augmented, never
  auto-labelled. Every model is evaluated **once** on it.
- **Validation:** 8 author-prepared drawings (real-valid-8, 184 labels), used for
  model selection and for tuning — never for fitting.
- **Tuning rule:** post-processing parameters are tuned on the validation
  set and on non-test drawings only. They are never tuned directly on the
  test set.
- **Honesty rule:** the headline is the best honestly-measured number
  across all models, never cherry-picked. Where a later run scores lower
  than an earlier one, the paper reports the later number and explains it.

## What is not claimed

- The thesis figures (92.3% detection, 89.3% cost; Faster R-CNN 87.5% /
  72.4%; Mask R-CNN 89.2% / 75.8%; traditional CV 76.8% / 65.2%) are
  unmeasured claims with no measurement behind them in the old code.
  They are not presented as baselines here.
- The traditional-CV baseline from the thesis is not reproduced: the
  thesis describes it only in general terms (edge detection, contours,
  thresholding) with no parameters, no code and no mapping from contours
  to element classes, so it cannot be reproduced. It is reported as a
  literature-cited baseline only.
- The 5-fold cross-validation and the timed manual-vs-system comparison
  are still pending; they are not claimed here.
