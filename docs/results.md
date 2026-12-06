# Results

All numbers below are measured on the **locked test-6** — six original
drawings (Rooms 2, 9, 10, 16, 25, 26), 89 labels, 4 classes (Column,
Door, Wall, Window). Every model was evaluated **once** on it. Cost
accuracy is measured on the 5 unique test rooms (Room 26 is the same
room as Room 25 and is excluded from every mean), priced at MRS 2024.

## Detection

| Model | Training data | mAP@50 | mAP@50–95 | Precision | Recall | F1 | TP / FP / FN |
|---|---|---|---|---|---|---|---|
| YOLOv8s, Run 1 (white) | 100 gen + 30 real | 0.870 | 0.652 | 0.872 | 0.775 | 0.810 | 64 / 5 / 25 |
| YOLOv8s, Run 1b (dark) | 200 gen + 30 real | 0.873 | 0.651 | 0.913 | 0.811 | 0.859 | 70 / 4 / 19 |
| YOLOv8s, Run 2 (1,000) | 1,000 gen + 30 real | 0.847 | 0.632 | 0.952 | 0.751 | 0.862 | 72 / 6 / 17 |
| YOLOv8n (1,000) | 1,000 gen + 30 real | 0.813 | 0.546 | 0.912 | 0.697 | 0.790 | 62 / 6 / 27 |
| YOLO11s (1,000) | 1,000 gen + 30 real | 0.801 | 0.586 | 0.956 | 0.730 | 0.828 | 65 / 3 / 24 |
| Faster R-CNN (Kaggle, COCOeval) | 1,000 gen + 30 real | 0.917 | 0.675 | — | — | — | — |

Precision, recall and F1 are at confidence 0.25, IoU 0.5, by greedy
matching. The Faster R-CNN row is detection only, measured with COCOeval
on Kaggle's free GPU — a different evaluator from the Ultralytics
validation used for the YOLO runs — so the gap is indicative until its
per-class numbers and BOQ cost land.

Per-class F1 (test-6, confidence 0.25):

| Model | Column | Door | Wall | Window |
|---|---|---|---|---|
| YOLOv8s, Run 1 | 0.807 | 1.000 | 0.836 | 0.429 |
| YOLOv8s, Run 1b | 0.800 | 1.000 | 0.917 | 0.625 |
| YOLOv8s, Run 2 | 0.793 | 1.000 | 0.944 | 0.588 |
| YOLOv8n | 0.692 | 0.947 | 0.901 | 0.400 |
| YOLO11s | 0.692 | 1.000 | 0.928 | 0.625 |

**Window is the weakest class everywhere** (recall 27–45%). Windows are
small (~23×13 px) and the model misses most of them.

## Cost accuracy

| Model | MAPE | RMSE (Rs) | Cost accuracy |
|---|---|---|---|
| YOLOv8s, Run 1b | 2.74% | 21,021.84 | 97.26% |
| YOLO11s | 3.28% | 29,768.72 | 96.72% |
| YOLOv8n | 8.37% | 74,808.88 | 91.63% |
| YOLOv8s, Run 2 | 9.99% | 87,240.24 | 90.01% |

Per-room errors (AI grand total vs corrected manual grand total):

| Room | Manual (Rs) | Run 1b | Run 2 | YOLOv8n | YOLO11s |
|---|---|---|---|---|---|
| 2 | 549,648.69 | −1.59% | −4.35% | −7.00% | −1.59% |
| 9 | 698,810.80 | −4.16% | +17.59% | −4.16% | +8.61% |
| 10 | 701,259.63 | −3.39% | −4.91% | −2.82% | −2.82% |
| 16 | 669,995.85 | −1.39% | +5.54% | +22.99% | −1.39% |
| 25 | 800,304.24 | −3.15% | −17.58% | +4.89% | +2.00% |
| 26 (dup, not in mean) | 891,696.38 | −9.40% | +20.78% | +11.50% | +14.82% |

## OCR dimension reading

EasyOCR read all needed dimensions in all 6 test rooms, with 100%
precision on the values read (every extracted value matches the corrected
workbooks, except a 0.52 floor-thickness misread in Rooms 2 and 16 — a
~4% error on the small PCC item only, kept as-is). Both walls were read
correctly in 6/6 rooms. Room 9's wall height reads 16, which is the
**corrected** workbook value (the original said 15) — the drawing is
the source of truth.

## Baselines

| Baseline | Cost accuracy | Note |
|---|---|---|
| EfficientNet-B3 (old code, reproduced) | 92.48% on all 35 rooms; 93.1% on held-out test rooms | Cost only; does not hold on floors (13.77%) or overall (58.96%) |
| Thesis claim (detection 92.3%, cost 89.3%) | — | Unmeasured; no measurement behind it in the old code |
| Thesis Faster R-CNN claim (87.5% / 72.4%) | — | Unmeasured |
| Thesis Mask R-CNN claim (89.2% / 75.8%) | — | Unmeasured |
| Thesis traditional-CV claim (76.8% / 65.2%) | — | Unmeasured and unreproducible (no parameters or code) |

The EfficientNet-B3 baseline (92.48% on 35 rooms) now exceeds Run 2's
90.01% on the 5 test rooms. The comparison is indicative, not
head-to-head (different test sets), and the paper says so.

## Honest findings

1. **Detection and cost do not move together.** YOLO11s has the lowest
   detection score of the YOLO models (mAP@50 0.801) but the second-best
   cost accuracy (96.72%). The BOQ depends on detection *counts* on the
   dark Rooms drawings, and YOLO11s counts well there. Cost accuracy
   does not track mAP.
2. **Scaling the generated data 10× did not improve the end-to-end
   result.** Run 2 (1,000 generated drawings, fixed renderer) scores
   lower than Run 1b on both detection (0.847 vs 0.873) and cost
   (90.01% vs 97.26%). The 1,000-set taught the model to detect more
   wall segments and doors; on simple single-room drawings the extra
   detections survive wall-merging as extra walls/doors (Rooms 9, 26)
   or merge a real wall away (Room 25). The paper reports Run 2's
   numbers as the headline and explains this; it does not present Run
   1b's 97.26% as the paper's result.
3. **Run 1 / Run 1b trained on degraded data.** The v1/v2 renderer did
   not draw vertical walls (a bug, now fixed), so their training images
   had invisible vertical walls. Their test-6 numbers still stand
   (measured on real drawings), but Run 2 must not be compared to Run 1
   as if the training data were equal.
4. **The test set is small.** 6 images, 89 labels. A 0.026 mAP gap
   (Run 2 vs Run 1b) is within noise on this set. The numbers are real
   measurements, not large-sample results.

## In progress (not yet measured — no numbers are claimed)

- Faster R-CNN on the research laptop (epoch 6/12 at last check).
- Mask R-CNN on Google Colab (T4).
- Improvement round: wall-merging re-tuning on the validation set, one
  bounded window fix (lower confidence threshold for Window only).
- Timed manual-vs-system comparison (thesis claim: 45 min → 1.8 min per
  room = 96% less time; to be measured).
- 5-fold cross-validation over the 44 real images.

These will be added here when they land.
