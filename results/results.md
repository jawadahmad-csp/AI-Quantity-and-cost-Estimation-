# Measured results

All numbers are measured on the **test-6 (held out of training/tuning)** — six original drawings
(Rooms 2, 9, 10, 16, 25, 26), 89 labels, 4 classes (Column, Door, Wall,
Window). Every model was evaluated **once** on it. See
`docs/results.md` for the full discussion and the honest findings.

## Corrected primary evaluation — Faster R-CNN, white drawings, fixed logic

BOQ generated from the white QTO drawings with the fixed quantity logic
(F1–F7, `code/redo_boq_fixed.py`), scored against Jawad's independently
verified drawing-based quantities for the same drawings
(`code/pipeline/reference/verified_reference.json`), MRS 2024. This is
the headline evaluation.

| | All 6 rooms | Excl. Room 26 |
|---|---|---|
| **Total cost accuracy** | **97.03%** | **97.20%** |
| Mean absolute error | 2.97% | 2.80% |

Per-item MAPE (quantity, all 6 / excl. Room 26): brickwork 4.32% /
4.18%, chowkat 0.02% / 0.02%, joinery 0.05% / 0.05%, PCC 3.05% /
2.12%, plaster 1.29% / 0.85%. Per-room total errors: Room 2 −5.54%,
Room 9 −2.95%, Room 10 −0.70%, Room 16 −0.99%, Room 25 −3.81%,
Room 26 −3.84%. Full per-item and per-room numbers:
`results/corrected_evaluation.csv`.

> **Withdrawn figure.** An earlier reported accuracy of 47.90%
> (52.10% mean absolute error) is withdrawn — it compared BOQs
> generated from the dark thesis Rooms drawings against quantities
> derived from the white QTO drawings (different drawings, same Room
> numbers), so it measured the drawing-set difference, not system
> accuracy.

## Detection (test-6)

| model | training_data | map50 | map50_95 | precision | recall | f1 | tp | fp | fn |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s Run 1 (white) | 100 gen + 30 author-prepared | 0.870 | 0.652 | 0.872 | 0.775 | 0.810 | 64 | 5 | 25 |
| YOLOv8s Run 1b (dark) | 200 gen + 30 author-prepared | 0.873 | 0.651 | 0.913 | 0.811 | 0.859 | 70 | 4 | 19 |
| YOLOv8s Run 2 (1,000) | 1,000 gen + 30 author-prepared | 0.847 | 0.632 | 0.952 | 0.751 | 0.862 | 72 | 6 | 17 |
| YOLOv8n (1,000) | 1,000 gen + 30 author-prepared | 0.813 | 0.546 | 0.912 | 0.697 | 0.790 | 62 | 6 | 27 |
| YOLO11s (1,000) | 1,000 gen + 30 author-prepared | 0.801 | 0.586 | 0.956 | 0.730 | 0.828 | 65 | 3 | 24 |
| Faster R-CNN (rat) | 1,000 gen + 30 author-prepared | 1.000 | 0.777 | 0.957 | 1.000 | 0.978 | 89 | 4 | 0 |
| Mask R-CNN (Colab T4) | 1,000 gen + 30 author-prepared | 0.999 | 0.795 | 0.926 | 0.989 | 0.957 | 88 | 7 | 1 |

Per-class F1 (test-6, confidence 0.25):

| model | column_f1 | door_f1 | wall_f1 | window_f1 |
|---|---|---|---|---|
| YOLOv8s Run 1 | 0.807 | 1.000 | 0.836 | 0.429 |
| YOLOv8s Run 1b | 0.800 | 1.000 | 0.917 | 0.625 |
| YOLOv8s Run 2 | 0.793 | 1.000 | 0.944 | 0.588 |
| YOLOv8n | 0.692 | 0.947 | 0.901 | 0.400 |
| YOLO11s | 0.692 | 1.000 | 0.928 | 0.625 |
| Faster R-CNN (rat) | 0.955 | 1.000 | 0.986 | 1.000 |
| Mask R-CNN (Colab) | 0.970 | 1.000 | 0.935 | 0.952 |

## Cost accuracy — provisional workbook reference (test-6, 5 unique rooms, MRS 2024)

> **Archive banner:** historical provisional comparison only; not a paper result, workbooks not in Zenodo v4.2, do not quote as system accuracy.

Scored against the corrected thesis workbooks (dark/thesis drawings) —
**provisional** as a measure of the current research. The corrected
primary evaluation above is the headline.

| model | mape_pct | rmse_rs | cost_accuracy_pct |
|---|---|---|---|
| YOLOv8s Run 1b | 2.74 | 21021.84 | 97.26 |
| YOLO11s | 3.28 | 29768.72 | 96.72 |
| YOLOv8n | 8.37 | 74808.88 | 91.63 |
| YOLOv8s Run 2 | 9.99 | 87240.24 | 90.01 |
| Faster R-CNN (rat) | 39.46 | 278499.45 | 60.54 |
| Mask R-CNN (Colab) | 49.48 | 359100.72 | 50.52 |

## OCR comparison (measured, 6 test rooms)

| ocr | legend_42 | dim_lines_distinct_10 | dim_lines_per_wanted_18 | speed_s_per_room |
|---|---|---|---|---|
| PP-OCRv6 (RapidOCR v3) | 42/42 = 100% | 9/10 = 90% | 16/18 = 89% | 5.0 |
| PP-OCRv4 | 42/42 = 100% | 6/10 = 60% | 11/18 = 61% | 2.1 |
| EasyOCR 1.7.2 | 42/42 = 100% | 3/10 = 30% | 5/18 = 28% | 11.2 |

Key finding: the OCR was not the main problem — the pipeline was not
parsing the legend. Parsing the legend is the fix that corrects the
BOQs (`code/ocr_rapid.py`).

## Improvement round — both attempts negative (2026-12-07)

Wall-merging re-tuning (72 combinations): best combination beats the
defaults by exactly one wall on one image — defaults kept, no code
change. Window confidence-threshold sweep (0.10–0.25): identical numbers
at every threshold — no threshold adopted. The gaps are model capability
gaps, not parameter problems.

## Timed comparison — measured (2026-12-07)

Mean system time **1.34 s/room including the first-call warm-up** (steady state **1.08 s/room** excluding warm-up, the figure reported in the paper) (detection + OCR + BOQ),
GPU timing, models loaded; thesis-reported 45 min manual figure is not like-for-like, no percentage reduction claimed. Including amortised initialisation, ~6.2 s/room.

## 5-fold cross-validation — complete (2026-12-07)

YOLOv8s, 60 epochs per fold, 100 generated white + 35 author-prepared per fold,
validated on the held-out fold (final-validation mAP@50). Total training
9,891 s (~2.75 h).

| fold | map50 | map50_95 | precision | recall | training_s |
|---|---|---|---|---|---|
| 0 | 0.6508 | 0.4450 | 0.9112 | 0.5586 | 1418 |
| 1 | 0.6733 | 0.4844 | 0.8078 | 0.5769 | 1403 |
| 2 | 0.7980 | 0.5568 | 0.8927 | 0.6821 | 1790 |
| 3 | 0.8481 | 0.6100 | 0.8757 | 0.7301 | 3301 |
| 4 | 0.7783 | 0.5372 | 0.8000 | 0.6771 | 1979 |
| mean | 0.7497 | 0.5267 | 0.8575 | 0.6450 | 1978 |

Honest reading: the CV mean (0.7497) is well below the test-6 mAP50
(0.873 / 0.847) — it tempers the test-6 numbers rather than confirming
them.

## Unified pipeline test (dark drawings, MRS 2025)

`code/pipeline/`, end-to-end on the 6 test rooms, scored against Jawad's
verified quantities: YOLOv8s Run 2 — 20.96% mean abs. total error
(79.04% accuracy); Faster R-CNN — 48.96% (51.04%). Per-item MAPE:
brickwork 16.25% / 43.66%, chowkat 62.12% / 82.29%, joinery 78.62% /
152.43%, PCC 2.14% / 2.14%, plaster 14.29% / 43.40%. Detection mAP does
not predict BOQ accuracy on these drawings.

## Baselines

| baseline | cost_accuracy_pct | note |
|---|---|---|
| EfficientNet-B3 (old code, reproduced) | 92.48 | on all 35 room drawings; 93.1% on held-out test rooms |
| Thesis claim (detection 92.3%, cost 89.3%) | — | unmeasured |
| Thesis Faster R-CNN claim (87.5% / 72.4%) | — | unmeasured |
| Thesis Mask R-CNN claim (89.2% / 75.8%) | — | unmeasured |
| Thesis traditional-CV claim (76.8% / 65.2%) | — | unmeasured and unreproducible |

## Still open (no numbers claimed)

- Mask R-CNN weights not in the Zenodo deposit (still on Colab); the
  two Mask R-CNN evaluation JSONs were not confirmed downloaded.
- YOLO26 and RF-DETR (paper #2) — notebooks in `code/paper2/`; numbers
  not yet measured.
- Rooms 25/26 scale approximate (no OCR dimension line read); one extra
  column detected in Rooms 2/9/10.

Last updated: 7 December 2026.
