# Measured results

All numbers are measured on the **locked test-6** — six original drawings
(Rooms 2, 9, 10, 16, 25, 26), 89 labels, 4 classes (Column, Door, Wall,
Window). Every model was evaluated **once** on it. Cost accuracy is
measured on the 5 unique test rooms (Room 26 is the same room as Room 25
and is excluded from every mean), priced at MRS 2024. See
`docs/results.md` for the full discussion and the honest findings.

## Detection (test-6)

| model | training_data | map50 | map50_95 | precision | recall | f1 | tp | fp | fn |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv8s Run 1 (white) | 100 gen + 30 real | 0.870 | 0.652 | 0.872 | 0.775 | 0.810 | 64 | 5 | 25 |
| YOLOv8s Run 1b (dark) | 200 gen + 30 real | 0.873 | 0.651 | 0.913 | 0.811 | 0.859 | 70 | 4 | 19 |
| YOLOv8s Run 2 (1,000) | 1,000 gen + 30 real | 0.847 | 0.632 | 0.952 | 0.751 | 0.862 | 72 | 6 | 17 |
| YOLOv8n (1,000) | 1,000 gen + 30 real | 0.813 | 0.546 | 0.912 | 0.697 | 0.790 | 62 | 6 | 27 |
| YOLO11s (1,000) | 1,000 gen + 30 real | 0.801 | 0.586 | 0.956 | 0.730 | 0.828 | 65 | 3 | 24 |
| Faster R-CNN (Kaggle, COCOeval) | 1,000 gen + 30 real | 0.917 | 0.675 | — | — | — | — | — | — |

Per-class F1 (test-6, confidence 0.25):

| model | column_f1 | door_f1 | wall_f1 | window_f1 |
|---|---|---|---|---|
| YOLOv8s Run 1 | 0.807 | 1.000 | 0.836 | 0.429 |
| YOLOv8s Run 1b | 0.800 | 1.000 | 0.917 | 0.625 |
| YOLOv8s Run 2 | 0.793 | 1.000 | 0.944 | 0.588 |
| YOLOv8n | 0.692 | 0.947 | 0.901 | 0.400 |
| YOLO11s | 0.692 | 1.000 | 0.928 | 0.625 |

## Cost accuracy (test-6, 5 unique rooms, MRS 2024)

| model | mape_pct | rmse_rs | cost_accuracy_pct |
|---|---|---|---|
| YOLOv8s Run 1b | 2.74 | 21021.84 | 97.26 |
| YOLO11s | 3.28 | 29768.72 | 96.72 |
| YOLOv8n | 8.37 | 74808.88 | 91.63 |
| YOLOv8s Run 2 | 9.99 | 87240.24 | 90.01 |

## Baselines

| baseline | cost_accuracy_pct | note |
|---|---|---|
| EfficientNet-B3 (old code, reproduced) | 92.48 | on all 35 room drawings; 93.1% on held-out test rooms |
| Thesis claim (detection 92.3%, cost 89.3%) | — | unmeasured |
| Thesis Faster R-CNN claim (87.5% / 72.4%) | — | unmeasured |
| Thesis Mask R-CNN claim (89.2% / 75.8%) | — | unmeasured |
| Thesis traditional-CV claim (76.8% / 65.2%) | — | unmeasured and unreproducible |

## In progress (no numbers claimed)

- Faster R-CNN on the research laptop (training).
- Mask R-CNN on Google Colab (training).
- Improvement round, timed comparison, 5-fold cross-validation (pending).

Last updated: 6 December 2026.
