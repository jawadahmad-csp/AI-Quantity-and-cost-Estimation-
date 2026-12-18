# Results

All numbers below are measured on the **test-6 (held out of training/tuning)** — six original
drawings (Rooms 2, 9, 10, 16, 25, 26), 89 labels, 4 classes (Column,
Door, Wall, Window). Every model was evaluated **once** on it.

## Corrected primary evaluation — Faster R-CNN, white drawings, fixed logic

This is the headline evaluation. The BOQ pipeline runs on the **white
QTO drawings** (the current research data) with the fixed quantity
logic (fixes F1–F7, `code/redo_boq_fixed.py`), using Faster R-CNN
detections, and is scored against the first author's author-verified
drawing-based quantities for the **same** drawings
(`code/pipeline/reference/verified_reference.json`). Priced at MRS 2024.

| | All 6 rooms | Excl. Room 26 |
|---|---|---|
| **Total cost accuracy** | **97.03%** | **97.20%** |
| Mean absolute total error | 2.97% | 2.80% |
| Aggregate total error | −2.76% | — |

Per-item MAPE (quantity):

| Item | All 6 rooms | Excl. Room 26 |
|---|---|---|
| Brickwork | 4.32% | 4.18% |
| Chowkat | 0.02% | 0.02% |
| Joinery | 0.05% | 0.05% |
| PCC | 3.05% | 2.12% |
| Plaster | 1.29% | 0.85% |

Per-room total errors (MRS 2024): Room 2 −5.54%, Room 9 −2.95%, Room
10 −0.70%, Room 16 −0.99%, Room 25 −3.81%, Room 26 −3.84%. All errors
are under-estimates — there is no error cancellation in the total. The
largest remaining drivers are the approximate scale for Rooms 25/26
(no OCR dimension line read; centreline −3.3%, floor −7.7%) and one
extra column detected in Rooms 2/9/10 (brickwork −5 to −7.5%).

Detection counts on the white images (Faster R-CNN, after wall merging,
vs actual W/D/Win/C): Room 2: 4/1/0/5 vs 4/1/0/4; Room 9: 4/1/0/9 vs
4/1/0/8; Room 10: 4/1/1/1 vs 4/1/1/0 (one extra column each); Room 16:
6/2/5/8 — **perfect**; Room 25: 6/3/2/6 — **perfect**; Room 26:
6/2/3/6 — **perfect**. Faster R-CNN's mAP50 1.000 does translate to
correct counts on the white images.

### Withdrawn figure — the 52.10% / 47.90% comparison

An earlier reported accuracy of 47.90% (52.10% mean absolute error) is
**withdrawn**. The BOQ pipeline (`code/redo_boq.py`) runs on the **dark
thesis Rooms drawings**, while the quantities it was scored against were
derived from the **white QTO drawings**. These are different drawings
that happen to share the same Room numbers (dark Room 2 is a 22′×15′
room; white Room 2 is a 10′×10′ room), so the comparison measured the
difference between two drawing sets, not system accuracy. The corrected
evaluation above compares the same (white) drawings on both sides. The
withdrawn figures are kept in this document only where they are needed
to record what was previously reported.

The seven quantity-logic fixes (F1–F7) behind the corrected evaluation:
F1 per-door/per-window quantities scale by the detected count; F2 OCR
dimensions validated against detected geometry; F3 no item for a class
with 0 detections; F4 plaster included whenever walls exist; F5
dashed-line beams excluded from wall quantities; F6 concrete mix from
the project specification (PCC 1:4:8 consistently), never assumed
per-room; F7 columns/beams/openings deducted without double-counting.
Two corrections found while building the fixed logic: MRS rates are
metric, so feet convert (volumes CFT→CUM /35.3147, areas SFT→SQM
/10.7639, lengths RFT→RM /3.28084); and window chowkat is all four sides
including the sill (16 ft), not 12 ft. Materials are wooden windows
throughout (no aluminium) and PCC 1:4:8 throughout, per the project
scope boundary.

## Detection

| Model | Training data | mAP@50 | mAP@50–95 | Precision | Recall | F1 | TP / FP / FN |
|---|---|---|---|---|---|---|---|
| YOLOv8s, Run 1 (white) | 100 gen + 30 author-prepared | 0.870 | 0.652 | 0.872 | 0.775 | 0.810 | 64 / 5 / 25 |
| YOLOv8s, Run 1b (dark) | 200 gen + 30 author-prepared | 0.873 | 0.651 | 0.913 | 0.811 | 0.859 | 70 / 4 / 19 |
| YOLOv8s, Run 2 (1,000) | 1,000 gen + 30 author-prepared | 0.847 | 0.632 | 0.952 | 0.751 | 0.862 | 72 / 6 / 17 |
| YOLOv8n (1,000) | 1,000 gen + 30 author-prepared | 0.813 | 0.546 | 0.912 | 0.697 | 0.790 | 62 / 6 / 27 |
| YOLO11s (1,000) | 1,000 gen + 30 author-prepared | 0.801 | 0.586 | 0.956 | 0.730 | 0.828 | 65 / 3 / 24 |
| Faster R-CNN (rat, ResNet50-FPN) | 1,000 gen + 30 author-prepared | **1.000** | 0.777 | 0.957 | 1.000 | 0.978 | 89 / 4 / 0 |
| Mask R-CNN (Colab T4, ResNet50-FPN) | 1,000 gen + 30 author-prepared | 0.999 | 0.795 | 0.926 | 0.989 | 0.957 | 88 / 7 / 1 |

Protocol note: the YOLO test-6 mAP@50 values in this table are Ultralytics-validator figures (e.g. YOLOv8s Run 2, 0.847). The paper also reports COCO-style re-scoring of the stored predictions at confidence 0.25 (Run 2, 0.768 on the QTO 6; 0.794 on the 106 rooms). The two scorers are not directly comparable.

Precision, recall and F1 are at confidence 0.25, IoU 0.5, by greedy
matching (R-CNN rows: COCO mAP; P/R/F1 by the same greedy method).
Faster R-CNN (rat, 12 epochs, seed 42, batch 2, full fine-tune, Quadro
P1000, ~5.6 h, final loss 0.153; final validation on real-valid-8: AP50
0.909) is the complete run — the earlier Kaggle Faster R-CNN figure
(AP50 0.917, COCOeval, T4 x2) is superseded by it. Mask R-CNN (Colab
T4, 12 epochs, seed 42, batch 2, full fine-tune, ~1 h 59 m, loss
0.857 → 0.243; final validation on real-valid-8: mAP50 0.9456) is the
complete run. Its masks are box-derived — the dataset has no
pixel-level masks — so the reported metric is box mAP, not
segmentation. Note: the two Mask R-CNN evaluation JSONs were read from
the Colab notebook's own summary-cell output (verified); the files were
not confirmed downloaded from the Colab runtime.

Per-class F1 (test-6, confidence 0.25):

| Model | Column | Door | Wall | Window |
|---|---|---|---|---|
| YOLOv8s, Run 1 | 0.807 | 1.000 | 0.836 | 0.429 |
| YOLOv8s, Run 1b | 0.800 | 1.000 | 0.917 | 0.625 |
| YOLOv8s, Run 2 | 0.793 | 1.000 | 0.944 | 0.588 |
| YOLOv8n | 0.692 | 0.947 | 0.901 | 0.400 |
| YOLO11s | 0.692 | 1.000 | 0.928 | 0.625 |
| Faster R-CNN (rat) | 0.955 | 1.000 | 0.986 | 1.000 |
| Mask R-CNN (Colab) | 0.970 | 1.000 | 0.935 | 0.952 |

**Window is the weakest class across the YOLO runs** (recall 27–45%).
Windows are small (~23×13 px) and the model misses most of them. Mask
R-CNN is the exception: Window F1 0.9524, recall 0.9091 — the best
window recall of any model.

## Cost accuracy — provisional workbook reference (all models)

> **Archive banner:** historical provisional comparison only; not a paper result, workbooks not in Zenodo v4.2, do not quote as system accuracy.

These figures were scored against the corrected thesis workbooks, which
belong to the dark (thesis) drawings. They are **provisional** as a
measure of the current research — the corrected primary evaluation above
is the headline. They are kept here for the full model comparison.

| Model | MAPE | RMSE (Rs) | Cost accuracy |
|---|---|---|---|
| YOLOv8s, Run 1b | 2.74% | 21,021.84 | 97.26% |
| YOLO11s | 3.28% | 29,768.72 | 96.72% |
| YOLOv8n | 8.37% | 74,808.88 | 91.63% |
| YOLOv8s, Run 2 | 9.99% | 87,240.24 | 90.01% |
| Faster R-CNN (rat) | 39.46% | 278,499.45 | 60.54% |
| Mask R-CNN (Colab) | 49.48% | 359,100.72 | 50.52% |

Per-room errors (AI grand total vs corrected manual grand total):

| Room | Manual (Rs) | Run 1b | Run 2 | YOLOv8n | YOLO11s | Faster R-CNN | Mask R-CNN |
|---|---|---|---|---|---|---|---|
| 2 | 549,648.69 | −1.59% | −4.35% | −7.00% | −1.59% | +51.08% | +59.75% |
| 9 | 698,810.80 | −4.16% | +17.59% | −4.16% | +8.61% | +55.47% | +31.24% |
| 10 | 701,259.63 | −3.39% | −4.91% | −2.82% | −2.82% | +46.61% | +52.48% |
| 16 | 669,995.85 | −1.39% | +5.54% | +22.99% | −1.39% | +27.94% | +86.23% |
| 25 | 800,304.24 | −3.15% | −17.58% | +4.89% | +2.00% | +16.20% | +17.70% |
| 26 (dup, not in mean) | 891,696.38 | −9.40% | +20.78% | +11.50% | +14.82% | +48.89% | +54.36% |

## 106-room evaluation — expanded test set (7 December 2026)

Four models with weights available (YOLOv8s Run 2, YOLOv8n, YOLO11s,
Faster R-CNN) ran inference only, no retraining, on 106 rooms: the 6
QTO rooms plus 100 rooms modelled in Autodesk Revit 2026 (RT001–RT100;
41 single rectangular, 31 L-shaped, 28 complex multi-room plans; 100
distinct plans; 1,741 annotations — Wall 540, Column 581, Door 253,
Window 367; verified quantities at MRS 2025, grand total
Rs 93,769,331.85). Detection scored COCO-style (confidence 0.25); BOQ
with the fixed quantity logic (F1–F7), thickness scale, no QTO
correction, MRS 2025. **Mask R-CNN archive note:** Mask R-CNN rows elsewhere in this repository are archived test-6 measurements (weights not deposited, not in the 106-room comparison or the paper headline); `code/paper2/` notebooks are for a future paper and report no results here. Mask R-CNN is not in this comparison — its
weights are still on the Colab runtime and could not be downloaded.
Scorer: `code/eval-106/`.

Detection on 106 rooms (1,830 labels):

| Model | mAP@50 | mAP@50–95 | P | R | F1 |
|---|---|---|---|---|---|
| YOLOv8s, Run 2 | **0.794** | **0.498** | **0.641** | **0.861** | **0.735** |
| YOLO11s | 0.744 | 0.467 | 0.631 | 0.831 | 0.717 |
| YOLOv8n | 0.717 | 0.437 | 0.602 | 0.814 | 0.692 |
| Faster R-CNN | 0.512 | 0.310 | 0.452 | 0.640 | 0.530 |

On the Revit 100 alone: YOLOv8s 0.798, YOLO11s 0.748, YOLOv8n 0.723,
Faster R-CNN 0.483. On the QTO 6: Faster R-CNN 1.000, YOLOv8s 0.768.

Per-class F1 on 106 rooms:

| Model | Column | Door | Wall | Window | Overall F1 |
|---|---|---|---|---|---|
| YOLOv8s, Run 2 | 0.856 | 0.947 | 0.518 | 0.837 | 0.735 |
| YOLO11s | 0.853 | 0.894 | 0.518 | 0.786 | 0.717 |
| YOLOv8n | 0.849 | 0.874 | 0.477 | 0.765 | 0.692 |
| Faster R-CNN | 0.649 | 0.470 | 0.577 | 0.290 | 0.530 |

Wall is the weakest class for every model (F1 0.477–0.577). Faster
R-CNN reports 1,052 raw wall boxes, merging to 661 against 540 true
walls; it detects 515 doors against 253 true, and its window recall is
0.264 (97 of 367 on the Revit 100).

BOQ cost accuracy on 106 rooms (MRS 2025):

| Model | Mean abs. total error | Mean signed error | RMSE (Rs) | Cost accuracy | Revit 100 | QTO 6 |
|---|---|---|---|---|---|---|
| YOLOv8s, Run 2 | 10.46% | −8.12% | 111,835.95 | **89.54%** | **89.32%** | 93.28% |
| YOLO11s | 11.59% | −10.09% | 119,893.06 | 88.41% | 87.97% | 95.80% |
| YOLOv8n | 12.34% | −9.50% | 131,025.04 | 87.66% | 87.28% | 94.00% |
| Faster R-CNN | 19.80% | +17.49% | 201,594.20 | 80.20% | 79.19% | **97.05%** |

Aggregate total errors over all 106 rooms: YOLOv8s −8.03%, YOLO11s
−9.17%, YOLOv8n −8.06%, Faster R-CNN +15.28%. Per-item MAPE on the
Revit 100 (brick / chowkat / joinery / PCC / plaster): YOLOv8s 13.26 /
16.97 / 16.28 / 20.55 / 13.27; YOLO11s 11.03 / 21.85 / 21.04 / 18.33 /
11.06; YOLOv8n 11.90 / 23.26 / 22.42 / 20.65 / 11.90; Faster R-CNN
20.01 / 55.25 / 59.99 / 29.40 / 20.05. Rooms within 10% total error
(Revit 100): YOLOv8s 60, YOLO11s 48, YOLOv8n 53, Faster R-CNN 34;
rooms above 50% error: 0, 0, 1, 7. All models are worst on single
rooms (YOLOv8s 12.70%, Faster R-CNN 28.56% mean absolute error).
Sensitivity: applying the QTO thickness correction to the Revit rooms
helps the YOLO models (YOLOv8s 89.32% → 91.16%) and hurts Faster R-CNN
(79.19% → 74.54%) — bias cancellation, not calibration; the ranking
is the same under both variants.

**The ranking reverses.** Faster R-CNN is best on 6 rooms (97.03% on
MRS 2024, reproduced exactly) and worst on 106 rooms; YOLOv8s is best
on the 106-room set by both detection and BOQ. The 6-room figures
remain valid measurements on those rooms, but they do not support a
claim about which model is best in general.

## OCR dimension reading — comparison (measured, 6 test rooms)

Three OCR engines tested on the same 6 test-room drawings (rat CPU).
Ground truth is the text actually printed on each drawing (the project
legend + the dimension lines), read by eye.

| | Legend (42 lines) | Dimension lines, distinct (10) | Dimension lines, per wanted (18) | Speed (mean/room) |
|---|---|---|---|---|
| **PP-OCRv6** (RapidOCR v3) | **42/42 = 100%** | **9/10 = 90%** | **16/18 = 89%** | 5.0 s |
| PP-OCRv4 (rapidocr-onnxruntime 1.4.4) | 42/42 = 100% | 6/10 = 60% | 11/18 = 61% | 2.1 s |
| EasyOCR 1.7.2 (incumbent) | 42/42 = 100% | 3/10 = 30% | 5/18 = 28% | 11.2 s |

PP-OCRv6 is 3× EasyOCR on dimension lines and 2.2× faster. It reads
the L-shape dimensions EasyOCR misses entirely (14′-3″, 20′-3″,
39′-3″ on Rooms 25/26); EasyOCR reads no dimension line on Rooms 25/26
(0/4) or Room 16 (0/4). PP-OCRv6's only miss is Room 16's 39′-3″ (both
instances, garbled). Surya OCR and GOT-OCR 2.0 were researched but not
tested (both need ~4 GB VRAM; Surya's weights carry a commercial
restriction). TrOCR is recognition-only, not a full pipeline, and was
not tested.

**The key finding: the OCR was not the main problem.** All three OCRs
read the legend correctly, and the legend contains every value the BOQ
needs (wall height 10 ft, door 3′×7′, window 4′×4′, slab 6″, wall 9″).
The system's wrong values (wall height 15/16 ft, floor 29.5×22.5 ft,
door 3.5 ft, window 2.416×5.416) did not come from misreading the
legend — they came from the pipeline **not using the legend** and
deriving dimensions from pixel measurements. The fix that actually
corrects the BOQs is to **parse the legend** (works with any OCR;
PP-OCRv6 makes it most reliable). The integration module is
`code/ocr_rapid.py` (PP-OCRv6 first, EasyOCR fallback; `pip install
rapidocr`, ~30 MB of ONNX models auto-downloaded).

Correction to the earlier statement: the paper's "OCR 100% precision"
was measured against the thesis-era workbooks, not the drawings. The
correct statement is: all three OCRs read the printed legend correctly
(42/42); PP-OCRv6 reads 90% of the distinct dimension-line values vs
30% for EasyOCR.

Downstream effect of parsing the legend (illustration, vs Jawad's
verified quantities): Room 10 PCC error +215% → 0% (floor 29.5×28.5 →
20×20 ft); Room 2 PCC error +939% → 0%. Door chowkat and joinery become
exact in both rooms. What legend parsing does not fix: wall lengths,
counts, and items for a class with 0 detections — those are the F1–F7
fixes.

## Improvement round — DONE, both attempts negative (2026-12-07)

Run on the Run 2 YOLOv8s checkpoint (`code/redo_tune.py`; tuning set:
real-valid-8 + 6 non-test Rooms drawings, Rooms 1, 3, 5, 7, 11, 13.
Test-6 was never touched for tuning).

- **Part A — wall-merging grid search (72 combinations): NO meaningful
  improvement. Defaults kept.** Best combination (gap 60, line 5, short
  0.20, contained 0.70) beats the defaults by exactly one wall on one
  image (Room_20: 7 merged = ground truth 7, vs defaults 6). Per the
  "prefer defaults on a tie" rule, the defaults stand —
  `code/redo_boq.py` is unchanged. The model under-detects walls, and
  merging cannot create a wall the detector missed.
- **Part B — window confidence-threshold sweep (0.10–0.25, Window
  only): NO effect. No threshold adopted.** Identical numbers at every
  threshold (Window P 0.955, R 0.350, F1 0.512). Lowering the threshold
  detects zero additional windows — there are no window detections with
  confidence between 0.10 and 0.25. The window recall gap is a model
  capability gap, not a threshold problem.

## Timed comparison — MEASURED (2026-12-07)

Run 1b YOLOv8s-dark checkpoint, 6 test-6 (held out of training/tuning) rooms
(`code/redo_time.py`): **mean system time 1.34 s per room including the first-call warm-up** (steady state **1.08 s per room** excluding warm-up, the figure reported in the paper)
(0.022 min/room) — detection 0.05–1.3 s, OCR 0.94–1.31 s, BOQ compute
<0.01 s. Per-room totals: Room 2: 2.61 s (includes first-call warmup),
Room 9: 1.01 s, Room 10: 1.10 s, Room 16: 1.08 s, Room 25: 1.03 s,
Room 26: 1.19 s. No percentage reduction is claimed against the
thesis-reported 45 min manual figure: that figure covers hand
quantity and cost estimation, a different scope from timed GPU
compute with models loaded. Including one-time initialisation
amortised over the run, ~6.2 s/room.

## 5-fold cross-validation — COMPLETE (2026-12-07)

Five folds over the 44 author-prepared images (9, 9, 9, 9, 8). Each fold trains
YOLOv8s 60 epochs (seed 42, imgsz 640, batch 8) on 100
computer-generated white images (stratified, same 100 for all folds) +
the other 35 author-prepared images, and validates on the held-out fold
(final-validation mAP@50). Total training 9,891 s (~2.75 h). The run
survived a link drop and a battery low of 14%.

| Fold | mAP@50 | mAP@50–95 | Precision | Recall | Training (s) |
|---|---|---|---|---|---|
| 0 | 0.6508 | 0.4450 | 0.9112 | 0.5586 | 1,418 |
| 1 | 0.6733 | 0.4844 | 0.8078 | 0.5769 | 1,403 |
| 2 | 0.7980 | 0.5568 | 0.8927 | 0.6821 | 1,790 |
| 3 | 0.8481 | 0.6100 | 0.8757 | 0.7301 | 3,301 |
| 4 | 0.7783 | 0.5372 | 0.8000 | 0.6771 | 1,979 |
| **Mean** | **0.7497** | **0.5267** | **0.8575** | **0.6450** | **1,978** |
| Range | 0.6508–0.8481 | | | | |

**Honest reading:** the CV mean (0.7497) is well below the test-6
mAP50 (Run 1b 0.873, Run 2 0.847). Each fold validates on held-out author-prepared
rooms the model never saw in training (8–9 author-prepared images per fold),
while the test-6 models were trained on 30 author-prepared images + 1,000
generated. The CV measures generalisation to unseen author-prepared drawings; the
test-6 numbers measure the best-trained models on the held-out test set.
The CV does **not** confirm the test-6 numbers — it tempers them. The
wide fold range (0.6508–0.8481) shows the result depends strongly on
which author-prepared rooms are held out (small author-prepared dataset). Note: the CV
protocol (100 generated + 35 author-prepared per fold) is not the same training
set as Run 1b (230 train images, dark-inclusive) or Run 2 (1,000+30) —
compare with care.

## Unified pipeline — data transfer between models

`code/pipeline/` is the unified, model-agnostic pipeline (built
2026-12-07): one standard detection-output schema (v1.0 — image id and
size; per-detection class, pixel and normalised bounding box,
confidence, model name/version), one BOQ generator consuming only that
schema (with the F1–F7 fixed logic), thin per-model adapters (YOLO
family, R-CNN family), input validation that fails loudly, and stage
logging so every BOQ is traceable to its detection document. Full audit
of the old data flow in `code/pipeline/data-flow-audit.md` (15
mismatches found, including: the BOQ never read the stored evaluated
predictions — it re-ran detection inline; the evaluated mAP and the
BOQ's detection were measured on different images; no shared schema or
validation; rates hardcoded to MRS 2024 only; OCR dimensions used
without validation).

End-to-end test on the 6 test rooms (dark Rooms drawings, CPU only,
scored against Jawad's verified quantities, MRS 2025):

| Model | Mean abs. total error | Cost accuracy |
|---|---|---|
| YOLOv8s Run 2 | 20.96% | 79.04% |
| Faster R-CNN | 48.96% | 51.04% |

Per-item MAPE: brickwork 16.25% / 43.66%, chowkat 62.12% / 82.29%,
joinery 78.62% / 152.43%, PCC **2.14%** / **2.14%**, plaster 14.29% /
43.40% (YOLOv8s / Faster R-CNN). Baseline (old Run 2 BOQ, before the
F1–F7 fixes, same reference): 52.10% mean abs. error, 47.90% accuracy
— the fixed logic cuts the YOLOv8s error by more than half and PCC from
231% to 2.14%. Note: these pipeline figures are on the **dark**
drawings scored against the white-drawing reference (still mismatched);
the corrected primary evaluation (97.03%) is on the **white** drawings,
same on both sides. Headline finding, confirmed on the BOQ's own input
images: **detection mAP does not predict BOQ accuracy** — Faster R-CNN
has the best mAP (1.000) but the worst BOQ accuracy here (51.04%),
because it splits walls into 11–12 fragments where the drawing has 4–6.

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
   cost accuracy (96.72%). Faster R-CNN has perfect detection (1.000)
   but the worst workbook-scored cost (60.54%); Mask R-CNN is
   near-perfect on detection (0.999) and worst on cost (50.52%). The
   BOQ depends on detection *counts* on the dark Rooms drawings, and
   the R-CNN models over-detect wall segments there. Cost accuracy
   does not track mAP. On the white drawings, the corrected evaluation
   shows Faster R-CNN *is* the best BOQ model (97.03%) — the paradox
   is specific to the dark drawings, where the R-CNN splits walls.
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
   (measured on author-prepared drawings), but Run 2 must not be compared to Run 1
   as if the training data were equal.
4. **The test set is small.** 6 images, 89 labels. A 0.026 mAP gap
   (Run 2 vs Run 1b) is within noise on this set. The numbers are real
   measurements, not large-sample results. The 5-fold CV (mean mAP50
   0.7497) tempers the test-6 figures.
5. **The OCR was not the main problem.** All three OCRs read the legend
   correctly; the pipeline was not using it. Parsing the legend is the
   fix that corrects the BOQs (see the OCR comparison above).
6. **The ground-truth reference matters as much as the model.** Scoring
   dark-drawing BOQs against white-drawing quantities produced a
   spurious 47.90% accuracy that measured the drawing-set difference,
   not the system. The corrected evaluation (same drawings both sides)
   is 97.03%.

## Still open (not yet measured — no numbers are claimed)

- Mask R-CNN weights are not in the Zenodo deposit (still on the Colab
  runtime); the two Mask R-CNN evaluation JSONs were not confirmed
  downloaded from Colab.
- YOLO26 and RF-DETR (paper #2, the model-comparison paper) — notebooks
  in `code/paper2/`; their numbers are not yet measured.
- Rooms 25/26 scale is approximate (no OCR dimension line read) — the
  main remaining error source in the corrected evaluation (−3 to −8%).
  A targeted upscaled OCR of their dimension-line region would fix it.
- One extra column is detected in Rooms 2/9/10 (Faster R-CNN false
  positive); filtering columns not on a wall corner would help.
- The evaluation should be re-run on the Rooms (dark) drawings so the
  reported mAP describes the BOQ's actual input images.

Last updated: 7 December 2026.
