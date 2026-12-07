# Pipeline test record — end-to-end, 6 test rooms, 2 models

Date: **2026-12-07** (rat, CPU only — the 5-fold CV held the GPU).
Command: `pipeline_test.bat yolov8s` then `pipeline_test.bat frcnn`
(each runs detect.py → run_pipeline.py → score.py).
Inputs: the 6 locked test rooms (2, 9, 10, 16, 25, 26), the DARK Rooms
drawings (`D:\Desktop\Project Files\1 AI system\Rooms`), conf 0.25.
Reference: `reference/verified_reference.json` (Jawad's verified
drawing-based quantities, MRS 2025 basis).

## What was checked

| Check | YOLOv8s Run 2 | Faster R-CNN |
|---|---|---|
| Detections pass schema validation (v1.0) | PASS (6/6 images) | PASS (6/6 images) |
| Unified generator produces a BOQ for each room | PASS (6/6) | PASS (6/6) |
| BOQ structure IDENTICAL between models (same 6 items, same MRS codes, same units) | YES — the only differences are the quantities | YES |
| No aluminium when 0 windows detected (and wooden material) | PASS (0.00 m² in every room) | PASS (0.00 m² in every room) |
| Plaster present in every room | PASS | PASS |
| Quantities scaled by the detected count (F1) | PASS (chowkat/joinery scale with door count) | PASS |
| No crash, no silent wrong BOQ | PASS — every disagreement is a flag in the run log | PASS |

## Results (MRS 2025 basis, vs Jawad's verified quantities)

| Model | Mean abs. total error (all 6) | Mean abs. total error (excl. Room 26) | Cost accuracy (100 − MAPE, all 6) |
|---|---|---|---|
| YOLOv8s Run 2 | **20.96%** | 21.62% | **79.04%** |
| Faster R-CNN | 48.96% | 51.06% | 51.04% |

Per-item MAPE (all 6 rooms):

| Item | YOLOv8s Run 2 | Faster R-CNN |
|---|---|---|
| Brickwork | 16.25% | 43.66% |
| Chowkat | 62.12% | 82.29% |
| Joinery | 78.62% | 152.43% |
| PCC | **2.14%** | **2.14%** |
| Plaster | 14.29% | 43.40% |

Per-room total error (MRS 2025):

| Room | YOLOv8s | Faster R-CNN |
|---|---|---|
| 2 | +3.6% | +60.7% |
| 9 | +42.9% | +114.6% |
| 10 | −7.0% | +56.5% |
| 16 | −25.7% | −10.0% |
| 25 | −28.8% | +13.5% |
| 26 | +17.6% | +38.4% |

Baseline for comparison — the OLD Run 2 BOQ (the one Jawad cross-checked,
`redo_boq.py` before the F1–F7 fixes, same reference): mean abs. total
error **52.10%** (all 6), cost accuracy 47.90%; per-item MAPE brickwork
55.47%, chowkat 62.13%, joinery 70.02%, PCC 231.06%, plaster 85.00%.
The fixed pipeline logic cuts the YOLOv8s total error from 52.10% to
20.96% and PCC from 231% to 2.14%.

## The headline finding — detection mAP does NOT predict BOQ accuracy

Faster R-CNN has the best detection score on the white test images
(mAP50 1.000) but the WORST BOQ cost accuracy here (51.04%), while
YOLOv8s (mAP50 0.847) gives 79.04%. The cause is visible in the
detection counts on the DARK Rooms drawings (the actual BOQ input):

| Room | Drawing truth (W/D/Wn/C) | YOLOv8s detected | Faster R-CNN detected |
|---|---|---|---|
| 2 | 4 / 1 / 0 / 4 | 8 / 1 / 1 / 8 | **11** / 1 / 2 / 9 |
| 9 | 4 / 1 / 0 / 8 | **11** / 3 / 0 / 6 | **12** / 4 / 5 / 5 |
| 10 | 4 / 1 / 1 / 0 | 7 / 1 / 0 / 6 | 8 / 1 / 1 / 4 |
| 16 | 6 / 2 / 5 / 8 | 9 / 1 / 1 / 7 | 9 / 1 / 2 / 4 |
| 25 | 6 / 3 / 2 / 6 | 4 / 4 / 0 / 6 | 8 / 3 / 1 / 6 |
| 26 | 6 / 2 / 3 / 6 | 9 / 5 / 0 / 5 | **12** / 3 / 3 / 4 |

Faster R-CNN splits walls into many fragments (11–12 wall boxes where the
drawing has 4–6). The wall-merge step joins collinear fragments, but not
enough of them, so brickwork and plaster are inflated (Room 2 brickwork
11.05 vs 7.84; Room 10 brickwork 30.89 vs 16.84). YOLOv8s also over-counts
walls (7–11) but less, and its wall boxes are longer, so its brickwork is
closer. YOLOv8s's main error is doors: it over-counts doors (Room 9: 3
detected vs 1; Room 26: 5 vs 2), which drives the chowkat (62%) and
joinery (79%) MAPEs. Both models under-detect windows on the dark
drawings (Room 16: 1–2 detected vs 5; Room 25: 0–1 vs 2).

This is the paper's "detection–cost paradox" measured on the BOQ's own
input images, not on the white test images. The pipeline makes the cause
measurable: the run log flags every count mismatch, and the BOQ is
traceable to the exact detection document that produced it.

## Fixes made to the pipeline DURING this test (all in boq.py, F2)

1. **Scale anchor corrected.** The first version anchored the ft/px scale
   on the OCR wall1 length. Room 2's OCR wall1 is 22.75 ft on a 10×10 ft
   room, so the scale was wrong and the floor area came out ~652 ft².
   Fixed: the scale is anchored on the spec's external dims + the wall
   bbox; the OCR length is a cross-check and the detected geometry wins
   on a >25% disagreement.
2. **Door/window HEIGHT is vertical — never override it from a plan box.**
   The first version replaced the OCR door height (7 ft) with the
   detected box height (~3.8 ft, the swing arc). Fixed: the OCR printed
   height is the authority; the plan-box height is not a height.
3. **Door/window WIDTH is the OCR printed size — never override it from
   a plan box.** The detected door box is the swing arc (~1.5 ft for a
   3 ft door) and the window box is the thin window line (~0.3 ft);
   using them as the opening width made joinery far too small
   (Room 2 joinery 1.12 m² vs 1.95 m²). Fixed: the OCR width is the
   authority; a disagreement is flagged only. (Walls are different:
   a wall box's long side IS the wall, so geometry wins for wall
   lengths.)
4. **Image-id normalisation.** The Rooms drawings are named "Room 2.png"
   (space) and the test images "Room_2.png" (underscore). The adapter
   now normalises both to "Room_2".

Effect of fix 3 on the YOLOv8s run: mean abs. total error 23.58% →
20.96%; joinery MAPE 95.57% → 78.62%.

## Known limitations (not fixed here — they belong to the detection and
## quantity-rule work, not the plumbing)

- **L-shaped rooms distort the wall-bbox scale.** For Rooms 16/25/26 the
  x and y scales differ by up to 34% (flagged "Non-uniform scale" in the
  run log). The wall-bbox scale assumes the detected walls span the
  full external footprint, which fails when walls are missed.
- **Wall over-segmentation (R-CNN) / door over-count (YOLO) on the dark
  drawings** is a detection problem; the pipeline propagates the counts
  faithfully and flags them, but it cannot create a wall the detector
  missed or remove a door the detector invented.
- **Chowkat rule.** The reference chowkat for Room 16 (34.75 m) is far
  above 2 doors × 17.5 ft (10.67 m) — the reference appears to count
  window frames as chowkat too, while the pipeline counts only doors
  (plus windows only when the window material is not wooden — see
  boq.py). The chowkat rule needs confirming against the project
  specification; it is the single largest remaining per-item error.
- **The mAP and the BOQ are measured on different images** (audit
  finding O). The white-image mAP does not describe the dark-drawing
  detection that feeds the BOQ. The evaluation must be re-run on the
  Rooms drawings for the mAP to describe the BOQ input.

## Outputs (rat, pipeline/output/)

- `detections_yolov8s.json`, `detections_frcnn.json` — standard-schema
  detection documents (validated).
- `boq_yolov8s.json`, `boq_yolov8s.xlsx`, `boq_frcnn.json`,
  `boq_frcnn.xlsx` — pipeline BOQs (named `boq-pipeline-<model>-…` in
  spirit; the runner writes `boq_<tag>.json/.xlsx`).
- `run_yolov8s.log`, `run_frcnn.log` — per-stage logs with flags.
- `ocr_cache.json` — the OCR reads (shared by both models).
