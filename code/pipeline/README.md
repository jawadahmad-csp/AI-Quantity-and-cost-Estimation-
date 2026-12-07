# Unified detection → BOQ pipeline

A single, model-agnostic pipeline that turns architectural floor-plan
drawings into priced Bills of Quantities. Built 2026-12-07 (data-transfer
pipeline coordinator) to replace the fragmented data flow documented in
`data-flow-audit.md`.

## Why this exists

Five detection models (YOLOv8s, YOLOv8n, YOLO11s, Faster R-CNN,
Mask R-CNN) each had their own output format and their own path into BOQ
generation. The BOQ re-ran detection inline instead of consuming the
evaluated predictions, the count-grouping logic was copy-pasted in three
scripts, the generator read ground-truth workbooks, and OCR dimensions
were used without validation. The same drawing therefore gave different
BOQs from different models in ways that were hard to compare, and the
quantity logic had to be fixed per model. This pipeline fixes the data
transfer, not just the quantities: one schema, one generator, one adapter
per model family, and a log for every BOQ.

## Layout

| File | What it is |
|---|---|
| `detection_schema.json` | The standard detection-output schema (v1.0). The contract. |
| `schema.py` | Hand-rolled validator for the schema (no extra deps). Fails loudly. |
| `adapters.py` | Native → standard conversion (YOLO eval files, R-CNN eval files, live Ultralytics Results, `predict_image` output). Pure functions. |
| `detect.py` | Runner: run one model on images, write a standard detection JSON. |
| `ocr.py` | EasyOCR dimension reading + the tolerant parser (copied from `redo_boq.py`). |
| `walls.py` | Wall merging + wall1/wall2 grouping — the single shared copy. |
| `rates.py` | MRS rates (2025 main, 2024 comparison) + item codes. Single source of truth. |
| `boq.py` | The unified BOQ generator (fixes F1–F7). No model-specific code. No workbook reads. |
| `run_pipeline.py` | End-to-end runner: detections → OCR → BOQ → JSON + Excel + log. |
| `score.py` | Score a pipeline BOQ against the verified reference BOQs. |
| `spec.json` | Per-room spec (wall height/thickness, PCC thickness, mix, window material, plaster, expected counts). |
| `reference/verified_reference.json` | The verified reference quantities (Jawad's drawing-derived BOQs). |
| `output/` | Generated BOQs, Excel workbooks and run logs (created at runtime). |

## The standard detection schema (v1.0)

One file per model run: `{schema_version, model{name, kind, checkpoint, version}, conf_threshold, images:[{id, file, width_px, height_px, detections:[{class, confidence, box_px, box_norm}]}]}`.
- `class` is one of Column, Door, Wall, Window. Beam is NOT a class.
- `box_px` is `[x1, y1, x2, y2]` in pixels (inside the image);
  `box_norm` is the same box normalised 0–1 and must agree with
  `box_px` within 0.01.
- `confidence` must be ≥ `conf_threshold`.
- `id` is the file stem (`Room_2`), never the file name with extension.

`schema.py` enforces all of this. `validate_or_raise` lists EVERY
violation — a bad input is never silently accepted.

## How data flows now

```
model checkpoint ──► detect.py ──► standard detection JSON (validated)
                                        │
Rooms PNG ──► EasyOCR ──► ocr.py ───────┤
                                        ▼
                         run_pipeline.py ──► boq.py (F1–F7) ──► BOQ JSON + Excel + log
                                        │
spec.json (rates, mix, ────────────────┘
  height, PCC, material,
  expected counts)
                         score.py ──► verified reference ──► per-item + total errors
```

The BOQ consumes the STORED detections (the evaluated predictions), not
a fresh inline detection run — so a BOQ is reproducible from its inputs.
Every BOQ carries its model, checkpoint, counts, dims actually used, and
a flags log.

## Quantity-logic fixes (F1–F7) — in `boq.py`

- **F1** Per-door/per-window quantities scale by the DETECTED count.
  The OCR gives the per-instance size; the count comes from detection.
- **F2** OCR dims are validated against the spec and the detected
  geometry (wall height/thickness vs spec; floor area vs the wall-bbox
  footprint; door/window sizes vs detected boxes). Disagreements are
  flagged and the spec/geometry value is used.
- **F3** No item for a class with 0 detections (aluminium 0 when
  0 windows; window joinery 0 when 0 windows; chowkat 0 when 0 doors).
- **F4** Plaster is included whenever walls exist and the spec says
  plaster applies. It does not depend on an OCR plaster label.
- **F5** Dashed-line beams are not walls. The generator flags a
  wall-count mismatch against the spec's expected count (a beam counted
  as a wall shows up there). A Beam class is future work.
- **F6** The concrete mix comes from the spec. If the spec does not
  state a mix, the generator FAILS (it never assumes one silently).
- **F7** Columns, beams and openings are deducted without
  double-counting. Beam deduction (spec option) adds the beam-column
  overlap back once.

## How to run it (on rat)

```bat
REM 1. Detect with one model (writes a standard, validated JSON).
py -3.12 pipeline\detect.py --model frcnn --checkpoint runs\frcnn_1000\final_weights.pt --images "D:\Desktop\Project Files\1 AI system\Rooms" --out pipeline\output\detections_frcnn.json --version 1000

REM 2. Run the pipeline (OCR + BOQ). --ocr-device cpu avoids GPU contention
REM    while a training job holds the GPU. --ocr-cache makes re-runs fast.
py -3.12 pipeline\run_pipeline.py --detections pipeline\output\detections_frcnn.json --images "D:\Desktop\Project Files\1 AI system\Rooms" --out pipeline\output --tag frcnn --ocr-device cpu --ocr-cache pipeline\output\ocr_cache.json

REM 3. Score against the verified reference.
py -3.12 pipeline\score.py --boq pipeline\output\boq_frcnn.json --reference pipeline\reference\verified_reference.json --basis 2025
```

Run `detect.py` + `run_pipeline.py` for each model you want to compare
(YOLOv8s Run 2, Faster R-CNN, …). The BOQ structure (items, codes,
units) is identical between models — only the quantities differ by model.
That is the point: models are now comparable on the same footing.

## How to add a new model

1. Write a thin adapter in `adapters.py` that converts the model's
   native per-detection dicts to the standard shape (see
   `native_to_standard_image`). Do NOT touch `boq.py`.
2. Add a `--model` branch in `detect.py` that loads the model and calls
   your adapter. Reuse `predict_image`-style helpers where they exist.
3. Run `detect.py` → `run_pipeline.py` → `score.py` on the 6 test
   rooms. If the BOQ structure matches and only the quantities differ,
   the model is in.
4. Record the model (name, kind, checkpoint, version) in the run log —
   `detect.py` does this automatically from the `--model` and
   `--checkpoint` arguments.

## How to add a new room

Add its entry to `spec.json` (expected counts, wall height/thickness,
PCC thickness, mix, window material, plaster, expected floor area).
Put its PNG in the Rooms directory and its id in the detection file.
No code change is needed.

## Known limits (honest)

- The generator uses the OCR-printed dimensions, validated against the
  detected geometry and the spec (F2). For WALL LENGTHS the detected
  geometry wins on a >25% disagreement; for door/window sizes the OCR
  printed size wins (the detected box is the drawing symbol, not the
  opening — see TESTS.md). For L-shaped rooms the wall-bbox scale is
  non-uniform (flagged in the run log) and the wall lengths are less
  reliable.
- Beam-as-wall is flagged, not fixed: without a Beam class the
  generator cannot re-classify a detection. The spec's expected wall
  count is what catches it.
- Mask R-CNN weights live on Colab, not on rat. `detect.py --model
  mrcnn` fails clearly until the weights are fetched. The adapter
  accepts stored Mask R-CNN predictions (same format as Faster R-CNN),
  so a stored-predictions run works today.
- The OCR parser is the tolerant regex from `redo_boq.py`. If it is
  fixed, fix it in both places (or, better, make `redo_boq.py` import
  it from here).

## Test record

Full record: `TESTS.md`. End-to-end test run on rat 2026-12-07 (CPU
only; the 5-fold CV held the GPU) on the 6 locked test rooms with
YOLOv8s Run 2 and Faster R-CNN, scored against Jawad's verified
quantities (MRS 2025):

- Both models' detections pass schema validation; the unified generator
  produces a BOQ for each room; the BOQ structure (items, MRS codes,
  units) is IDENTICAL between models — only the quantities differ.
- **YOLOv8s Run 2:** mean abs. total error **20.96%** (cost accuracy
  79.04%); per-item MAPE brickwork 16.25%, chowkat 62.12%, joinery
  78.62%, **PCC 2.14%**, plaster 14.29%.
- **Faster R-CNN:** mean abs. total error **48.96%** (cost accuracy
  51.04%); per-item MAPE brickwork 43.66%, chowkat 82.29%, joinery
  152.43%, PCC 2.14%, plaster 43.40%.
- Baseline (the old Run 2 BOQ, before the F1–F7 fixes, same reference):
  mean abs. total error 52.10%, cost accuracy 47.90%. The fixed logic
  cuts the YOLOv8s error by more than half.
- Headline finding: Faster R-CNN has the best detection mAP (1.000 on
  the white test images) but the worst BOQ accuracy — it splits walls
  into 11–12 fragments where the drawing has 4–6, inflating brickwork
  and plaster. Detection mAP does not predict BOQ cost accuracy.

## Portability note (added when this code was added to the repository)

`detect.py` sets `REPO_ROOT` to the original research laptop's path
(`C:\Users\imran\Desktop\FYP-Research-Redo`). Point it at your own
checkout / data layout before running — the same applies to the
`REDO` path in `code/redo_boq_fixed.py` and the `Rooms` image
directory in the run commands above. Everything else in this folder is
portable as written.
