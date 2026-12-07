# Data-flow audit — how data moves between models and into the BOQ

Date: 2026-12-07. Auditor: data-transfer pipeline coordinator.
Scope: the research redo (5 detection models, 1 BOQ pipeline, 6 test rooms).
Sources read: `redo_boq.py`, `redo_boq_rcnn.py`, `redo_eval.py`,
`redo_eval_rcnn.py`, `redo_rcnn_common.py`, `redo_time.py` (rat),
`rcnn_kaggle.py` + `colab_mrcnn.ipynb` (VM, Kaggle/Colab),
`eval/*.json` on rat (frcnn_1000, yolov8s_1000_best, boq_results_frcnn_1000).

## 1. The models and where they live

| Model | Checkpoint on rat | Platform trained on | Detection code |
|---|---|---|---|
| YOLOv8s Run 2 | `runs/yolov8s_1000/training/weights/best.pt` | rat (laptop) | Ultralytics `YOLO.predict` |
| YOLOv8n | `runs/yolov8n_1000/training/weights/best.pt` | rat | Ultralytics `YOLO.predict` |
| YOLO11s | `runs/yolo11s_1000/training/weights/best.pt` | rat | Ultralytics `YOLO.predict` |
| YOLOv8s dark (Run 1b) | `runs/yolov8s_dark/training/weights/best.pt` | rat | Ultralytics `YOLO.predict` |
| Faster R-CNN | `runs/frcnn_1000/final_weights.pt` | rat | `redo_rcnn_common.predict_image` |
| Mask R-CNN | NOT on rat (Colab runtime only) | Colab | `rcnn_kaggle.predict_image` (same code) |

The R-CNN family (Faster rat, Mask Colab, Kaggle) shares ONE prediction
function (`predict_image`). The YOLO family shares one (Ultralytics
`predict`). The two families do NOT share an output schema.

## 2. Detection output formats (what each model actually produces)

YOLO family (`redo_eval.py` → `eval/<model>_<ckpt>_results.json`):
- Predictions keyed by image file name WITH extension: `"Room_2.png"`.
- Per detection: `{class (int 0-3), name, score,
  box_xywh_norm [cx, cy, w, h] 0-1, box_xyxy_px [x1, y1, x2, y2]}`.
- Operating point: conf 0.25, IoU 0.5, max_det 400, imgsz 640.

R-CNN family (`redo_rcnn_common.predict_image` → `eval/<kind>_<tag>_results.json`):
- Predictions keyed by image STEM (no extension): `"Room_2"`.
- Per detection: `{class (int 0-3), name, score,
  box_xyxy_px [x1, y1, x2, y2], box_xywh_norm [cx, cy, w, h] 0-1}`.
- Operating point: conf 0.25 (eval uses 0.01 for the PR curve),
  min_size 640, max_size 1024, box_detections_per_img 400.
- Class indexing: 1-based COCO ids internally (1=Column..4=Window),
  converted to 0-based in `predict_image`. YOLO is 0-based throughout.

### Mismatches found

- **A — prediction dict keys differ.** YOLO uses `"Room_2.png"`,
  R-CNN uses `"Room_2"`. A consumer keyed on one form cannot read the
  other. There is no shared key convention.
- **B — no shared schema or validation.** The per-detection fields are
  the same set (class, name, score, box_xyxy_px, box_xywh_norm) but in
  different order, with no schema file and no validation. A missing or
  out-of-range field fails silently downstream (or not at all).
- **C — the BOQ never reads the stored eval predictions (the big one).**
  `redo_boq.py` and `redo_boq_rcnn.py` re-run detection inline (a fresh
  `model.predict` / `predict_image` call) and re-derive the counts.
  The stored `eval/*_results.json` predictions are dead data for the
  BOQ: you cannot reproduce a BOQ from the stored predictions, the BOQ
  carries no detection provenance, and the BOQ's counts are not the
  evaluated counts (same checkpoint/threshold in practice, but nothing
  guarantees it).
- **D — image size is not carried with the detections.** The prediction
  files store boxes but not the image width/height. The BOQ's wall
  merging uses pixel lengths, so it re-reads the image size at BOQ time.
  A detection file on its own is not self-describing.
- **E — two count systems in one BOQ file.** `eval/boq_results*.json`
  carries both `counts` (wall1/wall2 grouped by length — a BOQ-internal
  concept) and `det_counts` (raw walls/doors/windows). They are different
  numbers for the same room and the file does not explain the mapping.

## 3. The BOQ path (detection → OCR → quantities → pricing)

```
image ──► detection (counts) ──┐
                                ├──► compute_boq ──► BOQ JSON (eval/boq_results*.json)
image ──► EasyOCR (sizes) ─────┘        ▲
                                         └── reads corrected workbooks
                                             (manual total + plaster scope)
```

- Detection gives the COUNTS (walls grouped wall1/wall2, doors,
  windows). OCR gives the SIZES (wall L×W×H, door W×H×T, window W×H,
  floor L×W×T + ratio, chowkat lengths, plaster flag).
- `compute_boq` (in `redo_boq.py`, imported by the R-CNN path) plugs
  counts × sizes into the workbook formulas with hardcoded MRS 2024
  rates (`RATES` dict; FT_PER_M 3.281, SQFT_PER_SQM 10.76,
  CFT_PER_CUM 35.32) and sums a grand total.
- The R-CNN BOQ (`redo_boq_rcnn.py`) already imports `parse_ocr_text`,
  `_merge_walls`, `compute_boq` and `read_workbook` from `redo_boq` —
  so the quantity engine is shared, but the detection front-end and the
  count-grouping are duplicated.

### Mismatches found

- **F — the count-grouping logic is duplicated three times.**
  Wall merging (`_merge_walls`) + the wall1/wall2 largest-gap split +
  door_single/door_double appears in `redo_boq.py` main(),
  `redo_boq_rcnn.py` main() and `redo_time.py` main(). Only the
  R-CNN path imports `_merge_walls`; the grouping is copy-pasted in
  all three. A fix in one copy does not reach the others.
- **G — the generator reads ground truth.** `read_workbook` loads the
  corrected workbook to get the manual total AND the plaster scope
  (`has_plaster`). The generator should take the scope as an input
  spec, not read ground truth. This couples the generator to the
  thesis workbooks (which are a mismatched reference for the 44
  drawings — see the BOQ correction report).
- **H — rates are hardcoded (MRS 2024).** `RATES` is a dict in
  `redo_boq.py`. The MRS 2025 rates (the current edition, used by the
  verified reference BOQs) are not used by the pipeline. There is no
  single rates source.
- **I — OCR dimensions are used without validation.** The OCR values
  are plugged in as-is. Example (Room 2, from
  `boq_results_frcnn_1000.json`): OCR wall height 12 ft (drawing:
  10 ft), OCR floor 29.5 × 22.5 ft (room: 10 × 10 ft). The BOQ
  silently uses these wrong sizes. This is the quantity-logic flaw
  (fix F2 in the BOQ improvement plan).
- **J — OCR dims are global, not per-detection.** One wall1, one
  wall2, one door, one window, one floor per room. The BOQ multiplies
  the single OCR size by the detected count. There is no linkage
  between a detected instance and its size, so a wrong OCR value
  poisons every instance of that class.
- **K — chowkat is a repeated label.** The OCR chowkat (17.5 ft) is
  the same in every room and is used as the total, not scaled by the
  door count in a validated way. (The fixed logic scales it by the
  detected door count.)
- **L — no provenance in the BOQ file.** A `boq_results*.json` does
  not record which checkpoint, which OCR run, or which rates produced
  it (rates only implicitly via the amounts). The model is in the
  filename at best.

## 4. Transfers between platforms (manual steps)

| Route | Method | Status |
|---|---|---|
| VM → rat (files) | `xfer_up_stream.py` (one SSH session, gzip+base64) | Works. Standardise on this for >100 KB. |
| rat → VM (small files) | `xfer_down_fast.py` (chunked base64) | Works. |
| rat → VM (large files) | `xfer_down_stream.py` (one SSH session) | Works for >20 MB. |
| VM → Colab (dataset) | Browser Files-panel upload of the zip | Manual. No API. |
| VM → Kaggle (dataset) | Browser upload | Manual. File-input size limit hit at 335 MB (fixed by removing weights). No API token. |
| Colab → VM (Mask R-CNN results) | Browser Download | **Gap: never confirmed downloaded.** Eval JSONs + weights remain on the Colab runtime; numbers were read from the notebook summary cell. |
| VM → Zenodo (deposit) | Zenodo records API (create entry → PUT bytes → commit → publish) | Works. DOI 10.5281/zenodo.24905285. API token not stored (regenerate if needed). |
| Roboflow export | API / website | v5 export stuck; do not wait. |

- **M — result transfers have no manifest.** Eval/BOQ JSONs are moved
  ad hoc with no SHA, no source checkpoint, no run record. The Zenodo
  deposit is the only transfer with a manifest (SHA256SUMS).
- **N — Mask R-CNN weights are not on rat.** Any pipeline step that
  needs Mask R-CNN must either fetch the weights from Colab (gap M)
  or run the adapter against the stored Colab predictions. The adapter
  is written to accept stored predictions, so a missing checkpoint is
  a clear error, not a silent wrong BOQ.
- **O — the evaluated mAP and the BOQ's detection are measured on
  DIFFERENT images.** The eval predictions (`eval/*_results.json`)
  are produced from the white QTO test images
  (`train_data_1000/images/test`), while the BOQ detects on the dark
  Rooms drawings (`D:\Desktop\Project Files\1 AI system\Rooms`).
  Same room, different rendering. Proof: Room 2, Faster R-CNN —
  the stored eval predictions give 4 walls / 1 door / 0 windows,
  while the BOQ run's fresh detection gives 7 walls / 1 door /
  2 windows. The reported mAP therefore does NOT describe the
  detection that feeds the BOQ. The pipeline fixes the plumbing
  (one schema, one generator), but the evaluation itself must be
  re-run on the Rooms drawings for the mAP to describe the BOQ input.
  Until then, any BOQ accuracy claim must state which images the
  detection ran on.

## 5. What the new pipeline must fix (design requirements)

1. One standard detection-output schema (JSON), validated on read.
2. One unified BOQ generator consuming ONLY that schema + OCR dims +
   a spec (rates, mix, plaster scope, wall height/thickness, PCC
   thickness). No model-specific code in the generator. No workbook
   reads in the generator.
3. One thin adapter per model family (YOLO, R-CNN) converting native
   output to the standard schema. Adapters are pure functions.
4. The BOQ consumes stored detections (the evaluated predictions),
   not a fresh inline detection run — so a BOQ is reproducible from
   its inputs.
5. OCR dims validated against the spec and the detected geometry;
   disagreements flagged, spec value used, flag recorded (fix F2).
6. The 7 quantity-logic fixes (F1–F7) in the unified generator.
7. Every stage logged (detection → OCR → quantities → pricing) so any
   BOQ traces back to its inputs (model, checkpoint, image, dims,
   rates, spec).
8. Transfers standardised on the working methods (xfer_up_stream /
   xfer_down_stream / Zenodo API) with a manifest (SHA + source) for
   result files.
