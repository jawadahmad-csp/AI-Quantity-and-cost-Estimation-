# 106-room evaluation

Scorer and YOLO detection runner for the expanded 106-room test set:
the 6 author-prepared QTO rooms plus 100 rooms modelled in Autodesk
Revit 2026 (RT001–RT100).

- `score106.py` — detection scoring (COCO-style mAP) and BOQ scoring
  (fixed quantity logic F1–F7) for one model's standard-schema
  detections. Usage: `python3 score106.py <detections.json> <tag>`
  (tag e.g. `frcnn`). Writes `<tag>_detection_scores.json` and
  `<tag>_boq.json` next to the script. MRS 2025 rates; the Revit rooms
  use the wall-thickness scale with no QTO correction (the primary
  figures in the paper). The QTO thickness correction is computed but
  reported as a sensitivity only.
- `detect106_yolo.py` — YOLO detection runner used for the 106-room
  evaluation. It drops degenerate zero-area boxes before the schema
  adapter (a spurious full-width line detection along the image border
  crashed the first attempt) and saves detections incrementally after
  every image, so a crash does not lose the run.

## Data layout

`score106.py` expects the ground-truth files in this layout
(`BASE` is the parent of this folder, i.e. `code/`):

```
code/eval-106/qto_coco_test.json   QTO test-6 COCO annotations
code/annotations/RT001.json ... RT100.json   per-room Revit COCO files
code/quantities/RT001.json ... RT100.json    per-room Revit quantities
```

The verified QTO reference quantities are embedded in the script as
`QTO_REF`. The 106-room data is not in this repository. It is in the
Zenodo deposit cited in the paper (version 4.2,
DOI 10.5281/zenodo.25398261; concept DOI 10.5281/zenodo.24905284).
Exact extraction steps:

1. Download `author-prepared-144-rooms.zip` and
   `revit-test-rooms.zip` from the Zenodo record and unzip both.
2. Copy `author-prepared-144-rooms/annotations/qto_44/coco_test.json`
   to `code/eval-106/qto_coco_test.json`.
3. Copy `revit-test-rooms/annotations/RT*.json` (100 files) into a new
   `code/annotations/` folder.
4. Copy `revit-test-rooms/quantities/RT*.json` (100 files) into a new
   `code/quantities/` folder.
5. Run `python3 code/eval-106/score106.py <detections.json> <tag>`.
   The detection JSON must use the standard schema (element class,
   bounding box, confidence, drawing identifier), as written by
   `detect106_yolo.py` or the pipeline adapters.

## Results reproduced

| Model | mAP50 (106 rooms) | BOQ cost accuracy (106 rooms, MRS 2025) |
|---|---|---|
| YOLOv8s Run 2 | 0.794 | 89.54% |
| YOLO11s | 0.744 | 88.41% |
| YOLOv8n | 0.717 | 87.66% |
| Faster R-CNN | 0.512 | 80.20% |

Mask R-CNN is not in this comparison: its weights are still on the
Colab runtime and could not be downloaded. No Mask R-CNN numbers are
reported for the 106 rooms.
