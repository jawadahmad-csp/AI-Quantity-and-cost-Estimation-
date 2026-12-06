# AI-Based Quantity and Cost Estimation

Automated quantity takeoff and cost estimation from building drawings:
a drawing goes in, a priced Bill of Quantities (BOQ) comes out.

> **Status (6 December 2026):** research in progress. The YOLO comparison
> runs are measured and reported below. Faster R-CNN is training on the
> research laptop and Mask R-CNN is training on Google Colab; their numbers
> will be added here when they land. The paper title is still to be decided.
> This repository holds the code and the measured results — the working
> title above is the project's working name, not the final paper title.

## What it does

A quantity surveyor reads a floor plan, measures every wall, door and
window, and prices the work against a rate schedule. This system does the
same thing automatically, in four stages:

1. **Detection.** A YOLO model (or Faster / Mask R-CNN) finds the building
   elements on the drawing — columns, doors, walls and windows — and counts
   them.
2. **Dimension reading.** EasyOCR reads the dimension text printed on the
   drawing (wall lengths, door and window sizes, floor thickness, chowkat
   lengths), so the sizes come from what the drawing says.
3. **Quantities.** The detected counts and the OCR-read sizes are combined
   into quantities (brickwork volume, joinery area, aluminium area, PCC
   volume, plaster area) using the workbook's own formulas.
4. **Pricing.** The quantities are priced against the Market Rate System
   (MRS 2024, Peshawar) and summed into a complete priced BOQ, which is
   compared against a corrected manual BOQ for the same room.

The headline result is reported on a **locked real test set** — six original
drawings (Rooms 2, 9, 10, 16, 25, 26), 89 labels — never used in training
or validation, never augmented, never auto-labelled.

## Results so far

Detection on the locked test-6 (mAP@50, IoU 0.5; P/R/F1 at confidence 0.25):

| Model | Training data | mAP@50 | mAP@50–95 | P | R | F1 |
|---|---|---|---|---|---|---|
| YOLOv8s, Run 1 (white) | 100 generated + 30 real | 0.870 | 0.652 | 0.872 | 0.775 | 0.810 |
| YOLOv8s, Run 1b (dark) | 200 generated + 30 real | 0.873 | 0.651 | 0.913 | 0.811 | 0.859 |
| YOLOv8s, Run 2 (1,000) | 1,000 generated + 30 real | 0.847 | 0.632 | 0.952 | 0.751 | 0.862 |
| YOLOv8n (1,000) | 1,000 generated + 30 real | 0.813 | 0.546 | 0.912 | 0.697 | 0.790 |
| YOLO11s (1,000) | 1,000 generated + 30 real | 0.801 | 0.586 | 0.956 | 0.730 | 0.828 |
| Faster R-CNN (Kaggle, COCOeval) | 1,000 generated + 30 real | 0.917 | 0.675 | — | — | — |

Cost accuracy on the same test-6 (5 unique rooms; Room 26 is the same room
as Room 25 and is excluded from the mean):

| Model | MAPE | RMSE (Rs) | Cost accuracy |
|---|---|---|---|
| YOLOv8s, Run 1b | 2.74% | 21,021.84 | 97.26% |
| YOLO11s | 3.28% | 29,768.72 | 96.72% |
| YOLOv8n | 8.37% | 74,808.88 | 91.63% |
| YOLOv8s, Run 2 | 9.99% | 87,240.24 | 90.01% |

Two honest findings, reported in full in `results/` and `docs/results.md`:

- **Detection and cost do not move together.** YOLO11s has the lowest
  detection score of the YOLO models (mAP@50 0.801) but the second-best
  cost accuracy (96.72%). The BOQ depends on detection *counts* on the
  dark Rooms drawings, and YOLO11s counts well there.
- **Scaling the generated data 10× did not improve the end-to-end result.**
  Run 2 (1,000 generated drawings, fixed renderer) scores lower than Run 1b
  on both detection (0.847 vs 0.873) and cost (90.01% vs 97.26%). The paper
  reports Run 2's numbers as the headline and explains this; it does not
  cherry-pick the higher earlier number.

The Faster R-CNN figure above (AP50 0.917) is detection only, measured with
COCOeval on Kaggle's free GPU — a different evaluator from the Ultralytics
validation used for the YOLO runs, so treat the gap as indicative until
its per-class numbers and BOQ cost land. Its BOQ cost and Mask R-CNN are
still in progress.

For comparison, the EfficientNet-B3 baseline from the earlier code
reproduces 92.48% cost accuracy on all 35 room drawings (93.1% on its
held-out test rooms). The thesis figures (92.3% detection, 89.3% cost)
are unmeasured claims — they have no measurement behind them in the old
code — and are not presented as baselines here.

## Repository layout

```
.
├── README.md                 this file
├── LICENSE                   MIT
├── requirements.txt          third-party packages the pipeline imports
├── code/                     the pipeline that reproduces the results
│   ├── redo_train.py         YOLO training (yolov8s / yolov8n / yolo11s)
│   ├── redo_eval.py          YOLO evaluation, once, on the locked test-6
│   ├── redo_boq.py           BOQ / cost evaluation (YOLO counts + OCR sizes)
│   ├── redo_rcnn_common.py   R-CNN shared helpers (data, model, COCO mAP)
│   ├── redo_train_rcnn.py    Faster / Mask R-CNN training
│   ├── redo_eval_rcnn.py     R-CNN evaluation, once, on the locked test-6
│   ├── redo_boq_rcnn.py      BOQ / cost evaluation (R-CNN counts + OCR sizes)
│   ├── synth_gen.py          computer-generated floor-plan generator
│   ├── redo_build_data_1000.py   builds the 1,000 + 30 training set
│   ├── coco_to_yolo.py       converts the QTO COCO export to YOLO format
│   ├── crosscheck_100.py     style cross-check (generated vs real drawings)
│   ├── redo_time.py          timed manual-vs-system comparison
│   ├── redo_tune.py          improvement-round tuning (wall merging, window)
│   ├── redo_build_cv.py      builds the 5-fold cross-validation datasets
│   ├── redo_run_cv.py        runs the 5-fold cross-validation
│   ├── yolo_runtime.py       portable environment setup (see below)
│   ├── rcnn_kaggle.py        portable R-CNN module (Kaggle / Colab / local)
│   ├── rcnn_kaggle.ipynb     Kaggle notebook (Faster + Mask R-CNN)
│   └── colab_mrcnn.ipynb     Colab notebook (Mask R-CNN only)
├── docs/
│   ├── methodology.md        the pipeline, in plain words
│   ├── dataset.md            the data: 44 real + 1,000 generated drawings
│   └── results.md            the measured results, with the honest findings
└── results/
    ├── results.md            results tables (same numbers as this README)
    └── results.csv           the same numbers as a CSV
```

The dataset images, the trained weights (`.pt`), and the corrected
workbooks are **not** in this repository — they are too large for a code
repository and the workbooks contain project data. See
[`docs/dataset.md`](docs/dataset.md) for how the data is composed and how
to obtain it.

## Reproducing the results

### Setup

```bash
git clone https://github.com/jawadahmad47752-csp/AI-Quantity-and-cost-Estimation-.git
cd AI-Quantity-and-cost-Estimation-
python -m pip install -r requirements.txt
```

You need a CUDA GPU. The original runs used an NVIDIA Quadro P1000
(4 GB) and Kaggle / Colab free T4 GPUs. Training uses about 3.5–4 GB of
GPU memory at batch 8 (YOLO) and batch 2 (R-CNN).

Download the pretrained weights and place them under
`07_MODELS/pretrained/` in the repository root:

- YOLO: `yolov8s.pt`, `yolov8n.pt`, `yolo11s.pt` (Ultralytics).
- R-CNN: `fasterrcnn_resnet50_fpn_coco-258fb6c6.pth` and
  `maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth`
  (https://download.pytorch.org/models/). Verify the SHA-256 hashes —
  they are recorded in each run's `comparison_config.json` and in
  `code/rcnn_kaggle.py`.

### Data

The training data is not in this repository. Build it with the code in
`code/` (see [`docs/dataset.md`](docs/dataset.md) for the composition):

```bash
# 1. Generate the 1,000 computer-generated drawings (white + dark styles).
python code/synth_gen.py --n 1000 --seed 42 --out <synth_1000_dir>

# 2. Convert the 44 real drawings (QTO COCO export) to YOLO format.
python code/coco_to_yolo.py <coco_unzip_dir> <qto_yolo_dir>

# 3. Assemble the training set: 1,000 white + 1,000 dark + 30 real-train.
python code/redo_build_data_1000.py
```

The locked test set is Rooms 2, 9, 10, 16, 25, 26 (6 original images,
89 labels). It is present in the assembled dataset only so the evaluation
can use it — training never sees it.

### Train, evaluate, BOQ

```bash
# Train YOLOv8s (60 epochs, seed 42, imgsz 640, batch 8, AdamW).
python code/redo_train.py yolov8s 60

# Evaluate ONCE on the locked test-6.
python code/redo_eval.py yolov8s best

# BOQ / cost evaluation against the corrected workbooks.
python code/redo_boq.py runs/yolov8s/training/weights/best.pt 2 9 10 16 25 26
```

For the R-CNN comparison (same data, same test set):

```bash
python code/redo_train_rcnn.py frcnn 12 1000
python code/redo_eval_rcnn.py frcnn 1000
python code/redo_boq_rcnn.py frcnn 1000 2 9 10 16 25 26
```

Or run the R-CNN on Kaggle / Colab with `code/rcnn_kaggle.ipynb`
(Faster + Mask R-CNN) or `code/colab_mrcnn.ipynb` (Mask R-CNN only).
`code/rcnn_kaggle.py` is the same code with no laptop-specific imports,
so it runs on any machine with torch installed.

### Environment note

The YOLO scripts import `yolo_runtime`, which on the original research
laptop loads torch and ultralytics from vendored wheels in the EviQTO
project folder. This repository ships a portable `code/yolo_runtime.py`
that provides the same `configure()` and `ROOT` interface on a standard
pip install — it sets the deterministic-CUDA workspace config and local
cache directories, and does not need the vendored wheels. The scripts also
reference the original laptop's data paths (`REDO`, `ROOMS_IMG`); point
those at your own data layout before running.

## Method in brief

Four classes, no Beam (beam lines confused the model with walls):
Column, Door, Wall, Window. Training uses augmentation only (YOLO
defaults: flips and mosaic); the test set is original images only. The
BOQ prices quantities against the MRS 2024 rates (Peshawar) and compares
the AI grand total with the corrected manual workbook grand total for the
same room. Room 26 is the same room as Room 25, so it is reported
per-room only and excluded from every mean. Full detail:
[`docs/methodology.md`](docs/methodology.md).

## Limitations (stated honestly)

- The test set is only 6 images (89 labels). One image swings the score
  substantially — the numbers are real measurements on a small test set,
  not large-sample results.
- Window recall is poor (27–45% across the YOLO runs). Windows are small
  and the model misses most of them; on the dark Rooms drawings the BOQ
  misses the aluminium cost entirely.
- The 1,000-set scale-up did not improve the end-to-end result (see
  above). The improvement round (wall-merging re-tuning, one bounded
  window fix) is in progress.
- Mask R-CNN masks are derived from the bounding boxes — the dataset has
  no pixel-level masks — so the reported metric is box mAP, not
  segmentation.
- The timed comparison (manual 45 min vs system time per room) and the
  5-fold cross-validation over the 44 real images are still pending.

## Authors

- **Jawad Ahmad** (first author and corresponding author) — Brains
  Institute, Peshawar, Pakistan.
- Azal Khan
- Arshad Hassan

Supervisor: Engr. Shumaila Feroz. Final-year project, session 2021–2025,
Brains Institute Peshawar. This repository is the research redo of that
project: the same research question, re-measured from scratch with a
locked test set and a corrected ground truth.

## Citation

If you use this code or data, please cite the paper (citation to be added
when the paper is published — the title is still to be decided).

## Licence

MIT — see [LICENSE](LICENSE). Copyright 2026 Jawad Ahmad.
