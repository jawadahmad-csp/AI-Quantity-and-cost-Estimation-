# AI-Based Quantity and Cost Estimation

Automated quantity takeoff and cost estimation from building drawings:
a drawing goes in, a priced Bill of Quantities (BOQ) comes out.

> **Status (19 December 2026):** headline results are the **106-room**
> evaluation (6 QTO rooms + 100 rooms modelled in Autodesk Revit 2026):
> YOLOv8s Run 2 mAP50 0.794 and BOQ cost accuracy 89.54% at MRS 2025,
> Faster R-CNN 0.512 and 80.20%. Dimensions for the 100 Revit rooms
> come from detected wall thickness and fixed standard sizes, not OCR.
> The white six-room verified-quantities sub-evaluation (Faster R-CNN)
> is 97.03% at MRS 2024 and 97.05% at MRS 2025 under shared
> measurement rules and author verification; it is not the end-to-end
> figure. The dark six-room test (79.04% Run 2, 51.04% Faster R-CNN)
> is a cross-set stress test against white-drawing quantities. Priced
> six-room runs used EasyOCR; PP-OCRv6 was compared separately and
> produced no priced BOQ. No drawing comes from a real construction
> project. Dataset and weights: Zenodo version 4.2, DOI
> 10.5281/zenodo.25398261 (concept DOI 10.5281/zenodo.24905284),
> 18 files, CC BY 4.0. The paper is "End-to-End Automated Bill of
> Quantities Generation from Architectural Floor Plans Using Object
> Detection and Optical Character Recognition".

## What it does

A quantity surveyor reads a floor plan, measures every wall, door and
window, and prices the work against a rate schedule. This system does
the same thing automatically, in four stages:

1. **Detection.** A YOLO model (or Faster / Mask R-CNN) finds the
   building elements on the drawing — columns, doors, walls and
   windows — and counts them.
2. **Dimension reading.** EasyOCR reads dimension text in the priced
   six-room runs. PP-OCRv6 (RapidOCR 3.10.0) was compared separately
   (90% of distinct dimension-line values against 30% for EasyOCR,
   CPU) and is the candidate next reader with EasyOCR as fallback; it
   produced no priced BOQ here. The 100 Revit rooms carry no printed
   dimensions: scale there comes from detected wall thickness.
3. **Quantities.** The detected counts and the OCR-read sizes are
   combined into quantities (brickwork volume, chowkat length, joinery
   area, PCC volume, plaster area) using the fixed quantity logic
   (fixes F1–F7, [`code/pipeline/boq.py`](code/pipeline/boq.py) and
   [`code/redo_boq_fixed.py`](code/redo_boq_fixed.py)).
4. **Pricing.** The quantities are priced against the Market Rate
   System (MRS, Peshawar) and summed into a priced draft BOQ of five architectural
   items, compared against author-verified quantities.

The six-room check uses six
original drawings (Rooms 2, 9, 10, 16, 25, 26), 89 labels — never used
in training or validation, never augmented, never auto-labelled. The
expanded 106-room test set adds 100 rooms modelled in Autodesk Revit
2026 (RT001–RT100), 1,741 annotations, verified quantities at MRS 2025
(grand total Rs 93,769,331.85).

## Results so far

### Verified-quantities sub-evaluation — Faster R-CNN, white QTO drawings

The system's BOQ is generated from the **white QTO drawings** (the
current research data) with the fixed quantity logic (F1–F7) and
scored against the first author's author-verified drawing-based quantities
for the same drawings. Total cost accuracy 97.03% at MRS 2024 and 97.05% at MRS 2025 (all 6 drawings; Room 26 duplicates Room 25):

| | All 6 rooms | Excl. Room 26 |
|---|---|---|
| **Cost accuracy** | **97.03%** | **97.20%** |
| Mean absolute error | 2.97% | 2.80% |

Per-item MAPE (quantity, all 6 rooms): brickwork **4.32%**, chowkat
**0.02%**, joinery **0.05%**, PCC **3.05%**, plaster **1.29%**. Per-room
total errors: Room 2 −5.54%, Room 9 −2.95%, Room 10 −0.70%, Room 16
−0.99%, Room 25 −3.81%, Room 26 −3.84% (all under-estimates; aggregate
total error −2.76%). Full detail in `docs/results.md` and
`results/corrected_evaluation.csv`.

> **Withdrawn figure.** An earlier reported accuracy of 47.90%
> (52.10% mean absolute error) is **withdrawn**. It compared BOQs
> generated from the dark thesis Rooms drawings against quantities
> derived from the white QTO drawings — different drawings that happen
> to share the same Room numbers — so it measured the difference
> between two drawing sets, not system accuracy. The corrected
> evaluation above compares the same (white) drawings on both sides.

### Detection on the test-6 (held out of training/tuning) (mAP@50, IoU 0.5; P/R/F1 at confidence 0.25)

| Model | Training data | mAP@50 | mAP@50–95 | P | R | F1 |
|---|---|---|---|---|---|---|
| YOLOv8s, Run 1 (white) | 100 generated + 30 author-prepared | 0.870 | 0.652 | 0.872 | 0.775 | 0.810 |
| YOLOv8s, Run 1b (dark) | 200 generated + 30 author-prepared | 0.873 | 0.651 | 0.913 | 0.811 | 0.859 |
| YOLOv8s, Run 2 (1,000) | 1,000 generated + 30 author-prepared | 0.847 | 0.632 | 0.952 | 0.751 | 0.862 |
| YOLOv8n (1,000) | 1,000 generated + 30 author-prepared | 0.813 | 0.546 | 0.912 | 0.697 | 0.790 |
| YOLO11s (1,000) | 1,000 generated + 30 author-prepared | 0.801 | 0.586 | 0.956 | 0.730 | 0.828 |
| Faster R-CNN (rat, ResNet50-FPN) | 1,000 generated + 30 author-prepared | **1.000** | 0.777 | 0.957 | 1.000 | 0.978 |
| Mask R-CNN (Colab T4, ResNet50-FPN) | 1,000 generated + 30 author-prepared | 0.999 | 0.795 | 0.926 | 0.989 | 0.957 |

Protocol note: the YOLO test-6 mAP@50 values in this table are Ultralytics-validator figures (e.g. YOLOv8s Run 2, 0.847). The paper also reports COCO-style re-scoring of the stored predictions at confidence 0.25 (Run 2, 0.768 on the QTO 6; 0.794 on the 106 rooms). The two scorers are not directly comparable.

The Kaggle Faster R-CNN figure (AP50 0.917, COCOeval) is superseded by
the rat run's test-6 mAP50 1.000 — the complete run with per-class
numbers and BOQ cost. Mask R-CNN masks are box-derived (the dataset has
no pixel-level masks), so its metric is box mAP, not segmentation.

### 106-room evaluation — expanded test set (7 December 2026)

The four models with weights available (YOLOv8s Run 2, YOLOv8n, YOLO11s,
Faster R-CNN) ran inference only, no retraining, on 106 rooms: the 6
QTO rooms plus 100 rooms modelled in Autodesk Revit 2026 (41 single
rectangular, 31 L-shaped, 28 complex multi-room plans; 100 distinct
plans; 1,741 annotations — Wall 540, Column 581, Door 253, Window 367;
verified quantities at MRS 2025, grand total Rs 93,769,331.85).
Detection scored COCO-style (confidence 0.25); BOQ with the fixed
quantity logic (F1–F7), thickness scale, no QTO correction, MRS 2025.
**Mask R-CNN archive note:** Mask R-CNN rows elsewhere in this repository are archived test-6 measurements (weights not deposited, not in the 106-room comparison or the paper headline); `code/paper2/` notebooks are for a future paper and report no results here. Mask R-CNN is not in this comparison — its weights are still on the
Colab runtime and could not be downloaded.

Detection on 106 rooms (1,830 labels):

| Model | mAP@50 | mAP@50–95 | P | R | F1 |
|---|---|---|---|---|---|
| YOLOv8s, Run 2 | **0.794** | **0.498** | **0.641** | **0.861** | **0.735** |
| YOLO11s | 0.744 | 0.467 | 0.631 | 0.831 | 0.717 |
| YOLOv8n | 0.717 | 0.437 | 0.602 | 0.814 | 0.692 |
| Faster R-CNN | 0.512 | 0.310 | 0.452 | 0.640 | 0.530 |

BOQ cost accuracy on 106 rooms (MRS 2025), as reported in the paper:

| Model | Cost accuracy |
|---|---|
| YOLOv8s, Run 2 | **89.54%** |
| YOLO11s | 88.41% |
| YOLOv8n | 87.66% |
| Faster R-CNN | 80.20% |


**The ranking reverses on the large set.** Faster R-CNN is best on 6
white QTO rooms (97.03% on MRS 2024, 97.05% on MRS 2025) and worst on 100 Revit rooms (79.19%); YOLOv8s is best on the
106-room set by both detection and BOQ. Causes measured: Faster R-CNN
wall fragmentation (1,052 raw wall boxes → 661 merged vs 540 true),
door over-count (515 vs 253), window recall 0.264. YOLO models
under-estimate Revit totals (−8 to −10% signed); Faster R-CNN
over-estimates (+17.49% mean signed error on 106 rooms). Per-class F1 on 106 rooms: Wall is weakest
for every model (0.477–0.577); Window is weakest for Faster R-CNN
(0.290). Full detail in `docs/results.md`; the scorer is
`code/eval-106/`.

### Archive — provisional workbook reference (all models, not a paper result)

> **Archive banner:** the table below is a historical provisional
> comparison against thesis-era workbooks for the dark drawings. It
> is not a result of the paper, the workbooks are not in Zenodo
> version 4.2, and no figure below should be quoted as system
> accuracy.

| Model | MAPE | RMSE (Rs) | Cost accuracy |
|---|---|---|---|
| YOLOv8s, Run 1b | 2.74% | 21,021.84 | 97.26% |
| YOLO11s | 3.28% | 29,768.72 | 96.72% |
| YOLOv8n | 8.37% | 74,808.88 | 91.63% |
| YOLOv8s, Run 2 | 9.99% | 87,240.24 | 90.01% |
| Faster R-CNN (rat) | 39.46% | 278,499.45 | 60.54% |
| Mask R-CNN (Colab) | 49.48% | 359,100.72 | 50.52% |

Two honest findings, reported in full in `results/` and
`docs/results.md`:

- **Detection and cost do not move together.** YOLO11s has the lowest
  detection score of the YOLO models (mAP@50 0.801) but the second-best
  cost accuracy (96.72%). Faster R-CNN has perfect detection (mAP@50
  1.000) but the worst workbook-scored cost (60.54%); Mask R-CNN is
  near-perfect on detection (0.999) and worst on cost (50.52%). The
  R-CNN models over-detect wall segments on the dark Rooms drawings,
  inflating brickwork and aluminium. Cost accuracy does not track mAP.
- **Scaling the generated data 10× did not improve the end-to-end result.**
  Run 2 (1,000 generated drawings, fixed renderer) scores lower than Run 1b
  on both detection (0.847 vs 0.873) and cost (90.01% vs 97.26%). The paper
  reports Run 2's numbers as the headline and explains this; it does not
  cherry-pick the higher earlier number.

For comparison, the EfficientNet-B3 baseline from the earlier code
reproduces 92.48% cost accuracy on all 35 room drawings (93.1% on its
held-out test rooms). The thesis figures (92.3% detection, 89.3% cost)
are unmeasured claims — they have no measurement behind them in the old
code — and are not presented as baselines here.

### Improvement round — both attempts returned negative results (2026-12-07)

- **Wall-merging re-tuning** (72 parameter combinations, tuned on the
  validation set + 6 non-test Rooms drawings, never on test-6): the best
  combination beats the defaults by exactly one wall on one image.
  Defaults **kept**; `code/redo_boq.py` unchanged. The wall-count
  problem is a detection recall problem, not a merging-parameter problem.
- **Window confidence-threshold sweep** (0.10–0.25, Window only):
  identical numbers at every threshold — lowering the threshold detects
  zero additional windows. The window recall gap is a model capability
  gap, not a threshold problem. No threshold adopted.

### Timed comparison — measured (2026-12-07)

Mean system time **1.34 s per room including the first-call warm-up** (steady state **1.08 s per room** excluding warm-up, the figure reported in the paper) (detection + OCR +
BOQ), on the laptop GPU (Run 1b, dark drawings, models loaded). The thesis-reported 45 min manual figure has a different scope and is not like-for-like; no percentage reduction is claimed.
The thesis's 1.8 min/room figure is not reproduced; the system is
about 80× faster than claimed. Including one-time initialisation
amortised over the run, ~6.2 s/room (99.77% reduction).

### 5-fold cross-validation — complete (2026-12-07)

Five folds over the 44 author-prepared images (9, 9, 9, 9, 8). Each fold trains
YOLOv8s 60 epochs on 100 computer-generated white images + the other 35
author-prepared images, and validates on the held-out fold. Mean mAP@50 **0.7497**
(range 0.6508–0.8481); mean mAP@50–95 0.5267; mean precision 0.8575;
mean recall 0.6450; total training 9,891 s (~2.75 h). The honest
reading: the CV mean is well below the test-6 mAP50 (0.873 / 0.847) —
it tempers the test-6 numbers rather than confirming them, and the wide
fold range shows the result depends strongly on which author-prepared rooms are
held out. Per-fold numbers in `docs/results.md`.

### Unified pipeline and OCR comparison

- [`code/pipeline/`](code/pipeline/) is the unified, model-agnostic
  data-transfer pipeline: one standard detection-output schema (v1.0),
  one BOQ generator with the F1–F7 fixes, thin adapters per model
  family, input validation, and stage logging. End-to-end test on the 6
  rooms (dark drawings): YOLOv8s 79.04% cost accuracy, Faster R-CNN
  51.04% — the same detection–cost paradox, measured on the BOQ's own
  input images.
- **OCR comparison** (6 test rooms): PP-OCRv6 reads 90% of distinct
  dimension-line values vs 30% for EasyOCR (legend 42/42 = 100% for
  all three OCRs tested), and is 2.2× faster. The key finding: the OCR
  was not the main problem — the pipeline was not parsing the legend.
  Parsing the legend is the fix that corrects the BOQs.

## Repository layout

```
.
├── README.md                 this file
├── LICENSE                   MIT
├── requirements.txt          third-party packages the pipeline imports
├── code/                     the pipeline that reproduces the results
│   ├── redo_train.py         YOLO training (yolov8s / yolov8n / yolo11s)
│   ├── redo_eval.py          YOLO evaluation, once, on the test-6 (held out of training/tuning)
│   ├── redo_boq.py           BOQ / cost evaluation (YOLO counts + OCR sizes)
│   ├── redo_boq_fixed.py    fixed quantity logic (F1–F7) for the white drawings
│   ├── redo_rcnn_common.py   R-CNN shared helpers (data, model, COCO mAP)
│   ├── redo_train_rcnn.py    Faster / Mask R-CNN training
│   ├── redo_eval_rcnn.py     R-CNN evaluation, once, on the test-6 (held out of training/tuning)
│   ├── redo_boq_rcnn.py      BOQ / cost evaluation (R-CNN counts + OCR sizes)
│   ├── redo_build_data_1000.py   builds the 1,000 + 30 training set
│   ├── coco_to_yolo.py       converts the QTO COCO export to YOLO format
│   ├── crosscheck_100.py     style cross-check (generated vs author-prepared drawings)
│   ├── redo_time.py          timed manual-vs-system comparison
│   ├── redo_tune.py          improvement-round tuning (wall merging, window)
│   ├── redo_build_cv.py      builds the 5-fold cross-validation datasets
│   ├── redo_run_cv.py        runs the 5-fold cross-validation
│   ├── yolo_runtime.py       portable environment setup (see below)
│   ├── ocr_rapid.py          PP-OCRv6 (RapidOCR) dimension reading + legend parsing
│   ├── eval-106/             106-room evaluation (scorer + YOLO runner)
│   ├── colab_mrcnn.ipynb     Colab notebook (Mask R-CNN only)
│   ├── pipeline/             unified detection → BOQ pipeline (schema, adapters,
│   │                         generator, tests — see code/pipeline/README.md)
│   └── paper2/               Colab notebooks for the NEXT paper (YOLO26, RF-DETR)
├── docs/
│   ├── methodology.md        the pipeline, in plain words
│   ├── dataset.md            the data: 44 Revit-modelled + 100 Revit test rooms + 1,000 generated drawings
│   └── results.md            the measured results, with the honest findings
└── results/
    ├── results.md            results tables (same numbers as this README)
    ├── results.csv           the same numbers as a CSV
    └── corrected_evaluation.csv   the corrected primary evaluation (97.03%)
```

The dataset images, the trained weights (`.pt`), are **not** in this repository — they are too large for a code
repository. Thesis-era workbooks are not in Zenodo version 4.2. See
[`docs/dataset.md`](docs/dataset.md) for how the data is composed and how
to obtain it. The dataset and weights are published on Zenodo:
**DOI 10.5281/zenodo.24905284** (concept DOI, always the latest version) —
https://doi.org/10.5281/zenodo.24905284

Version 4.2 (DOI: 10.5281/zenodo.25398261) is the version cited in the paper: 144 annotated Revit drawings, 1,000 computer-generated drawings, Revit models and verified quantities for RT001-RT100 in eight packs, and trained weights for the four detectors in the 106-room comparison (Run 1b weights are not deposited), in 18 files under CC BY 4.0.

## Reproducing the results

### Setup

```bash
git clone https://github.com/jawadahmad-csp/AI-Quantity-and-cost-Estimation-.git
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
  they are recorded in each run's `comparison_config.json`.

### Data

The dataset is provided as files in the Zenodo deposit (DOI
10.5281/zenodo.24905284 — see [`docs/dataset.md`](docs/dataset.md)
for the composition and the download link). The 144 Revit-modelled drawings (44 QTO drawings plus the 100
Revit test rooms), the 1,000 computer-generated drawings and the 205
corrected workbooks are supplied as data — you do
not need to generate them. The generation method is described in
[`docs/methodology.md`](docs/methodology.md) and in the paper; the
generator code itself is not included in this repository.

The held-out test set is Rooms 2, 9, 10, 16, 25, 26 (6 original images,
89 labels). It is present in the assembled dataset only so the evaluation
can use it — training never sees it.

### Train, evaluate, BOQ

```bash
# Train YOLOv8s (60 epochs, seed 42, imgsz 640, batch 8, AdamW).
python code/redo_train.py yolov8s 60

# Evaluate ONCE on the test-6 (held out of training/tuning).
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

Mask R-CNN was run on Colab with `code/colab_mrcnn.ipynb` (Mask R-CNN
only). For the 106-room evaluation, see `code/eval-106/README.md`
(`score106.py` and `detect106_yolo.py`); the per-room specification for
the 6 test rooms is `code/pipeline/spec.json`.

The corrected primary evaluation (97.03%) uses the fixed quantity
logic on the white drawings: `code/redo_boq_fixed.py` (Faster R-CNN
detections on the white test-6 images, scored against the verified
reference in `code/pipeline/reference/verified_reference.json`). The
unified pipeline in `code/pipeline/` is the model-agnostic version of
the same logic — see `code/pipeline/README.md` for how to run it.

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
BOQ prices quantities against the MRS rates (Peshawar) and compares the
AI grand total with a verified manual BOQ grand total for the same room.
Room 26 is the same room as Room 25, so it is reported per-room only
and excluded from every mean. The corrected primary evaluation prices
at MRS 2024 and scores against the first author's author-verified
drawing-based quantities for the white QTO drawings. Full detail:
[`docs/methodology.md`](docs/methodology.md).

## Limitations (stated honestly)

- The original test set is only 6 images (89 labels). One image swings the score
  substantially — the numbers are real measurements on a small test set,
  not large-sample results. The 5-fold CV (mean mAP50 0.7497) tempers
  the test-6 figures. The expanded 106-room test set (section above)
  is the larger check: YOLOv8s 89.54% cost accuracy, Faster R-CNN 80.20%.
- **No drawing in this study comes from a real construction project.**
  The 44 drawings and the 100 Revit rooms are author-created for this
  study. The Revit rooms are regular and clean compared with drawings
  from real projects, so the reported accuracies describe performance on
  author-created drawings only; testing on drawings from real projects
  is future work.
- Window recall is poor (27–45% across the YOLO runs). Windows are small
  and the model misses most of them; on the dark Rooms drawings the BOQ
  misses the aluminium cost entirely.
- The 1,000-set scale-up did not improve the end-to-end result (see
  above). The improvement round (wall-merging re-tuning, one bounded
  window fix) returned negative results on both attempts — defaults kept,
  no threshold adopted.
- Mask R-CNN masks are derived from the bounding boxes — the dataset has
  no pixel-level masks — so the reported metric is box mAP, not
  segmentation. The two Mask R-CNN evaluation JSONs were read from the
  Colab notebook's own summary output; the files were not confirmed
  downloaded from the Colab runtime.
- The R-CNN cost figures (60.54% / 50.52%) are scored against the
  thesis workbooks (provisional reference). The corrected primary
  evaluation (97.03%) is the Faster R-CNN result on the white drawings
  against the verified reference.
- YOLO26 and RF-DETR are for the next paper (the model-comparison
  paper), not this one — their notebooks are in `code/paper2/` and
  their numbers are not yet measured.

## Authors

- **Jawad Ahmad** (first author and corresponding author) — Brains
  Institute, Peshawar, Pakistan. jawad.ahmad.47752@gmail.com
- Azal Khan — azalkhan098@gmail.com
- Arshad Hassan — arshadhassan1483@gmail.com
- Shumaila Feroz (supervisor)

Final-year project, session 2021–2025, Brains Institute Peshawar. This
repository is the research redo of that project: the same research
question, re-measured from scratch with a held-out test set and verified
ground truth. The 44 drawings modelled in Autodesk Revit were prepared
by the authors for this study, after the final-year project — they are
not thesis data.

## Citation

If you use this code or data, please cite the paper: Ahmad, Khan,
Hassan and Feroz, "End-to-End Automated Bill of Quantities Generation
from Architectural Floor Plans Using Object Detection and Optical
Character Recognition" (full citation to be added when the paper is
published). The
dataset and trained weights are published at
**DOI 10.5281/zenodo.24905284** (concept DOI, always the latest version) —
https://doi.org/10.5281/zenodo.24905284

Version 4.2 (DOI: 10.5281/zenodo.25398261) is the version cited in the paper: 144 annotated Revit drawings, 1,000 computer-generated drawings, Revit models and verified quantities for RT001-RT100 in eight packs, and trained weights for the four detectors in the 106-room comparison (Run 1b weights are not deposited), in 18 files under CC BY 4.0.

## Licence

MIT — see [LICENSE](LICENSE). Copyright 2026 Jawad Ahmad.
