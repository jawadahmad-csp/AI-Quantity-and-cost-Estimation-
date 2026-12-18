# Dataset

The data has three parts: 44 drawings modelled in Autodesk Revit by the
authors, 100 further rooms modelled in Autodesk Revit 2026 for the
expanded test set, and 1,000 computer-generated drawings. The composition
is stated transparently — the generated drawings are **not** hidden, and
no drawing in this study comes from a real construction project. The
headline results are always reported on the author-prepared test sets.

## Author-prepared drawings modelled in Revit — 44 images

Source: the QTO_Project dataset (Roboflow), 44 floor-plan drawings of
rooms and floors, modelled in Autodesk Revit by the authors and each
annotated by hand. These are genuine Revit models, not drawings from real
construction projects. 1,200 annotations in COCO format across 5 classes:

| Class | Annotations |
|---|---|
| Wall | 363 |
| Column | 354 |
| Window | 209 |
| Beam | 143 |
| Door | 131 |

**Beam is dropped.** The 4-class rebuild (`qto_yolo_4cls`) has 1,057
labels: Column, Door, Wall, Window. Beam lines (dashed) confused the
model with walls.

Splits (locked):

| Split | Images | Labels | Rooms |
|---|---|---|---|
| Train | 30 | 784 | Rooms 5, 6, 7, 8, 14, 18, 19, 21, 22, 23, 24, 27–45 |
| Valid | 8 | 184 | Rooms 1, 3, 11, 12, 13, 15, 17, 20 |
| Test (locked) | 6 | 89 | Rooms 2, 9, 10, 16, 25, 26 |

The test set is 6 original images, never augmented, never auto-labelled.
It is the set the headline numbers are measured on. The expanded test
set is 106 rooms: these 6 plus the 100 Revit test rooms below (1,830
labels in total).

## Revit test rooms — 100 rooms (RT001–RT100)

100 rooms modelled in Autodesk Revit 2026 for this study, built with a
Revit add-in from a room specification and exported as drawings. 100
distinct plans: 41 single rectangular rooms, 31 L-shaped rooms, 28
complex multi-room plans. 1,741 COCO annotations (Wall 540, Column 581,
Door 253, Window 367). Verified quantities at MRS 2025, grand total
about Rs 93.77 million (author-verified quantities). No model was
trained or tuned on these rooms; they are test data only. The rooms are
regular and clean compared with drawings from real construction projects,
and no evaluation in this study uses drawings from a real project.

**Annotation colours** (Roboflow, used whenever the drawings are
annotated for display): Wall blue `#00B7EB`, Column orange `#FF8000`,
Door pink `#FE0056`, Window teal `#00FFCE`, Beam purple `#8622FF`.
These are viewer overlay colours, not image data — the drawings
themselves are grayscale.

## Computer-generated drawings — 1,000 images

The 1,000 drawings are computer-generated floor plans. Each plan is
laid out programmatically — walls, columns, doors and windows — so the
YOLO label file is exact by construction: no manual labelling, no
auto-labelling correction. The generation method is described in
[`docs/methodology.md`](methodology.md) and in the paper; the
generator code itself is not included in this repository.

Nine plan types, 1,000 drawings, 32,985 labels:

| Plan type | Drawings | Description |
|---|---|---|
| single_rect | 120 | single rectangular room |
| L_shape | 100 | L-shaped plan |
| U_shape | 100 | U-shaped plan |
| T_shape | 80 | T-shaped plan |
| multi_room | 120 | grid of rooms |
| commercial_hall | 80 | large hall with interior columns |
| floor_plan | 200 | full floor plan with corridor |
| courtyard | 100 | rooms around a central courtyard |
| irregular | 100 | irregular / stepped-bay plan |

| Class | Labels |
|---|---|
| Column | 13,006 |
| Door | 3,439 |
| Wall | 13,374 |
| Window | 3,166 |

Each plan is rendered twice (white style and dark AutoCAD style) from
the same geometry and the same labels. Room sizes 8–40 ft, room counts
1–12. The drawings are called **computer-generated** (or programmatically
generated) in the paper — never "synthetic" — and their composition is
disclosed.

**Style matching.** The generated drawings were cross-checked against the
44 author-prepared drawings (`code/crosscheck_100.py`) before the scale-up: column
fill (hollow, not solid), wall line thickness (thin lines, normalised by
image width), door and window box sizes, and grayscale (0% colour).
The verdict was MATCH. A vertical-wall renderer bug found during this
work (vertical walls drawn as two short horizontal ticks) was fixed
before the 1,000-set was generated; the earlier runs trained on images
whose vertical walls were invisible, which is recorded in
`docs/results.md`.

## Training set (Run 2 and the comparison runs)

| Split | Images | Labels |
|---|---|---|
| Train | 2,030 (1,000 white + 1,000 dark + 30 author-prepared) | 66,754 |
| Valid | 8 (real-valid-8) | 184 |
| Test (locked) | 6 (Rooms 2, 9, 10, 16, 25, 26) | 89 |

Built by `code/redo_build_data_1000.py`, which verifies the per-class
label counts against the expected manifest before writing
`build_manifest.json`. Class order: 0 Column, 1 Door, 2 Wall, 3 Window.

## Archive — thesis-era workbooks (provisional reference, removed from deposit)

The cost ground truth for the earlier comparison runs is 205 corrected
workbooks (Room 1–135, Floor 1–35, Wall 1–35), produced by auditing the
original workbooks and fixing 1,673 errors (wrong wall inputs, a plaster
formula that overstated by Rs 381,447.28, a mortar factor applied twice,
an undefined total, and Rooms 25/26 being the same room twice). The
originals were never touched. The corrected grand totals for the test
rooms are:

| Room | Corrected grand total (Rs) |
|---|---|
| 2 | 549,648.69 |
| 9 | 698,810.80 |
| 10 | 701,259.63 |
| 16 | 669,995.85 |
| 25 | 800,304.24 |
| 26 | 891,696.38 (same room as 25 — excluded from means) |

**Ground-truth correction (7 December 2026).** Those workbooks belong
to the dark (thesis) drawings. They are a **provisional** reference for
the current research, not the primary one: the corrected primary
evaluation (97.03%, see `docs/results.md`) scores the system against
the first author's author-verified drawing-based quantities for the **white
QTO drawings** — the same drawings the system reads. That reference is
in the repository at `code/pipeline/reference/verified_reference.json`
(MRS 2025 main basis; MRS 2024 for comparison):

| Room | Verified total, MRS 2025 (Rs) | Verified total, MRS 2024 (Rs) |
|---|---|---|
| 2 | 268,963.76 | 244,068.17 |
| 9 | 473,753.14 | 433,509.55 |
| 10 | 556,309.77 | 506,272.60 |
| 16 | 1,212,017.16 | 1,094,409.60 |
| 25 | 1,166,002.91 | 1,058,439.75 |
| 26 | 1,153,110.86 | 1,046,948.51 |

An earlier reported accuracy of 47.90% (52.10% mean absolute error) is
withdrawn — it compared BOQs generated from the dark thesis drawings
against these white-drawing quantities, i.e. two different drawing sets
that happen to share Room numbers. It measured the drawing-set
difference, not system accuracy.

## What is not in this repository

- **The 44 Revit-modelled drawings, the 100 Revit test rooms and the 1,000 generated images.** They are
  supplied as files in the dataset deposit (see Availability below), not
  in this code repository. The generation method is described in
  [`docs/methodology.md`](methodology.md) and in the paper; the
  generator code itself is not included in this repository.
- **The trained weights** (`.pt` files, 6–22 MB each). They are supplied
  in the dataset deposit (see Availability below). The pretrained base
  weights are also listed in the README for anyone who wants to train
  from scratch.
- Thesis-era workbooks are **not** in Zenodo version 4.2 and are not
  the reference for any paper result; the section above is archive
  history only.

## Availability

The dataset and the trained weights are provided as files in a public
deposit on Zenodo:

- **DOI: 10.5281/zenodo.24905284** (concept DOI, always the latest version)
- **https://doi.org/10.5281/zenodo.24905284**

Version 4.2 (DOI: 10.5281/zenodo.25398261), the version cited in the
paper, holds 18 files under CC BY 4.0: 144 annotated Revit drawings
(the 44 QTO drawings and the 100 Revit test rooms), 1,000
computer-generated drawings, Revit models and verified quantities for
RT001-RT100 in eight packs, trained weights for the four detectors in
the 106-room comparison (Run 1b weights are not deposited), and the
deposit README, metadata, licence and checksum files.
