# Dataset

The data has two parts: 44 real drawings and 1,000 computer-generated
drawings. The composition is stated transparently — the generated drawings
are **not** hidden, and the headline results are always reported on the
real test set.

## Real drawings — 44 images

Source: the QTO_Project dataset (Roboflow), 44 floor-plan drawings of
rooms and floors, each annotated by hand. 1,200 annotations in COCO
format across 5 classes:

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
It is the only set the headline numbers are measured on.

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
[`docs/methodology.md`](docs/methodology.md) and in the paper; the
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
44 real drawings (`code/crosscheck_100.py`) before the scale-up: column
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
| Train | 2,030 (1,000 white + 1,000 dark + 30 real-train) | 66,754 |
| Valid | 8 (real-valid-8) | 184 |
| Test (locked) | 6 (Rooms 2, 9, 10, 16, 25, 26) | 89 |

Built by `code/redo_build_data_1000.py`, which verifies the per-class
label counts against the expected manifest before writing
`build_manifest.json`. Class order: 0 Column, 1 Door, 2 Wall, 3 Window.

## Ground truth — corrected workbooks

The cost ground truth is 205 corrected workbooks (Room 1–135, Floor
1–35, Wall 1–35), produced by auditing the original workbooks and fixing
1,673 errors (wrong wall inputs, a plaster formula that overstated by
Rs 381,447.28, a mortar factor applied twice, an undefined total, and
Rooms 25/26 being the same room twice). The originals were never touched.
The corrected grand totals for the test rooms are:

| Room | Corrected grand total (Rs) |
|---|---|
| 2 | 549,648.69 |
| 9 | 698,810.80 |
| 10 | 701,259.63 |
| 16 | 669,995.85 |
| 25 | 800,304.24 |
| 26 | 891,696.38 (same room as 25 — excluded from means) |

## What is not in this repository

- **The 44 real drawings and the 1,000 generated images.** They are
  supplied as files in the dataset deposit (see Availability below), not
  in this code repository. The generation method is described in
  `docs/methodology.md` and in the paper; the generator code itself is
  not included in this repository.
- **The trained weights** (`.pt` files, 6–22 MB each). They are supplied
  in the dataset deposit (see Availability below). The pretrained base
  weights are also listed in the README for anyone who wants to train
  from scratch.
- **The corrected workbooks** (205 files). They are supplied in the
  dataset deposit. The test-room grand totals above are the values the
  BOQ evaluation compares against.

## Availability

The dataset (44 real drawings, 1,000 computer-generated drawings,
corrected workbooks) and the trained weights are provided as files in a
public deposit on Zenodo, with a DOI and download link to be added here
when the deposit is published with the paper. Until then, they are
available from the authors on request, for research use.
