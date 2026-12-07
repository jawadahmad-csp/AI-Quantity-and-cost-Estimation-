# Paper #2 — model comparison (YOLO26 and RF-DETR)

These Colab notebooks are for the **next paper** (the model-comparison
paper), **not** the main paper. The main paper proceeds with the six
models already measured (YOLOv8s Runs 1/1b/2, YOLOv8n, YOLO11s, Faster
R-CNN, Mask R-CNN) and does not wait for these runs.

- `colab_yolo26.ipynb` — YOLO26s, 60 epochs, same recipe as the
  YOLOv8s / YOLO11s runs (ultralytics 8.4.228, pinned). Same data
  (1,000 computer-generated + 30 real train), same locked test-6, same
  evaluation + BOQ cost.
- `colab_rfdetr.ipynb` — RF-DETR-Base, 60 epochs, Roboflow's
  transformer detector (Apache 2.0, rfdetr 1.13.0). Same data, same
  locked test-6, same evaluation + BOQ cost.

Run them on Google Colab (T4 GPU), one at a time, after the Mask R-CNN
Colab run finishes. **No numbers are measured yet** — the results go to
paper #2 when they land.
