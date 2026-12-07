"""Detection runner: run one model on a set of images and write a standard
detection-set JSON (detection_schema.json v1.0).

Usage:
  python detect.py --model yolov8s --checkpoint runs/yolov8s_1000/training/weights/best.pt --images <dir> --out detections_yolov8s.json [--device cpu|cuda] [--conf 0.25]
  python detect.py --model frcnn --checkpoint runs/frcnn_1000/final_weights.pt --images <dir> --out detections_frcnn.json [--device cpu|cuda] [--conf 0.25]

Models: yolov8s | yolov8n | yolo11s | frcnn | mrcnn.
  - YOLO models load through ultralytics (vendored torch, same as redo_boq.py).
  - R-CNN models load through redo_rcnn_common.make_model (same as
    redo_boq_rcnn.py). The checkpoint must exist — a missing checkpoint
    is a clear error, never a silent wrong output. Mask R-CNN weights
    live on Colab, not on rat; --model mrcnn will fail clearly until
    the weights are fetched (see the README).
  - --device cpu runs inference on the CPU (use it while a training job
    holds the GPU — the P1000 is 4 GB). The detections are the same
    model and threshold; CPU/GPU floating-point differences are tiny
    and are reported by score.py if they change a count.

The output file is validated against the schema before it is written.
A model is never run twice for the same images in one pipeline run:
run_pipeline.py reads this file; it does not re-detect (audit finding C).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import adapters
import schema as _schema

REPO_ROOT = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
YOLO_MODELS = ("yolov8s", "yolov8n", "yolo11s")
RCNN_MODELS = ("frcnn", "mrcnn")


def _load_yolo(checkpoint):
    """Load a YOLO checkpoint. ultralytics is NOT installed in the system
    Python — it is vendored through the EviQTO runtime, so configure()
    must run first (same as redo_train.py and _load_rcnn)."""
    sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
    from yolo_runtime import configure  # noqa: E402
    configure()
    from ultralytics import YOLO, settings  # noqa: E402
    settings.update({'sync': False, 'hub': False, 'wandb': False,
                     'mlflow': False, 'comet': False, 'clearml': False,
                     'dvc': False, 'neptune': False, 'tensorboard': False})
    return YOLO(str(checkpoint))


def _load_rcnn(kind, checkpoint, device):
    # Same imports as redo_boq_rcnn.py (vendored torch + COCO weights).
    sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
    from yolo_runtime import configure, ROOT
    configure()
    sys.path.insert(0, str(ROOT / '10_CODE' / 'vendor_coco'))
    import torch
    from redo_rcnn_common import PRETRAINED, make_model
    weights_file = PRETRAINED / ('fasterrcnn_resnet50_fpn_coco-258fb6c6.pth'
                                 if kind == 'frcnn' else
                                 'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth')
    if not weights_file.exists():
        raise FileNotFoundError(f"COCO-pretrained weights missing: {weights_file}")
    model = make_model(kind, weights_file, min_size=640, max_size=1024)
    model.load_state_dict(torch.load(str(checkpoint), map_location='cpu',
                                    weights_only=True))
    model.to(torch.device(device))
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True,
                    choices=list(YOLO_MODELS) + list(RCNN_MODELS))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--images", required=True,
                    help="directory of Room PNGs (or a single PNG)")
    ap.add_argument("--rooms", default=None,
                    help="comma-separated room numbers to process, e.g. "
                         "2,9,10,16,25,26 (default: all PNGs in --images)")
    ap.add_argument("--out", required=True, help="output standard JSON path")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--version", default="", help="run/tag, e.g. run2, 1000")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"checkpoint missing: {ckpt} — the pipeline never invents a "
            "model. For mrcnn the weights live on Colab; fetch them first "
            "(see README).")
    img_path = Path(args.images)
    if img_path.is_file():
        images = [img_path]
    else:
        images = sorted(img_path.glob("*.png"))
    if args.rooms:
        want = {f"Room {n.strip()}" for n in args.rooms.split(",") if n.strip()}
        images = [p for p in images if p.stem in want]
    if not images:
        raise FileNotFoundError(f"no PNG images in {img_path}"
                                + (f" for rooms {args.rooms}" if args.rooms else ""))

    kind = "yolo" if args.model in YOLO_MODELS else "rcnn"
    model_info = {"name": args.model, "kind": kind,
                  "checkpoint": str(ckpt),
                  "version": args.version or ckpt.parent.parent.name}
    out_images = []

    if kind == "yolo":
        model = _load_yolo(ckpt)
        for img in images:
            res = model.predict(source=str(img), imgsz=640, device=args.device,
                                half=False, conf=args.conf, iou=0.5,
                                max_det=400, verbose=False)[0]
            out_images.append(adapters.yolo_result_to_standard(
                res, img.stem, img.name, model_info, args.conf))
            print(f"detected {img.name}: "
                  f"{len(out_images[-1]['detections'])} detections", flush=True)
    else:
        # configure() FIRST: it inserts the vendored torch so that
        # `import torch` below loads the vendored build, not the system
        # one (the vendored torchvision registers ops the system torch
        # does not have — importing torch first breaks torchvision::nms).
        sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
        from yolo_runtime import configure, ROOT
        configure()
        import torch  # noqa: E402  (after configure)
        from PIL import Image  # noqa: E402
        sys.path.insert(0, str(ROOT / '10_CODE' / 'vendor_coco'))
        # redo_rcnn_common lives in the research root (not in vendor_coco).
        sys.path.insert(0, str(REPO_ROOT))
        from redo_rcnn_common import predict_image
        model = _load_rcnn(args.model, ckpt, args.device)
        device = torch.device(args.device)
        for img in images:
            with Image.open(img) as im:
                w, h = im.size
            preds = predict_image(model, str(img), device, score_thresh=args.conf)
            out_images.append(adapters.rcnn_preds_to_standard(
                preds, img.stem, img.name, w, h, model_info, args.conf))
            print(f"detected {img.name}: "
                  f"{len(out_images[-1]['detections'])} detections", flush=True)

    doc = _schema.detection_set(model_info, args.conf, out_images)
    _schema.validate_or_raise(doc)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2))
    print(f"wrote {out} ({len(out_images)} images, model {args.model}, "
          f"device {args.device}, conf {args.conf})")


if __name__ == "__main__":
    main()
