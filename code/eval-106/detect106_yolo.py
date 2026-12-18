"""YOLO detection runner for the 106-room test set (resume script).

Same model loading as pipeline/detect.py, with two fixes the pipeline lacks:
 1. Degenerate zero-area YOLO boxes (a full-width line on the image border,
    e.g. [455.2, 0.0, 1557.2, 0.0]) are DROPPED before the adapter instead of
    crashing schema validation and losing the whole run. A zero-area box is
    not a detection.
 2. Results are saved INCREMENTALLY after every image
    (detections_<tag>_partial.json), so a later crash loses nothing.
Does not touch the shared pipeline files.
Usage (from the repository root):
  python code/eval-106/detect106_yolo.py --model yolov8n \
    --checkpoint <weights.pt> --images <images106 dir> \
    --out detections_yolov8n.json --device cuda --conf 0.25
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import adapters
import schema as _schema
import detect as _detect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["yolov8n", "yolo11s", "yolov8s"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--version", default="1000")
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint missing: {ckpt}")
    images = sorted(Path(args.images).glob("*.png"))
    if not images:
        raise FileNotFoundError(f"no PNG images in {args.images}")
    model_info = {"name": args.model, "kind": "yolo", "checkpoint": str(ckpt),
                  "version": args.version}
    model = _detect._load_yolo(ckpt)
    out_path = Path(args.out)
    partial_path = out_path.with_name(out_path.stem + "_partial.json")
    out_images = []
    dropped_total = 0
    for img in images:
        res = model.predict(source=str(img), imgsz=640, device=args.device,
                            half=False, conf=args.conf, iou=0.5,
                            max_det=400, verbose=False)[0]
        h, w = res.orig_shape
        native = []
        dropped = 0
        if res.boxes is not None and len(res.boxes) > 0:
            for b, c, s in zip(res.boxes.xyxy.cpu().tolist(),
                               res.boxes.cls.cpu().tolist(),
                               res.boxes.conf.cpu().tolist()):
                x1, y1, x2, y2 = [float(v) for v in b]
                if x2 <= x1 or y2 <= y1:
                    dropped += 1
                    continue
                native.append({"class": int(c), "score": float(s),
                               "box_xyxy_px": [x1, y1, x2, y2],
                               "box_xywh_norm": [(x1+x2)/2/w, (y1+y2)/2/h,
                                                 (x2-x1)/w, (y2-y1)/h]})
        dropped_total += dropped
        out_images.append(adapters.native_to_standard_image(
            native, img.stem, img.name, w, h, model_info, args.conf))
        print(f"detected {img.name}: {len(out_images[-1]['detections'])} detections"
              + (f" ({dropped} zero-area dropped)" if dropped else ""), flush=True)
        doc = _schema.detection_set(model_info, args.conf, out_images)
        _schema.validate_or_raise(doc)
        partial_path.write_text(json.dumps(doc, indent=2))
    doc = _schema.detection_set(model_info, args.conf, out_images)
    _schema.validate_or_raise(doc)
    out_path.write_text(json.dumps(doc, indent=2))
    print(f"wrote {out_path} ({len(out_images)} images, model {args.model}, "
          f"device {args.device}, conf {args.conf}, zero-area dropped total {dropped_total})")


if __name__ == "__main__":
    main()
