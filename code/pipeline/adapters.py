"""Adapters: convert each model's native detection output into the standard
schema (detection_schema.json, v1.0).

Audit finding: the two model families' per-detection dicts ALREADY carry
the same fields — {class (int), name, score, box_xyxy_px, box_xywh_norm} —
in both `redo_eval.py` (YOLO) and `redo_rcnn_common.predict_image`
(R-CNN). What differed was the container (prediction-dict keys:
"Room_2.png" vs "Room_2"), the missing image size, and the absence of
any validation or provenance. The adapter therefore does three things and
nothing else:
  1. normalise the image id to the file stem (no extension, no path);
  2. convert the native per-detection dicts to the standard shape
     (box_px + box_norm, class name, confidence, model provenance);
  3. validate the result against the schema — and fail loudly if it
     does not validate (a bad adapter output is never passed on).

Adapters are pure functions: they take already-produced detections and
return standard dicts. They never load a model and never run inference.
Running a model and writing a standard file is `detect.py`'s job.
"""
from pathlib import Path

from schema import CLASSES, detection_set, validate_or_raise


def stem_of(name):
    """Image id = file stem, spaces normalised to underscores.
    'Room_2.png' -> 'Room_2'; 'Room 2.png' -> 'Room_2' (the Rooms
    drawings use a space, the test images an underscore — one id)."""
    return Path(str(name)).stem.replace(" ", "_")


def native_to_standard_image(native_detections, image_id, image_file,
                             width, height, model_info, conf_threshold):
    """One image's native detections -> one standard image entry.

    native_detections: list of dicts with keys class (int 0-3), name,
    score, box_xyxy_px [x1,y1,x2,y2], box_xywh_norm [cx,cy,w,h].
    This is exactly what redo_eval.py stores (YOLO) and what
    redo_rcnn_common.predict_image returns (R-CNN). Detections below
    conf_threshold are dropped (they should not be there, but the
    adapter enforces the threshold rather than trusting the caller).
    """
    dets = []
    for d in native_detections:
        score = float(d["score"])
        if score < conf_threshold:
            continue
        name = d.get("name")
        if name is None:
            name = CLASSES[int(d["class"])]
        if name not in CLASSES:
            raise ValueError(f"adapter: class {name!r} not in {list(CLASSES)} "
                             f"(image {image_id})")
        x1, y1, x2, y2 = [float(v) for v in d["box_xyxy_px"]]
        cx, cy, bw, bh = [float(v) for v in d["box_xywh_norm"]]
        box_norm = [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]
        dets.append({"class": name, "confidence": score,
                     "box_px": [x1, y1, x2, y2], "box_norm": box_norm})
    image_id = stem_of(image_id)
    img = {"id": image_id, "file": image_file,
           "width_px": int(width), "height_px": int(height),
           "detections": dets}
    errs = __import__("schema").validate_image(img, conf_threshold,
                                              f"images[{image_id}]")
    if errs:
        raise ValueError("adapter output failed schema validation:\n- "
                         + "\n- ".join(errs))
    return img


def eval_file_to_standard(preds_dict, model_info, conf_threshold, image_sizes):
    """Convert a stored eval predictions dict to a standard detection set.

    preds_dict: {key: [native detection dicts]} as stored in
    eval/<model>_results.json. Keys may be 'Room_2' (R-CNN) or
    'Room_2.png' (YOLO) — both normalise to the stem.
    image_sizes: {stem: (width_px, height_px)} — REQUIRED, because the
    eval files do not store the image size (audit mismatch D). Raises a
    clear error if a size is missing instead of guessing.
    """
    images = []
    for key in sorted(preds_dict):
        image_id = stem_of(key)
        if image_id not in image_sizes:
            raise ValueError(f"adapter: no image size for {image_id!r} — "
                             "image_sizes must supply (width, height) for "
                             "every image (the eval files do not store it)")
        w, h = image_sizes[image_id]
        image_file = key if str(key).endswith(".png") else key + ".png"
        images.append(native_to_standard_image(
            preds_dict[key], image_id, image_file, w, h,
            model_info, conf_threshold))
    doc = detection_set(model_info, conf_threshold, images)
    return validate_or_raise(doc)


def yolo_result_to_standard(res, image_id, image_file, model_info, conf_threshold):
    """Convert one live Ultralytics Results object to a standard image entry.

    res: ultralytics Results (one image). Boxes are read from
    res.boxes.xyxy / .cls / .conf; image size from res.orig_shape.
    ultralytics is imported lazily so this module imports without torch.
    """
    h, w = res.orig_shape
    native = []
    if res.boxes is not None and len(res.boxes) > 0:
        for b, c, s in zip(res.boxes.xyxy.cpu().tolist(),
                           res.boxes.cls.cpu().tolist(),
                           res.boxes.conf.cpu().tolist()):
            x1, y1, x2, y2 = [float(v) for v in b]
            native.append({"class": int(c), "score": float(s),
                           "box_xyxy_px": [x1, y1, x2, y2],
                           "box_xywh_norm": [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                                             (x2 - x1) / w, (y2 - y1) / h]})
    return native_to_standard_image(native, image_id, image_file, w, h,
                                    model_info, conf_threshold)


def rcnn_preds_to_standard(preds, image_id, image_file, width, height,
                           model_info, conf_threshold):
    """Convert one predict_image() output list to a standard image entry.

    preds: list of dicts from redo_rcnn_common.predict_image (or
    rcnn_kaggle.predict_image — same format). width/height are the image
    size (predict_image does not return it, so the caller supplies it).
    """
    return native_to_standard_image(preds, image_id, image_file, width, height,
                                    model_info, conf_threshold)
