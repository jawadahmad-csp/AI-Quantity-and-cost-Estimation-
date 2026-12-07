"""Validate a detection-output document against the standard schema (v1.0).

Hand-rolled validator (no jsonschema dependency — the pipeline must run on
rat with only the packages already installed). Validates the same rules as
detection_schema.json. Fails loudly: validate() raises ValueError listing
EVERY violation found, so a bad input is never silently accepted.

Classes: Column, Door, Wall, Window (the 4-class set). Beam is NOT a
class — dashed beams are excluded by the BOQ generator (fix F5).
"""
import json
from pathlib import Path

SCHEMA_VERSION = "1.0"
CLASSES = ("Column", "Door", "Wall", "Window")
MODEL_KINDS = ("yolo", "rcnn")


def _is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_image(img, conf_threshold, path="images[?]"):
    """Validate one image entry. Returns a list of error strings (empty = OK)."""
    errs = []
    if not isinstance(img, dict):
        return [f"{path}: image entry is not an object"]
    for key in ("id", "file", "width_px", "height_px", "detections"):
        if key not in img:
            errs.append(f"{path}: missing '{key}'")
    if errs:
        return errs
    if not isinstance(img["id"], str) or not img["id"]:
        errs.append(f"{path}: 'id' must be a non-empty string")
    if not isinstance(img["file"], str) or not img["file"]:
        errs.append(f"{path}: 'file' must be a non-empty string")
    w, h = img["width_px"], img["height_px"]
    if not isinstance(w, int) or isinstance(w, bool) or w < 1:
        errs.append(f"{path}: 'width_px' must be a positive integer, got {w!r}")
    if not isinstance(h, int) or isinstance(h, bool) or h < 1:
        errs.append(f"{path}: 'height_px' must be a positive integer, got {h!r}")
    if not isinstance(img["detections"], list):
        errs.append(f"{path}: 'detections' must be a list")
        return errs
    for i, d in enumerate(img["detections"]):
        dp = f"{path}.detections[{i}]"
        if not isinstance(d, dict):
            errs.append(f"{dp}: detection is not an object")
            continue
        for key in ("class", "confidence", "box_px", "box_norm"):
            if key not in d:
                errs.append(f"{dp}: missing '{key}'")
        if "class" in d and d["class"] not in CLASSES:
            errs.append(f"{dp}: 'class' {d['class']!r} not in {list(CLASSES)}")
        if "confidence" in d:
            c = d["confidence"]
            if not _is_num(c) or not (0.0 <= c <= 1.0):
                errs.append(f"{dp}: 'confidence' must be in [0, 1], got {c!r}")
            elif c < conf_threshold - 1e-9:
                errs.append(f"{dp}: 'confidence' {c} is below conf_threshold {conf_threshold}")
        if "box_px" in d and "box_norm" in d and isinstance(w, int) and isinstance(h, int) and w >= 1 and h >= 1:
            bp, bn = d["box_px"], d["box_norm"]
            if not (isinstance(bp, list) and len(bp) == 4 and all(_is_num(v) for v in bp)):
                errs.append(f"{dp}: 'box_px' must be 4 numbers")
            else:
                x1, y1, x2, y2 = bp
                if not (x2 > x1 and y2 > y1):
                    errs.append(f"{dp}: 'box_px' has no area: {bp}")
                if not (0.0 <= x1 and x2 <= w and 0.0 <= y1 and y2 <= h):
                    errs.append(f"{dp}: 'box_px' {bp} outside image {w}x{h}")
            if not (isinstance(bn, list) and len(bn) == 4 and all(_is_num(v) for v in bn)):
                errs.append(f"{dp}: 'box_norm' must be 4 numbers")
            else:
                nx1, ny1, nx2, ny2 = bn
                if not (nx2 > nx1 and ny2 > ny1):
                    errs.append(f"{dp}: 'box_norm' has no area: {bn}")
                if not (0.0 <= nx1 and nx2 <= 1.0 and 0.0 <= ny1 and ny2 <= 1.0):
                    errs.append(f"{dp}: 'box_norm' {bn} outside [0, 1]")
                if isinstance(bp, list) and len(bp) == 4 and all(_is_num(v) for v in bp):
                    expect = [bp[0] / w, bp[1] / h, bp[2] / w, bp[3] / h]
                    for j in range(4):
                        if abs(bn[j] - expect[j]) > 0.01:
                            errs.append(f"{dp}: 'box_norm' {bn} disagrees with "
                                        f"'box_px' {bp} (expected {expect})")
                            break
    return errs


def validate(doc):
    """Validate a whole detection-set document. Returns a list of errors."""
    errs = []
    if not isinstance(doc, dict):
        return ["document is not an object"]
    if doc.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"'schema_version' must be {SCHEMA_VERSION!r}, "
                    f"got {doc.get('schema_version')!r}")
    model = doc.get("model")
    if not isinstance(model, dict):
        errs.append("'model' must be an object")
    else:
        for key in ("name", "kind", "checkpoint"):
            if key not in model:
                errs.append(f"'model' missing '{key}'")
        if "kind" in model and model["kind"] not in MODEL_KINDS:
            errs.append(f"'model.kind' {model['kind']!r} not in {list(MODEL_KINDS)}")
    ct = doc.get("conf_threshold")
    if not _is_num(ct) or not (0.0 <= ct <= 1.0):
        errs.append(f"'conf_threshold' must be a number in [0, 1], got {ct!r}")
        ct = 0.0
    images = doc.get("images")
    if not isinstance(images, list) or not images:
        errs.append("'images' must be a non-empty list")
        return errs
    seen = set()
    for i, img in enumerate(images):
        if isinstance(img, dict) and isinstance(img.get("id"), str):
            if img["id"] in seen:
                errs.append(f"images[{i}]: duplicate image id {img['id']!r}")
            seen.add(img["id"])
        errs.extend(validate_image(img, ct, f"images[{i}]"))
    return errs


def validate_or_raise(doc):
    """Validate and raise ValueError with every violation if invalid."""
    errs = validate(doc)
    if errs:
        raise ValueError("Invalid detection document (%d error(s)):\n- %s"
                         % (len(errs), "\n- ".join(errs)))
    return doc


def load_and_validate(path):
    """Load a detection JSON file and validate it. Raises on any problem."""
    path = Path(path)
    doc = json.loads(path.read_text())
    return validate_or_raise(doc)


def detection_set(model_info, conf_threshold, images):
    """Build a standard detection-set document."""
    return {"schema_version": SCHEMA_VERSION,
            "model": dict(model_info),
            "conf_threshold": conf_threshold,
            "images": images}
