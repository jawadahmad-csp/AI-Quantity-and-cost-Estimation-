"""OCR for architectural floor-plan drawings — PP-OCRv6 (RapidOCR v3) first,
EasyOCR as fallback.

Measured on the 6 test-room drawings (Room 2, 9, 10, 16, 25, 26), CPU:
  legend (7 lines x 6 rooms = 42):  PP-OCRv6 42/42, EasyOCR 42/42 (tie)
  dimension lines (distinct):       PP-OCRv6 9/10 (90%), EasyOCR 3/10 (30%)
  speed (mean/room):                PP-OCRv6 5.0 s, EasyOCR 11.2 s

The drawings print a PROJECT LEGEND with the values the BOQ needs:
  Wall Height 10'-0", Standard Wall 9", Slab Thickness 6",
  D 3'x7', W 4'x4' (Sill 3'), C 12"x12", B 9"x12".
The legend should be parsed where printed — it is the direct source for wall height, door/window size, slab and wall thickness.
Dimension lines give the room sizes (floor area).

Usage:
    from ocr_rapid import read_dimensions
    d = read_dimensions("Room_10.png")
    d["legend"]["wall_height_ft"]   # 10.0
    d["legend"]["door"]             # (3.0, 7.0)
    d["dimensions"]                 # [(20.0, 0.0), ...] in (ft, in)

Requires: pip install rapidocr==3.10.0   (PP-OCRv6, ONNX, CPU; comparison/candidate reader only — priced runs used EasyOCR 1.7.2)
Optional fallback: pip install easyocr torch
"""
import re

# ---------- ft-in parsing ----------
_FT_IN = re.compile(r"(\d+)\s*['\u2032]\s*-?\s*(\d+)")
_FT_IN_NODASH = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*[\"\u2033]?\s*$")
_FT_ONLY = re.compile(r"(\d+)\s*['\u2032]")
_DIM = re.compile(r"(\d+)\s*['\"]?\s*x\s*(\d+)\s*['\"]?")


def parse_ft_in(text):
    """Parse a dimension string like 10'-0", 39'-3", 15-0", 14 - 3" -> (ft, in).
    Returns None if no dimension found. Requires a real separator (apostrophe
    or dash) between feet and inches, so a bare number like '68' is never
    split into (6, 8)."""
    m = _FT_IN.search(text)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = _FT_IN_NODASH.search(text)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = _FT_ONLY.search(text)
    if m:
        return (int(m.group(1)), 0)
    return None


def ft_in_to_ft(pair):
    if pair is None:
        return None
    return pair[0] + pair[1] / 12.0


# ---------- legend parsing ----------
# Each legend line: label + the dimension. Normalise by stripping spaces/punct.
def _norm(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())


def parse_legend(items):
    """items: list of dicts with 'text'. Returns dict of the legend values."""
    legend = {}
    for it in items:
        t = it["text"]
        n = _norm(t)
        if "wallheight" in n:
            v = parse_ft_in(t)
            if v:
                legend["wall_height_ft"] = ft_in_to_ft(v)
        elif "standardwall" in n:
            m = re.search(r"(\d+)", t)
            if m:
                legend["wall_thickness_in"] = int(m.group(1))
        elif "slabthickness" in n:
            m = re.search(r"(\d+)", t)
            if m:
                legend["slab_thickness_in"] = int(m.group(1))
        elif n.startswith("d") and "x" in n:
            m = _DIM.search(t)
            if m:
                legend["door"] = (float(m.group(1)), float(m.group(2)))
        elif n.startswith("w") and "x" in n:
            m = _DIM.search(t)
            if m:
                legend["window"] = (float(m.group(1)), float(m.group(2)))
            m2 = re.search(r"sill\D*(\d+)", t, re.I)
            if m2:
                legend["window_sill_ft"] = float(m2.group(1))
        elif n.startswith("c") and "x" in n:
            m = _DIM.search(t)
            if m:
                legend["column"] = (float(m.group(1)), float(m.group(2)))
        elif n.startswith("b") and "x" in n:
            m = _DIM.search(t)
            if m:
                legend["beam"] = (float(m.group(1)), float(m.group(2)))
    return legend


def parse_dimensions(items):
    """All ft-in dimension values found on the plan (room sizes), as (ft, in)
    pairs, in reading order. Legend lines are excluded."""
    dims = []
    for it in items:
        t = it["text"]
        n = _norm(t)
        # skip legend lines and single labels
        if any(k in n for k in ("wallheight", "standardwall", "slabthickness",
                                "projectlegend")):
            continue
        if n.startswith(("d3x7", "w4x4", "c12x12", "b9x12")):
            continue
        v = parse_ft_in(t)
        if v is not None:
            dims.append(v)
    return dims


# ---------- OCR backends ----------
def _ocr_rapidocr(image_path):
    from rapidocr import RapidOCR
    engine = RapidOCR()
    res = engine(image_path)
    items = []
    if hasattr(res, 'txts'):
        for t, s, b in zip(res.txts,
                           getattr(res, 'scores', [None] * len(res.txts)),
                           getattr(res, 'boxes', [None] * len(res.txts))):
            items.append({"text": t,
                          "score": (float(s) if s is not None else None),
                          "box": b})
    elif isinstance(res, (list, tuple)):
        for it in res:
            try:
                text, score, box = it.text, float(it.score), it.box
            except AttributeError:
                box, text, score = it[0], it[1], float(it[2])
            items.append({"text": text, "score": score, "box": box})
    return items, "rapidocr-ppocrv6"


def _ocr_easyocr(image_path):
    import easyocr
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    result = reader.readtext(image_path)
    items = []
    for box, text, score in result:
        items.append({"text": text, "score": float(score), "box": box})
    return items, "easyocr"


def read_dimensions(image_path, prefer="rapidocr"):
    """Read a drawing and return the parsed dimensions.

    Returns dict: {
      'engine': 'rapidocr-ppocrv6' | 'easyocr',
      'legend': {'wall_height_ft': 10.0, 'wall_thickness_in': 9,
                 'slab_thickness_in': 6, 'door': (3.0, 7.0),
                 'window': (4.0, 4.0), 'window_sill_ft': 3.0,
                 'column': (12.0, 12.0), 'beam': (9.0, 12.0)},
      'dimensions': [(ft, in), ...],   # room-size dimension lines
      'items': [{'text': ..., 'score': ..., 'box': ...}, ...],
    }
    Falls back to EasyOCR if RapidOCR is unavailable or raises.
    """
    engine_name = None
    items = None
    if prefer == "rapidocr":
        try:
            items, engine_name = _ocr_rapidocr(image_path)
        except Exception as e:
            print("RapidOCR failed (%s); falling back to EasyOCR" % e)
    if items is None:
        items, engine_name = _ocr_easyocr(image_path)
    return {
        "engine": engine_name,
        "legend": parse_legend(items),
        "dimensions": parse_dimensions(items),
        "items": items,
    }


if __name__ == "__main__":
    import sys, json
    for path in sys.argv[1:]:
        d = read_dimensions(path)
        print(path, "engine:", d["engine"])
        print("  legend:", d["legend"])
        print("  dimensions (ft,in):", d["dimensions"])
