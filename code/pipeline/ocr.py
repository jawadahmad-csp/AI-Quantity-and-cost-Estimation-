"""EasyOCR dimension reading for the pipeline.

`parse_ocr_text` is copied verbatim (logic unchanged) from
redo_boq.py — the project's own OCR parser, measured at 100% precision /
90% per-wall recall on 30 Rooms drawings (diagnosis agent's ocr_measure.py).
It is copied here (not imported) so the pipeline is self-contained: a
reviewer can read the pipeline without chasing imports into the old
scripts. If the parser is fixed, fix it here and in redo_boq.py together.

The parser is TOLERANT: EasyOCR garbles dimension strings ('*' becomes
'"', '=' becomes '-'), so separators between numbers are matched as ANY
non-digit run, and the label/number divider as '-' or '='. Patterns are
tried per OCR line so a label stays attached to its own numbers.

`read_dimensions` runs EasyOCR on one image and returns (dims, read, lines):
  dims: wall1/wall2 (L, W, H) ft; door (W, H, T) ft; window (W, H) ft;
        floor (L, W, T) ft; floor_ratio ('1:2:4' or '1:4:8');
        chowkat_single / chowkat_double (ft, first number only);
        plaster (bool — 'Cement Plaster' text present);
        overall_ft (sorted list of ft-in dimensions found, largest first).
  read: {key: bool} — which dims were actually read (not assumed).
  lines: the raw OCR text lines (kept for the run log / debugging).
"""
import re

import numpy as np


def ft_in_to_ft(s):
    """Parse a dimension like 29'-6" or 22'-0" to feet (float)."""
    m = re.match(r"""\s*(\d+)\s*'\s*-\s*(\d+)\s*"?\s*$""", s)
    if not m:
        return None
    return float(m.group(1)) + float(m.group(2)) / 12.0


def parse_ocr_text(lines):
    """Parse EasyOCR text lines into the dimension dict. Returns (dims, read).

    Copied from redo_boq.py (same function, same behaviour). See the
    module docstring for the method.
    """
    dims = {}
    read = {}

    def _nums(s):
        return [float(x) for x in re.findall(r"\d+\.?\d*", s)]

    for line in lines:
        t = line
        for key in ('wall1', 'wall2'):
            if key in dims:
                continue
            m = re.search(r"Wall%s\)\s*\([^)]*\)\s*[-=]?\s*(.+)$" % key[-1], t)
            if not m:
                continue
            ns = _nums(m.group(1))
            if len(ns) >= 3 and ns[0] >= 5 and 0.5 <= ns[1] <= 1.5 and ns[2] >= 5:
                dims[key] = (ns[0], ns[1], ns[2])
                read[key] = True
        if 'door' not in dims:
            m = re.search(r"\(W[^)]*H[^)]*T\)\s*[-=]?\s*\(?\s*(.+)$", t)
            if m:
                ns = _nums(m.group(1))
                if len(ns) >= 3 and 1 <= ns[0] <= 6 and 5 <= ns[1] <= 9:
                    dims['door'] = (ns[0], ns[1], ns[2])
                    read['door'] = True
        if 'window' not in dims:
            m = re.search(r"\(W[^)]*H\)\s*[-=]?\s*\(?\s*(.+)$", t)
            if m:
                ns = _nums(m.group(1))
                if len(ns) >= 2 and 0.5 <= ns[0] <= 6 and 1 <= ns[1] <= 8:
                    dims['window'] = (ns[0], ns[1])
                    read['window'] = True
        if 'floor' not in dims:
            m = re.search(r"\(L[^)]*W[^)]*T\)\s*[-=]?\s*\(?\s*(.+)$", t)
            if m:
                ns = _nums(m.group(1))
                if len(ns) >= 3 and ns[0] >= 5 and ns[1] >= 5:
                    dims['floor'] = (ns[0], ns[1], ns[2])
                    read['floor'] = True
        if 'floor_ratio' not in dims:
            m = re.search(r"P\.C\.C[^0-9]*([0-9][0-9.:]*)", t)
            if m:
                ratio = m.group(1).replace('.', ':')
                if ratio.startswith('1:2:4') or ratio.startswith('1:4:8'):
                    dims['floor_ratio'] = ratio
                    read['floor_ratio'] = True
        if 'chowkat_double' not in dims and 'Double' in t and 'Chowkat' in t:
            m = re.search(r"Double Door Chowkat.*?[-=]\s*\(?\s*(\d+\.?\d*)", t)
            if m:
                dims['chowkat_double'] = float(m.group(1))
                read['chowkat_double'] = True
        if 'chowkat_single' not in dims and 'Chowkat' in t and 'Double' not in t:
            m = re.search(r"Door Chowkat.*?[-=]\s*\(?\s*(\d+\.?\d*)", t)
            if m:
                dims['chowkat_single'] = float(m.group(1))
                read['chowkat_single'] = True

    for key in ('wall1', 'wall2', 'door', 'window', 'floor', 'floor_ratio',
                'chowkat_single', 'chowkat_double'):
        read.setdefault(key, False)
    text = ' '.join(lines)
    dims['plaster'] = bool(re.search(r"Cement Plaster", text))
    read['plaster'] = dims['plaster']
    overall = []
    for m in re.finditer(r"(\d+\s*'\s*-\s*\d+\s*\"?)", text):
        v = ft_in_to_ft(m.group(1))
        if v is not None:
            overall.append(v)
    dims['overall_ft'] = sorted(set(overall), reverse=True)
    read['overall'] = len(dims['overall_ft']) >= 2
    return dims, read


def read_dimensions(image_path, reader):
    """Run EasyOCR on one image and parse the dimensions.

    image_path: path to the Rooms PNG. reader: an easyocr.Reader.
    The PNGs are RGBA; EasyOCR's readtext fails on them, so the image is
    converted to 2D grayscale with PIL first (same as redo_boq.py).
    Returns (dims, read, lines).
    """
    from PIL import Image as _PILImage
    grey = np.array(_PILImage.open(image_path).convert('L'))
    ocr = reader.readtext(grey)
    lines = [t for _, t, _ in ocr]
    dims, read = parse_ocr_text(lines)
    return dims, read, lines
