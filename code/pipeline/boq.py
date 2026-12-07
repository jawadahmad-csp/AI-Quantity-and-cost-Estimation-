"""Unified BOQ generator — the ONLY quantity engine in the pipeline.

Consumes ONLY:
  - one standard detection image (validated against the schema), and
  - OCR dimensions (from ocr.py), and
  - a per-room spec (spec.json: wall height/thickness, PCC thickness,
    concrete mix, window material, plaster scope, expected counts), and
  - MRS rates (rates.py).

It contains NO model-specific code (no YOLO, no R-CNN, no checkpoint
paths) and it does NOT read any workbook (audit finding G). The ground
truth is never an input to the generator — scoring against the verified
reference is score.py's job.

Quantity-logic fixes F1–F7 (BOQ improvement plan) are implemented here:
  F1  per-door/per-window quantities are scaled by the DETECTED count
      (the OCR gives the per-instance size; the count comes from
      detection). An OCR value is never used as a total.
  F2  OCR dimensions are validated against the spec and the detected
      geometry. Disagreements are flagged in the log and the SPEC value
      is used. The generator never silently uses a wrong OCR size.
  F3  no item is generated for a class with 0 detections (aluminium 0
      when 0 windows; window joinery 0 when 0 windows; chowkat 0 when
      0 doors).
  F4  plaster is included whenever walls exist and the spec says
      plaster applies. It does NOT depend on an OCR plaster label.
  F5  dashed-line beams are not walls. The generator flags a wall-count
      mismatch against the spec's expected count (a beam counted as a
      wall shows up here); the wall-merge in walls.py already drops
      short fragments. A beam detector (a Beam class) is future work —
      the generator cannot re-classify a detection it was given.
  F6  the concrete mix comes from the spec. If the spec does not state
      a mix, the generator FAILS (it never assumes a mix silently).
  F7  columns, beams and openings are deducted without double-counting:
      brickwork deducts doors, windows and column overlap; if the spec
      asks for a beam deduction, the beam volume is deducted and the
      beam-column overlap is added back ONCE.

Output: a BOQ dict (items with quantities + MRS 2025 and MRS 2024
amounts, grand totals, counts, dims actually used, and a flags/log list
so any BOQ traces back to its inputs). A room whose needed OCR dims are
missing is marked FAILED with the reason — never silently wrong.
"""
import math

import rates as _rates
import walls as _walls
from schema import validate_image


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def compute_boq(image, dims, spec, rates_2025=None, rates_2024=None):
    """Compute one room's BOQ. Returns a BOQ dict (or a failure dict).

    image: standard detection image dict (validated here).
    dims: OCR dims dict from ocr.parse_ocr_text.
    spec: per-room spec dict (already merged with defaults).
    Returns {'status': 'ok', ...} or {'status': 'failed', 'reason': ...}.
    """
    rates_2025 = rates_2025 or _rates.RATES_2025
    rates_2024 = rates_2024 or _rates.RATES_2024
    log = []
    room = spec.get("room", image.get("id", "?"))

    # --- 1. Validate the detection input (fail loudly). ---
    errs = validate_image(image, 0.0, f"images[{room}]")
    # (conf_threshold is enforced by the adapter; here we only check the
    # shape/bounds, so pass 0.0 — the schema check on the file already
    # enforced the threshold.)
    if errs:
        return {"status": "failed", "room": room,
                "reason": "detection failed schema validation: " + "; ".join(errs),
                "log": log}

    # --- 2. Split detections by class; merge walls; group counts. ---
    dets = image["detections"]
    by_class = {"Column": [], "Door": [], "Wall": [], "Window": []}
    for d in dets:
        by_class[d["class"]].append(d)
    wall_dicts = [{"class": "Wall", "score": d["confidence"],
                   "box": [float(v) for v in d["box_px"]],
                   "long_px": max(d["box_px"][2] - d["box_px"][0],
                                  d["box_px"][3] - d["box_px"][1]),
                   "short_px": min(d["box_px"][2] - d["box_px"][0],
                                   d["box_px"][3] - d["box_px"][1])}
                  for d in by_class["Wall"]]
    merged_walls = _walls.merge_walls(wall_dicts)
    n_wall1, n_wall2 = _walls.group_wall_counts(merged_walls)
    n_door = len(by_class["Door"])
    n_window = len(by_class["Window"])
    n_column = len(by_class["Column"])
    counts = {"wall1": n_wall1, "wall2": n_wall2, "door": n_door,
              "window": n_window, "column": n_column,
              "walls_merged": len(merged_walls),
              "walls_raw": len(by_class["Wall"])}

    # --- 3. Flag count mismatches vs the spec (fix F5 context). ---
    expected = spec.get("expected", {})
    for key, got in (("walls", len(merged_walls)), ("doors", n_door),
                     ("windows", n_window), ("columns", n_column)):
        want = expected.get(key)
        if want is not None and got != want:
            log.append(f"COUNT MISMATCH: detected {key}={got}, drawing has "
                       f"{want} (spec). The BOQ uses the detected count; "
                       f"a beam counted as a wall would show up here (F5).")

    # --- 4. Spec values (the authority) and OCR validation (fix F2). ---
    height = float(spec["wall_height_ft"])
    thick = float(spec["wall_thickness_ft"])
    pcc_in = float(spec["pcc_thickness_in"])
    mix = spec["concrete_mix"]
    material = spec["window_material"]
    plaster_on = bool(spec["plaster"])
    try:
        pcc_key = _rates.pcc_rate_key(mix)
        pcc_code, pcc_desc, _u = _rates.pcc_item(mix)
    except ValueError as e:
        return {"status": "failed", "room": room, "reason": str(e), "log": log}

    # Wall height / thickness: spec wins; flag an OCR disagreement.
    for key in ("wall1", "wall2"):
        if key in dims:
            L, W, H = dims[key]
            if abs(H - height) > 0.5:
                log.append(f"OCR {key} height {H} ft != spec height {height} ft "
                           f"(F2) — using spec height.")
            if abs(W - thick) > 0.05:
                log.append(f"OCR {key} thickness {W} ft != spec thickness {thick} ft "
                           f"(F2) — using spec thickness.")
    # --- F2: scale from the SPEC's external dims + the wall bbox. ---
    # The scale (ft per px) is anchored on the drawing's known external
    # footprint (spec), NOT on an OCR length. The OCR wall lengths are
    # template values in several rooms; anchoring on them propagates the
    # error (Room 2: OCR wall1 22.75 ft on a 10x10 ft room). If the OCR
    # and the detected geometry agree (within 25%), the OCR printed size
    # is used (it is more precise). If they disagree, the DETECTED
    # geometry wins and the disagreement is flagged.
    if "wall1" not in dims or "wall2" not in dims:
        return {"status": "failed", "room": room,
                "reason": "OCR did not read wall1/wall2 dimensions — cannot "
                          "price brickwork without wall lengths.",
                "log": log}
    wall1_L_ocr = float(dims["wall1"][0])
    wall2_L_ocr = float(dims["wall2"][0])
    scale = None
    bbox = _walls.wall_bbox(merged_walls)
    ext_L = spec.get("external_L_ft")
    ext_W = spec.get("external_W_ft")
    if bbox is not None and ext_L and ext_W:
        bw_px = bbox[2] - bbox[0]
        bh_px = bbox[3] - bbox[1]
        if bw_px > 0 and bh_px > 0:
            sx = float(ext_L) / bw_px
            sy = float(ext_W) / bh_px
            if abs(sx - sy) / max((sx + sy) / 2.0, 1e-9) > 0.10:
                log.append(f"Non-uniform scale (F2): x {sx:.4f} ft/px vs y "
                           f"{sy:.4f} ft/px — using the average.")
            scale = (sx + sy) / 2.0
    # Wall lengths: OCR vs detected (group medians x scale). Geometry wins.
    wall1_L, wall2_L = wall1_L_ocr, wall2_L_ocr
    if scale is not None and merged_walls:
        ls = sorted([w["long_px"] for w in merged_walls], reverse=True)
        g1 = ls[:n_wall1] if n_wall1 > 0 else []
        g2 = ls[n_wall1:] if n_wall2 > 0 else []
        m1 = _median(g1) * scale if g1 else None
        m2 = _median(g2) * scale if g2 else None
        if m1 is not None and abs(m1 - wall1_L_ocr) / max(wall1_L_ocr, 1e-9) > 0.25:
            log.append(f"OCR wall1 length {wall1_L_ocr} ft disagrees with the "
                       f"detected wall1 boxes (~{m1:.1f} ft, F2) — using the "
                       f"detected length.")
            wall1_L = m1
        if m2 is not None and abs(m2 - wall2_L_ocr) / max(wall2_L_ocr, 1e-9) > 0.25:
            log.append(f"OCR wall2 length {wall2_L_ocr} ft disagrees with the "
                       f"detected wall2 boxes (~{m2:.1f} ft, F2) — using the "
                       f"detected length.")
            wall2_L = m2
    # Floor area: OCR vs the spec's expected floor area (F2). The spec
    # area is the verified drawing value; the wall bbox overestimates
    # L-shaped rooms, so it is not used for the floor area.
    expected_floor = spec.get("expected_floor_area_ft2")
    floor_area = None
    if "floor" in dims:
        fl, fw, _ft = dims["floor"]
        floor_area = float(fl) * float(fw)
    if expected_floor is not None and floor_area is not None:
        if abs(floor_area - float(expected_floor)) / max(float(expected_floor), 1e-9) > 0.25:
            log.append(f"OCR floor {fl} x {fw} ft ({floor_area:.1f} ft2) "
                       f"disagrees with the spec floor area "
                       f"{float(expected_floor):.1f} ft2 (F2) — using the spec area.")
            floor_area = float(expected_floor)
    elif floor_area is None and expected_floor is not None:
        floor_area = float(expected_floor)
        log.append("OCR did not read the floor dims (F2) — using the spec "
                   f"floor area {floor_area:.1f} ft2.")
    if floor_area is None:
        return {"status": "failed", "room": room,
                "reason": "No floor area: OCR did not read the floor dims "
                          "and the spec has no expected floor area.",
                "log": log}
    # Door / window per-instance sizes (OCR), cross-checked vs boxes.
    if n_door > 0 and "door" not in dims:
        return {"status": "failed", "room": room,
                "reason": "Doors detected but OCR did not read a door size.",
                "log": log}
    if n_window > 0 and "window" not in dims:
        return {"status": "failed", "room": room,
                "reason": "Windows detected but OCR did not read a window size.",
                "log": log}
    door_W = door_H = win_W = win_H = None
    if "door" in dims:
        door_W, door_H = float(dims["door"][0]), float(dims["door"][1])
    if "window" in dims:
        win_W, win_H = float(dims["window"][0]), float(dims["window"][1])
    # Door / window sizes. The OCR printed size is the authority. The
    # detected box is the DRAWING SYMBOL, not the opening: a door box is
    # the swing arc (~1.5 ft for a 3 ft door) and a window box is the
    # thin window line (~0.3 ft). Using the symbol as the opening width
    # makes joinery far too small, so a disagreement is FLAGGED only and
    # never overrides the OCR size. (Same reasoning as the height, which
    # is vertical and not visible in a plan.) Walls are different: a
    # wall box's long side IS the wall, so geometry wins for wall lengths.
    if scale is not None and door_W is not None and by_class["Door"]:
        dw = _median([(d["box_px"][2] - d["box_px"][0]) * scale
                      for d in by_class["Door"]])
        if dw and abs(dw - door_W) / max(door_W, 1e-9) > 0.25:
            log.append(f"OCR door width {door_W} ft disagrees with detected "
                       f"door symbols (~{dw:.1f} ft, F2) — the symbol is not "
                       f"the opening, so the OCR size is kept.")
    if scale is not None and win_W is not None and by_class["Window"]:
        ww = _median([(d["box_px"][2] - d["box_px"][0]) * scale
                      for d in by_class["Window"]])
        if ww and abs(ww - win_W) / max(win_W, 1e-9) > 0.25:
            log.append(f"OCR window width {win_W} ft disagrees with detected "
                       f"window symbols (~{ww:.1f} ft, F2) — the symbol is "
                       f"not the opening, so the OCR size is kept.")
    # Chowkat: per-door length from OCR; scaled by the detected door count (F1).
    chow_single = dims.get("chowkat_single")
    chow_double = dims.get("chowkat_double")
    if n_door > 0 and chow_single is None and chow_double is None:
        return {"status": "failed", "room": room,
                "reason": "Doors detected but OCR did not read a chowkat length.",
                "log": log}
    if chow_double is not None:
        n_door_double, n_door_single = n_door, 0
    else:
        n_door_double, n_door_single = 0, n_door

    # --- 5. Quantities (fix F1: OCR size x detected count, never a total). ---
    items = {}

    def _add(name, quantity, unit, code, desc, key25, key24=None):
        key24 = key24 or key25
        items[name] = {
            "code": code, "description": desc, "unit": unit,
            "quantity": round(quantity, 4),
            "rate2025": rates_2025[key25], "rate2024": rates_2024[key24],
            "amount2025": round(quantity * rates_2025[key25], 2),
            "amount2024": round(quantity * rates_2024[key24], 2),
        }

    # 1. Brickwork (fix F7: deductions without double-counting).
    wall_vol = (n_wall1 * wall1_L * thick * height
                + n_wall2 * wall2_L * thick * height)
    dd_door = n_door * (door_W or 0) * thick * (door_H or 0)
    dd_win = n_window * (win_W or 0) * thick * (win_H or 0)
    dd_col = n_column * 1.0 * thick * height  # column overlap with the wall
    net_cft = wall_vol - dd_door - dd_win - dd_col
    if spec.get("beam_deduction"):
        beam_depth = float(spec.get("beam_depth_ft", 1.0))
        total_wall_L = n_wall1 * wall1_L + n_wall2 * wall2_L
        beam_vol = total_wall_L * beam_depth * thick
        beam_col_overlap = n_column * 1.0 * beam_depth * thick
        net_cft = net_cft - beam_vol + beam_col_overlap  # add back once (F7)
        log.append(f"Beam deduction applied (spec): beam volume "
                   f"{beam_vol:.1f} ft3 deducted, beam-column overlap "
                   f"{beam_col_overlap:.1f} ft3 added back once (F7).")
    brick_cum = net_cft / _rates.CFT_PER_CUM
    code, desc, unit = _rates.ITEMS["brickwork"]
    _add("brickwork", brick_cum, unit, code, desc, "brickwork")

    # 2. Chowkat (F1: per-door OCR length x detected door count; F3: 0 doors -> 0).
    chow_ft = (n_door_single * (chow_single or 0)
               + n_door_double * (chow_double or 0))
    code, desc, unit = _rates.ITEMS["chowkat"]
    _add("chowkat", chow_ft / _rates.FT_PER_M, unit, code, desc, "chowkat")

    # 3. Joinery + 4. Aluminium (F1, F3: material from the spec, counts from detection).
    door_area = n_door * (door_W or 0) * (door_H or 0)
    win_area = n_window * (win_W or 0) * (win_H or 0)
    if material == "wooden":
        join_m2 = (door_area + win_area) / _rates.SQFT_PER_SQM
        alum_m2 = 0.0
    elif material == "aluminium":
        join_m2 = door_area / _rates.SQFT_PER_SQM
        alum_m2 = win_area / _rates.SQFT_PER_SQM
    else:
        return {"status": "failed", "room": room,
                "reason": f"unknown window_material {material!r} in spec "
                          "(expected 'wooden' or 'aluminium')", "log": log}
    code, desc, unit = _rates.ITEMS["joinery"]
    _add("joinery", join_m2, unit, code, desc, "joinery")
    code, desc, unit = _rates.ITEMS["aluminium"]
    _add("aluminium", alum_m2, unit, code, desc, "aluminium")

    # 5. PCC (F6: mix from the spec; thickness from the spec).
    pcc_cum = floor_area * (pcc_in / 12.0) / _rates.CFT_PER_CUM
    _add("pcc", pcc_cum, "CUM", pcc_code, pcc_desc, pcc_key)

    # 6. Plaster (F4: whenever walls exist and the spec says plaster).
    if (n_wall1 + n_wall2) > 0 and plaster_on:
        wall_area = (n_wall1 * wall1_L * height + n_wall2 * wall2_L * height)
        plaster_m2 = (2 * wall_area - 2 * door_area - 2 * win_area) / _rates.SQFT_PER_SQM
        code, desc, unit = _rates.ITEMS["plaster"]
        _add("plaster", plaster_m2, unit, code, desc, "plaster")
    elif (n_wall1 + n_wall2) > 0 and not plaster_on:
        log.append("Plaster not included: spec says plaster does not apply "
                   "to this room (F4).")
    else:
        log.append("Plaster not included: no walls detected (F4).")

    total25 = round(sum(v["amount2025"] for v in items.values()), 2)
    total24 = round(sum(v["amount2024"] for v in items.values()), 2)
    return {
        "status": "ok", "room": room,
        "model": image.get("model", {}),
        "items": items,
        "grand_total_2025": total25, "grand_total_2024": total24,
        "counts": counts,
        "dims_used": {
            "wall1_L_ft": wall1_L, "wall2_L_ft": wall2_L,
            "wall_height_ft": height, "wall_thickness_ft": thick,
            "door_W_ft": door_W, "door_H_ft": door_H,
            "window_W_ft": win_W, "window_H_ft": win_H,
            "floor_area_ft2": round(floor_area, 2),
            "pcc_thickness_in": pcc_in, "concrete_mix": mix,
            "window_material": material,
            "chowkat_single_ft": chow_single, "chowkat_double_ft": chow_double,
            "scale_ft_per_px": (round(scale, 6) if scale is not None else None),
        },
        "log": log,
    }
