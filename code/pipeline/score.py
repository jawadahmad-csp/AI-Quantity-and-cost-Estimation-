"""Score a pipeline BOQ against the verified reference BOQs.

Usage:
  python score.py --boq output/boq_frcnn.json --reference reference/verified_reference.json [--basis 2025|2024]

The reference is the first author's author-verified drawing-derived quantities
(boq-corrected-6-rooms.xlsx) — NOT the thesis workbooks (which are a
different dataset and a mismatched reference; see the BOQ correction
report). The scorer reports, per room and overall:
  - per-item quantity error % and amount error (MRS 2025 and MRS 2024),
  - per-room total error %,
  - mean signed error and mean absolute error across the rooms (all 6,
    and excluding Room 26 — both shown, so the exclusion is transparent),
  - per-item MAPE across the rooms.
A room whose BOQ failed (status != ok) is reported as failed, not scored
as zero. The scorer never invents a number: every figure comes from the
two files it is given.
"""
import argparse
import json
import math
from pathlib import Path

ITEM_ORDER = ["brickwork", "chowkat", "joinery", "aluminium", "pcc", "plaster"]


def _qty(items, name):
    it = items.get(name)
    return None if it is None else float(it["quantity"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boq", required=True, help="pipeline BOQ JSON")
    ap.add_argument("--reference", required=True,
                    help="verified reference JSON")
    ap.add_argument("--basis", default="2025", choices=["2025", "2024"],
                    help="rate basis for the totals (default 2025)")
    args = ap.parse_args()

    gen = json.loads(Path(args.boq).read_text())
    ref = json.loads(Path(args.reference).read_text())
    gt_key = f"grand_total_{args.basis}"
    amt_key = f"amount{args.basis}"
    per_room = {}
    for room, r in sorted(gen["rooms"].items(), key=lambda kv: int(kv[0])):
        if r.get("status") != "ok":
            per_room[room] = {"status": "failed",
                              "reason": r.get("reason")}
            continue
        rr = ref["rooms"][room]
        ref_items = {it["code"]: it for it in rr["items"]}
        # Map reference items to BOQ item names by MRS code.
        code_to_name = {}
        for name, it in r["items"].items():
            code_to_name[it["code"]] = name
        item_errs = {}
        for it in rr["items"]:
            name = code_to_name.get(it["code"])
            if name is None:
                item_errs[it["code"]] = {"status": "missing in generated BOQ"}
                continue
            gq = _qty(r["items"], name)
            rq = float(it["quantity"])
            if rq == 0:
                err = None if gq == 0 else float("inf")  # added in error
            else:
                err = (gq - rq) / rq * 100
            item_errs[name] = {
                "generated_qty": gq, "reference_qty": rq,
                "error_pct": (None if err is None else round(err, 2)),
                "generated_amount": r["items"][name][amt_key],
                "reference_amount": it[amt_key],
            }
        gen_total = r[gt_key]
        ref_total = rr[gt_key]
        total_err = (gen_total - ref_total) / ref_total * 100
        per_room[room] = {"status": "ok", "items": item_errs,
                          "generated_total": gen_total,
                          "reference_total": ref_total,
                          "total_error_pct": round(total_err, 2)}
    # Aggregates.
    ok_rooms = [r for r, v in per_room.items() if v.get("status") == "ok"]
    for label, rooms in (("all_6", ok_rooms),
                         ("excl_room26", [r for r in ok_rooms if int(r) != 26])):
        errs = [per_room[r]["total_error_pct"] for r in rooms]
        if errs:
            per_room[f"_mean_{label}"] = {
                "rooms": rooms,
                "mean_signed_error_pct": round(sum(errs) / len(errs), 2),
                "mean_absolute_error_pct": round(
                    sum(abs(e) for e in errs) / len(errs), 2),
            }
    per_item = {}
    for name in ITEM_ORDER:
        errs = []
        for r in ok_rooms:
            e = per_room[r]["items"].get(name, {}).get("error_pct")
            if e is not None and e != float("inf"):
                errs.append(abs(e))
        if errs:
            per_item[name] = {"mape_pct": round(sum(errs) / len(errs), 2),
                              "rooms": len(errs)}
    out = {"boq_file": args.boq, "reference_file": args.reference,
           "basis": args.basis, "rooms": per_room,
           "per_item_mape": per_item}
    print(json.dumps(out, indent=2))
    print()
    print(f"Basis MRS {args.basis}. Mean absolute total error: "
          f"{per_room.get('_mean_all_6', {}).get('mean_absolute_error_pct')} "
          f"(all 6) / {per_room.get('_mean_excl_room26', {}).get('mean_absolute_error_pct')} "
          f"(excl. Room 26). Cost accuracy (100 - MAPE): "
          f"{100 - per_room.get('_mean_all_6', {}).get('mean_absolute_error_pct', 0):.2f}% "
          f"(all 6).")
    print("Per-item MAPE:", {k: v["mape_pct"] for k, v in per_item.items()})


if __name__ == "__main__":
    main()
