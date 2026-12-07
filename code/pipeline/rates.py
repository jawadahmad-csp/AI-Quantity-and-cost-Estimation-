"""MRS rates and BOQ item definitions — the SINGLE source of truth.

Audit finding H: rates were hardcoded in redo_boq.py (MRS 2024 only).
The verified reference BOQs use MRS 2025 as the main basis and MRS 2024
for comparison. Both editions live here, so the generator and the scorer
never disagree about a rate.

Rates verified against the official MRS-2025 (1st Bi-Annual) schedule,
MRS Cell, Finance Department, Government of Khyber Pakhtunkhwa
(MRS-2025-1st-BiAnnual-KP.pdf, Peshawar area factor 1.00), and the
MRS 2024 rates as implied by the corrected workbooks. Do not edit a rate
without recording the source and the date in the change note below.

Change note: 2026-12-07 — rates transcribed from the verified reference
BOQs (boq-corrected-6-rooms.xlsx). MRS 2025 is the main basis.
"""
# Rs per unit. Keys are the BOQ item names used by boq.py.
RATES_2025 = {
    'brickwork': 18128.70,   # 07-05-a-03, Rs/CUM
    'chowkat': 2139.62,      # 12-70-a, Rs/m
    'joinery': 30903.75,     # 12-08-c, Rs/m2
    'aluminium': 16369.48,   # 12-65-a-06, Rs/m2
    'pcc_124': 17035.28,     # 06-05-f, Rs/CUM
    'pcc_148': 12340.56,     # 06-05-i, Rs/CUM
    'plaster': 519.49,       # 11-09-b, Rs/m2
}
RATES_2024 = {
    'brickwork': 16680.13,
    'chowkat': 1442.69,
    'joinery': 28002.66,
    'aluminium': 15817.18,
    'pcc_124': 15436.87,
    'pcc_148': 11471.96,
    'plaster': 483.05,
}

# BOQ items: MRS code, description (as in the MRS schedule), unit.
ITEMS = {
    'brickwork': ('07-05-a-03', '1st class brickwork, GF, cement sand mortar 1:4', 'CUM'),
    'chowkat': ('12-70-a', 'MS sheet 16-gauge box-type chowkats', 'm'),
    'joinery': ('12-08-c', 'First class deodar wood joinery, 1.5 in thick', 'm2'),
    'aluminium': ('12-65-a-06', 'Aluminium sliding window, premium, 2 mm, 4 in', 'm2'),
    'pcc': ('06-05-i', 'Plain cement concrete 1:4:8', 'CUM'),  # code replaced per mix (see below)
    'plaster': ('11-09-b', 'Cement plaster 1:4, up to 20 ft, 1/2 in thick', 'm2'),
}
# PCC item code/description by mix (the code differs; the rate differs).
PCC_BY_MIX = {
    '1:2:4': ('06-05-f', 'Plain cement concrete 1:2:4', 'pcc_124'),
    '1:4:8': ('06-05-i', 'Plain cement concrete 1:4:8', 'pcc_148'),
}

# Unit conversions (same constants redo_boq.py used).
FT_PER_M = 3.281
SQFT_PER_SQM = 10.76
CFT_PER_CUM = 35.32


def pcc_rate_key(mix):
    """Rate-dict key for a concrete mix. Raises on an unknown mix."""
    if mix not in PCC_BY_MIX:
        raise ValueError(f"unknown concrete mix {mix!r} — expected one of "
                         f"{sorted(PCC_BY_MIX)} (fix F6: the mix comes from "
                         "the project specification, never assumed)")
    return PCC_BY_MIX[mix][2]


def pcc_item(mix):
    """(MRS code, description, unit) for a concrete mix."""
    if mix not in PCC_BY_MIX:
        raise ValueError(f"unknown concrete mix {mix!r}")
    code, desc, _key = PCC_BY_MIX[mix]
    return code, desc, 'CUM'
