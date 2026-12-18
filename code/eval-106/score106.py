"""Score 106-room test set: detection (COCO-style mAP) + BOQ (F1-F7 white path).
Reads standard-schema detections (pipeline detect.py output). GT on VM mirror.
Usage: python3 score106.py <detections.json> <tag>   (tag e.g. frcnn)
Writes: <tag>_detection_scores.json, <tag>_boq.json in the same dir as this script.
Method (documented, no GT leakage into the BOQ):
 - Scale: wall-thickness scale (T / median detected-wall short side) x corr,
   corr = median over QTO rooms 2,9,10,16 of (OCR-dimension scale / thickness scale)
   measured from THIS model's own QTO detections (printed dimensions are on the
   drawings; corr is NOT measured on Revit GT).
 - QTO 6 rooms: white-path formulas exactly as boq_white.py (F1-F7, column
   deduction in brickwork, OCR scale where available).
 - Revit 100: brick = (cl*H*T - openings*T - 2.8125*n_Tends)/35.3147 (columns NOT
   deducted -- verified exact on all 100 GT quantities; Revit HOST_VOLUME is net
   of openings + T-junction trim, not columns). Chowkat/joinery/plaster/PCC as
   validated (0 mismatches on GT inputs). MRS 2025 rates.
"""
import json, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent  # revit-test-100/
T = 0.75; H = 10.0; DOOR = (3.0, 7.0); WIN = (4.0, 4.0); COL = 1.0
CFT = 35.3147; SFT = 10.7639; FTM = 3.28084
RATES25 = {'brick': 18128.70, 'chow': 2139.62, 'join': 30903.75, 'pcc': 12340.56, 'plaster': 519.49}
RATES24 = {'brick': 16680.13, 'chow': 1442.69, 'join': 28002.66, 'pcc': 11471.96, 'plaster': 483.05}
CLASSES = ['Wall', 'Column', 'Door', 'Window']
OCR_INTERNAL_LEN = {2: 10.0, 9: 25.0, 10: 20.0, 16: 39.25}
QTO_REF = {
    2:  {'brick': 7.84,  'chow': 5.18, 'join': 1.95, 'pcc': 0.94, 'plaster': 75.99, 'total24': 244068.17, 'floor': 100.0, 'cl': 43.0, 'walls': 4, 'doors': 1, 'wins': 0, 'cols': 4},
    9:  {'brick': 15.48, 'chow': 5.18, 'join': 1.95, 'pcc': 3.54, 'plaster': 150.32, 'total24': 433509.55, 'floor': 375.0, 'cl': 83.0, 'walls': 4, 'doors': 1, 'wins': 0, 'cols': 8},
    10: {'brick': 16.84, 'chow': 10.06, 'join': 3.44, 'pcc': 3.78, 'plaster': 147.34, 'total24': 506272.60, 'floor': 400.0, 'cl': 83.0, 'walls': 4, 'doors': 1, 'wins': 1, 'cols': 0},
    16: {'brick': 29.69, 'chow': 34.75, 'join': 11.33, 'pcc': 8.64, 'plaster': 274.62, 'total24': 1094409.60, 'floor': 915.56, 'cl': 160.0, 'walls': 6, 'doors': 2, 'wins': 5, 'cols': 8},
    25: {'brick': 30.69, 'chow': 25.30, 'join': 8.83, 'pcc': 11.13, 'plaster': 279.64, 'total24': 1058439.75, 'floor': 1179.56, 'cl': 160.0, 'walls': 6, 'doors': 3, 'wins': 2, 'cols': 6},
    26: {'brick': 30.79, 'chow': 24.99, 'join': 8.36, 'pcc': 11.13, 'plaster': 280.57, 'total24': 1046948.51, 'floor': 1179.56, 'cl': 160.0, 'walls': 6, 'doors': 2, 'wins': 3, 'cols': 6},
}
for _r in QTO_REF.values():
    _r['total25'] = sum(_r[k] * RATES25[k] for k in ('brick', 'chow', 'join', 'pcc', 'plaster'))

def merge_walls(walls, gap_px=40, align_px=30):
    horiz = [w for w in walls if (w['box'][2]-w['box'][0]) >= (w['box'][3]-w['box'][1])]
    vert = [w for w in walls if (w['box'][2]-w['box'][0]) < (w['box'][3]-w['box'][1])]
    def merge_axis(segs, long_axis):
        cross = 1 - long_axis
        segs = sorted(segs, key=lambda s: (s['box'][cross]+s['box'][cross+2])/2)
        groups = []
        for s in segs:
            c = (s['box'][cross]+s['box'][cross+2])/2; placed = False
            for g in groups:
                gc = statistics.mean((x['box'][cross]+x['box'][cross+2])/2 for x in g)
                if abs(c-gc) <= align_px: g.append(s); placed = True; break
            if not placed: groups.append([s])
        out = []
        for g in groups:
            g = sorted(g, key=lambda s: s['box'][long_axis]); merged = [dict(g[0])]
            for s in g[1:]:
                last = merged[-1]; gap = s['box'][long_axis]-last['box'][long_axis+2]
                if gap <= gap_px:
                    nb = list(last['box'])
                    nb[long_axis] = min(nb[long_axis], s['box'][long_axis]); nb[long_axis+2] = max(nb[long_axis+2], s['box'][long_axis+2])
                    nb[cross] = min(nb[cross], s['box'][cross]); nb[cross+2] = max(nb[cross+2], s['box'][cross+2])
                    last['box'] = nb
                else: merged.append(dict(s))
            out.extend(merged)
        return out
    return merge_axis(horiz, 0) + merge_axis(vert, 1)

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2-x1); ih = max(0.0, y2-y1); inter = iw*ih
    if inter <= 0: return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)

def ap101(recalls, precisions):
    # COCO 101-point interpolation
    ap = 0.0
    for t in [i/100 for i in range(101)]:
        p = max([pr for rc, pr in zip(recalls, precisions) if rc >= t], default=0.0)
        ap += p
    return ap/101

def score_detection(preds, gts, iou_thr=0.5):
    """preds: {img: [(cls, conf, box)]}; gts: {img: [(cls, box)]}. Returns per-class + overall."""
    out = {}
    for cls in CLASSES:
        tp = fp = fn = 0; aps = []
        for thr in [0.5 + 0.05*i for i in range(10)]:
            plist = []
            for img, ps in preds.items():
                for (c, conf, box) in ps:
                    if c == cls: plist.append((conf, img, box))
            plist.sort(key=lambda x: -x[0])
            matched = {img: [False]*len([g for g in gts.get(img, []) if g[0] == cls]) for img in gts}
            gt_boxes = {img: [g[1] for g in gts.get(img, []) if g[0] == cls] for img in gts}
            n_gt = sum(len(v) for v in gt_boxes.values())
            tp_c = fp_c = 0; precs = []; recs = []
            for conf, img, box in plist:
                best_iou = thr; best_j = -1
                for j, gb in enumerate(gt_boxes.get(img, [])):
                    if matched[img][j]: continue
                    v = iou(box, gb)
                    if v >= best_iou: best_iou = v; best_j = j
                if best_j >= 0:
                    matched[img][best_j] = True; tp_c += 1
                else: fp_c += 1
                precs.append(tp_c/(tp_c+fp_c)); recs.append(tp_c/n_gt if n_gt else 0.0)
            aps.append(ap101(recs, precs))
            if abs(thr-0.5) < 1e-9:
                tp, fp = tp_c, fp_c
                fn = n_gt - tp_c
        prec = tp/(tp+fp) if tp+fp else 0.0; rec = tp/(tp+fn) if tp+fn else 0.0
        f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
        out[cls] = {'ap50': round(aps[0], 4), 'ap50_95': round(sum(aps)/len(aps), 4),
                    'precision': round(prec, 4), 'recall': round(rec, 4), 'f1': round(f1, 4),
                    'tp': tp, 'fp': fp, 'fn': fn, 'n_gt': tp+fn, 'n_pred': tp+fp}
    return out

def summarize_det(per_class):
    return {'mAP50': round(statistics.mean(v['ap50'] for v in per_class.values()), 4),
            'mAP50_95': round(statistics.mean(v['ap50_95'] for v in per_class.values()), 4),
            'precision': round(sum(v['tp'] for v in per_class.values())/max(1, sum(v['tp']+v['fp'] for v in per_class.values())), 4),
            'recall': round(sum(v['tp'] for v in per_class.values())/max(1, sum(v['tp']+v['fn'] for v in per_class.values())), 4)}

def count_tends(walls, scale):
    n = 0
    for i, w in enumerate(walls):
        x1, y1, x2, y2 = w['box']; horiz = (x2-x1) >= (y2-y1)
        ends = [(x1, (y1+y2)/2), (x2, (y1+y2)/2)] if horiz else [((x1+x2)/2, y1), ((x1+x2)/2, y2)]
        for (ex, ey) in ends:
            for j, v in enumerate(walls):
                if i == j: continue
                vx1, vy1, vx2, vy2 = v['box']; vhor = (vx2-vx1) >= (vy2-vy1)
                if vhor:
                    if abs(ey-(vy1+vy2)/2) <= max(20, (vy2-vy1)/2+8) and vx1+1.0/scale < ex < vx2-1.0/scale: n += 1; break
                else:
                    if abs(ex-(vx1+vx2)/2) <= max(20, (vx2-vx1)/2+8) and vy1+1.0/scale < ey < vy2-1.0/scale: n += 1; break
    return n

def empty_corners(walls, tol=30):
    xs = [w['box'][0] for w in walls]+[w['box'][2] for w in walls]
    ys = [w['box'][1] for w in walls]+[w['box'][3] for w in walls]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); out = []
    for (cx, cy) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]:
        hit = any(not (w['box'][2] < cx-tol or w['box'][0] > cx+tol or w['box'][3] < cy-tol or w['box'][1] > cy+tol) for w in walls)
        if not hit: out.append((cx, cy))
    return out, (x0, x1, y0, y1)

def qto_geometry(walls_merged, scale):
    xs = [w['box'][0] for w in walls_merged]+[w['box'][2] for w in walls_merged]
    ys = [w['box'][1] for w in walls_merged]+[w['box'][3] for w in walls_merged]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    outer_ft = ((x1-x0)*scale, (y1-y0)*scale)
    cl = 2*(outer_ft[0]+outer_ft[1]) - 4*T
    lint, wint = outer_ft[0]-2*T, outer_ft[1]-2*T
    floor = lint*wint; shape = 'rect'; inner = None
    if len(walls_merged) == 6:
        shape = 'L'
        vx = [w for w in walls_merged if (w['box'][2]-w['box'][0]) < (w['box'][3]-w['box'][1])]
        hx = [w for w in walls_merged if (w['box'][2]-w['box'][0]) >= (w['box'][3]-w['box'][1])]
        iv = [w for w in vx if x0+40 < (w['box'][0]+w['box'][2])/2 < x1-40]
        ih = [w for w in hx if y0+40 < (w['box'][1]+w['box'][3])/2 < y1-40]
        if iv and ih:
            cx = max(w['box'][2] for w in iv); cy = max(w['box'][3] for w in ih)
            inner = (cx, cy)
            nw = (x1-cx)*scale; nh = (cy-y0)*scale
            if nw < 5 or nh < 5: nh = (y1-cy)*scale
            floor = lint*wint - nw*nh
    return {'outer_ft': outer_ft, 'cl': cl, 'floor': floor, 'shape': shape, 'inner_corner': inner}

def quantities_from(cl, floor, n_doors, n_wins, n_cols, brick_mode):
    op = n_doors*DOOR[0]*DOOR[1] + n_wins*WIN[0]*WIN[1]
    if brick_mode == 'qto':
        brick = (cl*H*T - n_cols*COL*COL*H - op*T)/CFT
    else:  # revit: openings + T-trim handled by caller via cl already? no -- trim passed in brick via extra arg
        brick = None
    chow = (n_doors*(2*DOOR[1]+DOOR[0]) + n_wins*(2*WIN[1]+2*WIN[0]))/FTM
    join = op/SFT
    pcc = (floor*(4.0/12))/CFT
    plaster = ((cl*H*2 - op*2)/SFT)
    return {'brick': brick, 'chow': chow, 'join': join, 'pcc': pcc, 'plaster': plaster}

def totals(qty, rates):
    return sum(qty[k]*rates[k] for k in ('brick', 'chow', 'join', 'pcc', 'plaster'))

def main():
    det_path, tag = sys.argv[1], sys.argv[2]
    det = json.loads(Path(det_path).read_text())
    by_id = {im['id']: im for im in det['images']}
    # ---- GT ----
    gt_qto = {}
    coco = json.loads((HERE/'qto_coco_test.json').read_text())
    id2room = {}
    for im in coco['images']:
        room = int(im['file_name'].split('_')[1]); id2room[im['id']] = f'Room_{room}'
    for a in coco['annotations']:
        if a['category_id'] not in (2, 3, 4, 5): continue
        name = {2: 'Column', 3: 'Door', 4: 'Wall', 5: 'Window'}[a['category_id']]
        x, y, w, h = a['bbox']
        gt_qto.setdefault(id2room[a['image_id']], []).append((name, [x, y, x+w, y+h]))
    gt_revit = {}
    for f in sorted((BASE/'annotations').glob('RT*.json')):
        a = json.loads(f.read_text()); rid = a['images'][0]['file_name'][:-4]
        for an in a['annotations']:
            name = {2: 'Column', 3: 'Door', 4: 'Wall', 5: 'Window'}[an['category_id']]
            x, y, w, h = an['bbox']
            gt_revit.setdefault(rid, []).append((name, [x, y, x+w, y+h]))
    def preds_for(ids):
        return {i: [(d['class'], d['confidence'], d['box_px']) for d in by_id[i]['detections']] for i in ids if i in by_id}
    det_scores = {}
    for label, ids, gts in (('106', list(by_id), {**gt_qto, **gt_revit}),
                            ('qto6', [f'Room_{r}' for r in (2, 9, 10, 16, 25, 26)], gt_qto),
                            ('revit100', [f'RT{i:03d}' for i in range(1, 101)], gt_revit)):
        pc = score_detection(preds_for(ids), {i: gts[i] for i in ids if i in gts})
        det_scores[label] = {'per_class': pc, 'overall': summarize_det(pc),
                             'n_gt': sum(v['n_gt'] for v in pc.values()), 'n_pred': sum(v['n_pred'] for v in pc.values())}
    (HERE/f'{tag}_detection_scores.json').write_text(json.dumps(
        {'model': det['model'], 'conf_threshold': det['conf_threshold'], 'splits': det_scores}, indent=2))
    # ---- BOQ: per-model thickness-scale correction from QTO OCR rooms ----
    qto_info = {}
    for r in (2, 9, 10, 16, 25, 26):
        im = by_id[f'Room_{r}']
        walls = [{'box': d['box_px'], 'short_px': min(d['box_px'][2]-d['box_px'][0], d['box_px'][3]-d['box_px'][1])}
                 for d in im['detections'] if d['class'] == 'Wall']
        walls = [w for w in walls if w['short_px'] >= 5]
        s_th = T/statistics.median([w['short_px'] for w in walls]) if walls else None
        merged = merge_walls([{'box': list(w['box'])} for w in walls])
        xs = [w['box'][0] for w in merged]+[w['box'][2] for w in merged]
        outer_px_x = (max(xs)-min(xs)) if merged else 0
        s_ocr = (OCR_INTERNAL_LEN[r]+2*T)/outer_px_x if r in OCR_INTERNAL_LEN and outer_px_x else None
        qto_info[r] = {'walls_raw': len(walls), 'walls_merged': len(merged), 'scale_th': s_th, 'scale_ocr': s_ocr,
                       'outer_px_x': outer_px_x}
    ratios = [qto_info[r]['scale_ocr']/qto_info[r]['scale_th'] for r in (2, 9, 10, 16)
              if qto_info[r]['scale_ocr'] and qto_info[r]['scale_th']]
    corr = statistics.median(ratios) if ratios else 1.0
    # ---- QTO BOQ ----
    boq = {'model': det['model'], 'conf_threshold': det['conf_threshold'],
           'thickness_scale_correction': {'ratios': [round(x, 4) for x in ratios], 'median_corr': round(corr, 4)},
           'qto6': {}, 'revit100': {}}
    for r in (2, 9, 10, 16, 25, 26):
        im = by_id[f'Room_{r}']; info = qto_info[r]
        scale = info['scale_ocr'] if info['scale_ocr'] else info['scale_th']*corr
        scale_src = 'OCR dimension' if info['scale_ocr'] else 'thickness x corr (approx)'
        walls = [{'box': d['box_px']} for d in im['detections'] if d['class'] == 'Wall'
                 and min(d['box_px'][2]-d['box_px'][0], d['box_px'][3]-d['box_px'][1]) >= 5]
        merged = merge_walls(walls)
        geo = qto_geometry(merged, scale)
        nd = sum(1 for d in im['detections'] if d['class'] == 'Door')
        nw = sum(1 for d in im['detections'] if d['class'] == 'Window')
        nc = sum(1 for d in im['detections'] if d['class'] == 'Column')
        qty = quantities_from(geo['cl'], geo['floor'], nd, nw, nc, 'qto')
        ref = QTO_REF[r]
        errs = {k: round((qty[k]-ref[k])/ref[k]*100, 2) if ref[k] else None for k in ('brick', 'chow', 'join', 'pcc', 'plaster')}
        t25, t24 = totals(qty, RATES25), totals(qty, RATES24)
        boq['qto6'][str(r)] = {'scale': round(scale, 6), 'scale_src': scale_src, 'walls_merged': len(merged),
            'counts_det': {'walls': len(merged), 'doors': nd, 'windows': nw, 'columns': nc},
            'counts_ref': {'walls': ref['walls'], 'doors': ref['doors'], 'windows': ref['wins'], 'columns': ref['cols']},
            'geometry': {'cl_ft': round(geo['cl'], 2), 'floor_sqft': round(geo['floor'], 2), 'shape': geo['shape'],
                         'cl_ref': ref['cl'], 'floor_ref': ref['floor']},
            'qty': {k: round(v, 4) for k, v in qty.items()},
            'ref_qty': {k: ref[k] for k in ('brick', 'chow', 'join', 'pcc', 'plaster')},
            'total25': round(t25, 2), 'total24': round(t24, 2), 'ref_total25': round(ref['total25'], 2),
            'ref_total24': ref['total24'], 'item_err_pct': errs,
            'total_err25_pct': round((t25-ref['total25'])/ref['total25']*100, 2),
            'total_err24_pct': round((t24-ref['total24'])/ref['total24']*100, 2)}
    # ---- Revit BOQ ----
    # Primary: raw thickness scale (corr=1). The QTO-derived corr is rendering-specific
    # (median true/thickness = 1.008 on Revit GT validation vs 1.08 on QTO) and does NOT
    # transfer to the Revit rendering, which has no printed dimensions to calibrate from.
    # Sensitivity (QTO corr applied) is computed as well and reported separately.
    def revit_boq(corr_r):
        out = {}
        for i in range(1, 101):
            rid = f'RT{i:03d}'; im = by_id[rid]
            q = json.loads((BASE/'quantities'/f'{rid}.json').read_text())
            ref_items = {'brick': None, 'chow': None, 'join': None, 'pcc': None, 'plaster': None}
            _map = {'brickwork': 'brick', 'chowkat': 'chow', 'joinery': 'join', 'pcc': 'pcc', 'plaster': 'plaster'}
            for it in q['items']:
                ref_items[_map[it['item']]] = it['quantity']
            walls = [{'box': d['box_px'], 'short_px': min(d['box_px'][2]-d['box_px'][0], d['box_px'][3]-d['box_px'][1])}
                     for d in im['detections'] if d['class'] == 'Wall']
            walls = [w for w in walls if w['short_px'] >= 5]
            s_th = T/statistics.median([w['short_px'] for w in walls]) if walls else None
            scale = s_th*corr_r if s_th else None
            merged = merge_walls([{'box': list(w['box'])} for w in walls])
            if scale is None or not merged:
                out[rid] = {'status': 'failed', 'reason': 'no usable wall detections'}; continue
            cl = sum(max(w['box'][2]-w['box'][0], w['box'][3]-w['box'][1]) for w in merged)*scale - len(merged)*T
            ec, (x0, x1, y0, y1) = empty_corners(merged)
            is_L = len(ec) == 1
            floor = (x1-x0)*scale*(y1-y0)*scale
            if is_L:
                vx = [w for w in merged if (w['box'][2]-w['box'][0]) < (w['box'][3]-w['box'][1])]
                hx = [w for w in merged if (w['box'][2]-w['box'][0]) >= (w['box'][3]-w['box'][1])]
                iv = [w for w in vx if x0+40 < (w['box'][0]+w['box'][2])/2 < x1-40]
                ih = [w for w in hx if y0+40 < (w['box'][1]+w['box'][3])/2 < y1-40]
                if iv and ih:
                    cx = max(w['box'][2] for w in iv); cy = max(w['box'][3] for w in ih)
                    nw_ = (x1-cx)*scale; nh = (cy-y0)*scale
                    if nw_ < 5 or nh < 5: nh = (y1-cy)*scale
                    floor -= nw_*nh
            nt = count_tends(merged, scale)
            nd = sum(1 for d in im['detections'] if d['class'] == 'Door')
            nw = sum(1 for d in im['detections'] if d['class'] == 'Window')
            nc = sum(1 for d in im['detections'] if d['class'] == 'Column')
            op = nd*DOOR[0]*DOOR[1] + nw*WIN[0]*WIN[1]
            qty = {'brick': (cl*H*T - op*T - 2.8125*nt)/CFT,
                   'chow': (nd*(2*DOOR[1]+DOOR[0]) + nw*(2*WIN[1]+2*WIN[0]))/FTM,
                   'join': op/SFT, 'pcc': (floor*(4.0/12))/CFT,
                   'plaster': ((cl*H*2 - op*2)/SFT)}
            t25 = totals(qty, RATES25)
            errs = {k: round((qty[k]-ref_items[k])/ref_items[k]*100, 2) if ref_items[k] else (None if qty[k] == 0 else float('inf'))
                    for k in ('brick', 'chow', 'join', 'pcc', 'plaster')}
            out[rid] = {'status': 'ok', 'scale': round(scale, 6), 'scale_th': round(s_th, 6),
                'walls_raw': len(walls), 'walls_merged': len(merged), 'shape_L': is_L, 'n_tends': nt,
                'counts_det': {'walls': len(merged), 'doors': nd, 'windows': nw, 'columns': nc},
                'counts_ref': {'walls': sum(1 for g in gt_revit[rid] if g[0] == 'Wall'),
                               'doors': q['inputs']['n_doors'], 'windows': q['inputs']['n_windows'], 'columns': q['inputs']['n_columns']},
                'geometry': {'cl_ft': round(cl, 2), 'cl_ref': q['inputs']['centreline_wall_length_ft'],
                             'floor_sqft': round(floor, 2), 'floor_ref': q['inputs']['floor_area_sqft']},
                'qty': {k: round(v, 4) for k, v in qty.items()},
                'ref_qty': ref_items, 'total25': round(t25, 2), 'ref_total25': q['total_rs'],
                'item_err_pct': errs, 'total_err_pct': round((t25-q['total_rs'])/q['total_rs']*100, 2)}
        return out
    boq['revit100'] = revit_boq(1.0)
    boq['revit100_qto_corr_sensitivity'] = revit_boq(corr)
    (HERE/f'{tag}_boq.json').write_text(json.dumps(boq, indent=2))
    # ---- print summary ----
    def agg_boq(rooms):
        ok = [r for r in rooms.values() if r.get('total_err_pct') is not None or r.get('total_err25_pct') is not None]
        return ok
    q6 = list(boq['qto6'].values())
    r100 = [v for v in boq['revit100'].values() if v.get('status') == 'ok']
    print(f"== {tag} detection ==")
    for split, s in det_scores.items():
        o = s['overall']
        print(f"{split}: mAP50 {o['mAP50']} mAP50-95 {o['mAP50_95']} P {o['precision']} R {o['recall']} GT {s['n_gt']} pred {s['n_pred']}")
        for c, v in s['per_class'].items():
            print(f"  {c}: AP50 {v['ap50']} AP50-95 {v['ap50_95']} P {v['precision']} R {v['recall']} F1 {v['f1']} TP {v['tp']} FP {v['fp']} FN {v['fn']}")
    print(f"== {tag} BOQ (QTO corr {corr:.4f}; Revit primary uses raw thickness scale) ==")
    r100s = [v for v in boq['revit100_qto_corr_sensitivity'].values() if v.get('status') == 'ok']
    for label, rooms, key in (('QTO6-2025', q6, 'total_err25_pct'), ('QTO6-2024', q6, 'total_err24_pct'),
                              ('Revit100', r100, 'total_err_pct'),
                              ('Revit100-QTOcorr-sensitivity', r100s, 'total_err_pct')):
        errs = [r[key] for r in rooms]
        mape = {it: round(statistics.mean(abs(r['item_err_pct'][it]) for r in rooms if r['item_err_pct'][it] is not None and abs(r['item_err_pct'][it]) != float('inf')), 2) for it in ('brick', 'chow', 'join', 'pcc', 'plaster')}
        print(f"{label}: mean abs total err {statistics.mean(abs(e) for e in errs):.2f}% cost acc {100-statistics.mean(abs(e) for e in errs):.2f}% "
              f"mean signed {statistics.mean(errs):.2f}% rooms {len(rooms)} per-item MAPE {mape}")

if __name__ == '__main__':
    main()
