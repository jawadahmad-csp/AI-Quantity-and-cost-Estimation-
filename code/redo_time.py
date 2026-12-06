"""Timed manual-vs-system comparison for the research redo (own code).

Usage: python redo_time.py <model_checkpoint> [room ...]
  model_checkpoint: path to a trained YOLO .pt (the run-2 best.pt, or the
    run-1b dark best.pt). Room numbers default to the locked test-6
    (2 9 10 16 25 26).

Measures the SYSTEM time per room, stage by stage, using the same pipeline
as redo_boq.py (YOLO detection -> EasyOCR dimension reading -> BOQ
computation). The MANUAL time is the thesis figure: 45 min per room
(hand quantity + cost estimation). Reports mean system time per room and
the time reduction % (45 -> system = 96% if the system takes 1.8 min).

Run on rat with py -3.12. Do NOT run while a training job holds the GPU
(the P1000 is 4 GB and training uses ~3.7 GB) — run after training
finishes, or the inference/OCR timings will be distorted by contention.
Writes eval/timing_results.json.
"""
import sys

sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
from yolo_runtime import configure, ROOT

configure()
import json
import sys as _sys
import time
from pathlib import Path
import numpy as np
from ultralytics import YOLO, settings

settings.update({'sync': False, 'hub': False, 'wandb': False, 'mlflow': False,
                 'comet': False, 'clearml': False, 'dvc': False, 'neptune': False,
                 'tensorboard': False})

REDO = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
ROOMS_IMG = Path(r"D:\Desktop\Project Files\1 AI system\Rooms")
MANUAL_MIN_PER_ROOM = 45.0

# Reuse the BOQ pipeline pieces (parse + compute) without re-running its main.
import redo_boq as boq


def main():
    ckpt = _sys.argv[1]
    rooms = [int(x) for x in _sys.argv[2:]] or [2, 9, 10, 16, 25, 26]
    model = YOLO(ckpt)
    import easyocr
    reader = easyocr.Reader(['en'], gpu=True, verbose=False)
    out = {'checkpoint': ckpt, 'manual_min_per_room': MANUAL_MIN_PER_ROOM,
           'rooms': {}}
    totals = []
    for room in rooms:
        img = ROOMS_IMG / f'Room {room}.png'
        assert img.exists(), f"missing Rooms image {img}"
        gt = boq.read_workbook(room)
        # --- detection ---
        t0 = time.time()
        res = model.predict(source=str(img), imgsz=640, device=0, half=False,
                            conf=0.25, iou=0.5, max_det=400, verbose=False)[0]
        t_det = time.time() - t0
        # --- OCR ---
        from PIL import Image as _PILImage
        grey = np.array(_PILImage.open(img).convert('L'))
        t0 = time.time()
        ocr = reader.readtext(grey)
        t_ocr = time.time() - t0
        lines = [t for _, t, _ in ocr]
        # --- BOQ (parse + compute) ---
        t0 = time.time()
        dims, read = boq.parse_ocr_text(lines)
        # Counts from the detection (same merging as redo_boq).
        walls, doors, wins = [], [], []
        for b, c, s in zip(res.boxes.xyxy.cpu().tolist(),
                           res.boxes.cls.cpu().tolist(),
                           res.boxes.conf.cpu().tolist()):
            x1, y1, x2, y2 = b
            d = {'class': boq.NAMES[int(c)], 'score': float(s),
                 'long_px': max(x2 - x1, y2 - y1), 'short_px': min(x2 - x1, y2 - y1),
                 'box': [float(v) for v in b]}
            if int(c) == 2:
                walls.append(d)
            elif int(c) == 1:
                doors.append(d)
            elif int(c) == 3:
                wins.append(d)
        walls = boq._merge_walls(walls)
        counts = {'door': len(doors), 'window': len(wins)}
        if walls and 'wall1' in dims and 'wall2' in dims:
            ls = sorted([d['long_px'] for d in walls], reverse=True)
            if len(ls) >= 2:
                gaps = [(ls[i] - ls[i + 1], i) for i in range(len(ls) - 1)]
                _, split = max(gaps)
                counts['wall1'] = split + 1
                counts['wall2'] = len(ls) - split - 1
            else:
                counts['wall1'] = len(ls)
                counts['wall2'] = 0
        else:
            counts['wall1'] = counts['wall2'] = 0
        if dims.get('chowkat_double'):
            counts['door_double'] = counts['door']
            counts['door_single'] = 0
        else:
            counts['door_single'] = counts['door']
            counts['door_double'] = 0
        needed = ['wall1', 'wall2', 'door', 'window', 'floor']
        missing = [k for k in needed if k not in dims]
        if not missing:
            total, items = boq.compute_boq(dims, counts, gt['has_plaster'])
        t_boq = time.time() - t0
        total_s = t_det + t_ocr + t_boq
        totals.append(total_s)
        out['rooms'][str(room)] = {
            'detection_s': round(t_det, 2), 'ocr_s': round(t_ocr, 2),
            'boq_s': round(t_boq, 3), 'total_s': round(total_s, 2),
            'total_min': round(total_s / 60, 3),
            'ocr_missing_dims': missing}
        try:
            print(json.dumps({'room': room, 'detection_s': round(t_det, 2),
                              'ocr_s': round(t_ocr, 2), 'total_s': round(total_s, 2)}))
        except (BrokenPipeError, OSError):
            pass
    mean_s = sum(totals) / len(totals) if totals else 0.0
    mean_min = mean_s / 60.0
    reduction = (MANUAL_MIN_PER_ROOM - mean_min) / MANUAL_MIN_PER_ROOM * 100
    out['mean_system_s_per_room'] = round(mean_s, 2)
    out['mean_system_min_per_room'] = round(mean_min, 3)
    out['time_reduction_pct'] = round(reduction, 1)
    out['note'] = (f"Manual {MANUAL_MIN_PER_ROOM} min/room (thesis) vs system "
                   f"{mean_min:.3f} min/room = {reduction:.1f}% time reduction. "
                   "45 -> 1.8 min is 96% (NOT '87% faster').")
    (REDO / 'eval' / 'timing_results.json').write_text(json.dumps(out, indent=2))
    try:
        print(json.dumps({'mean_system_min_per_room': round(mean_min, 3),
                          'time_reduction_pct': round(reduction, 1)}))
    except (BrokenPipeError, OSError):
        pass


if __name__ == '__main__':
    main()
