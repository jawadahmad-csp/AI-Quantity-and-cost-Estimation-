"""Run the 5-fold cross-validation (YOLOv8s, one training per fold).

Usage: python redo_run_cv.py
  For each fold k (0-4): runs `py -3.12 redo_train.py yolov8s 60 cv{k}`
  (tag cv{k} -> train_data_cv{k} and run dir runs/yolov8s_cv{k}).
  Then collects each fold's final-validation mAP@50 (real-valid-8 = the
  held-out fold) from runs/yolov8s_cv{k}/results.json and writes
  eval/cv_results.json with the mean mAP@50 across folds.

Run on rat with py -3.12, ONLY when the GPU is free (no other training
running — the P1000 is 4 GB). Each fold is ~24 min (135 train images);
5 folds ~2 hours. Run as a background process; it is broken-pipe safe
(redo_train.py wraps its prints). Writes eval/cv_results.json at the end
(and after each fold, so a partial result survives an interruption).
"""
import json
import subprocess
import sys
from pathlib import Path

REDO = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
PY = sys.executable  # py -3.12
N_FOLDS = 5


def main():
    out = {'folds': {}, 'model': 'yolov8s', 'epochs': 60, 'seed': 42,
           'imgsz': 640, 'note': '5-fold CV over the 44 real images; each fold '
           'trains on 100 synth-white + the other 35 real images and validates '
           'on the held-out fold.'}
    for k in range(N_FOLDS):
        tag = f'cv{k}'
        data_dir = REDO / f'train_data_{tag}'
        run_dir = REDO / 'runs' / f'yolov8s_{tag}'
        assert data_dir.exists(), f"missing fold dataset: {data_dir}"
        if run_dir.exists():
            print(f"fold {k}: run dir exists, skipping training (reuse results.json)")
        else:
            print(f"fold {k}: training yolov8s 60 {tag} ...", flush=True)
            r = subprocess.run([PY, str(REDO / 'redo_train.py'), 'yolov8s', '60', tag],
                               cwd=str(REDO))
            if r.returncode != 0:
                print(f"fold {k}: TRAINING FAILED (exit {r.returncode})", flush=True)
                out['folds'][str(k)] = {'error': f'training exit {r.returncode}'}
                (REDO / 'eval' / 'cv_results.json').write_text(json.dumps(out, indent=2))
                continue
        res = json.loads((run_dir / 'results.json').read_text())
        val = res['ultralytics_final_validation']
        out['folds'][str(k)] = {
            'run_dir': str(run_dir.relative_to(REDO)),
            'checkpoint': res['primary_checkpoint'],
            'training_seconds': res['training_seconds'],
            'map50': val.get('metrics/mAP50(B)'),
            'map50_95': val.get('metrics/mAP50-95(B)'),
            'precision': val.get('metrics/precision(B)'),
            'recall': val.get('metrics/recall(B)') }
        print(f"fold {k}: mAP@50 = {out['folds'][str(k)]['map50']}", flush=True)
        (REDO / 'eval' / 'cv_results.json').write_text(json.dumps(out, indent=2))
    maps = [v['map50'] for v in out['folds'].values()
            if isinstance(v, dict) and v.get('map50') is not None]
    if maps:
        out['mean_map50'] = round(sum(maps) / len(maps), 4)
        out['min_map50'] = round(min(maps), 4)
        out['max_map50'] = round(max(maps), 4)
        out['n_folds_done'] = len(maps)
    (REDO / 'eval' / 'cv_results.json').write_text(json.dumps(out, indent=2))
    print(json.dumps({'mean_map50': out.get('mean_map50'),
                      'n_folds_done': out.get('n_folds_done')}), flush=True)


if __name__ == '__main__':
    main()
