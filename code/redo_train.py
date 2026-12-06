"""Fresh YOLO training for the research redo (own code; EviQTO recipe adapted
to the redo protocol). Run on rat with py -3.12 (the vendored torch is cp312;
system python 3.10.9 cannot load it).

Usage: python redo_train.py <model> [epochs] [tag]
  model: yolov8s | yolov8n | yolo11s   (yolov8s is the primary; yolo11s is a
  comparison run only)
  tag: optional dataset/run tag. Empty = the main dataset (train_data,
  synth100-white + real-train30) and run dir runs/<model>. A tag (e.g.
  'dark') uses train_data_<tag> and run dir runs/<model>_<tag> — used for
  the dark-inclusive cost run (train_data_dark: white+dark synth + real-train).

Redo protocol (differs from EviQTO where noted):
  seed 42 (EviQTO 20260922); imgsz 640 (EviQTO 1280); epochs 60; batch 8,
  nbs 8 (EviQTO batch 2, nbs 4); AdamW lr0 0.001, lrf 0.01, cosine, momentum
  0.9, weight_decay 0.0005, warmup_epochs 1.0, warmup_bias_lr 0.0; freeze 0;
  FP32 (amp False, half False); rect False (EviQTO True); deterministic True;
  augmentation ON in training only (YOLO defaults: mosaic 1.0, fliplr 0.5,
  flipud 0.0, translate 0.1, scale 0.5, degrees 0, shear 0, perspective 0,
  mixup 0, copy_paste 0, hsv defaults, erasing 0.4); workers 0; save_period 20;
  val on real-valid-8 at the end (default conf, full PR curve).

Data: Desktop redo folder train_data (130 train = 100 synth-white + 30
real-train; val 8 real-valid; test 6 locked, never used in training), or
train_data_<tag> when a tag is given (e.g. train_data_dark for the
dark-inclusive cost run).
Output: runs/<model>/ (or runs/<model>_<tag>/) with config, console log,
training history, weights.
"""
import sys

sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
from yolo_runtime import configure, ROOT

configure()
import json
import time
import sys as _sys
import hashlib
import contextlib
from pathlib import Path
import torch
from ultralytics import YOLO, settings
from ultralytics.utils import LOGGER

settings.update({'sync': False, 'hub': False, 'wandb': False, 'mlflow': False,
                 'comet': False, 'clearml': False, 'dvc': False, 'neptune': False,
                 'tensorboard': False})

REDO = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
RUNS = REDO / "runs"


@contextlib.contextmanager
def capture(path):
    with path.open('w', encoding='utf-8') as log:
        streams = [(h, h.stream) for h in LOGGER.handlers if hasattr(h, 'setStream')]
        for h, _ in streams:
            h.setStream(log)
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                yield
        finally:
            for h, stream in streams:
                h.setStream(stream)


def main():
    name = _sys.argv[1]
    assert name in ['yolov8n', 'yolov8s', 'yolo11s'], f"unknown model {name}"
    epochs = int(_sys.argv[2]) if len(_sys.argv) > 2 else 60
    tag = _sys.argv[3] if len(_sys.argv) > 3 else ''
    data_dir = REDO / (f"train_data_{tag}" if tag else "train_data")
    run_dir = RUNS / (f"{name}_{tag}" if tag else name)
    assert torch.cuda.is_available(), 'CUDA runtime unavailable'
    pre = json.loads((REDO / 'gpu_preflight_640.json').read_text())
    assert all(x['fp32_forward_backward'] and x.get('batch') == 8 for x in pre['checks']), \
        'preflight did not pass at batch 8'
    out = run_dir
    assert not out.exists(), f"run dir already exists: {out} (refusing to overwrite)"
    out.mkdir(parents=True)
    weights = ROOT / '07_MODELS/pretrained/yolo' / f'{name}.pt'
    manifest = json.loads((data_dir / 'build_manifest.json').read_text())
    config = {
        'model': name,
        'weights_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
        'dataset_manifest_sha256': hashlib.sha256(
            (data_dir / 'build_manifest.json').read_bytes()).hexdigest(),
        'dataset': manifest,
        'dataset_dir': str(data_dir),
        'tag': tag,
        'epochs': epochs, 'imgsz': 640, 'batch': 8, 'nominal_batch_size': 8,
        'pretrained': True, 'backbone_freeze': False,
        'primary_checkpoint': 'last.pt after fixed epochs',
        'test_used': False,
        'scope': (f"Redo run 1{' (' + tag + ')' if tag else ''}: "
                  f"{manifest['splits']['train']['note']}, 4 classes, seed 42. "
                  'Test set (locked 6) NOT used in training or validation.'),
        'gpu': pre['gpu'],
        'software': {'torch': torch.__version__, 'ultralytics': '8.3.203'},
    }
    (out / 'comparison_config.json').write_text(json.dumps(config, indent=2))
    (out / 'executed_script.py').write_bytes(Path(__file__).read_bytes())
    (out / 'runtime_snapshot.py').write_bytes(
        (Path(__file__).parent / 'yolo_runtime.py').read_bytes()
        if (Path(__file__).parent / 'yolo_runtime.py').exists()
        else (ROOT / '10_CODE/eviqto/yolo_runtime.py').read_bytes())
    stdout = _sys.stdout
    state = {'updates': 0}
    start = time.time()
    history = []

    def train_start(trainer):
        state['trainable_parameters'] = sum(
            p.numel() for p in trainer.model.parameters() if p.requires_grad)
        state['frozen_parameters'] = [n for n, p in trainer.model.named_parameters()
                                      if not p.requires_grad]

        def counted(*args, **kwargs):
            state['updates'] += 1
        trainer.optimizer.register_step_post_hook(counted)

    def epoch_end(trainer):
        row = {'epoch': trainer.epoch + 1, 'updates': state['updates'],
               'seconds': time.time() - start,
               'loss': [float(v) for v in trainer.tloss.detach().cpu().flatten()],
               'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20}
        history.append(row)
        (out / 'progress.json').write_text(json.dumps(row))
        (out / 'training_history.json').write_text(json.dumps(history, indent=2))
        if row['epoch'] % 5 == 0 or row['epoch'] == 1:
            # Print to the original stdout for live monitoring, but NEVER let
            # a dead SSH session kill the training (run 1 died after epoch 60
            # because this print hit a broken pipe when the SSH tunnel died).
            # Progress is already safe in progress.json / training_history.json.
            try:
                print(json.dumps({'model': name, **row}), file=stdout, flush=True)
            except (BrokenPipeError, OSError):
                pass

    torch.set_num_threads(4)
    model = YOLO(str(weights))
    model.add_callback('on_train_start', train_start)
    model.add_callback('on_train_epoch_end', epoch_end)
    with capture(out / 'console.log'):
        model.train(data=str(data_dir / 'data.yaml'), epochs=epochs, patience=0,
                    imgsz=640, batch=8, nbs=8, device=0, workers=0, pretrained=True,
                    freeze=0, amp=False, half=False, optimizer='AdamW', lr0=.001,
                    lrf=.01, momentum=.9, weight_decay=.0005, warmup_epochs=1.0,
                    warmup_bias_lr=0.0, cos_lr=True, seed=42, deterministic=True,
                    rect=False, cache=False, mosaic=1.0, mixup=0., copy_paste=0.,
                    close_mosaic=0, degrees=0., translate=.1, scale=.5, shear=0.,
                    perspective=0., flipud=0., fliplr=.5, hsv_h=.015, hsv_s=.7,
                    hsv_v=.4, multi_scale=False, plots=False, val=True, save=True,
                    save_period=20, conf=.01, iou=.5, max_det=400,
                    project=str(out), name='training', exist_ok=False, verbose=False)
    training_seconds = time.time() - start
    (out / 'training_state.json').write_text(
        json.dumps({'training_seconds': training_seconds, **state}))
    checkpoint = out / 'training' / 'weights' / 'last.pt'
    assert checkpoint.exists() and len(history) == epochs, \
        f"training incomplete: checkpoint={checkpoint.exists()} epochs={len(history)}"
    # Final validation on real-valid-8 (default conf: full PR curve for mAP).
    final = YOLO(str(checkpoint))
    with capture(out / 'final_validation.log'):
        val = final.val(data=str(data_dir / 'data.yaml'), split='val', imgsz=640,
                        batch=1, device=0, workers=0, half=False, max_det=400,
                        plots=False, save_json=False, project=str(out),
                        name='final_validation', verbose=False)
    result = {'model': name, 'primary_checkpoint': str(checkpoint.relative_to(REDO)),
              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'training_seconds': training_seconds,
              'total_seconds': time.time() - start, 'epochs': epochs, **state,
              'ultralytics_final_validation': {k: float(v) for k, v in
                                               val.results_dict.items()},
              'test_used': False}
    (out / 'results.json').write_text(json.dumps(result, indent=2))
    # Final print for live monitoring — never let a dead SSH session kill the
    # run after the results are already safe in results.json.
    try:
        print(json.dumps(result), flush=True)
    except (BrokenPipeError, OSError):
        pass


if __name__ == '__main__':
    main()
