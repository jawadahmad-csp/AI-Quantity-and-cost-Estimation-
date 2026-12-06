"""Train Faster R-CNN / Mask R-CNN for the research redo (own code).

Usage: python redo_train_rcnn.py <frcnn|mrcnn> [epochs] [tag]
  frcnn: Faster R-CNN ResNet50-FPN. mrcnn: Mask R-CNN ResNet50-FPN.
  epochs: default 12 (COCO 1x schedule). tag: dataset/run tag (default
    '1000' -> train_data_1000, the same 1,000+30 set as Run 2).
  Run on rat with py -3.12, ONLY when the GPU is free (no other training
  running — the P1000 is 4 GB).

Recipe (the canonical Faster/Mask R-CNN fine-tune, documented so the
comparison is fair): ResNet50-FPN, COCO-pretrained weights loaded from a
local file, 91-class predictor replaced with a 5-way predictor
(background + Column, Door, Wall, Window). The backbone is NOT frozen —
the whole model is fine-tuned (unlike EviQTO's frozen-backbone run, which
crippled it to AP50 20.49%). SGD lr 0.005, momentum 0.9, weight_decay
0.0005, MultiStepLR milestones [8, 11] gamma 0.1, batch 2, seed 42,
min_size 640 / max_size 1024, no augmentation (torchvision detection
training has no built-in augmentation; adding it would complicate the
comparison). Images are the original PNGs (640x640 synthetic, 1920-wide
real); the model's transform resizes them.

Mask R-CNN note: the dataset has NO pixel-level masks, so masks are
derived from the bounding boxes (the mask is the box interior). This is
disclosed in the paper — the reported metric is BOX mAP; the mask head
is not evaluated as segmentation. The box head is what the comparison
measures.

Output: runs/<kind>_<tag>/ with comparison_config.json, console.log,
training_history.json, progress.json, results.json, weights
(final_weights.pt). Final validation on real-valid-8 (COCO mAP via
pycocotools). Test set (locked 6) is NOT used in training or validation.
"""
import sys

sys.path.insert(0, r"E:\Moved-from-Desktop\FYDP Project Data\EviQTO_Project\10_CODE\eviqto")
from yolo_runtime import configure, ROOT

configure()
sys.path.insert(0, str(ROOT / '10_CODE' / 'vendor_coco'))
import json
import time
import sys as _sys
import hashlib
import contextlib
from pathlib import Path
import numpy as np
import torch
from redo_rcnn_common import (REDO, PRETRAINED, NAMES, make_model, load_split,
                              item_to_target, predict_image, coco_map)

RUNS = REDO / "runs"


@contextlib.contextmanager
def capture(path):
    with path.open('w', encoding='utf-8') as log:
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                yield
        finally:
            pass


def main():
    kind = _sys.argv[1]
    assert kind in ('frcnn', 'mrcnn'), f"unknown model {kind}"
    epochs = int(_sys.argv[2]) if len(_sys.argv) > 2 else 12
    tag = _sys.argv[3] if len(_sys.argv) > 3 else '1000'
    data_dir = REDO / (f"train_data_{tag}" if tag else "train_data")
    run_dir = RUNS / f"{kind}_{tag}"
    assert torch.cuda.is_available(), 'CUDA runtime unavailable'
    assert not run_dir.exists(), f"run dir already exists: {run_dir} (refusing to overwrite)"
    run_dir.mkdir(parents=True)
    weights_file = PRETRAINED / ('fasterrcnn_resnet50_fpn_coco-258fb6c6.pth'
                                 if kind == 'frcnn' else
                                 'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth')
    assert weights_file.exists(), f"missing pretrained weights {weights_file}"
    manifest = json.loads((data_dir / 'build_manifest.json').read_text())
    config = {
        'model': 'fasterrcnn_resnet50_fpn' if kind == 'frcnn' else 'maskrcnn_resnet50_fpn',
        'weights_sha256': hashlib.sha256(weights_file.read_bytes()).hexdigest(),
        'dataset_manifest_sha256': hashlib.sha256(
            (data_dir / 'build_manifest.json').read_bytes()).hexdigest(),
        'dataset': manifest,
        'dataset_dir': str(data_dir),
        'tag': tag,
        'epochs': epochs, 'batch': 2, 'seed': 42,
        'min_size': 640, 'max_size': 1024,
        'optimizer': 'SGD lr 0.005 momentum 0.9 weight_decay 0.0005',
        'lr_schedule': 'MultiStepLR milestones [8, 11] gamma 0.1',
        'augmentation': 'none',
        'backbone': 'ResNet50-FPN, COCO-pretrained, NOT frozen (full fine-tune)',
        'mask_note': ('Mask R-CNN masks are derived from bounding boxes '
                      '(no pixel-level masks in the dataset); reported metric '
                      'is box mAP.') if kind == 'mrcnn' else None,
        'primary_checkpoint': 'final_weights.pt after fixed epochs',
        'test_used': False,
        'scope': (f"Redo R-CNN run ({kind}, {tag}): "
                  f"{manifest['splits']['train']['note']}, 4 classes, seed 42. "
                  'Test set (locked 6) NOT used in training or validation.'),
        'gpu': 'Quadro P1000',
        'software': {'torch': torch.__version__},
    }
    (run_dir / 'comparison_config.json').write_text(json.dumps(config, indent=2))
    (run_dir / 'executed_script.py').write_bytes(Path(__file__).read_bytes())
    stdout = _sys.stdout
    device = torch.device('cuda:0')
    torch.manual_seed(42)
    np.random.seed(42)
    train_items = load_split(data_dir, 'train')
    valid_items = load_split(data_dir, 'valid')
    print(f"train {len(train_items)} images, valid {len(valid_items)} images", flush=True)
    model = make_model(kind, weights_file, min_size=640, max_size=1024)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[8, 11], gamma=0.1)
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"parameters: total {n_total}, trainable {n_trainable}", flush=True)
    start = time.time()
    history = []
    updates = 0
    with capture(run_dir / 'console.log'):
        for epoch in range(epochs):
            model.train()
            rng = np.random.default_rng(42 + epoch)
            order = rng.permutation(len(train_items))
            losses = []
            for i in range(0, len(order), 2):
                batch_idx = order[i:i + 2]
                images, targets = [], []
                for j in batch_idx:
                    x, t = item_to_target(train_items[int(j)], kind, device)
                    images.append(x)
                    targets.append(t)
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
                assert torch.isfinite(loss), f"non-finite loss: {loss_dict}"
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 10)
                opt.step()
                updates += 1
                losses.append(float(loss.detach()))
            sched.step()
            row = {'epoch': epoch + 1, 'updates': updates,
                   'seconds': time.time() - start,
                   'loss': float(np.mean(losses)),
                   'peak_gpu_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20}
            history.append(row)
            (run_dir / 'progress.json').write_text(json.dumps(row))
            (run_dir / 'training_history.json').write_text(json.dumps(history, indent=2))
            try:
                print(json.dumps({'model': kind, **row}), file=stdout, flush=True)
            except (BrokenPipeError, OSError):
                pass
            if (epoch + 1) % 6 == 0:
                torch.save(model.state_dict(), run_dir / f'checkpoint-epoch{epoch + 1}.pt')
    training_seconds = time.time() - start
    torch.save(model.state_dict(), run_dir / 'final_weights.pt')
    (run_dir / 'training_state.json').write_text(json.dumps(
        {'training_seconds': training_seconds, 'updates': updates,
         'trainable_parameters': n_trainable, 'total_parameters': n_total}))
    # Final validation on real-valid-8 (COCO mAP, full PR curve).
    pred_by_name = {}
    for it in valid_items:
        pred_by_name[it['name']] = predict_image(
            model, it['image_path'], device, score_thresh=0.01)
    val = coco_map(valid_items, pred_by_name)
    result = {'model': kind, 'primary_checkpoint': str((run_dir / 'final_weights.pt').relative_to(REDO)),
              'checkpoint_sha256': hashlib.sha256((run_dir / 'final_weights.pt').read_bytes()).hexdigest(),
              'training_seconds': training_seconds,
              'total_seconds': time.time() - start, 'epochs': epochs, 'updates': updates,
              'trainable_parameters': n_trainable, 'total_parameters': n_total,
              'ultralytics_final_validation': None,
              'coco_final_validation': val,
              'test_used': False}
    (run_dir / 'results.json').write_text(json.dumps(result, indent=2))
    try:
        print(json.dumps(result), flush=True)
    except (BrokenPipeError, OSError):
        pass


if __name__ == '__main__':
    main()
