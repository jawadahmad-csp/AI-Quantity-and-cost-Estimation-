"""Build the 5-fold cross-validation datasets for the research redo.

5 folds over the 44 real QTO images. For each fold k (0-4):
  train = 100 computer-generated white images (stratified sample across the
          9 plan types of the fixed 1,000-set, seed 42, SAME 100 for all
          folds) + the 35 real images NOT in fold k.
  valid = fold k's real images (held out).
  test  = fold k's real images (same as valid).

Why 100 white-only synthetic (not the full 1,000 white+dark): 5 folds at the
full 1,000-set scale would need ~27 hours of GPU time. The CV measures
real-image variability (is the test-6 result a fluke of 6 images?), and the
synthetic scale is secondary. The main run-2 result uses the full
1,000-set (white+dark); the CV uses the same recipe otherwise (YOLOv8s,
60 epochs, seed 42, imgsz 640, batch 8). Documented in redo-results.md.

Sources (read-only, never modified):
  synth 1000: ...\\synthetic\\synth_1000\\images\\white + labels + manifest.json
  real 4-class: ...\\qto_yolo_4cls\\qto_yolo_4cls\\{images,labels}\\{train,valid,test}
Output: train_data_cv0 .. train_data_cv4 (each with images/labels/{train,valid,test}
  + data.yaml + build_manifest.json). Class order: 0 Column, 1 Door, 2 Wall, 3 Window.
No Beam anywhere.
"""
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

REDO = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
SYNTH_WHITE = REDO / r"synthetic\synth_1000\images\white"
SYNTH_LBL = REDO / r"synthetic\synth_1000\labels"
SYNTH_MAN = REDO / r"synthetic\synth_1000\manifest.json"
REAL = REDO / r"qto_yolo_4cls\qto_yolo_4cls"
NAMES = ['Column', 'Door', 'Wall', 'Window']
N_FOLDS = 5
N_SYNTH = 100
SEED = 42


def count_labels(label_files):
    counts = {n: 0 for n in NAMES}
    total = 0
    for f in label_files:
        for line in f.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            cls = int(line.split()[0])
            assert 0 <= cls <= 3, f"class id out of range in {f}: {line}"
            counts[NAMES[cls]] += 1
            total += 1
    return counts, total


def copy_pair(img, lbl, dst_img_dir, dst_lbl_dir):
    shutil.copy2(img, dst_img_dir / img.name)
    shutil.copy2(lbl, dst_lbl_dir / lbl.name)


def main():
    for src in (SYNTH_WHITE, SYNTH_LBL, SYNTH_MAN, REAL):
        assert src.exists(), f"missing source: {src}"
    rng = random.Random(SEED)
    # --- Sample 100 synthetic plans, stratified by plan type (seed 42). ---
    man = json.loads(SYNTH_MAN.read_text())
    by_type = defaultdict(list)
    for p in man['plans']:
        by_type[p['type']].append(p['plan_id'])
    # Proportional counts (sum 100): floor_plan 20, single_rect 12,
    # multi_room 12, L_shape 10, U_shape 10, courtyard 10, irregular 10,
    # T_shape 8, commercial_hall 8.
    want = {'floor_plan': 20, 'single_rect': 12, 'multi_room': 12,
            'L_shape': 10, 'U_shape': 10, 'courtyard': 10, 'irregular': 10,
            'T_shape': 8, 'commercial_hall': 8}
    synth_ids = []
    for t, n in want.items():
        ids = sorted(by_type[t])
        assert len(ids) >= n, f"not enough {t} plans: {len(ids)} < {n}"
        synth_ids.extend(rng.sample(ids, n))
    assert len(synth_ids) == N_SYNTH
    synth_ids = sorted(synth_ids)
    # --- Collect all 44 real images + labels. ---
    real = []  # (image_path, label_path)
    for split in ('train', 'valid', 'test'):
        for img in sorted((REAL / 'images' / split).glob('*.png')):
            lbl = REAL / 'labels' / split / (img.stem + '.txt')
            assert lbl.exists(), f"missing real label {lbl}"
            real.append((img, lbl))
    assert len(real) == 44, f"expected 44 real images, got {len(real)}"
    rng.shuffle(real)
    folds = [real[i::N_FOLDS] for i in range(N_FOLDS)]
    print('fold sizes:', [len(f) for f in folds])
    print('synth sample types:', dict(Counter(
        next(p['type'] for p in man['plans'] if p['plan_id'] == s)
        for s in synth_ids)))
    # --- Build one dataset per fold. ---
    for k in range(N_FOLDS):
        out = REDO / f"train_data_cv{k}"
        if out.exists():
            shutil.rmtree(out)
        held = folds[k]
        rest = [r for j, f in enumerate(folds) if j != k for r in f]
        assert len(held) + len(rest) == 44
        train_img = out / 'images' / 'train'
        train_lbl = out / 'labels' / 'train'
        train_img.mkdir(parents=True, exist_ok=True)
        train_lbl.mkdir(parents=True, exist_ok=True)
        for pid in synth_ids:
            img = SYNTH_WHITE / (pid + '.png')
            lbl = SYNTH_LBL / (pid + '.txt')
            assert img.exists() and lbl.exists(), f"missing synth {pid}"
            copy_pair(img, lbl, train_img, train_lbl)
        for img, lbl in rest:
            copy_pair(img, lbl, train_img, train_lbl)
        counts, total = count_labels(sorted(train_lbl.glob('*.txt')))
        manifest = {'sources': {'synth_white': str(SYNTH_WHITE), 'real': str(REAL)},
                    'classes': NAMES, 'fold': k, 'n_folds': N_FOLDS,
                    'synth_sample': synth_ids,
                    'held_out': sorted(p.stem for p, _ in held),
                    'splits': {'train': {'images': N_SYNTH + len(rest), 'labels': total,
                                         'per_class': counts,
                                         'note': f'100 synth-white + {len(rest)} real (folds != {k})'}}}
        for split, imgs in (('valid', held), ('test', held)):
            d_img = out / 'images' / split
            d_lbl = out / 'labels' / split
            d_img.mkdir(parents=True, exist_ok=True)
            d_lbl.mkdir(parents=True, exist_ok=True)
            for img, lbl in imgs:
                copy_pair(img, lbl, d_img, d_lbl)
            c, t = count_labels(sorted(d_lbl.glob('*.txt')))
            manifest['splits'][split] = {'images': len(imgs), 'labels': t,
                                         'per_class': c}
        manifest['splits']['test']['note'] = f'CV fold {k} held-out real images'
        (out / 'data.yaml').write_text(
            "path: " + str(out).replace('\\', '/') + "\n"
            "train: images/train\nval: images/valid\ntest: images/test\n"
            "nc: 4\nnames: ['Column', 'Door', 'Wall', 'Window']\n")
        (out / 'build_manifest.json').write_text(json.dumps(manifest, indent=2))
        print(f"fold {k}: train {N_SYNTH + len(rest)} images / {total} labels; "
              f"held-out {len(held)} images; BUILD_OK")
    print('CV_BUILD_OK')


if __name__ == '__main__':
    main()
