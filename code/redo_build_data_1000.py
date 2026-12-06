"""Build the run-2 redo training dataset on rat (fresh redo code).

Run 2: the 1,000 computer-generated set (v3-style, fixed vertical-wall
renderer, 9 plan types) + 30 real-train. White + dark variants, as in run 1b.

Sources (read-only, never modified):
  synth white: ...\\synthetic\\synth_1000\\images\\white + labels
  synth dark:  ...\\synthetic\\synth_1000\\images\\dark  + labels (same label files)
  real 4-class: ...\\qto_yolo_4cls\\qto_yolo_4cls\\{images,labels}\\{train,valid,test}

Output (fresh, in the Desktop redo folder):
  train_data_1000\\images\\{train,valid,test} + labels\\{train,valid,test} + data.yaml
  train = 1000 synth-white + 1000 synth-dark + 30 real-train (2030 images)
          dark images are prefixed 'dark_' so filenames cannot collide.
  val   = 8 real-valid
  test  = 6 real-test (locked test set) — present only so model.val can use
          it; training never sees it.

Verifies per-class label counts against the expected manifest and writes
build_manifest.json. Class order: 0 Column, 1 Door, 2 Wall, 3 Window.
No Beam anywhere.
"""
import json
import shutil
from pathlib import Path

REDO = Path(r"C:\Users\imran\Desktop\FYP-Research-Redo")
SYNTH_WHITE = REDO / r"synthetic\synth_1000\images\white"
SYNTH_DARK = REDO / r"synthetic\synth_1000\images\dark"
SYNTH_LBL = REDO / r"synthetic\synth_1000\labels"
REAL = REDO / r"qto_yolo_4cls\qto_yolo_4cls"
OUT = REDO / "train_data_1000"
NAMES = ['Column', 'Door', 'Wall', 'Window']

# Expected label counts (counted from the 1,000-set label files, verified).
EXPECTED = {
    'synth': {'Column': 13006, 'Door': 3439, 'Wall': 13374, 'Window': 3166},
    'real_train': {'Column': 275, 'Door': 94, 'Wall': 277, 'Window': 138},
    'real_valid': {'Column': 47, 'Door': 27, 'Wall': 50, 'Window': 60},
    'real_test': {'Column': 32, 'Door': 10, 'Wall': 36, 'Window': 11},
}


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


def copy_split(src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir):
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted(src_img_dir.glob('*.png'))
    assert imgs, f"no images in {src_img_dir}"
    for img in imgs:
        lbl = src_lbl_dir / (img.stem + '.txt')
        assert lbl.exists(), f"missing label for {img.name}"
        shutil.copy2(img, dst_img_dir / img.name)
        shutil.copy2(lbl, dst_lbl_dir / lbl.name)
    return imgs


def main():
    for src in (SYNTH_WHITE, SYNTH_DARK, SYNTH_LBL, REAL):
        assert src.exists(), f"missing source: {src}"
    if OUT.exists():
        shutil.rmtree(OUT)
    manifest = {'sources': {'synth_white': str(SYNTH_WHITE),
                            'synth_dark': str(SYNTH_DARK), 'real': str(REAL)},
                'classes': NAMES, 'splits': {}}

    # Train: synth white (1000) + synth dark (1000, prefixed 'dark_') + real train (30).
    train_img = OUT / 'images' / 'train'
    train_lbl = OUT / 'labels' / 'train'
    train_img.mkdir(parents=True, exist_ok=True)
    train_lbl.mkdir(parents=True, exist_ok=True)
    synth_imgs = sorted(SYNTH_WHITE.glob('*.png'))
    assert len(synth_imgs) == 1000, f"expected 1000 synth white images, got {len(synth_imgs)}"
    for img in synth_imgs:
        lbl = SYNTH_LBL / (img.stem + '.txt')
        assert lbl.exists(), f"missing synth label {lbl}"
        shutil.copy2(img, train_img / img.name)
        shutil.copy2(lbl, train_lbl / lbl.name)
    dark_imgs = sorted(SYNTH_DARK.glob('*.png'))
    assert len(dark_imgs) == 1000, f"expected 1000 synth dark images, got {len(dark_imgs)}"
    for img in dark_imgs:
        lbl = SYNTH_LBL / (img.stem + '.txt')
        assert lbl.exists(), f"missing synth label {lbl}"
        shutil.copy2(img, train_img / ('dark_' + img.name))
        shutil.copy2(lbl, train_lbl / ('dark_' + img.stem + '.txt'))
    real_train_imgs = copy_split(REAL / 'images' / 'train', REAL / 'labels' / 'train',
                                 train_img, train_lbl)
    assert len(real_train_imgs) == 30
    counts, total = count_labels(sorted(train_lbl.glob('*.txt')))
    exp = {k: EXPECTED['synth'][k] * 2 + EXPECTED['real_train'][k] for k in NAMES}
    assert counts == exp, f"train label counts {counts} != expected {exp}"
    manifest['splits']['train'] = {'images': 2030, 'labels': total, 'per_class': counts,
                                   'note': '1000 synth-white + 1000 synth-dark + 30 real-train'}

    # Valid: 8 real-valid. Test: 6 real-test (locked set).
    for split, key in (('valid', 'real_valid'), ('test', 'real_test')):
        imgs = copy_split(REAL / 'images' / split, REAL / 'labels' / split,
                          OUT / 'images' / split, OUT / 'labels' / split)
        counts, total = count_labels(sorted((OUT / 'labels' / split).glob('*.txt')))
        assert counts == EXPECTED[key], f"{split} label counts {counts} != {EXPECTED[key]}"
        manifest['splits'][split] = {'images': len(imgs), 'labels': total,
                                     'per_class': counts}
    manifest['splits']['test']['note'] = 'LOCKED test set: Rooms 2, 9, 10, 16, 25, 26'

    (OUT / 'data.yaml').write_text(
        "path: " + str(OUT).replace('\\', '/') + "\n"
        "train: images/train\nval: images/valid\ntest: images/test\n"
        "nc: 4\nnames: ['Column', 'Door', 'Wall', 'Window']\n")
    (OUT / 'build_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print('BUILD_OK')


if __name__ == '__main__':
    main()
