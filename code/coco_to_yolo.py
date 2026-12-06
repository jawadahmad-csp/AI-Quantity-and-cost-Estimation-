#!/usr/bin/env python3
"""Convert the verified QTO COCO export to YOLO format with the LOCKED split.

Source of truth: QTO_Project.coco.zip (44 images, 1,200 annotations,
train 30 / valid 8 / test 6), already verified against the live Roboflow
project read. The Roboflow v5 export download is stuck (progress 1, no zip)
and is NOT used.

COCO category ids: 1=Beam, 2=Column, 3=Door, 4=Wall, 5=Window (0=Components, empty).
YOLO class ids (alphabetical, fixed): 0=Beam, 1=Column, 2=Door, 3=Wall, 4=Window.

Usage: coco_to_yolo.py <coco_unzip_dir> <yolo_out_dir>
Writes images/{train,valid,test} + labels/{train,valid,test} + data.yaml,
and prints a verification table (label lines and per-class counts per split).
"""
import json
import os
import shutil
import sys
from collections import Counter

COCO_TO_YOLO = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
NAMES = ["Beam", "Column", "Door", "Wall", "Window"]


def clean_name(coco_name):
    # 'Room_2_png.rf.IiKEkbXLD6Q4W5ClMnRq.png' -> 'Room_2.png'
    base = coco_name.split("_png.rf.")[0]
    return base + ".png"


def main():
    src, out = sys.argv[1], sys.argv[2]
    totals = Counter()
    for split in ("train", "valid", "test"):
        ann_path = os.path.join(src, split, "_annotations.coco.json")
        d = json.load(open(ann_path))
        img_by_id = {i["id"]: i for i in d["images"]}
        anns_by_img = {}
        for a in d["annotations"]:
            anns_by_img.setdefault(a["image_id"], []).append(a)
        img_dir = os.path.join(out, "images", split)
        lbl_dir = os.path.join(out, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        split_counts = Counter()
        for img_id, img in img_by_id.items():
            name = clean_name(img["file_name"])
            shutil.copy(os.path.join(src, split, img["file_name"]),
                        os.path.join(img_dir, name))
            w, h = img["width"], img["height"]
            lines = []
            for a in anns_by_img.get(img_id, []):
                yid = COCO_TO_YOLO[a["category_id"]]
                x, y, bw, bh = a["bbox"]
                cx = (x + bw / 2) / w
                cy = (y + bh / 2) / h
                lines.append("%d %.6f %.6f %.6f %.6f" % (yid, cx, cy, bw / w, bh / h))
                split_counts[NAMES[yid]] += 1
            with open(os.path.join(lbl_dir, name.replace(".png", ".txt")), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
        print("%s: images=%d label_lines=%d per-class=%s" % (
            split, len(img_by_id), sum(split_counts.values()), dict(split_counts)))
        totals.update(split_counts)
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write("path: .\n")
        f.write("train: images/train\n")
        f.write("val: images/valid\n")
        f.write("test: images/test\n")
        f.write("nc: 5\n")
        f.write("names: ['Beam', 'Column', 'Door', 'Wall', 'Window']\n")
    print("TOTAL label lines:", sum(totals.values()), dict(totals))
    print("data.yaml written to", os.path.join(out, "data.yaml"))


if __name__ == "__main__":
    main()
