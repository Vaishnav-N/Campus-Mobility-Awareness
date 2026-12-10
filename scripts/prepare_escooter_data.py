"""Build the e-scooter training data from two sources, and a road-user test set for the pretrained detector.

ScooterDet (LabelMe JSON, parked scooters) is converted to YOLO format and split by blocks of frames.
Three Roboflow sets are reduced to their e-scooter class: "E-Scooter, Human, Helmet" and
"electric scooters images" (ridden scooters), and "electric_scooter" by ETG (parked scooters).
"""
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
SD_SRC = DATASETS / "scooterdet"
SD_DST = DATASETS / "scooterdet_yolo"        # e-scooter boxes only
SD_COCO = DATASETS / "scooterdet_coco"       # test split with COCO class ids, to score the pretrained detector
RF_SRC = DATASETS / "escooter_roboflow"
RF_DST = DATASETS / "escooter_roboflow_1cls"  # e-scooter boxes only
PK_SRC = DATASETS / "escooter_parked_roboflow"
PK_DST = DATASETS / "escooter_parked_1cls"    # e-scooter boxes only
R2_SRC = DATASETS / "escooter_extra1"
R2_DST = DATASETS / "escooter_riders2_1cls"   # e-scooter boxes only

COCO_IDS = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
BLOCK = 30   # consecutive frames kept together, so near-identical frames never straddle two splits
SEED = 0


def frame_number(path):
    return int(path.stem.split("_")[1])


def labelme_boxes(label_file):
    d = json.loads(label_file.read_text())
    w, h = d["imageWidth"], d["imageHeight"]
    out = []
    for s in d["shapes"]:
        xs, ys = [p[0] for p in s["points"]], [p[1] for p in s["points"]]
        x1, x2 = max(0, min(xs)), min(w, max(xs))
        y1, y2 = max(0, min(ys)), min(h, max(ys))
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            out.append((s["label"], (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h))
    return out


def prepare_scooterdet():
    labels = sorted((SD_SRC / "labels").glob("*.json"), key=frame_number)
    data = {f: labelme_boxes(f) for f in labels}
    blocks = [labels[i:i + BLOCK] for i in range(0, len(labels), BLOCK)]

    def scooters(block):
        return sum(1 for f in block for b in data[f] if b[0] == "scooter")

    with_scooter = sorted((b for b in blocks if scooters(b)), key=scooters, reverse=True)
    without = [b for b in blocks if not scooters(b)]
    split_of = {}
    pattern = ["train", "test", "val", "train", "train", "test", "val", "train"]
    for i, block in enumerate(with_scooter):
        for f in block:
            split_of[f] = pattern[i % len(pattern)]
    random.Random(SEED).shuffle(without)
    for i, block in enumerate(without):
        split = "train" if i < 0.70 * len(without) else "val" if i < 0.85 * len(without) else "test"
        for f in block:
            split_of[f] = split

    counts = defaultdict(Counter)
    for f, split in split_of.items():
        img = SD_SRC / "images" / (f.stem + ".jpg")
        (SD_DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (SD_DST / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, SD_DST / "images" / split / img.name)
        lines = [f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in data[f] if c == "scooter"]
        (SD_DST / "labels" / split / (f.stem + ".txt")).write_text("\n".join(lines))
        counts[split]["images"] += 1
        counts[split]["e-scooter boxes"] += len(lines)
        if split == "test":
            (SD_COCO / "images" / "test").mkdir(parents=True, exist_ok=True)
            (SD_COCO / "labels" / "test").mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, SD_COCO / "images" / "test" / img.name)
            lines = [f"{COCO_IDS[c]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in data[f] if c in COCO_IDS]
            (SD_COCO / "labels" / "test" / (f.stem + ".txt")).write_text("\n".join(lines))
            for c, *_ in data[f]:
                if c in COCO_IDS:
                    counts["road users in test"][c] += 1
    return counts


def prepare_roboflow(src, dst, class_name):
    names = yaml.safe_load((src / "data.yaml").read_text())["names"]
    scooter_id = str(names.index(class_name))
    counts = defaultdict(Counter)
    for split in ("train", "valid", "test"):
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)
        for img in (src / split / "images").iterdir():
            label = src / split / "labels" / (img.stem + ".txt")
            rows = [ln.split() for ln in label.read_text().splitlines() if ln.strip()] if label.exists() else []
            lines = [" ".join(["0"] + r[1:5]) for r in rows if r[0] == scooter_id]
            shutil.copy2(img, dst / split / "images" / img.name)
            (dst / split / "labels" / (img.stem + ".txt")).write_text("\n".join(lines))
            counts[split]["images"] += 1
            counts[split]["e-scooter boxes"] += len(lines)
    return counts


def write_yaml(path, train, val, test):
    path.write_text(yaml.safe_dump({"path": DATASETS.as_posix(), "train": train, "val": val, "test": test,
                                    "names": {0: "e-scooter"}}, sort_keys=False))


def main():
    sd = prepare_scooterdet()
    rf = prepare_roboflow(RF_SRC, RF_DST, "escooter")
    pk = prepare_roboflow(PK_SRC, PK_DST, "electricscooter")
    r2 = prepare_roboflow(R2_SRC, R2_DST, "e-scooters rider")

    sd_dirs = {s: f"scooterdet_yolo/images/{s}" for s in ("train", "val", "test")}
    rf_dirs = {s: f"escooter_roboflow_1cls/{d}/images" for s, d in (("train", "train"), ("val", "valid"), ("test", "test"))}
    pk_dirs = {s: f"escooter_parked_1cls/{d}/images" for s, d in (("train", "train"), ("val", "valid"), ("test", "test"))}
    r2_dirs = {s: f"escooter_riders2_1cls/{d}/images" for s, d in (("train", "train"), ("val", "valid"), ("test", "test"))}
    sources = (sd_dirs, rf_dirs, pk_dirs, r2_dirs)
    write_yaml(DATASETS / "escooter_combined.yaml", *([d[s] for d in sources] for s in ("train", "val", "test")))
    write_yaml(DATASETS / "escooter_test_scooterdet.yaml", sd_dirs["train"], sd_dirs["val"], sd_dirs["test"])
    write_yaml(DATASETS / "escooter_test_ridden.yaml", rf_dirs["train"], rf_dirs["val"], rf_dirs["test"])
    write_yaml(DATASETS / "escooter_test_parked.yaml", pk_dirs["train"], pk_dirs["val"], pk_dirs["test"])
    write_yaml(DATASETS / "escooter_test_ridden2.yaml", r2_dirs["train"], r2_dirs["val"], r2_dirs["test"])

    print("ScooterDet (parked scooters, street view)")
    for split in ("train", "val", "test"):
        print(f"  {split:<6}{sd[split]['images']:>6} images {sd[split]['e-scooter boxes']:>6} e-scooter boxes")
    print("  road users in the test split:", dict(sd["road users in test"]))
    for title, counts in (("Roboflow E-Scooter, Human, Helmet (ridden scooters)", rf),
                          ("Roboflow electric_scooter, ETG (parked scooters)", pk),
                          ("Roboflow electric scooters images (ridden scooters, US city)", r2)):
        print(title)
        for split in ("train", "valid", "test"):
            print(f"  {split:<6}{counts[split]['images']:>6} images {counts[split]['e-scooter boxes']:>6} e-scooter boxes")


if __name__ == "__main__":
    main()
