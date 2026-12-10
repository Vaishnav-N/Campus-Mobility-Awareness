"""Download the Roboflow "E-Scooter, Human, Helmet" dataset in YOLO format."""
import os
from collections import Counter
from pathlib import Path

import yaml
from roboflow import Roboflow

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "datasets" / "escooter_roboflow"

key = os.environ.get("ROBOFLOW_API_KEY")
if not key:
    key_file = ROOT / "roboflow_key.txt"
    key = key_file.read_text().strip() if key_file.exists() else None
if not key:
    raise SystemExit("No Roboflow key found: put it in roboflow_key.txt or set ROBOFLOW_API_KEY.")

rf = Roboflow(api_key=key)
project = rf.workspace("dndqodqksgmailcom").project("e-scooter-human-helmet")
project.version(1).download("yolov11", location=str(DEST))

cfg = yaml.safe_load((DEST / "data.yaml").read_text())
names = cfg["names"]
print("Classes:", names)
for split in ("train", "valid", "test"):
    labels = list((DEST / split / "labels").glob("*.txt"))
    counts = Counter()
    for f in labels:
        for line in f.read_text().splitlines():
            if line.strip():
                counts[names[int(line.split()[0])]] += 1
    print(split, len(labels), "images", dict(counts))
