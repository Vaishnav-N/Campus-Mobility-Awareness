"""Download any Roboflow Universe dataset in YOLO format: download_roboflow.py <workspace> <project> <folder name>."""
import os
import sys
from collections import Counter
from pathlib import Path

import yaml
from roboflow import Roboflow

ROOT = Path(__file__).resolve().parents[1]
workspace, project_name, folder = sys.argv[1:4]
DEST = ROOT / "datasets" / folder

key = os.environ.get("ROBOFLOW_API_KEY")
if not key:
    key_file = ROOT / "roboflow_key.txt"
    key = key_file.read_text().strip() if key_file.exists() else None
if not key:
    raise SystemExit("No Roboflow key found: put it in roboflow_key.txt or set ROBOFLOW_API_KEY.")

project = Roboflow(api_key=key).workspace(workspace).project(project_name)
for number in range(12, 0, -1):   # newest version that can be exported
    try:
        project.version(number).download("yolov11", location=str(DEST))
        print("Downloaded version", number)
        break
    except Exception:
        continue
else:
    raise SystemExit("No version of the dataset could be downloaded.")

cfg = yaml.safe_load((DEST / "data.yaml").read_text())
names = cfg["names"]
print("Classes:", names, "| license:", cfg.get("roboflow", {}).get("license"))
for split in ("train", "valid", "test"):
    labels = list((DEST / split / "labels").glob("*.txt"))
    counts = Counter()
    for f in labels:
        for line in f.read_text().splitlines():
            if line.strip():
                counts[names[int(line.split()[0])]] += 1
    print(split, len(labels), "images", dict(counts))
