"""Download the Roboflow License Plate Recognition v11 dataset in YOLO format."""
import os
from pathlib import Path

import yaml
from roboflow import Roboflow

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "datasets" / "plates"

key = os.environ.get("ROBOFLOW_API_KEY")
if not key:
    key_file = ROOT / "roboflow_key.txt"
    key = key_file.read_text().strip() if key_file.exists() else None
if not key:
    raise SystemExit("No Roboflow key found: put it in roboflow_key.txt or set ROBOFLOW_API_KEY.")

rf = Roboflow(api_key=key)
project = rf.workspace("roboflow-universe-projects").project("license-plate-recognition-rxg4e")
project.version(11).download("yolov11", location=str(DEST))

cfg_path = DEST / "data.yaml"
cfg = yaml.safe_load(cfg_path.read_text())
cfg["path"] = str(DEST)
cfg["train"], cfg["val"], cfg["test"] = "train/images", "valid/images", "test/images"
cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

for split in ("train", "valid", "test"):
    print(split, len(list((DEST / split / "images").glob("*"))), "images")
