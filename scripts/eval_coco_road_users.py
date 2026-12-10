"""Per-class scores of the pretrained detector for road users, on the COCO val2017 benchmark (5,000 images)."""
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
COCO = ROOT / "datasets" / "coco_val"
OUT = ROOT / "runs" / "coco_road_users"
IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
LABELS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
SHARED = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck


def fetch(url, target_dir, marker):
    """Download and unpack a zip once; `marker` is a folder that exists when this has been done."""
    if marker.exists():
        return
    COCO.mkdir(parents=True, exist_ok=True)
    archive = COCO / url.rsplit("/", 1)[1]
    if not archive.exists():
        torch.hub.download_url_to_file(url, str(archive))
    with zipfile.ZipFile(archive) as z:
        z.extractall(target_dir)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    images = COCO / "images" / "val2017"
    labels = COCO / "labels" / "val2017"
    fetch(IMAGES_URL, COCO / "images", images)
    if not labels.exists():
        fetch(LABELS_URL, COCO / "labels_download", COCO / "labels_download" / "coco")
        found = next((COCO / "labels_download").rglob("labels/val2017"))
        labels.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(found, labels)

    model = YOLO(str(ROOT / "yolo11s.pt"))
    data = COCO / "data.yaml"
    data.write_text(yaml.safe_dump({"path": COCO.as_posix(), "train": "images/val2017", "val": "images/val2017",
                                    "names": dict(model.names)}, sort_keys=False))
    rows = []
    for imgsz in (640, 960):
        m = model.val(data=str(data), imgsz=imgsz, classes=SHARED, device=0,
                      project=str(OUT), name=f"imgsz_{imgsz}", exist_ok=True)
        boxes = dict(zip(m.box.ap_class_index.tolist(), m.nt_per_class[m.box.ap_class_index].tolist())) \
            if hasattr(m, "nt_per_class") else {}
        for i, c in enumerate(m.box.ap_class_index):
            if int(c) in SHARED:
                p, r, ap50, ap = m.box.class_result(i)
                rows.append({"input size": imgsz, "class": m.names[int(c)], "test boxes": int(boxes.get(int(c), 0)),
                             "precision": round(float(p), 3), "recall": round(float(r), 3),
                             "mAP50": round(float(ap50), 3), "mAP50-95": round(float(ap), 3)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "per_class.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
