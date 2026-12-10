"""Train the e-scooter detector, score it on ridden and parked scooters, and score the pretrained detector per class."""
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
RUNS = ROOT / "runs"
RUN_NAME = "escooter_v3_yolo11s"   # v1: one riding set; v2: plus parked scooters; v3: plus a second riding set
OUT = RUNS / "scooters_eval_v3"
SHARED = [0, 1, 2, 3, 5, 7]  # COCO ids of person, bicycle, car, motorcycle, bus, truck


def row(metrics, label):
    b = metrics.box
    return {"test set": label, "precision": round(float(b.mp), 3), "recall": round(float(b.mr), 3),
            "mAP50": round(float(b.map50), 3), "mAP50-95": round(float(b.map), 3)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolo11s.pt")
    model.train(data=str(DATASETS / "escooter_combined.yaml"), imgsz=640, epochs=40, patience=10, batch=16,
                workers=4, device=0, project=str(RUNS), name=RUN_NAME, exist_ok=True)

    best = YOLO(str(RUNS / RUN_NAME / "weights" / "best.pt"))
    scooter_rows = []
    for label, name in (("ridden scooters (Roboflow test)", "escooter_test_ridden"),
                        ("ridden scooters, US city (Roboflow test)", "escooter_test_ridden2"),
                        ("parked scooters (Roboflow ETG test)", "escooter_test_parked"),
                        ("parked scooters, street view (ScooterDet test)", "escooter_test_scooterdet"),
                        ("all sources", "escooter_combined")):
        m = best.val(data=str(DATASETS / f"{name}.yaml"), split="test", imgsz=640, device=0,
                     project=str(RUNS), name=f"{name}_v3_result", exist_ok=True)
        scooter_rows.append(row(m, label))
    scooters = pd.DataFrame(scooter_rows)
    scooters.to_csv(OUT / "escooter_detector.csv", index=False)

    # The pretrained COCO detector on ScooterDet test images, for the road users it already knows
    coco = YOLO("yolo11s.pt")
    view = DATASETS / "scooterdet_coco" / "data.yaml"
    view.write_text(yaml.safe_dump({"path": view.parent.as_posix(), "train": "images/test", "val": "images/test",
                                    "test": "images/test", "names": dict(coco.names)}, sort_keys=False))
    rows = []
    for imgsz in (640, 960):
        m = coco.val(data=str(view), split="test", imgsz=imgsz, classes=SHARED, device=0,
                     project=str(RUNS), name=f"coco_on_scooterdet_{imgsz}", exist_ok=True)
        for i, c in enumerate(m.box.ap_class_index):
            if int(c) in SHARED:
                p, r, ap50, ap = m.box.class_result(i)
                rows.append({"input size": imgsz, "class": m.names[int(c)], "precision": round(float(p), 3),
                             "recall": round(float(r), 3), "mAP50": round(float(ap50), 3),
                             "mAP50-95": round(float(ap), 3)})
    road_users = pd.DataFrame(rows)
    road_users.to_csv(OUT / "pretrained_road_users.csv", index=False)

    print("\nE-scooter detector")
    print(scooters.to_string(index=False))
    print("\nPretrained detector on ScooterDet test images")
    print(road_users.to_string(index=False))


if __name__ == "__main__":
    main()
