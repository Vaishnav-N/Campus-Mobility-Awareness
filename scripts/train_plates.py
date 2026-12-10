"""Fine-tune YOLO11s as a license plate detector and score it on the test split."""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "plates" / "data.yaml"
RUNS = ROOT / "runs"


def main():
    model = YOLO("yolo11s.pt")
    model.train(
        data=str(DATA),
        imgsz=640,
        epochs=50,
        patience=10,
        batch=16,
        workers=4,
        device=0,
        project=str(RUNS),
        name="plates_yolo11s",
        exist_ok=True,
    )

    best = YOLO(str(RUNS / "plates_yolo11s" / "weights" / "best.pt"))
    metrics = best.val(data=str(DATA), split="test", imgsz=640, device=0,
                       project=str(RUNS), name="plates_yolo11s_test", exist_ok=True)
    print(f"Test mAP@0.5:      {metrics.box.map50:.4f}")
    print(f"Test mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}   Recall: {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
