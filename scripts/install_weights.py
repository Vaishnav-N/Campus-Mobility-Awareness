"""Copy the released weights in weights/ to the places the scripts load them from."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "plate_detector.pt": ROOT / "runs" / "plates_yolo11s" / "weights" / "best.pt",
    "escooter_detector.pt": ROOT / "runs" / "escooter_v3_yolo11s" / "weights" / "best.pt",
    "facts2text.pt": ROOT / "models" / "facts2text.pt",
}

for name, target in TARGETS.items():
    source = ROOT / "weights" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    print(f"{name} -> {target.relative_to(ROOT)}")
