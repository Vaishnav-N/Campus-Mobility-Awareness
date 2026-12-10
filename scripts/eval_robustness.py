"""Plate reading under degraded image conditions, and single-view reading vs. voting over five views."""
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fast_plate_ocr import LicensePlateRecognizer
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "openalpr_us"
WEIGHTS = ROOT / "runs" / "plates_yolo11s" / "weights" / "best.pt"
OUT = ROOT / "runs" / "robustness"
DET_IMGSZ = 1280
VIEWS = 5
SEED = 0


def clean(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


# Degradations: each takes an image, the plate box (x, y, w, h) and a severity level 1-3
def motion_blur(img, box, level):
    k = (7, 13, 21)[level - 1]
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def low_resolution(img, box, level):
    f = (0.5, 0.35, 0.25)[level - 1]
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def low_light(img, box, level, rng=None):
    gain = (0.45, 0.25, 0.12)[level - 1]
    rng = rng or np.random.default_rng(SEED)
    dark = img.astype(np.float32) * gain + rng.normal(0, 4 * level, img.shape)
    return np.clip(dark, 0, 255).astype(np.uint8)


def glare(img, box, level):
    strength = (0.45, 0.65, 0.85)[level - 1]
    x, y, w, h = box
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
    cx, cy, sigma = x + 0.65 * w, y + 0.4 * h, 0.9 * w
    spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))[..., None] * strength
    return np.clip(img * (1 - spot) + 255 * spot, 0, 255).astype(np.uint8)


CONDITIONS = {"motion_blur": motion_blur, "low_resolution": low_resolution, "low_light": low_light, "glare": glare}


def random_view(img, box, rng):
    """One mildly degraded view, as a frame from a short video of the same plate might look."""
    out = img
    if rng.random() < 0.7:
        k = int(rng.choice([3, 5, 7, 9]))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        if rng.random() < 0.5:
            kernel = kernel.T
        out = cv2.filter2D(out, -1, kernel)
    f = rng.uniform(0.45, 1.0)
    h, w = out.shape[:2]
    out = cv2.resize(cv2.resize(out, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA), (w, h))
    out = out.astype(np.float32) * rng.uniform(0.5, 1.2) + rng.normal(0, 5, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def vote(reads):
    """Character-by-character vote, weighted by confidence, over readings of the most common length."""
    reads = [(t, c) for t, c in reads if t]
    if not reads:
        return ""
    length = Counter(len(t) for t, _ in reads).most_common(1)[0][0]
    text = ""
    for i in range(length):
        votes = defaultdict(float)
        for t, c in reads:
            if len(t) == length:
                votes[t[i]] += c
        text += max(votes, key=votes.get)
    return text


class Pipeline:
    def __init__(self):
        self.detector = YOLO(str(WEIGHTS))
        self.reader = LicensePlateRecognizer("cct-s-v2-global-model")
        self.rgb = self.reader.config.image_color_mode == "rgb"

    def read(self, img):
        """Detect the plate and read it; returns (text, confidence), or ("", 0) if no plate is found."""
        boxes = self.detector(img, imgsz=DET_IMGSZ, conf=0.25, verbose=False)[0].boxes
        if len(boxes) == 0:
            return "", 0.0
        x1, y1, x2, y2 = boxes.xyxy[int(boxes.conf.argmax())].tolist()
        px, py = (x2 - x1) * 0.10, (y2 - y1) * 0.10
        h, w = img.shape[:2]
        crop = img[max(0, int(y1 - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(w, int(x2 + px))]
        if crop.size == 0:
            return "", 0.0
        arr = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB if self.rgb else cv2.COLOR_BGR2GRAY)
        pred = self.reader.run_one(arr, return_confidence=True)
        conf = float(np.mean(pred.char_probs)) if pred.char_probs is not None else 1.0
        return clean(pred.plate), conf


def score(preds, truths):
    exact = 100 * sum(p == t for p, t in zip(preds, truths)) / len(truths)
    cer = 100 * sum(edit_distance(p, t) for p, t in zip(preds, truths)) / sum(len(t) for t in truths)
    found = 100 * sum(bool(p) for p in preds) / len(truths)
    return round(found, 1), round(exact, 1), round(cer, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    rng = np.random.default_rng(SEED)
    pipe = Pipeline()

    samples = []
    for ann in sorted(DATA.glob("*.txt")):
        name, x, y, w, h, truth = ann.read_text().split()[:6]
        img = cv2.imread(str(DATA / name))
        if img is not None:
            samples.append((img, tuple(map(int, (x, y, w, h))), clean(truth)))
    truths = [t for _, _, t in samples]

    rows = [("clean", 0, *score([pipe.read(img)[0] for img, _, _ in samples], truths))]
    for cond, fn in CONDITIONS.items():
        for level in (1, 2, 3):
            preds = [pipe.read(fn(img, box, level))[0] for img, box, _ in samples]
            rows.append((cond, level, *score(preds, truths)))
    table = pd.DataFrame(rows, columns=["condition", "severity", "plate_read_%", "exact_match_%", "CER_%"])
    table.to_csv(OUT / "conditions.csv", index=False)

    single, voted = [], []
    for img, box, _ in samples:
        reads = [pipe.read(random_view(img, box, rng)) for _ in range(VIEWS)]
        single.append([t for t, _ in reads])
        voted.append(vote(reads))
    single_scores = [score([s[i] for s in single], truths) for i in range(VIEWS)]
    voting = pd.DataFrame([
        ("single view (average of 5)", *np.round(np.mean(single_scores, axis=0), 1)),
        ("vote over 5 views", *score(voted, truths)),
    ], columns=["method", "plate_read_%", "exact_match_%", "CER_%"])
    voting.to_csv(OUT / "voting.csv", index=False)

    # One example image per condition at severity 2, for the report
    img, box, _ = samples[0]
    for cond, fn in CONDITIONS.items():
        cv2.imwrite(str(OUT / f"example_{cond}.jpg"), fn(img, box, 2))

    print(f"Images: {len(samples)}")
    print(table.to_string(index=False))
    print()
    print(voting.to_string(index=False))


if __name__ == "__main__":
    main()
