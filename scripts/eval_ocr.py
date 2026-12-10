"""Plate reading on the OpenALPR US set: full-frame EasyOCR vs. cropped EasyOCR vs. cropped fast-plate-ocr."""
import re
import sys
from pathlib import Path

import cv2
import easyocr
import pandas as pd
import torch
from fast_plate_ocr import LicensePlateRecognizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "openalpr_us"
WEIGHTS = ROOT / "runs" / "plates_yolo11s" / "weights" / "best.pt"
DET_IMGSZ = int(sys.argv[1]) if len(sys.argv) > 1 else 640  # detector input size
OUT = ROOT / "runs" / ("ocr_eval" if DET_IMGSZ == 640 else f"ocr_eval_{DET_IMGSZ}")
ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def clean(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def crop_box(img, x1, y1, x2, y2, pad=0.10):
    h, w = img.shape[:2]
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    return img[y1:y2, x1:x2]


def easyocr_full(reader, img):
    """Highest-confidence text in the whole frame that looks like a plate (4-8 letters/digits)."""
    best, best_conf = "", -1.0
    for _, text, conf in reader.readtext(img):
        t = clean(text)
        if 4 <= len(t) <= 8 and conf > best_conf:
            best, best_conf = t, conf
    return best


def easyocr_crop(reader, crop):
    """Tallest text line in the enlarged plate crop."""
    if crop.size == 0:
        return ""
    big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    best, best_h = "", 0.0
    for box, text, _ in reader.readtext(big, allowlist=ALNUM):
        height = max(p[1] for p in box) - min(p[1] for p in box)
        if height > best_h and clean(text):
            best, best_h = clean(text), height
    return best


def fast_crop(recognizer, crop):
    if crop.size == 0:
        return ""
    if recognizer.config.image_color_mode == "rgb":
        arr = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    else:
        arr = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return clean(recognizer.run_one(arr).plate)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    recognizer = LicensePlateRecognizer("cct-s-v2-global-model")
    detector = None
    if WEIGHTS.exists():
        from ultralytics import YOLO
        detector = YOLO(str(WEIGHTS))

    rows = []
    for ann in sorted(DATA.glob("*.txt")):
        name, x, y, w, h, truth = ann.read_text().split()[:6]
        img = cv2.imread(str(DATA / name))
        if img is None:
            continue
        x, y, w, h = map(int, (x, y, w, h))
        truth = clean(truth)

        row = {"image": name, "truth": truth, "easyocr_full": easyocr_full(reader, img)}

        gt_crop = crop_box(img, x, y, x + w, y + h)
        row["easyocr_gtbox"] = easyocr_crop(reader, gt_crop)
        row["fastplate_gtbox"] = fast_crop(recognizer, gt_crop)

        if detector is not None:
            boxes = detector(img, imgsz=DET_IMGSZ, conf=0.25, verbose=False)[0].boxes
            row["plate_found"] = len(boxes) > 0
            if len(boxes):
                x1, y1, x2, y2 = boxes.xyxy[int(boxes.conf.argmax())].tolist()
                det_crop = crop_box(img, x1, y1, x2, y2)
                row["easyocr_detbox"] = easyocr_crop(reader, det_crop)
                row["fastplate_detbox"] = fast_crop(recognizer, det_crop)
            else:
                row["easyocr_detbox"] = row["fastplate_detbox"] = ""
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_image.csv", index=False)

    methods = [c for c in df.columns if c.startswith(("easyocr_", "fastplate_"))]
    total_chars = df["truth"].str.len().sum()
    summary = pd.DataFrame([
        {
            "method": m,
            "exact_match_%": round(100 * (df[m] == df["truth"]).mean(), 1),
            "CER_%": round(100 * sum(edit_distance(p, t) for p, t in zip(df[m], df["truth"])) / total_chars, 1),
        }
        for m in methods
    ])
    summary.to_csv(OUT / "summary.csv", index=False)

    print(f"Images: {len(df)}")
    if detector is not None:
        print(f"Plates found by detector at {DET_IMGSZ} px: {int(df['plate_found'].sum())} / {len(df)}")
    else:
        print("Trained detector not found: only ground-truth boxes were used for cropping.")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
