"""Live vehicle tracking and license plate reading from a video file or camera."""
import argparse
import csv
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer
from ultralytics import YOLO

from describe import collect_facts, template_sentence

ROOT = Path(__file__).resolve().parents[1]
PLATE_WEIGHTS = ROOT / "runs" / "plates_yolo11s" / "weights" / "best.pt"
NAMES = {0: "Person", 1: "Bicycle", 2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}  # COCO class ids
SCOOTER = 80                        # class id given to detections from the e-scooter detector
NAMES[SCOOTER] = "E-scooter"
SCOOTER_RUNS = {"v1": "escooter_yolo11s", "v2": "escooter_v2_yolo11s", "v3": "escooter_v3_yolo11s"}
SCOOTER_ID_OFFSET = 1_000_000       # keeps e-scooter track IDs apart from the other tracker's IDs
PLATE_CLASSES = {2, 5, 7}          # vehicles whose license plate is searched for and read
COLORS = {0: (255, 140, 0), 1: (200, 0, 200), 3: (0, 215, 255), SCOOTER: (0, 0, 255)}  # box colors (BGR); vehicles are green

MAX_FRAME_SIDE = 1920      # px; larger frames (e.g. 4K) are shrunk so their longer side is this long
DISPLAY_WIDTH = 1280       # px; the preview window is shrunk to fit this width ...
DISPLAY_HEIGHT = 720       # ... and this height, so upright (portrait) videos fit on screen too
MIN_VEHICLE_WIDTH = 80     # px; smaller vehicles are too far away to read
MIN_PLATE_WIDTH = 40       # px
MAX_VEHICLES_PER_FRAME = 8 # plate search is limited to the largest vehicles in view
DESCRIBED_PLATE_MIN_CHARS = 6      # plates this short are likely cut off and stay out of descriptions
DESCRIBED_PLATE_MIN_CONFIDENCE = 0.8
SCENE_MIN_CONFIDENCE = 0.5 # below this the scene type is reported as unclear
DESCRIBE_EVERY = 60        # a scene description is produced every N frames
READ_EVERY = 2             # read a tracked vehicle's plate every N frames
MAX_READS = 25             # readings kept per vehicle (the most confident ones)
LOCK_READS = 10            # a plate is final once this many readings agree this strongly
LOCK_CONSENSUS = 0.95
RELINK_FRAMES = 60         # a lost road user that reappears nearby within N frames keeps its number
RELINK_OVERLAP = 0.3       # overlap (IoU) with its last known box needed for that
MIN_TRACK_FRAMES = 10      # shorter tracks are left out of the log
MIN_AGREEING_READS = 3     # readings of the same length needed before a plate is reported
MIN_CONSENSUS = 0.75       # average share of the vote won by each character
PLATE_FORMAT = re.compile(r"^[A-Z0-9]{5,8}$")
PARTIAL_FORMAT = re.compile(r"^[A-Z0-9]{3,8}$")  # a plate cut off by the edge of its vehicle box


class Track:
    def __init__(self, cls, frame):
        self.cls = cls
        self.cls_counts = defaultdict(int)
        self.first = self.last = frame
        self.frames = 0
        self.plate_seen = 0
        self.reads = []          # (frame, text, confidence, sharpness, partial)
        self.position = "center"
        self.num = None          # display number, given in order once the track is confirmed
        self.box = None          # last known box (x1, y1, x2, y2)
        self.partial = False     # True when the reported plate comes only from cut-off views
        self._vote = ("", 0.0)

    def add(self, frame, text, conf, sharp, partial=False):
        self.reads.append((frame, text, conf, sharp, partial))
        if len(self.reads) > MAX_READS:
            self.reads.remove(min(self.reads, key=lambda r: r[2]))  # drop the least confident reading
        self._update()

    @property
    def locked(self):
        full = sum(1 for r in self.reads if not r[4])
        return bool(self.plate) and not self.partial and full >= LOCK_READS and self.confidence >= LOCK_CONSENSUS

    def _update(self):
        """Full views of the plate decide the result; cut-off views are used only when there is nothing else."""
        full = [r for r in self.reads if not r[4]]
        self._vote = self._consensus(full)
        self.partial = False
        if not self._vote[0]:
            cut = [r for r in self.reads if r[4]]
            self._vote = self._consensus(cut)
            self.partial = bool(self._vote[0])

    @staticmethod
    def _consensus(reads):
        """Character-by-character vote, weighted by confidence, over readings of one length.

        Views that cut a plate short drop characters, so the longest well-supported length is tried first.
        """
        if not reads:
            return "", 0.0
        lengths = Counter(len(r[1]) for r in reads)
        needed = max(MIN_AGREEING_READS, 0.5 * max(lengths.values()))
        for length in sorted((n for n, c in lengths.items() if c >= needed), reverse=True):
            same = [(r[1], r[2]) for r in reads if len(r[1]) == length]
            text, shares = "", []
            for i in range(length):
                votes = defaultdict(float)
                for t, c in same:
                    votes[t[i]] += c
                best = max(votes, key=votes.get)
                text += best
                shares.append(votes[best] / sum(votes.values()))
            score = sum(shares) / length
            if score >= MIN_CONSENSUS:
                return text, score
        return "", 0.0

    @property
    def plate(self):
        return self._vote[0]

    @property
    def confidence(self):
        return self._vote[1]

    def absorb(self, other):
        """Merge a later track of the same vehicle (same plate) into this one."""
        self.last = max(self.last, other.last)
        self.frames += other.frames
        self.plate_seen += other.plate_seen
        self.reads += other.reads
        self.position = other.position
        for c, n in other.cls_counts.items():
            self.cls_counts[c] += n
        self.cls = max(self.cls_counts, key=self.cls_counts.get)
        self._update()

    def summary(self):
        kind = "partial plate" if self.partial else "plate"
        plate = f"{kind} {self.plate}" if self.plate else "plate not read"
        if self.cls == SCOOTER:
            return f"{NAMES[self.cls]}, {self.position} of frame."
        if self.cls not in PLATE_CLASSES:
            return f"{NAMES[self.cls]} {self.num}, {self.position} of frame."
        return f"{NAMES[self.cls]} {self.num}, {plate}, {self.position} of frame."


def inside(a, b):
    """Share of box a's area that lies inside box b (boxes are x1, y1, x2, y2)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w * h / area if w > 0 and h > 0 and area > 0 else 0.0


def is_occupant(person, vehicle):
    """A person box lying inside a vehicle box and ending well above the vehicle's bottom edge (no feet on the road)."""
    return inside(person, vehicle) > 0.9 and person[3] < vehicle[3] - 0.15 * (vehicle[3] - vehicle[1])


def described_plate(track):
    """The plate to put in a description: full, confident readings with letters and digits; otherwise none."""
    p = track.plate
    ok = (p and not track.partial and len(p) >= DESCRIBED_PLATE_MIN_CHARS
          and track.confidence >= DESCRIBED_PLATE_MIN_CONFIDENCE
          and any(c.isdigit() for c in p) and any(c.isalpha() for c in p))
    return p if ok else ""


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def relink(track, tracks, frame_no):
    """Number of a recently lost track of the same class whose last box overlaps this new one, or None."""
    best, best_iou = None, RELINK_OVERLAP
    for other in tracks.values():
        if (other is track or other.num is None or other.cls != track.cls or other.box is None
                or other.last > frame_no - 2 or frame_no - other.last > RELINK_FRAMES):
            continue
        overlap = iou(track.box, other.box)
        if overlap > best_iou:
            best, best_iou = other.num, overlap
    return best


def read_plates(recognizer, crops):
    """Read a batch of plate crops; returns (text, confidence) for each."""
    if recognizer.config.image_color_mode == "rgb":
        arrs = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]
    else:
        arrs = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in crops]
    out = []
    for pred in recognizer.run(arrs, return_confidence=True):
        text = re.sub(r"[^A-Z0-9]", "", pred.plate.upper())
        conf = float(np.mean(pred.char_probs)) if pred.char_probs is not None else 1.0
        out.append((text, conf))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="video file path or camera number")
    ap.add_argument("--name", default="live", help="output folder name under runs/")
    ap.add_argument("--no-show", action="store_true", help="run without the preview window")
    ap.add_argument("--save", action="store_true", help="save the annotated video")
    ap.add_argument("--road-users", action="store_true", help="also detect people, bicycles and motorcycles")
    ap.add_argument("--scooters", action="store_true", help="also run the e-scooter detector")
    ap.add_argument("--scooter-conf", type=float, default=0.4, help="confidence needed to accept an e-scooter")
    ap.add_argument("--scooter-model", choices=sorted(SCOOTER_RUNS), default="v3", help="which e-scooter detector to use")
    ap.add_argument("--describe", action="store_true", help="add scene type and template scene descriptions")
    ap.add_argument("--panel", action="store_true", help="with --describe: show the scene description in a panel beside the video")
    ap.add_argument("--imgsz", type=int, default=640, help="detector input size; larger finds smaller objects but is slower")
    args = ap.parse_args()

    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)

    is_camera = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW) if is_camera else cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")
    if is_camera:   # cameras default to a small picture; ask for Full HD and report what was granted
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(f"Camera {args.source}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} at {cap.get(cv2.CAP_PROP_FPS):.0f} FPS")

    classes = sorted(NAMES) if args.road_users else sorted(PLATE_CLASSES)
    vehicle_model = YOLO(str(ROOT / "yolo11s.pt"))
    plate_model = YOLO(str(PLATE_WEIGHTS))
    recognizer = LicensePlateRecognizer("cct-s-v2-global-model")
    scooter_weights = ROOT / "runs" / SCOOTER_RUNS[args.scooter_model] / "weights" / "best.pt"
    scooter_model = YOLO(str(scooter_weights)) if args.scooters else None

    # Warm-up so that one-time start-up costs are not counted in the timings
    blank = np.zeros((720, 1280, 3), np.uint8)
    vehicle_model.predict(blank, imgsz=640, verbose=False)
    plate_model.predict([blank[:320, :320]], imgsz=320, verbose=False)
    read_plates(recognizer, [blank[:64, :128]])
    scene_model = None
    if args.describe:
        from scene import SceneClassifier
        scene_model = SceneClassifier()
        scene_model(blank)
        (out / "scenes").mkdir(exist_ok=True)
    descriptions = []
    caption = ""
    panel_facts, small_model, small_text = None, None, ""
    show_panel = args.panel and args.describe
    if show_panel:
        from panel import add_panel
        if (ROOT / "models" / "facts2text.pt").exists():   # the small language model trained in this project
            import torch
            from facts2text import generate as small_generate, load as small_load
            from describe_vlm import fact_check, missing_facts
            small_device = "cuda" if torch.cuda.is_available() else "cpu"
            small_model = small_load(ROOT / "models" / "facts2text.pt", small_device)
            small_generate(small_model, {"scene": "street", "counts": {"Car": 1}, "plates": []}, small_device)
    if scooter_model is not None:
        scooter_model.predict(blank, imgsz=640, verbose=False)

    tracks = {}
    next_num = 1       # display numbers run 1, 2, 3, ... in order of confirmation
    plate_num = {}     # a plate seen again under a new track ID keeps its first display number
    stage = defaultdict(float)
    writer = None
    frame_no = 0
    fps_now = 0.0
    start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        if max(frame.shape[:2]) > MAX_FRAME_SIDE:
            s = MAX_FRAME_SIDE / max(frame.shape[:2])
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        h, w = frame.shape[:2]

        res = vehicle_model.track(frame, persist=True, tracker="bytetrack.yaml", classes=classes,
                                  imgsz=args.imgsz, conf=0.3, verbose=False)[0]
        found = []
        if res.boxes.id is not None:
            found += list(zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist(), res.boxes.cls.int().tolist()))
        t1 = time.perf_counter()
        if scooter_model is not None:
            sres = scooter_model.track(frame, persist=True, tracker="bytetrack.yaml",
                                       imgsz=args.imgsz, conf=args.scooter_conf, verbose=False)[0]
            if sres.boxes.id is not None:
                scooters = [(box, tid + SCOOTER_ID_OFFSET, SCOOTER)
                            for box, tid in zip(sres.boxes.xyxy.tolist(), sres.boxes.id.int().tolist())]
                # The pretrained detector tends to call an e-scooter a bicycle or motorcycle;
                # such a box lying mostly inside an e-scooter box is dropped in favor of the e-scooter.
                found = [f for f in found if not (f[2] in (1, 3) and any(inside(f[0], sc[0]) > 0.6 for sc in scooters))]
                found += scooters
        t1b = time.perf_counter()

        active = []
        for box, tid, cls in found:
            x1, y1, x2, y2 = (max(0, int(v)) for v in box)
            tr = tracks.setdefault(tid, Track(cls, frame_no))
            tr.last = frame_no
            tr.frames += 1
            tr.cls_counts[cls] += 1
            tr.cls = max(tr.cls_counts, key=tr.cls_counts.get)  # most frequent label so far
            cx = (x1 + x2) / 2
            tr.position = "left" if cx < w / 3 else "right" if cx > 2 * w / 3 else "center"
            tr.box = (x1, y1, x2, y2)
            if tr.num is None and tr.frames >= MIN_TRACK_FRAMES:
                tr.num = relink(tr, tracks, frame_no)
                if tr.num is None:
                    tr.num, next_num = next_num, next_num + 1
            active.append((tid, x1, y1, x2, y2))

        # Plate search inside the largest vehicles that are close enough and still need readings
        todo = [(tid, x1, y1, x2, y2) for tid, x1, y1, x2, y2 in active
                if tracks[tid].cls in PLATE_CLASSES and x2 - x1 >= MIN_VEHICLE_WIDTH and not tracks[tid].locked
                and tracks[tid].frames % READ_EVERY == 0]
        todo = sorted(todo, key=lambda v: (v[3] - v[1]) * (v[4] - v[2]), reverse=True)[:MAX_VEHICLES_PER_FRAME]
        plate_boxes = {}
        crops = []
        if todo:
            results = plate_model.predict([frame[y1:y2, x1:x2] for _, x1, y1, x2, y2 in todo],
                                          imgsz=320, conf=0.4, verbose=False)
            for (tid, x1, y1, x2, y2), r in zip(todo, results):
                if len(r.boxes) == 0:
                    continue
                px1, py1, px2, py2 = (int(v) for v in r.boxes.xyxy[int(r.boxes.conf.argmax())].tolist())
                if px2 - px1 < MIN_PLATE_WIDTH or py2 <= py1:
                    continue
                # A plate cut off by the edge of the vehicle box is partly hidden; its readings are kept as partial
                cut_off = px1 <= 2 or px2 >= (x2 - x1) - 2
                # Where vehicles overlap, a plate belongs to the vehicle it sits most centrally on
                pcx, pcy = x1 + (px1 + px2) / 2, y1 + (py1 + py2) / 2
                offset = abs(pcx - (x1 + x2) / 2) / (x2 - x1)
                if any(o != tid and tracks[o].cls in PLATE_CLASSES and ox1 <= pcx <= ox2 and oy1 <= pcy <= oy2
                       and abs(pcx - (ox1 + ox2) / 2) / (ox2 - ox1) < offset
                       for o, ox1, oy1, ox2, oy2 in active):
                    continue
                tracks[tid].plate_seen += 1
                plate_boxes[tid] = (x1 + px1, y1 + py1, x1 + px2, y1 + py2)
                crops.append((tid, frame[y1 + py1:y1 + py2, x1 + px1:x1 + px2], cut_off))
        t2 = time.perf_counter()

        if crops:
            for (tid, crop, cut_off), (text, conf) in zip(crops, read_plates(recognizer, [c[1] for c in crops])):
                if (PARTIAL_FORMAT if cut_off else PLATE_FORMAT).match(text):
                    sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                    tr = tracks[tid]
                    tr.add(frame_no, text, conf, sharp, cut_off)
                    if tr.plate and not tr.partial:
                        if tr.plate in plate_num:
                            tr.num = plate_num[tr.plate]
                        else:
                            if tr.num is None:
                                tr.num, next_num = next_num, next_num + 1
                            plate_num[tr.plate] = tr.num
        t3 = time.perf_counter()

        stage["detect_track"] += t1 - t0
        if scooter_model is not None:
            stage["scooter_detect"] += t1b - t1
        stage["plate_detect"] += t2 - t1b
        stage["plate_read"] += t3 - t2

        if scene_model is not None and frame_no % DESCRIBE_EVERY == 0:
            scene, prob = scene_model(frame)
            if prob < SCENE_MIN_CONFIDENCE:
                scene = "unclear"
            vehicle_boxes = [b for tid, *b in active if tracks[tid].cls in PLATE_CLASSES]
            in_view = []
            for tid, *box in active:
                tr = tracks[tid]
                if tr.frames < MIN_TRACK_FRAMES:
                    continue
                if tr.cls == 0 and any(is_occupant(box, v) for v in vehicle_boxes):
                    continue   # a person seen inside a vehicle is not reported as a road user
                in_view.append((NAMES[tr.cls], described_plate(tr)))
            facts = collect_facts(scene, prob, in_view)
            caption = template_sentence(facts)
            image_name = f"frame_{frame_no:06d}.jpg"
            cv2.imwrite(str(out / "scenes" / image_name), frame)   # clean frame, kept for the description study
            descriptions.append((frame_no, image_name, facts, caption))
            panel_facts = facts
            if small_model is not None:
                small_text = small_generate(small_model, facts, small_device)
                if fact_check(small_text, facts) or missing_facts(small_text, facts):
                    small_text = "(model sentence failed the fact check; not shown)"
            stage["describe"] += time.perf_counter() - t3
        inst = 1 / max(t3 - t0, 1e-6)
        fps_now = 0.9 * fps_now + 0.1 * inst if fps_now else inst

        if not args.no_show or args.save:
            for tid, x1, y1, x2, y2 in active:
                tr = tracks[tid]
                label = NAMES[tr.cls] + (f" {tr.num}" if tr.num and tr.cls != SCOOTER else "") + (f"  {tr.plate}{'?' if tr.partial else ''}" if tr.plate else "")
                color = COLORS.get(tr.cls, (0, 200, 0))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                if tid in plate_boxes:
                    a, b, c, d = plate_boxes[tid]
                    cv2.rectangle(frame, (a, b), (c, d), (0, 165, 255), 2)
            cv2.putText(frame, f"{fps_now:.0f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            if show_panel:
                frame = add_panel(frame, panel_facts, caption, small_text)
                h, w = frame.shape[:2]
            elif caption:
                cv2.rectangle(frame, (0, h - 44), (w, h), (0, 0, 0), -1)
                cv2.putText(frame, caption, (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 30, (w, h))
                writer.write(frame)
            if not args.no_show:
                scale = min(1.0, DISPLAY_WIDTH * (1.3 if show_panel else 1) / w, DISPLAY_HEIGHT / h)   # the panel gets extra width
                view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
                cv2.imshow("Plate reader (press q to quit)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    elapsed = time.perf_counter() - start
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    # A vehicle that leaves and re-enters the view gets a new track ID; tracks with the same plate are merged
    by_plate = {}
    kept = {}
    for tid, tr in sorted(tracks.items(), key=lambda kv: (kv[1].num or 10**9, kv[0])):
        full_plate = tr.plate if not tr.partial else ""
        if full_plate and full_plate in by_plate:
            kept[by_plate[full_plate]].absorb(tr)
        elif tr.plate or tr.frames >= MIN_TRACK_FRAMES:
            if tr.num is None:
                tr.num, next_num = next_num, next_num + 1
            kept[tid] = tr
            if full_plate:
                by_plate[full_plate] = tid

    # Tracks that share a display number are one road user seen in several stretches
    by_num = {}
    for tid, tr in sorted(kept.items(), key=lambda kv: kv[1].first):
        if tr.num in by_num:
            kept[by_num[tr.num]].absorb(tr)
            del kept[tid]
        else:
            by_num[tr.num] = tid
    ordered = sorted(kept.items(), key=lambda kv: kv[1].num)
    with open(out / "vehicle_log.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "type", "plate", "partial", "confidence", "readings", "first_frame", "last_frame", "summary"])
        for tid, tr in ordered:
            wr.writerow([tr.num, NAMES[tr.cls], tr.plate, "yes" if tr.partial else "no", f"{tr.confidence:.2f}", len(tr.reads),
                         tr.first, tr.last, tr.summary()])
    if descriptions:
        with open(out / "descriptions.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "image", "scene", "scene_confidence", "counts", "plates", "template"])
            for fr, image_name, facts, text in descriptions:
                wr.writerow([fr, image_name, facts["scene"], facts["scene_confidence"],
                             json.dumps(facts["counts"]), " ".join(facts["plates"]), text])
    with open(out / "readings.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "frame", "text", "confidence", "sharpness", "partial"])
        for tid, tr in ordered:
            for fr, text, conf, sharp, part in tr.reads:
                wr.writerow([tr.num, fr, text, f"{conf:.3f}", f"{sharp:.1f}", "yes" if part else "no"])

    vehicles = [tr for tr in kept.values() if tr.cls in PLATE_CLASSES]
    by_type = Counter(NAMES[tr.cls] for tr in kept.values())
    with_plate = [tr for tr in vehicles if tr.plate and not tr.partial]
    partial_only = [tr for tr in vehicles if tr.partial]
    plate_visible = [tr for tr in vehicles if tr.plate_seen >= MIN_AGREEING_READS]
    all_reads = [(tr.plate, r[1]) for tr in with_plate for r in tr.reads if not r[4]]
    work = sum(stage.values())
    n = max(frame_no, 1)
    lines = [
        f"Frames: {frame_no}  ({w}x{h} after resizing)" if frame_no else "Frames: 0",
        f"Processing speed: {frame_no / work:.1f} FPS (detect, track, find plate, read plate)" if work else "",
        f"End-to-end speed: {frame_no / elapsed:.1f} FPS (adds video decoding, drawing, saving and display)"
        if elapsed > 0 else "",
        *(f"  {k}: {1000 * v / n:.1f} ms per frame" for k, v in stage.items()),
        f"Road users logged: {len(kept)} (from {len(tracks)} raw tracks): "
        + ", ".join(f"{n} {k}" for k, n in sorted(by_type.items())),
        f"Vehicles with plates to read (car, bus, truck): {len(vehicles)}",
        f"Vehicles with a visible plate: {len(plate_visible)}",
        f"Vehicles with only a partial plate: {len(partial_only)}",
        f"Valid-read rate, all vehicles: {100 * len(with_plate) / len(vehicles):.1f}%" if vehicles else "",
        f"Valid-read rate, vehicles with a visible plate: "
        f"{100 * sum(1 for tr in plate_visible if tr.plate and not tr.partial) / len(plate_visible):.1f}%"
        if plate_visible else "",
        f"Read stability: {100 * sum(p == t for p, t in all_reads) / len(all_reads):.1f}%" if all_reads else "",
    ]
    lines = [ln for ln in lines if ln]
    (out / "metrics.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for fr, _, _, text in descriptions[:5]:
        print(f"[frame {fr}] {text}")
    if len(descriptions) > 5:
        print(f"... and {len(descriptions) - 5} more descriptions in {out / 'descriptions.csv'}")
    shown = ordered[:15]
    for tid, tr in shown:
        print(tr.summary())
    if len(kept) > len(shown):
        print(f"... and {len(kept) - len(shown)} more in {out / 'vehicle_log.csv'}")


if __name__ == "__main__":
    main()
