"""Side panel for the live view: shows the latest scene facts and sentences next to the video."""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, ACCENT, BACK = (245, 245, 245), (170, 170, 170), (68, 181, 242), (34, 30, 28)
PLURAL = {"Car": "cars", "Truck": "trucks", "Bus": "buses", "Motorcycle": "motorcycles",
          "Bicycle": "bicycles", "E-scooter": "e-scooters", "Person": "people"}


def wrap(text, scale, max_width):
    lines, line = [], ""
    for word in text.split():
        trial = (line + " " + word).strip()
        if line and cv2.getTextSize(trial, FONT, scale, 1)[0][0] > max_width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def add_panel(frame, facts, template, small=""):
    """Returns the frame with a panel on its right; facts is None until the first scene has been described."""
    h = frame.shape[0]
    s = h / 1080
    width = int(600 * s)
    pad = int(30 * s)
    panel = np.full((h, width, 3), BACK, np.uint8)
    y = int(64 * s)

    def put(text, scale, color, gap, thick=1):
        nonlocal y
        for line in wrap(text, scale * s, width - 2 * pad):
            if y > h - pad:
                return
            cv2.putText(panel, line, (pad, y), FONT, scale * s, color, max(1, round(thick * s)), cv2.LINE_AA)
            y += int(gap * s)

    def section(title, lines):
        nonlocal y
        y += int(22 * s)
        put(title, 0.62, ACCENT, 38, 2)
        for line in lines:
            put(line, 0.8, WHITE, 38)

    put("Scene description", 1.1, WHITE, 40, 2)
    if facts is None:
        section("STATUS", ["Waiting for the first scene..."])
        return np.hstack([frame, panel])
    scene = "unclear" if facts["scene"] == "unclear" else f"{facts['scene']} ({facts['scene_confidence']:.0%} sure)"
    section("SCENE TYPE", [scene])
    counts = [f"{n} {PLURAL[k] if n != 1 else k.lower()}" for k, n in facts["counts"].items()]
    section("IN VIEW (AT LEAST)", counts or ["no road users"])
    section("PLATES READ", [", ".join(facts["plates"]) or "none"])
    section("TEMPLATE SENTENCE", [template])
    if small:
        section("LANGUAGE MODEL SENTENCE", [small])
    return np.hstack([frame, panel])
