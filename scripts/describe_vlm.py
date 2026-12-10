"""Vision-language descriptions for saved scenes, an automatic fact check, and a sheet for manual rating.

Usage: describe_vlm.py <run folder name> [<run folder name> ...]   (folders under runs/ made with --describe)
"""
import csv
import html
import json
import random
import re
import sys
from pathlib import Path

from describe import PLURAL, SINGULAR

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "descriptions_eval"
MODEL = "Qwen/Qwen2-VL-2B-Instruct"
RATING_SCENES = 50
SEED = 0

NOUNS = {  # words a sentence may use -> class name used by the detectors
    "car": "Car", "cars": "Car", "truck": "Truck", "trucks": "Truck", "bus": "Bus", "buses": "Bus",
    "motorcycle": "Motorcycle", "motorcycles": "Motorcycle", "motorbike": "Motorcycle", "motorbikes": "Motorcycle",
    "bicycle": "Bicycle", "bicycles": "Bicycle", "bike": "Bicycle", "bikes": "Bicycle",
    "e-scooter": "E-scooter", "e-scooters": "E-scooter", "scooter": "E-scooter", "scooters": "E-scooter",
    "person": "Person", "people": "Person", "pedestrian": "Person", "pedestrians": "Person",
}
NUMBERS = {"no": 0, "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
NOUN_RE = "|".join(sorted(map(re.escape, NOUNS), key=len, reverse=True))
SINGULAR_RE = "|".join(sorted((re.escape(w) for w in NOUNS if not w.endswith("s") or w == "bus"), key=len, reverse=True))
NUMBER_RE = "|".join(w for w in NUMBERS if w not in ("a", "an"))
# "three parked cars" (a number, up to two describing words, a noun) or "a red car" (an article, a singular noun)
COUNT_RE = re.compile(rf"\b(\d+|{NUMBER_RE})\s+(?:(?!(?:\d+|{NUMBER_RE}|a|an)\b)[a-z-]+\s+){{0,2}}?({NOUN_RE})\b"
                      rf"|\b(an?)\s+(?:(?!(?:\d+|{NUMBER_RE})\b)[a-z-]+\s+)?({SINGULAR_RE})\b", re.I)
MENTION_RE = re.compile(rf"(?<![\w-])({NOUN_RE})(?![\w-])", re.I)
PLATE_COUNT_RE = re.compile(rf"\b(\d+|{NUMBER_RE})\s+(?:[a-z-]+\s+){{0,2}}?(?:license\s+)?plates?\b", re.I)
PLATE_RE = re.compile(r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{5,8}\b")
# Details the system never measures: what people wear or carry, colours, and which vehicle a plate belongs to
APPEARANCE_RE = re.compile(r"\b(wearing|helmets?|shirts?|jackets?|hats?|backpacks?|bags?|white|black|blue|red|green|yellow|"
                           r"children|adults)\b", re.I)
PLATE_OWNER_RE = re.compile(rf"\b(?:{NOUN_RE})(?:'s|s')\s+(?:license\s+)?plates?\b"
                            rf"|\b(?:{NOUN_RE})\s+(?:has|have)\s+(?:a\s+)?(?:license\s+)?plates?\b", re.I)
AT_LEAST_PLATE_RE = re.compile(r"(?i:at least )" + PLATE_RE.pattern)
# Activities and positions are not measured either; sentences used to train the small model must not contain them
STYLE_RE = re.compile(r"\b(parked|walking|driving|traveling|crossing|standing|waiting|passing|riding|moving|cyclists|"
                      r"drivers?|riders?|visitors?|sidewalk|near|nearby|along|front|left|right|side|closest|their|its|whom|"
                      r"them|others|another|some|few|group|bikes|possibly|appears)\b", re.I)
PLATED = ("Car", "Truck", "Bus")
# Teacher sentences that pin plates on vehicles ("at least 1 truck has a license plate ...") are not used as lessons
OWNER_ANY_RE = re.compile(r"\b(?:has|have)\s+(?:a\s+)?(?:license\s+)?plates?\b|'s\s+(?:license\s+)?plates?\b", re.I)


def fact_check(text, facts):
    """Compare what a sentence states with the detected facts. Returns the list of problems found."""
    counts, plates = facts["counts"], set(facts["plates"])
    problems = []
    # The scene name is not a road user: "bus station" must not count as a mention of a bus
    scene_words = re.escape(facts["scene"]).replace(r"\ ", r"\s+")
    text = re.sub(scene_words, " ", text, flags=re.I)
    text = re.sub(re.escape(facts["scene"].split(" (")[0]), " ", text, flags=re.I)
    for word in {m.group(1).lower() for m in MENTION_RE.finditer(text)}:
        if counts.get(NOUNS[word], 0) == 0:
            problems.append(f"mentions {word}, none detected")
    for n1, w1, n2, w2 in COUNT_RE.findall(text):
        number, word = (n1, w1) if n1 else (n2, w2)
        stated = int(number) if number.isdigit() else NUMBERS[number.lower()]
        detected = counts.get(NOUNS[word.lower()], 0)
        if detected and stated != detected:
            problems.append(f"says {stated} {word}, detected {detected}")
    for number in PLATE_COUNT_RE.findall(text):
        stated = int(number) if number.isdigit() else NUMBERS[number.lower()]
        if stated != len(plates):
            problems.append(f"says {stated} plates, {len(plates)} read")
    for plate in set(PLATE_RE.findall(text)) - plates:
        problems.append(f"plate {plate} not read by the system")
    for word in {m.group(1).lower() for m in APPEARANCE_RE.finditer(text)}:
        problems.append(f"describes appearance ({word}), not measured")
    if PLATE_OWNER_RE.search(text) and sum(counts.get(k, 0) for k in PLATED) != 1:
        problems.append("assigns a plate to a specific vehicle, not known")
    if AT_LEAST_PLATE_RE.search(text):
        problems.append("puts 'at least' before a plate")
    return problems


def repeats_itself(text, n=5):
    """True when the same run of n words appears twice, as in a looping sentence."""
    words = re.findall(r"[\w-]+", text.lower())
    grams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return len(grams) != len(set(grams))


def missing_facts(text, facts):
    """Detected facts that a sentence leaves out: classes never mentioned and plates not included."""
    scene_free = re.sub(re.escape(facts["scene"].split(" (")[0]), " ", text, flags=re.I)
    mentioned = {NOUNS[m.group(1).lower()] for m in MENTION_RE.finditer(scene_free)}
    missing = [f"{name.lower()} not mentioned" for name in facts["counts"] if name not in mentioned]
    missing += [f"plate {plate} left out" for plate in facts["plates"] if plate not in text]
    return missing


def prompt_for(facts):
    counts = ", ".join(f"{n} {SINGULAR[k] if n == 1 else PLURAL[k]}" for k, n in facts["counts"].items()) \
        or "no road users"
    plates = ", ".join(facts["plates"]) or "none"
    return ("Describe this traffic scene in one or two short sentences for a mobility log. "
            "Use only these verified facts and do not add any other objects, numbers or plates. "
            "Each count is a minimum, so write 'at least' before the counts. "
            "Call persons 'people', never 'pedestrians'.\n"
            f"Scene type: {facts['scene']}\nRoad users detected: {counts}\nLicense plates read: {plates}")


def load_scenes(run_names):
    scenes = []
    for name in run_names:
        with open(RUNS / name / "descriptions.csv", newline="") as f:
            for row in csv.DictReader(f):
                facts = {"scene": row["scene"], "counts": json.loads(row["counts"]),
                         "plates": row["plates"].split()}
                scenes.append({"run": name, "frame": int(row["frame"]),
                               "image": RUNS / name / "scenes" / row["image"],
                               "facts": facts, "template": row["template"]})
    return scenes


def run_vlm(scenes):
    """Adds a Qwen2-VL sentence to every scene. Sentences are cached, so a rerun only describes new scenes."""
    cache_file = OUT / "vlm_cache.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    key = lambda s: f"{s['run']}/{s['image'].name}|{prompt_for(s['facts'])}|no-repeat"
    todo = [s for s in scenes if key(s) not in cache]
    if todo:
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda")
        processor = AutoProcessor.from_pretrained(MODEL, min_pixels=256 * 28 * 28, max_pixels=768 * 28 * 28)
        for i, scene in enumerate(todo, 1):
            messages = [{"role": "user", "content": [{"type": "image"},
                                                     {"type": "text", "text": prompt_for(scene["facts"])}]}]
            text = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(text=[text], images=[Image.open(scene["image"]).convert("RGB")],
                               return_tensors="pt").to("cuda")
            with torch.no_grad():
                # no_repeat_ngram_size stops the model from looping on the same phrase
                out = model.generate(**inputs, max_new_tokens=80, do_sample=False, no_repeat_ngram_size=8)
            answer = processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
            cache[key(scene)] = " ".join(answer.split())
            print(f"[{i}/{len(todo)}] {cache[key(scene)]}")
            cache_file.write_text(json.dumps(cache), encoding="utf-8")
        del model
        torch.cuda.empty_cache()
    for scene in scenes:
        scene["vlm"] = cache[key(scene)]


def run_small_model(scenes):
    """Adds a sentence from the small facts-to-sentence model trained in this project, if it has been trained."""
    weights = ROOT / "models" / "facts2text.pt"
    if not weights.exists():
        return False
    import torch
    from facts2text import generate, load

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(weights, device)
    for scene in scenes:
        scene["small"] = generate(model, scene["facts"], device)
    return True


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    scenes = load_scenes(sys.argv[1:])
    run_vlm(scenes)
    methods = [("Template", "template"), ("Vision-language model (Qwen2-VL-2B)", "vlm")]
    if run_small_model(scenes):
        methods.append(("Small model trained in this project", "small"))

    for scene in scenes:
        for _, key in methods:
            scene[key + "_unsupported"] = fact_check(scene[key], scene["facts"])
            scene[key + "_missing"] = missing_facts(scene[key], scene["facts"])
    with open(OUT / "all_descriptions.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["run", "frame", "image", "scene", "counts", "plates"]
                    + [c for _, k in methods for c in (k, k + "_unsupported", k + "_missing")])
        for s in scenes:
            wr.writerow([s["run"], s["frame"], s["image"].name, s["facts"]["scene"], json.dumps(s["facts"]["counts"]),
                         " ".join(s["facts"]["plates"])]
                        + [c for _, k in methods
                           for c in (s[k], "; ".join(s[k + "_unsupported"]), "; ".join(s[k + "_missing"]))])

    sample = random.Random(SEED).sample(scenes, min(RATING_SCENES, len(scenes)))
    with open(OUT / "rating_sheet.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["scene_no", "run", "frame"]
                    + [c for _, k in methods for c in (k, k + "_correct(1/0)", k + "_fluent(1-5)", k + "_unsupported_details")])
        for i, s in enumerate(sample, 1):
            wr.writerow([i, s["run"], s["frame"]] + [c for _, k in methods for c in (s[k], "", "", "")])
    cards = "".join(
        f"<h3>Scene {i} ({html.escape(s['run'])}, frame {s['frame']})</h3>"
        f"<img src='{s['image'].as_uri()}' style='max-width:900px;max-height:600px'>"
        + "".join(f"<p><b>{html.escape(label)}:</b> {html.escape(s[k])}</p>" for label, k in methods) + "<hr>"
        for i, s in enumerate(sample, 1))
    (OUT / "rating_scenes.html").write_text(f"<html><body style='font-family:sans-serif'>{cards}</body></html>",
                                            encoding="utf-8")

    n = len(scenes)
    rows = [(label, 100 * sum(1 for s in scenes if not s[k + "_unsupported"]) / n,
             100 * sum(1 for s in scenes if not s[k + "_missing"]) / n) for label, k in methods]
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["method", "nothing_unsupported_%", "nothing_left_out_%"])
        wr.writerows((label, f"{a:.1f}", f"{b:.1f}") for label, a, b in rows)
    print(f"\nScenes described: {n}")
    print(f"{'method':<40}{'nothing unsupported':>22}{'nothing left out':>20}")
    for label, a, b in rows:
        print(f"{label:<40}{a:>21.1f}%{b:>19.1f}%")
    print(f"Rating sheet for {len(sample)} scenes: {OUT / 'rating_sheet.csv'} (pictures in rating_scenes.html)")


if __name__ == "__main__":
    main()
