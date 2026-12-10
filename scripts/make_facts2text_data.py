"""Training pairs for the small facts-to-sentence model: random fact sets, each with a sentence written by Qwen2-VL-2B.

Only sentences that state nothing unsupported, leave no fact out, say "at least" before counts
and say "people" (not "pedestrians") are kept. The file is appended to, so the run can be resumed.
"""
import json
import random
import string
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from describe_vlm import MODEL, fact_check, missing_facts, prompt_for
from facts2text import MAX_LEN, encode, facts_to_prompt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "datasets" / "facts2text" / "pairs_v3.jsonl"   # v1: few large counts, omissions allowed; v2: exact counts, "pedestrians"
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
BATCH = 16

SCENES = ["street", "highway", "parking lot", "crosswalk", "campus", "downtown", "residential neighborhood",
          "plaza", "bus station (indoor)", "gas station", "driveway", "alley", "bridge", "park", "promenade",
          "parking garage (outdoor)", "parking garage (indoor)", "courtyard", "building facade", "sidewalk",
          "train station (platform)", "field road", "forest road", "market (outdoor)", "office building",
          "unclear", "unclear", "unclear"]   # "unclear" is what the system reports when the scene model is unsure
CLASSES = ["Car", "Truck", "Bus", "Motorcycle", "Bicycle", "E-scooter", "Person"]
PRESENT = {"Car": 0.8, "Truck": 0.3, "Bus": 0.15, "Motorcycle": 0.1, "Bicycle": 0.25, "E-scooter": 0.25, "Person": 0.6}
LETTERS, DIGITS = string.ascii_uppercase, string.digits
PLATE_SHAPES = ["LLLDDDD", "LLDDLLL", "DLLLDDD", "LLLDDD", "DDDLLL", "LLLLDDD", "DLLDDDD", "LLDDDDL"]


def random_plate(rng):
    return "".join(rng.choice(LETTERS if c == "L" else DIGITS) for c in rng.choice(PLATE_SHAPES))


def random_facts(rng):
    counts = {}
    for name in CLASSES:
        if rng.random() < PRESENT[name]:
            if name in ("Car", "Person"):   # busy scenes are common: half the time any count from 1 to 25
                counts[name] = rng.randint(1, 25) if rng.random() < 0.5 else min(25, 1 + int(rng.expovariate(0.45)))
            else:
                counts[name] = rng.randint(1, 8) if rng.random() < 0.3 else min(8, 1 + int(rng.expovariate(1.0)))
    vehicles = sum(counts.get(k, 0) for k in ("Car", "Truck", "Bus"))
    plates = sorted({random_plate(rng) for _ in range(min(vehicles, rng.choice([0, 0, 1, 1, 2, 2, 3, 3, 4, 5])))})
    return {"scene": rng.choice(SCENES), "counts": counts, "plates": plates}


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = len(OUT.read_text(encoding="utf-8").splitlines()) if OUT.exists() else 0
    rng = random.Random(done)   # a resumed run continues with new fact sets

    model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda")
    processor = AutoProcessor.from_pretrained(MODEL)
    tok = processor.tokenizer
    tok.padding_side = "left"

    kept, tried = done, 0
    with open(OUT, "a", encoding="utf-8") as f:
        while kept < TARGET:
            batch = [random_facts(rng) for _ in range(BATCH)]
            texts = [processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt_for(facts)}]}],
                add_generation_prompt=True) for facts in batch]
            inputs = tok(texts, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=70, do_sample=False)
            answers = tok.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for facts, answer in zip(batch, answers):
                text = " ".join(answer.split())
                tried += 1
                fits = len(encode(facts_to_prompt(facts))) + len(encode(text)) + 1 <= MAX_LEN
                worded = "pedestrian" not in text.lower() and (not facts["counts"] or "at least" in text.lower())
                if text and fits and worded and not fact_check(text, facts) and not missing_facts(text, facts):
                    f.write(json.dumps({"facts": facts, "text": text}) + "\n")
                    kept += 1
            f.flush()
            print(f"kept {kept}/{TARGET}   (teacher sentences passing the fact check so far: "
                  f"{100 * (kept - done) / tried:.0f}%)", end="\r")
    print(f"\nPairs saved: {kept} in {OUT}")


if __name__ == "__main__":
    main()
