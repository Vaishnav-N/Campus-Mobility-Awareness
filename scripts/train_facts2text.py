"""Train the small facts-to-sentence model on teacher-written pairs and test it on held-out facts."""
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

import re

from describe_vlm import OWNER_ANY_RE, STYLE_RE, fact_check, missing_facts, repeats_itself
from facts2text import EOS, MAX_LEN, PAD, SEP, TinyGPT, encode, facts_to_prompt, generate, mark_plates

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "datasets" / "facts2text" / "pairs_v3.jsonl"
WEIGHTS = ROOT / "models" / "facts2text.pt"
OUT = ROOT / "runs" / "facts2text"
EPOCHS = 80
BATCH = 64
SEED = 0


def batches(rows, device):
    random.shuffle(rows)
    for i in range(0, len(rows), BATCH):
        chunk = rows[i:i + BATCH]
        width = max(len(ids) for ids, _ in chunk)
        x = torch.full((len(chunk), width), PAD, dtype=torch.long)
        y = torch.full((len(chunk), width), -100, dtype=torch.long)   # -100: position not scored
        for r, (ids, start) in enumerate(chunk):
            x[r, :len(ids)] = torch.tensor(ids)
            y[r, start - 1:len(ids) - 1] = torch.tensor(ids[start:])  # only the sentence part is learned
        yield x.to(device), y.to(device)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    WEIGHTS.parent.mkdir(exist_ok=True)

    pairs = [json.loads(line) for line in PAIRS.read_text(encoding="utf-8").splitlines() if line.strip()]
    total = len(pairs)
    # Lessons are re-checked with the current fact check; looping sentences and unmeasured activities are dropped
    pairs = [p for p in pairs
             if not fact_check(p["text"], p["facts"]) and not missing_facts(p["text"], p["facts"])
             and not repeats_itself(p["text"])
             and not STYLE_RE.search(re.sub(re.escape(p["facts"]["scene"]), " ", p["text"], flags=re.I))
             and not OWNER_ANY_RE.search(p["text"]) and mark_plates(p["text"], p["facts"]["plates"]) is not None]
    print(f"Lessons kept after re-checking: {len(pairs)} of {total}")
    random.shuffle(pairs)
    held_out = pairs[:max(50, len(pairs) // 10)]
    train = pairs[len(held_out):]

    rows = []
    for p in train:
        prompt = encode(facts_to_prompt(p["facts"]))
        ids = prompt + encode(mark_plates(p["text"], p["facts"]["plates"])) + [EOS]
        if len(ids) <= MAX_LEN:
            rows.append((ids, len(prompt)))
    print(f"Training pairs: {len(rows)}   held-out pairs: {len(held_out)}   device: {device}")

    model = TinyGPT().to(device)
    print(f"Model size: {sum(p.numel() for p in model.parameters()):,} parameters")
    steps = EPOCHS * ((len(rows) + BATCH - 1) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in batches(rows, device):
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total, n = total + loss.item(), n + 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:>2}/{EPOCHS}   loss {total / n:.3f}")
    torch.save(model.state_dict(), str(WEIGHTS))

    test = held_out[:200]
    consistent = complete = plates_ok = 0
    lines = []
    for p in test:
        text = generate(model, p["facts"], device)
        problems, missing = fact_check(text, p["facts"]), missing_facts(text, p["facts"])
        consistent += not problems
        complete += not missing
        plates_ok += all(plate in text for plate in p["facts"]["plates"])
        lines.append({"facts": p["facts"], "teacher": p["text"], "student": text,
                      "problems": problems, "missing": missing})
    (OUT / "held_out.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")

    print(f"\nHeld-out fact sets: {len(test)}")
    print(f"Sentences with nothing unsupported: {100 * consistent / len(test):.1f}%")
    print(f"Sentences that leave no fact out: {100 * complete / len(test):.1f}%")
    print(f"Sentences that copy every plate correctly: {100 * plates_ok / len(test):.1f}%")
    for x in lines[:5]:
        print(f"\nfacts:   {facts_to_prompt(x['facts']).replace(SEP, '')}\nteacher: {x['teacher']}\nstudent: {x['student']}")


if __name__ == "__main__":
    main()
