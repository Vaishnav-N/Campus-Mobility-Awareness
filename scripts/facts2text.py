"""A small character-level transformer, trained from scratch, that turns detected facts into a sentence.

The model writes the sentence around a plate mark (#); the plates themselves are filled in afterwards,
so a plate can never be miscopied by the model."""
import re

import torch
import torch.nn as nn

CHARS = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,:;=|()-'/>#")
PLATE_MARK = "#"
PAD, EOS = 0, 1
STOI = {c: i + 2 for i, c in enumerate(CHARS)}
ITOS = {i: c for c, i in STOI.items()}
VOCAB = len(CHARS) + 2
SEP = " > "
MAX_LEN = 400


def facts_to_prompt(facts):
    """{"scene": "highway", "counts": {"Car": 2}, "plates": ["ABC1234"]} -> "scene=highway|car=2|plates=1 > " """
    parts = [f"scene={facts['scene']}"]
    parts += [f"{name.lower()}={n}" for name, n in facts["counts"].items()]
    parts.append(f"plates={len(facts['plates']) or 'none'}")
    return "|".join(parts) + SEP


def join_plates(plates):
    return plates[0] if len(plates) == 1 else ", ".join(plates[:-1]) + " and " + plates[-1]


def mark_plates(text, plates):
    """Replaces the list of plates in a teacher sentence with the plate mark; None if the plates are not one clean list."""
    if not plates:
        return text
    if any(text.count(p) != 1 for p in plates):
        return None
    spots = sorted((text.find(p), p) for p in plates)
    start, end = spots[0][0], spots[-1][0] + len(spots[-1][1])
    rest = text[start:end]
    for _, p in spots:
        rest = rest.replace(p, "", 1)
    if not re.fullmatch(r"[\s,]*(?:and[\s,]*)*", rest):
        return None
    return text[:start] + PLATE_MARK + text[end:]


def fill_plates(text, plates):
    return text.replace(PLATE_MARK, join_plates(plates)) if plates else text.replace(PLATE_MARK, "")


def encode(text):
    return [STOI[c] for c in text if c in STOI]


def decode(ids):
    return "".join(ITOS[i] for i in ids if i in ITOS)


class TinyGPT(nn.Module):
    def __init__(self, d_model=192, heads=4, layers=4, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, d_model)
        block = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB)

    def forward(self, ids):
        t = ids.shape[1]
        x = self.tok(ids) + self.pos(torch.arange(t, device=ids.device))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=ids.device), diagonal=1)
        return self.head(self.norm(self.blocks(x, mask=causal)))


@torch.no_grad()
def generate(model, facts, device, max_new=240):
    """Greedy decoding: the most likely next character is added until the end mark."""
    model.eval()
    ids = encode(facts_to_prompt(facts))
    start = len(ids)
    for _ in range(max_new):
        if len(ids) >= MAX_LEN:
            break
        nxt = int(model(torch.tensor([ids], device=device))[0, -1].argmax())
        if nxt == EOS:
            break
        ids.append(nxt)
    return fill_plates(decode(ids[start:]).strip(), facts["plates"])


def load(path, device):
    model = TinyGPT().to(device)
    model.load_state_dict(torch.load(str(path), map_location=device, weights_only=True))
    return model.eval()
