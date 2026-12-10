"""Scene facts and template sentences built only from detector, tracker and plate-reader outputs."""
from collections import Counter

ORDER = ["Car", "Truck", "Bus", "Motorcycle", "Bicycle", "E-scooter", "Person"]
PLURAL = {"Car": "cars", "Truck": "trucks", "Bus": "buses", "Motorcycle": "motorcycles",
          "Bicycle": "bicycles", "E-scooter": "e-scooters", "Person": "people"}
SINGULAR = {k: k.lower() for k in ORDER}


def collect_facts(scene, scene_prob, in_view):
    """in_view: list of (class name, plate or "") for the road users tracked in the current frame."""
    counts = Counter(name for name, _ in in_view)
    plates = sorted({plate for _, plate in in_view if plate})
    return {"scene": scene, "scene_confidence": round(scene_prob, 2),
            "counts": {k: counts[k] for k in ORDER if counts[k]}, "plates": plates}


def join(items):
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def template_sentence(facts):
    counts = facts["counts"]
    seen = [f"{n} {SINGULAR[k] if n == 1 else PLURAL[k]}" for k, n in counts.items()]
    text = "Scene type unclear. " if facts["scene"] == "unclear" else f"Scene: {facts['scene']}. "
    # Counts are of tracked road users; distant or hidden ones are not counted, hence "at least"
    text += f"At least {join(seen)} in view." if seen else "No road users in view."
    if facts["plates"]:
        label = "Plate read" if len(facts["plates"]) == 1 else "Plates read"
        text += f" {label}: {', '.join(facts['plates'])}."
    return text
