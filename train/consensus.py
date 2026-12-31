"""Turn the grades in labels.json into one training target per stone."""
import collections
import json

# The first pass ("a") predates the anchor sheet and the final label names, so
# it counts for less than the passes made with the final rubric.
PASS_WEIGHT = {"a": 1.0}
DEFAULT_WEIGHT = 1.5


def consensus(labels_path, min_class=8):
    """Returns ({id: head class}, {id: full "category/label"}, head classes).

    A stone's label is the weighted majority `category/label` among its
    grades; ties go to the later pass. Labels with fewer than `min_class`
    stones are folded into "<category>/other" for the classifier head; the
    nearest-neighbour gallery keeps the full label.
    """
    raw = json.load(open(labels_path))
    full = {}
    for sid, grades in raw.items():
        if not grades:
            continue
        votes, last = collections.Counter(), {}
        for i, g in enumerate(grades):
            k = f'{g["category"]}/{g["label"]}'
            votes[k] += PASS_WEIGHT.get(g["pass"], DEFAULT_WEIGHT)
            last[k] = i
        full[sid] = max(votes, key=lambda k: (votes[k], last[k]))
    counts = collections.Counter(full.values())
    target = {sid: k if counts[k] >= min_class else k.split("/")[0] + "/other" for sid, k in full.items()}
    return target, full, sorted(set(target.values()))
