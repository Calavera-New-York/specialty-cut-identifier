#!/usr/bin/env python3
"""Merge graded sheets into data/labels.json.

Each pass is  <sheets dir>:<grades dir or file>:<tag>.  A grades file is
{"sheet_0001": ["category/label", ...], ...}; a directory is read as all of its
*.json files. Answers are normalised through data/aliases.json (synonyms ->
canonical label) and checked against the closed category list.

labels.json:  {stone id: [{"pass": tag, "category": c, "label": l}, ...]}
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

CATEGORIES = ["letter", "number", "symbol", "animal", "character", "plant",
              "object", "anatomy", "geometric", "standard", "unclear"]


def load_grades(path):
    files = sorted(glob.glob(os.path.join(path, "*.json"))) if os.path.isdir(path) else [path]
    out = {}
    for f in files:
        out.update(json.load(open(f)))
    return out


def normalise(answer, aliases):
    a = answer.strip().lower().replace(" ", "_")
    if a in ("-", ""):
        return None
    if "/" not in a:
        raise ValueError(answer)
    cat, lab = a.split("/", 1)
    lab = re.sub(r"[^a-z0-9_]+", "_", lab).strip("_")
    key = f"{cat}/{lab}"
    key = aliases.get(key, key)
    cat, lab = key.split("/", 1)
    if cat not in CATEGORIES or not lab:
        raise ValueError(answer)
    return cat, lab


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("passes", nargs="+")
    ap.add_argument("--labels", default="data/labels.json")
    ap.add_argument("--aliases", default="data/aliases.json")
    ap.add_argument("--fresh", action="store_true", help="start from empty instead of adding to --labels")
    a = ap.parse_args()

    aliases = json.load(open(a.aliases)) if os.path.exists(a.aliases) else {}
    labels = {} if a.fresh or not os.path.exists(a.labels) else json.load(open(a.labels))
    bad = 0
    for spec in a.passes:
        sheets, grades, tag = spec.split(":")
        index = json.load(open(os.path.join(sheets, "index.json")))
        got = load_grades(grades)
        missing = [s for s in index if s not in got]
        if missing:
            print(f"{tag}: {len(missing)} sheets ungraded, e.g. {missing[:3]}", file=sys.stderr)
        for sheet, ids in index.items():
            cells = got.get(sheet)
            if cells is None:
                continue
            if len(cells) < len(ids):
                print(f"{tag}: {sheet} has {len(cells)} answers for {len(ids)} cells", file=sys.stderr)
                bad += 1
                continue
            for sid, ans in zip(ids, cells):
                try:
                    n = normalise(ans, aliases)
                except ValueError:
                    print(f"{tag}: {sheet}: bad answer {ans!r}", file=sys.stderr)
                    bad += 1
                    continue
                if n is None:
                    continue
                rec = [g for g in labels.get(sid, []) if g["pass"] != tag]
                rec.append({"pass": tag, "category": n[0], "label": n[1]})
                labels[sid] = rec
    json.dump(labels, open(a.labels, "w"), indent=0, sort_keys=True)
    tally = collections.Counter(f'{g["category"]}/{g["label"]}' for v in labels.values() for g in v)
    print(f"{len(labels)} stones, {sum(tally.values())} grades, {len(tally)} distinct labels, {bad} problems")


if __name__ == "__main__":
    main()
