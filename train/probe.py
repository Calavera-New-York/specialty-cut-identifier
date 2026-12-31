#!/usr/bin/env python3
"""Cross-validated linear probe on frozen embeddings: a quick backbone comparison."""
import argparse
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "train")
from consensus import consensus  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("emb", nargs="+", help="embedding prefixes (data/emb/NAME)")
    ap.add_argument("--labels", default="data/labels.json")
    ap.add_argument("--min-class", type=int, default=8)
    a = ap.parse_args()
    target, _, classes = consensus(a.labels, a.min_class)
    for prefix in a.emb:
        X = np.load(prefix + ".npy")
        ids = open(prefix + ".ids").read().split()
        keep = [i for i, s in enumerate(ids) if s in target]
        X = X[keep]
        y = np.array([classes.index(target[ids[i]]) for i in keep])
        cat = np.array([classes[c].split("/")[0] for c in y])
        pred = np.zeros_like(y)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            clf = LogisticRegression(C=20, max_iter=2000).fit(X[tr], y[tr])
            pred[te] = clf.predict(X[te])
        pcat = np.array([classes[c].split("/")[0] for c in pred])
        print(f"{prefix}: n={len(y)} classes={len(classes)} label acc={np.mean(pred == y):.4f} category acc={np.mean(pcat == cat):.4f}")


if __name__ == "__main__":
    main()
