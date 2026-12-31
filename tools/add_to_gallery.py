#!/usr/bin/env python3
"""Teach the classifier a shape without retraining: add labelled photos to the
nearest-neighbour gallery.

    python tools/add_to_gallery.py --label character/pikachu a.jpg b.jpg c.jpg

The category must be one the model knows. Stones the classifier files under
"<category>/other" (or is unsure about) that match these photos closely will
then come back with this label.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from specialty_cut.classifier import MODEL_DIR, Classifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True, help="category/label")
    ap.add_argument("--model", default=MODEL_DIR)
    ap.add_argument("photos", nargs="+", help="paths or URLs")
    a = ap.parse_args()
    clf = Classifier(a.model)
    if a.label.split("/")[0] not in clf.categories:
        raise SystemExit(f"unknown category in {a.label!r}; known: {', '.join(clf.categories)}")
    x = np.stack([clf._tensor(p) for p in a.photos])
    emb = clf.session.run(["embedding"], {"image": x})[0]
    path = os.path.join(a.model, "gallery.npz")
    np.savez_compressed(path, emb=np.concatenate([clf.gallery, emb]).astype(np.float16),
                        label=np.concatenate([clf.gallery_label, np.array([a.label] * len(a.photos))]))
    print(f"added {len(a.photos)} photos as {a.label}; gallery now {len(clf.gallery) + len(a.photos)}")


if __name__ == "__main__":
    main()
