#!/usr/bin/env python3
"""Score held-out predictions (train.py --folds ... --dump) the way the shipped
classifier decides, and fit its calibration.

Reports label / category accuracy, the accuracy-versus-coverage trade-off of
the review threshold, per-category recall, and how well rare labels are named
from the nearest labelled photo. With --write-meta the fitted temperature and
thresholds are written into the model's meta.json.
"""
import argparse
import collections
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from specialty_cut.classifier import Classifier  # noqa: E402


def fit_temperature(logits, y):
    best = (1e9, 1.0)
    for t in np.arange(0.3, 3.01, 0.05):
        z = logits / t
        z = z - z.max(1, keepdims=True)
        nll = -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()
        best = min(best, (nll, float(t)))
    return round(best[1], 2)


def shell(classes, gallery, gallery_label, **params):
    """A Classifier without a model file: only its decision rule."""
    c = Classifier.__new__(Classifier)
    c.classes, c.version = list(classes), "eval"
    c.categories = sorted({k.split("/")[0] for k in c.classes})
    c._cat_of = np.array([c.categories.index(k.split("/")[0]) for k in c.classes])
    c.gallery, c.gallery_label = gallery, gallery_label
    c.temperature = params.get("temperature", 1.0)
    c.review_below = params.get("review_below", 0.0)
    c.neighbour_min = params.get("neighbour_min", 0.75)
    c.novel_below = params.get("novel_below", 0.0)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dump")
    ap.add_argument("--target", type=float, default=0.99,
                    help="category accuracy wanted on stones not sent to review")
    ap.add_argument("--write-meta", help="model/meta.json to update with the calibration")
    ap.add_argument("--errors", help="write held-out mistakes here (JSON) for inspection")
    a = ap.parse_args()

    d = np.load(a.dump, allow_pickle=False)
    classes, ids, full = list(d["classes"]), d["ids"], d["full"]
    rows = []   # (id, truth head class, truth full label, result)
    folds = sorted(set(d["fold"][d["fold"] >= 0].tolist()))
    T = fit_temperature(d["logits"][d["fold"] >= 0], d["y"][d["fold"] >= 0])
    for k in folds:
        te = np.where(d["fold"] == k)[0]
        tr = d[f"train_{k}"]
        clf = shell(classes, d[f"gallery_{k}"].astype(np.float32), full[tr], temperature=T)
        for i in te:
            rows.append((ids[i], classes[d["y"][i]], full[i], clf._decide(d["logits"][i], d["emb"][i])))
    n = len(rows)
    pred_head = [f'{r["category"]}/{r["label"]}' if r["label_source"] == "classifier" else r["category"] + "/other"
                 for *_, r in rows]
    head_ok = np.array([p == t for p, (_, t, _, _) in zip(pred_head, rows)])
    cat_ok = np.array([r["category"] == t.split("/")[0] for _, t, _, r in rows])
    full_ok = np.array([f'{r["category"]}/{r["label"]}' == f for _, _, f, r in rows])
    conf = np.array([r["confidence"] for *_, r in rows])
    print(f"held-out stones: {n}   temperature {T}")
    print(f"category accuracy   {cat_ok.mean():.4f}")
    print(f"label accuracy      {head_ok.mean():.4f}   (rare labels count as '<category>/other')")
    print(f"exact-label accuracy {full_ok.mean():.4f}  (rare labels must be named correctly)")

    print("\nreview threshold: stones kept automatic vs their accuracy")
    print("  conf>=   kept    category  label")
    chosen = 0.0
    for th in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        keep = conf >= th
        print(f"  {th:4.2f}   {keep.mean():6.1%}   {cat_ok[keep].mean():.4f}    {head_ok[keep].mean():.4f}")
        if not chosen and cat_ok[keep].mean() >= a.target:
            chosen = th
    chosen = chosen or 0.9
    keep = conf >= chosen
    print(f"\nchosen review_below = {chosen}: {keep.mean():.1%} automatic at "
          f"{cat_ok[keep].mean():.2%} category / {head_ok[keep].mean():.2%} label accuracy")

    print("\nper category (held-out):  n   recall   precision")
    truth_cat = np.array([t.split("/")[0] for _, t, _, _ in rows])
    pred_cat = np.array([r["category"] for *_, r in rows])
    for c in sorted(set(truth_cat)):
        m, p = truth_cat == c, pred_cat == c
        print(f"  {c:10s} {m.sum():5d}   {(pred_cat[m] == c).mean():.3f}    {(truth_cat[p] == c).mean() if p.sum() else float('nan'):.3f}")

    rare = np.array([t.endswith("/other") for _, t, _, _ in rows])
    named = np.array([r["label_source"] == "neighbour" for *_, r in rows])
    if rare.sum():
        print(f"\nrare labels (under the head's minimum): {rare.sum()} stones; "
              f"category right {cat_ok[rare].mean():.1%}, named exactly right {full_ok[rare].mean():.1%}")
    if named.sum():
        print(f"labels taken from the nearest photo: {named.sum()}, of which exactly right {full_ok[named].mean():.1%}")

    confusions = collections.Counter((t, p) for p, (_, t, _, _) in zip(pred_head, rows) if p != t)
    print("\ntop confusions (truth -> predicted):")
    for (t, p), c in confusions.most_common(12):
        print(f"  {c:4d}  {t} -> {p}")

    if a.errors:
        json.dump([{"id": str(i), "truth": str(f), "pred": f'{r["category"]}/{r["label"]}', "conf": r["confidence"]}
                   for (i, _, f, r), ok in zip(rows, head_ok) if not ok], open(a.errors, "w"), indent=0)
    if a.write_meta:
        meta = json.load(open(a.write_meta))
        meta.update(temperature=T, review_below=chosen,
                    heldout={"stones": n, "category_accuracy": round(float(cat_ok.mean()), 4),
                             "label_accuracy": round(float(head_ok.mean()), 4),
                             "automatic_share": round(float(keep.mean()), 4),
                             "automatic_category_accuracy": round(float(cat_ok[keep].mean()), 4),
                             "automatic_label_accuracy": round(float(head_ok[keep].mean()), 4)})
        json.dump(meta, open(a.write_meta, "w"), indent=1)
        print(f"\ncalibration written to {a.write_meta}")


if __name__ == "__main__":
    main()
