#!/usr/bin/env python3
"""Fine-tune a pretrained backbone on the labelled photos and export it.

    python train/train.py --folds 5 --dump cv.npz        # held-out predictions
    python train/train.py --out model                    # final model, all data

The exported model is one ONNX graph: photo tensor -> (class logits, L2
embedding). `model/meta.json` carries the class list and preprocessing;
`model/gallery.npz` the embedding and full label of every training photo, used
at inference for the nearest-neighbour check and for rare labels.
"""
import argparse
import json
import os
import sys

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, "train")
sys.path.insert(0, ".")
from consensus import consensus  # noqa: E402
from specialty_cut.preprocess import SIZE, letterbox  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def load_pixels(ids, img_dir, cache):
    """All photos letterboxed to SIZE, as one uint8 array (cached on disk)."""
    if os.path.exists(cache) and os.path.exists(cache + ".ids") and open(cache + ".ids").read().split() == ids:
        return np.load(cache, mmap_mode="r")
    px = np.zeros((len(ids), SIZE, SIZE, 3), np.uint8)
    for i, sid in enumerate(ids):
        px[i] = np.asarray(letterbox(Image.open(os.path.join(img_dir, sid + ".jpg"))))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.save(cache, px)
    open(cache + ".ids", "w").write("\n".join(ids))
    return px


def augment(x):
    """x: float batch (B,3,H,W) in 0..1 on device. Mild geometry, strong photometry.

    No flips and only small rotations: letters and digits are not mirror- or
    rotation-invariant (b/d, p/q, 6/9, n/u).
    """
    b = x.shape[0]
    ang = (torch.rand(b, device=x.device) - 0.5) * 2 * np.deg2rad(20)
    scale = 0.8 + 0.45 * torch.rand(b, device=x.device)       # zoom out and in
    tx = (torch.rand(b, 2, device=x.device) - 0.5) * 0.3
    cos, sin = torch.cos(ang) * scale, torch.sin(ang) * scale
    theta = torch.stack([torch.stack([cos, -sin, tx[:, 0]], 1), torch.stack([sin, cos, tx[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x - 1, grid, padding_mode="zeros", align_corners=False) + 1   # pad with white
    gain = 0.75 + 0.5 * torch.rand(b, 1, 1, 1, device=x.device)
    bias = (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.2
    x = (x - 0.5) * gain + 0.5 + bias
    grey = x.mean(1, keepdim=True)
    sat = torch.rand(b, 1, 1, 1, device=x.device) * 1.3        # 0 = greyscale: colour is not the signal
    x = grey + (x - grey) * sat
    inv = (torch.rand(b, 1, 1, 1, device=x.device) < 0.1).float()   # dark-background rigs
    x = inv * (1 - x) + (1 - inv) * x
    return x.clamp(0, 1)


class Net(nn.Module):
    def __init__(self, backbone, n_classes, size=SIZE):
        super().__init__()
        kw = {"img_size": size} if "dinov2" in backbone else {}
        self.body = timm.create_model(backbone, pretrained=True, num_classes=0, **kw)
        cfg = self.body.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        self.head = nn.Linear(self.body.num_features, n_classes)

    def forward(self, x):
        """x: (B,3,H,W) RGB in 0..1. Normalisation lives in the graph."""
        f = self.body((x - self.mean) / self.std)
        return self.head(f), F.normalize(f, dim=-1)


def run(px, y, train_idx, n_classes, a, test_idx=None, log=""):
    net = Net(a.backbone, n_classes).to(DEV)
    decay = [p for n, p in net.body.named_parameters()]
    opt = torch.optim.AdamW([{"params": decay, "lr": a.lr}, {"params": net.head.parameters(), "lr": a.lr * 10}],
                            weight_decay=0.05)
    steps = a.epochs * (len(train_idx) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 10], total_steps=steps, pct_start=0.1)
    counts = np.bincount(y[train_idx], minlength=n_classes)
    w = (1.0 / np.maximum(counts, 1)) ** 0.5                     # soften the 40:1 imbalance
    sampler_p = w[y[train_idx]] / w[y[train_idx]].sum()
    rng = np.random.default_rng(a.seed)
    yt = torch.from_numpy(y)
    for ep in range(a.epochs):
        net.train()
        order = rng.choice(train_idx, size=(len(train_idx) // a.batch) * a.batch, p=sampler_p)
        tot = 0.0
        for s in range(0, len(order), a.batch):
            idx = np.sort(order[s:s + a.batch])
            x = torch.from_numpy(np.ascontiguousarray(px[idx])).to(DEV).permute(0, 3, 1, 2).float() / 255
            logits, _ = net(augment(x))
            loss = F.cross_entropy(logits, yt[idx].to(DEV), label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        msg = f"{log}epoch {ep + 1}/{a.epochs} loss {tot / (len(order) // a.batch):.3f}"
        if test_idx is not None and (ep + 1) % 2 == 0:
            lg, _ = predict(net, px, test_idx, a.batch)
            msg += f" held-out acc {np.mean(lg.argmax(1) == y[test_idx]):.4f}"
        print(msg, flush=True)
    return net


@torch.no_grad()
def predict(net, px, idx, batch):
    net.eval()
    logits, embs = [], []
    for s in range(0, len(idx), batch * 2):
        j = idx[s:s + batch * 2]
        x = torch.from_numpy(np.ascontiguousarray(px[j])).to(DEV).permute(0, 3, 1, 2).float() / 255
        lg, e = net(x)
        logits.append(lg.float().cpu().numpy())
        embs.append(e.float().cpu().numpy())
    return np.concatenate(logits), np.concatenate(embs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--img", default="data/img")
    ap.add_argument("--labels", default="data/labels.json")
    ap.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-class", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=0, help="k-fold cross-validation instead of a final model")
    ap.add_argument("--only-fold", type=int, default=-1, help="with --folds: run just this fold (quick check)")
    ap.add_argument("--dump", help="with --folds: write held-out logits/embeddings here (.npz)")
    ap.add_argument("--out", default="model")
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    target, full, classes = consensus(a.labels, a.min_class)
    ids = sorted(s for s in target if os.path.exists(os.path.join(a.img, s + ".jpg")))
    y = np.array([classes.index(target[s]) for s in ids])
    px = load_pixels(ids, a.img, f"data/cache/px{SIZE}.npy")
    print(f"{len(ids)} photos, {len(classes)} classes, device {DEV}")

    if a.folds:
        logits = np.zeros((len(ids), len(classes)), np.float32)
        embs, fold_of, gallery = None, np.full(len(ids), -1), {}
        for k, (tr, te) in enumerate(StratifiedKFold(a.folds, shuffle=True, random_state=a.seed).split(px, y)):
            if a.only_fold >= 0 and k != a.only_fold:
                continue
            net = run(px, y, tr, len(classes), a, te, log=f"fold {k}: ")
            lg, e = predict(net, px, te, a.batch)
            if embs is None:
                embs = np.zeros((len(ids), e.shape[1]), np.float32)
            logits[te], embs[te], fold_of[te] = lg, e, k
            # the fold's own embedding of its training photos: the gallery its
            # held-out photos would be matched against
            gallery[f"gallery_{k}"] = predict(net, px, tr, a.batch)[1].astype(np.float16)
            gallery[f"train_{k}"] = tr
            print(f"fold {k}: acc {np.mean(lg.argmax(1) == y[te]):.4f}", flush=True)
        done = fold_of >= 0
        print(f"cross-validated label accuracy {np.mean(logits[done].argmax(1) == y[done]):.4f}")
        if a.dump:
            np.savez(a.dump, ids=np.array(ids), y=y, logits=logits, emb=embs, fold=fold_of,
                     classes=np.array(classes), full=np.array([full[s] for s in ids]), **gallery)
        return

    net = run(px, y, np.arange(len(ids)), len(classes), a)
    os.makedirs(a.out, exist_ok=True)
    _, emb = predict(net, px, np.arange(len(ids)), a.batch)
    np.savez_compressed(os.path.join(a.out, "gallery.npz"), emb=emb.astype(np.float16),
                        label=np.array([full[s] for s in ids]))
    net = net.cpu().eval()
    torch.onnx.export(net, torch.zeros(1, 3, SIZE, SIZE), os.path.join(a.out, "model.onnx"),
                      input_names=["image"], output_names=["logits", "embedding"],
                      dynamic_axes={"image": {0: "n"}, "logits": {0: "n"}, "embedding": {0: "n"}},
                      opset_version=17, dynamo=False)
    json.dump({"classes": classes, "size": SIZE, "backbone": a.backbone, "photos": len(ids)},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(f"wrote {a.out}/model.onnx, meta.json, gallery.npz")


if __name__ == "__main__":
    main()
