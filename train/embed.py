#!/usr/bin/env python3
"""Embed every downloaded photo with a frozen pretrained backbone.

Writes <out>.npy (float32, L2-normalised, one row per photo) and <out>.ids.
Backbones are timm model names; the default is the one the shipped classifier
uses, the others are for comparison.
"""
import argparse
import os

import numpy as np
import timm
import torch
from PIL import Image

from specialty_cut.preprocess import SIZE, to_tensor


class Photos(torch.utils.data.Dataset):
    def __init__(self, paths, mean, std):
        self.paths, self.mean, self.std = paths, mean, std

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            im = Image.open(self.paths[i])
            return torch.from_numpy(to_tensor(im, self.mean, self.std)), True
        except Exception:
            return torch.zeros(3, SIZE, SIZE), False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="data/img")
    ap.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--out", default="data/emb/dinov2_s")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    kw = {"img_size": SIZE} if "dinov2" in a.backbone else {}
    model = timm.create_model(a.backbone, pretrained=True, num_classes=0, **kw).eval().to(dev)
    cfg = model.pretrained_cfg
    ids = sorted(f[:-4] for f in os.listdir(a.dir) if f.endswith(".jpg"))
    ds = Photos([os.path.join(a.dir, i + ".jpg") for i in ids], cfg["mean"], cfg["std"])
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=6)
    feats, keep = [], []
    with torch.no_grad():
        for x, ok in dl:
            f = torch.nn.functional.normalize(model(x.to(dev)), dim=-1)
            feats.append(f.cpu().numpy())
            keep.extend(ok.tolist())
            print(f"\r{len(keep)}/{len(ids)}", end="", flush=True)
    feats = np.concatenate(feats)[np.array(keep)]
    ids = [i for i, k in zip(ids, keep) if k]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.save(a.out + ".npy", feats.astype(np.float32))
    open(a.out + ".ids", "w").write("\n".join(ids) + "\n")
    print(f"\n{feats.shape} -> {a.out}.npy")


if __name__ == "__main__":
    main()
