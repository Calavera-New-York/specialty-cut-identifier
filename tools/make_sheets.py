#!/usr/bin/env python3
"""Lay photos out on numbered labelling sheets.

Writes <dir>/sheet_NNNN.jpg and <dir>/index.json (sheet -> stone ids, in cell
order). Cells are numbered left to right, top to bottom, starting at 1.
"""
import argparse
import json
import os
import random

from PIL import Image, ImageDraw, ImageFont


def font(size):
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--img", default="data/img")
    ap.add_argument("--ids", help="file with one stone id per line (default: every photo in --img)")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cell", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep-order", action="store_true")
    a = ap.parse_args()

    if a.ids:
        ids = open(a.ids).read().split()
    else:
        ids = sorted(f[:-4] for f in os.listdir(a.img) if f.endswith(".jpg"))
    if not a.keep_order:
        random.Random(a.seed).shuffle(ids)
    os.makedirs(a.dir, exist_ok=True)
    per, f, index = a.cols * a.rows, font(22), {}
    for s in range(0, len(ids), per):
        name = f"sheet_{s // per + 1:04d}"
        sheet = Image.new("RGB", (a.cols * a.cell, a.rows * a.cell), "white")
        d = ImageDraw.Draw(sheet)
        for k, sid in enumerate(ids[s:s + per]):
            x, y = (k % a.cols) * a.cell, (k // a.cols) * a.cell
            im = Image.open(os.path.join(a.img, sid + ".jpg")).convert("RGB")
            im.thumbnail((a.cell - 4, a.cell - 4), Image.LANCZOS)
            sheet.paste(im, (x + (a.cell - im.width) // 2, y + (a.cell - im.height) // 2))
            d.rectangle([x, y, x + a.cell - 1, y + a.cell - 1], outline=(255, 0, 255))
            d.rectangle([x, y, x + 40, y + 28], fill=(255, 0, 255))
            d.text((x + 5, y + 2), str(k + 1), fill="white", font=f)
        sheet.save(os.path.join(a.dir, name + ".jpg"), quality=88)
        index[name] = ids[s:s + per]
    json.dump(index, open(os.path.join(a.dir, "index.json"), "w"))
    print(f"{len(index)} sheets, {len(ids)} photos -> {a.dir}")


if __name__ == "__main__":
    main()
