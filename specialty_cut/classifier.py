"""Classify a specialty-cut diamond photo into category and label."""
import io
import json
import os
import urllib.request

import numpy as np
import onnxruntime as ort
from PIL import Image

from .preprocess import letterbox

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

# Categories a storefront will usually want to hide or gate.
SENSITIVE = {"anatomy/penis", "anatomy/breasts", "anatomy/buttocks", "anatomy/middle_finger",
             "plant/cannabis_leaf", "object/gun"}


def fetch(url: str, timeout: float = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def load_image(src) -> Image.Image:
    """A PIL image, raw bytes, a local path or an http(s) URL."""
    if isinstance(src, Image.Image):
        return src
    if isinstance(src, (bytes, bytearray)):
        return Image.open(io.BytesIO(src))
    if str(src).startswith(("http://", "https://")):
        return Image.open(io.BytesIO(fetch(str(src))))
    return Image.open(src)


class Classifier:
    def __init__(self, model_dir: str = MODEL_DIR, threads: int = 0):
        meta = json.load(open(os.path.join(model_dir, "meta.json")))
        self.classes = meta["classes"]
        self.size = meta["size"]
        self.version = meta.get("version", "0")
        self.temperature = meta.get("temperature", 1.0)
        self.review_below = meta.get("review_below", 0.5)      # top-class probability
        self.neighbour_min = meta.get("neighbour_min", 0.75)   # cosine, to name a rare label
        self.novel_below = meta.get("novel_below", 0.0)        # cosine to nearest known photo
        self.categories = sorted({c.split("/")[0] for c in self.classes})
        self._cat_of = np.array([self.categories.index(c.split("/")[0]) for c in self.classes])
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        g = np.load(os.path.join(model_dir, "gallery.npz"))
        self.gallery = g["emb"].astype(np.float32)
        self.gallery_label = g["label"]

    def _tensor(self, src) -> np.ndarray:
        x = np.asarray(letterbox(load_image(src), self.size), dtype=np.float32) / 255.0
        return np.ascontiguousarray(x.transpose(2, 0, 1))

    def classify(self, src) -> dict:
        return self.classify_many([src])[0]

    def classify_many(self, sources) -> list:
        """One result per source. Deterministic: same pixels, same answer."""
        x = np.stack([self._tensor(s) for s in sources])
        logits, emb = self.session.run(None, {"image": x})
        return [self._decide(lg, e) for lg, e in zip(logits, emb)]

    def classify_views(self, sources) -> dict:
        """Several photos of ONE stone (e.g. 360 frames): logits and embeddings are averaged."""
        x = np.stack([self._tensor(s) for s in sources])
        logits, emb = self.session.run(None, {"image": x})
        e = emb.mean(0)
        return self._decide(logits.mean(0), e / np.linalg.norm(e))

    def _decide(self, logits, emb) -> dict:
        z = logits / self.temperature
        p = np.exp(z - z.max())
        p /= p.sum()
        top = int(p.argmax())
        cat_p = np.bincount(self._cat_of, weights=p, minlength=len(self.categories))
        cat = int(cat_p.argmax())
        if self._cat_of[top] != cat:   # the category vote outranks a single class
            top = int(np.where(self._cat_of == cat, p, -1).argmax())
        category, label = self.classes[top].split("/", 1)

        sims = self.gallery @ emb
        near = np.argsort(-sims)[:5]
        nn_label, nn_sim = str(self.gallery_label[near[0]]), float(sims[near[0]])
        source = "classifier"
        if label == "other":
            # A rare shape: the head only knows its category. Name it from the
            # closest labelled photo when that photo is close and agrees.
            if nn_sim >= self.neighbour_min and nn_label.split("/")[0] == category:
                label, source = nn_label.split("/", 1)[1], "neighbour"

        reasons = []
        if p[top] < self.review_below:
            reasons.append("low_confidence")
        if nn_sim < self.novel_below:
            reasons.append("unlike_known_shapes")
        if label == "other":
            reasons.append("unnamed_shape")
        if category == "unclear":
            reasons.append("unclear_photo")
        order = np.argsort(-p)[:3]
        return {
            "category": category,
            "label": label,
            "confidence": round(float(p[top]), 4),
            "category_confidence": round(float(cat_p[cat]), 4),
            "status": "review" if reasons else "ok",
            "reasons": reasons,
            "label_source": source,
            "sensitive": f"{category}/{label}" in SENSITIVE,
            "alternatives": [{"label": self.classes[i], "p": round(float(p[i]), 4)} for i in order[1:]],
            "nearest": {"label": nn_label, "similarity": round(nn_sim, 4)},
            "model": self.version,
        }
