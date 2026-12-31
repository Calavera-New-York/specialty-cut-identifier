"""Run with: python -m pytest tests   (needs the shipped model in specialty_cut/model)."""
import io
import os

import numpy as np
import pytest
from PIL import Image, ImageDraw

from specialty_cut.classifier import MODEL_DIR, Classifier
from specialty_cut.preprocess import SIZE, letterbox

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(MODEL_DIR, "model.onnx")),
                                reason="no trained model in specialty_cut/model")


def photo(w=560, h=420):
    im = Image.new("RGB", (w, h), (205, 208, 212))
    ImageDraw.Draw(im).ellipse([w * 0.3, h * 0.15, w * 0.7, h * 0.85], fill=(245, 245, 250), outline=(120, 120, 130))
    return im


@pytest.fixture(scope="module")
def clf():
    return Classifier()


def test_letterbox_keeps_whole_photo():
    out = letterbox(photo(800, 200))
    assert out.size == (SIZE, SIZE)
    assert out.getpixel((0, 0)) == (255, 255, 255)          # padded, not cropped
    assert out.getpixel((SIZE // 2, SIZE // 2)) != (255, 255, 255)


def test_deterministic(clf):
    a, b = clf.classify(photo()), clf.classify(photo())
    assert a == b


def test_batch_matches_single(clf):
    ims = [photo(), photo(420, 560)]
    many = clf.classify_many(ims)
    for im, m in zip(ims, many):
        one = clf.classify(im)
        assert (one["category"], one["label"]) == (m["category"], m["label"])
        assert abs(one["confidence"] - m["confidence"]) < 1e-3


def test_result_shape(clf):
    r = clf.classify(photo())
    assert r["category"] in clf.categories
    assert r["status"] in ("ok", "review")
    assert 0 <= r["confidence"] <= 1 and 0 <= r["category_confidence"] <= 1.0001
    assert (r["status"] == "review") == bool(r["reasons"])


def test_accepts_bytes_and_path(clf, tmp_path):
    im = photo()
    buf = io.BytesIO()
    im.save(buf, "PNG")
    p = tmp_path / "x.png"
    p.write_bytes(buf.getvalue())
    assert clf.classify(buf.getvalue())["label"] == clf.classify(str(p))["label"]


def test_gallery_is_normalised(clf):
    n = np.linalg.norm(clf.gallery[:50], axis=1)
    assert np.allclose(n, 1, atol=2e-2)
