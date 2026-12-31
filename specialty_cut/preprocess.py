"""Photo -> model input. One definition, shared by training and inference."""
import numpy as np
from PIL import Image

SIZE = 224
PAD = (255, 255, 255)


def letterbox(im: Image.Image, size: int = SIZE) -> Image.Image:
    """Whole photo, aspect preserved, centred on a white square.

    No crop: the outline is the signal and a centre crop can cut it off.
    """
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), PAD)
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def to_tensor(im: Image.Image, mean, std, size: int = SIZE) -> np.ndarray:
    x = np.asarray(letterbox(im, size), dtype=np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))
