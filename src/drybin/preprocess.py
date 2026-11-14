"""One shared preprocessing function, used on the laptop AND on the Raspberry Pi.

A mismatch between the preprocessing used at export/calibration time and at
inference time is the #1 cause of "works on the laptop, fails on the Pi", so
every script in this repo imports *this* file instead of re-implementing it.

Pipeline (identical to torchvision's ImageNet eval transform):
    1. open image, apply EXIF rotation (phone photos), convert to RGB
    2. resize so the SHORTER side is 256 px (bilinear, keeps aspect ratio)
    3. center-crop 224 x 224
    4. scale to [0, 1], normalise with ImageNet mean / std
    5. HWC -> NCHW float32, shape (1, 3, 224, 224)

Only Pillow + NumPy are needed (no torchvision on the Pi).
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageOps

RESIZE_SHORT = 256
CROP = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_rgb(path: Union[str, Path]) -> Image.Image:
    """Open an image file as an upright RGB PIL image."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def resize_and_crop(im: Image.Image) -> Image.Image:
    """Resize shorter side to 256 (torchvision rounding), then center-crop 224."""
    w, h = im.size
    if w <= h:
        new_w, new_h = RESIZE_SHORT, int(RESIZE_SHORT * h / w)
    else:
        new_w, new_h = int(RESIZE_SHORT * w / h), RESIZE_SHORT
    im = im.resize((new_w, new_h), Image.BILINEAR)
    left = int(round((new_w - CROP) / 2.0))
    top = int(round((new_h - CROP) / 2.0))
    return im.crop((left, top, left + CROP, top + CROP))


def to_tensor_array(im: Image.Image) -> np.ndarray:
    """224x224 RGB PIL image -> normalised float32 array of shape (1, 3, 224, 224)."""
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def preprocess_pil(im: Image.Image) -> np.ndarray:
    return to_tensor_array(resize_and_crop(im.convert("RGB")))


def preprocess(path: Union[str, Path]) -> np.ndarray:
    """Image path -> float32 NCHW array (1, 3, 224, 224), ImageNet-normalised."""
    return preprocess_pil(load_rgb(path))


def list_images(folder: Union[str, Path]) -> list[Path]:
    """All image files in a folder (non-recursive), sorted by name."""
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file())


# ----------------------------------------------------------------------------------------------
# Per-model preprocessing + test-time-augmentation views (used by modes / ensembles / CLIP).
# The defaults below reproduce `preprocess()` exactly, so MobileNetV2 behaves as before.
# ----------------------------------------------------------------------------------------------
from dataclasses import dataclass  # noqa: E402

_INTERP = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC}
VIEWS = ("orig", "flip", "crop5")


@dataclass(frozen=True)
class PreprocessSpec:
    resize: int = RESIZE_SHORT          # shorter side after resize
    crop: int = CROP                    # square crop fed to the model
    mean: tuple = tuple(MEAN.tolist())
    std: tuple = tuple(STD.tolist())
    interpolation: str = "bilinear"

    @classmethod
    def from_dict(cls, d: dict | None) -> "PreprocessSpec":
        d = dict(d or {})
        for k in ("mean", "std"):
            if k in d:
                d[k] = tuple(float(v) for v in d[k])
        return cls(**d)


def _resize_short(im: Image.Image, spec: PreprocessSpec) -> Image.Image:
    w, h = im.size
    if w <= h:
        size = (spec.resize, int(spec.resize * h / w))
    else:
        size = (int(spec.resize * w / h), spec.resize)
    return im.resize(size, _INTERP[spec.interpolation])


def _crop(im: Image.Image, left: int, top: int, c: int) -> Image.Image:
    return im.crop((left, top, left + c, top + c))


def _to_array(im: Image.Image, spec: PreprocessSpec) -> np.ndarray:
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - np.asarray(spec.mean, np.float32)) / np.asarray(spec.std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def preprocess_views(im: Image.Image, spec: PreprocessSpec = PreprocessSpec(),
                     views=("orig",)) -> list[np.ndarray]:
    """Return one (1,3,C,C) array per view.

    orig  = center crop (identical to preprocess() for the default spec)
    flip  = horizontally mirrored center crop
    crop5 = the four corner crops + center crop (5 arrays)
    """
    r = _resize_short(im.convert("RGB"), spec)
    w, h, c = r.size[0], r.size[1], spec.crop
    cl, ct = int(round((w - c) / 2.0)), int(round((h - c) / 2.0))
    center = _crop(r, cl, ct, c)
    out = []
    for v in views:
        if v == "orig":
            out.append(_to_array(center, spec))
        elif v == "flip":
            out.append(_to_array(center.transpose(Image.FLIP_LEFT_RIGHT), spec))
        elif v == "crop5":
            for (l, t) in ((0, 0), (w - c, 0), (0, h - c), (w - c, h - c), (cl, ct)):
                out.append(_to_array(_crop(r, l, t, c), spec))
        else:
            raise ValueError(f"unknown view {v!r}; choose from {VIEWS}")
    return out
