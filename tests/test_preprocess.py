import numpy as np
import pytest
from PIL import Image

from drybin.preprocess import MEAN, STD, list_images, preprocess, preprocess_pil, resize_and_crop


def test_shape_dtype_layout(tmp_path):
    p = tmp_path / "a.jpg"
    Image.new("RGB", (640, 480), (10, 200, 30)).save(p)
    x = preprocess(p)
    assert x.shape == (1, 3, 224, 224)
    assert x.dtype == np.float32
    assert x.flags["C_CONTIGUOUS"]


def test_solid_colour_normalisation():
    im = Image.new("RGB", (300, 300), (255, 0, 128))
    x = preprocess_pil(im)
    expected = (np.array([255, 0, 128], dtype=np.float32) / 255.0 - MEAN) / STD
    np.testing.assert_allclose(x[0, :, 112, 112], expected, atol=1e-5)


@pytest.mark.parametrize("size", [(640, 480), (480, 640), (224, 224), (1000, 257)])
def test_shorter_side_256_then_crop_224(size):
    assert resize_and_crop(Image.new("RGB", size)).size == (224, 224)


def test_grayscale_and_rgba_inputs(tmp_path):
    for mode in ("L", "RGBA", "P"):
        p = tmp_path / f"{mode}.png"
        Image.new(mode, (320, 240)).save(p)
        assert preprocess(p).shape == (1, 3, 224, 224)


def test_exif_rotation_is_applied(tmp_path):
    # left half red, right half blue; EXIF orientation 6 = rotate 90 deg clockwise on display
    im = Image.new("RGB", (400, 300), (255, 0, 0))
    im.paste((0, 0, 255), (200, 0, 400, 300))
    exif = Image.Exif()
    exif[0x0112] = 6
    p = tmp_path / "rot.jpg"
    im.save(p, exif=exif, quality=95)
    x = preprocess(p)
    top = x[0, :, 5, 112] * STD + MEAN
    bottom = x[0, :, 218, 112] * STD + MEAN
    assert top[0] > 0.8 and top[2] < 0.2        # displayed top is red
    assert bottom[2] > 0.8 and bottom[0] < 0.2  # displayed bottom is blue


def test_matches_torchvision_reference():
    tv = pytest.importorskip("torchvision.transforms")
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (375, 500, 3), dtype=np.uint8))
    ref = tv.Compose([tv.Resize(256), tv.CenterCrop(224), tv.ToTensor(),
                      tv.Normalize(MEAN.tolist(), STD.tolist())])(im).numpy()[None]
    np.testing.assert_allclose(preprocess_pil(im), ref, atol=1e-5)


def test_list_images_filters_extensions(tmp_path):
    for n in ("b.jpg", "a.PNG", "notes.txt", "c.jpeg"):
        (tmp_path / n).write_bytes(b"x")
    assert [p.name for p in list_images(tmp_path)] == ["a.PNG", "b.jpg", "c.jpeg"]
