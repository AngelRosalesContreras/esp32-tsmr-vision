import io

import pytest
import torch
from PIL import Image

from tsmr.config import MEAN, STD
from tsmr.preprocessing import ImageDecodeError, load_image, preprocess, preprocess_batch


def test_shape_dtype_and_normalization():
    white = Image.new("RGB", (640, 480), (255, 255, 255))
    t = preprocess(white)
    assert t.shape == (3, 224, 224) and t.dtype == torch.float32
    for c in range(3):
        assert t[c].mean().item() == pytest.approx((1 - MEAN[c]) / STD[c], abs=1e-4)


def test_no_horizontal_flip_left_stays_left():
    img = Image.new("RGB", (100, 100), (0, 0, 0))
    img.paste((255, 255, 255), (0, 0, 50, 100))  # mitad izquierda blanca
    t = preprocess(img)
    assert t[:, :, :20].mean() > t[:, :, -20:].mean()


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "CMYK"])
def test_other_modes_become_rgb(mode):
    img = Image.new(mode, (30, 30))
    assert load_image(img).mode == "RGB"


def test_exif_orientation_is_applied():
    img = Image.new("RGB", (60, 40), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotar 90° para mostrar
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    assert load_image(buf.getvalue()).size == (40, 60)


def test_bytes_path_and_filelike(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (20, 10), (1, 2, 3)).save(p)
    assert load_image(p).size == load_image(str(p)).size == load_image(p.read_bytes()).size == (20, 10)
    with open(p, "rb") as fh:
        assert load_image(fh).size == (20, 10)


@pytest.mark.parametrize("bad", [b"", b"esto no es una imagen", b"\x89PNG\r\n\x1a\n" + b"0" * 10])
def test_invalid_bytes_raise_decode_error(bad):
    with pytest.raises(ImageDecodeError):
        load_image(bad)


def test_missing_file_raises_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "nope.png")


def test_batch_stack_and_empty():
    imgs = [Image.new("RGB", (10 + i, 12), (i, i, i)) for i in range(3)]
    assert preprocess_batch(imgs).shape == (3, 3, 224, 224)
    with pytest.raises(ValueError):
        preprocess_batch([])
