"""Fixtures compartidas.

Los tests NO necesitan el modelo real: usan una ResNet-18 con pesos aleatorios, suficiente
para verificar el cableado (forma de tensores, softmax, lotes, API, errores). La calidad
del modelo real se mide con `python -m tsmr evaluate`, no con estos tests.
"""

import io
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tsmr.model import build_model  # noqa: E402
from tsmr.pipeline import InferencePipeline  # noqa: E402


@pytest.fixture(scope="session")
def random_weights(tmp_path_factory) -> Path:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("weights") / "random.pt"
    torch.save(build_model().state_dict(), path)
    return path


@pytest.fixture(scope="session")
def pipeline(random_weights) -> InferencePipeline:
    return InferencePipeline.from_checkpoint(random_weights)


def make_png_bytes(color=(200, 30, 30), size=(96, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def png_bytes() -> bytes:
    return make_png_bytes()


@pytest.fixture()
def image_files(tmp_path) -> list[Path]:
    paths = []
    for i, color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255), (120, 120, 120)]):
        p = tmp_path / f"img{i}.png"
        Image.new("RGB", (80 + 10 * i, 60), color).save(p)
        paths.append(p)
    return paths
