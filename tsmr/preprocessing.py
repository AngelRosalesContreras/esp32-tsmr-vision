"""Preprocesamiento idéntico al de evaluación en las Actividades 3.3/3.4:
Resize(224x224) -> ToTensor -> Normalize(ImageNet). Sin aumento de datos y, en
particular, SIN volteo horizontal (convertiría Izquierda en Derecha)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from .config import IMAGE_SIZE, MEAN, STD

ImageSource = Union[str, Path, bytes, bytearray, BinaryIO, Image.Image]

EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]
)


class ImageDecodeError(ValueError):
    """La entrada no se pudo interpretar como imagen."""


def load_image(source: ImageSource) -> Image.Image:
    """Abre la fuente (ruta, bytes, archivo o PIL) y la devuelve en RGB.

    Aplica la orientación EXIF para que fotos de celular se vean como en un visor:
    en una tarea Izquierda/Derecha la orientación importa.
    """
    try:
        if isinstance(source, Image.Image):
            img = source
        elif isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(bytes(source)))
        else:  # ruta o archivo abierto
            img = Image.open(source)
        img.load()  # fuerza la decodificación: detecta archivos truncados/corruptos
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
    except FileNotFoundError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageDecodeError(f"No se pudo leer la imagen: {exc}") from exc


def preprocess(image: Image.Image) -> torch.Tensor:
    """PIL RGB -> tensor float32 [3, 224, 224] normalizado."""
    return EVAL_TRANSFORM(image)


def preprocess_batch(images: list[Image.Image]) -> torch.Tensor:
    """Lista de PIL RGB -> tensor [N, 3, 224, 224]."""
    if not images:
        raise ValueError("La lista de imágenes está vacía.")
    return torch.stack([preprocess(im) for im in images])
