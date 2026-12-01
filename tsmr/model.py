"""Construcción y carga del modelo (ResNet-18 con capa final de 2 clases)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as models

from .config import CLASSES


def build_model(num_classes: int = len(CLASSES)) -> nn.Module:
    """ResNet-18 sin pesos preentrenados y con ``fc`` de 512 -> num_classes.

    No se descargan pesos de ImageNet: los pesos finales ya incluyen el backbone
    afinado, por lo que el contenedor no necesita internet en tiempo de ejecución.
    """
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _extract_state_dict(obj) -> dict:
    """Acepta un state_dict plano o un checkpoint que lo envuelva."""
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict):
        raise ValueError(
            "El archivo no contiene un state_dict (se esperaba un diccionario de tensores)."
        )
    # Quita el prefijo 'module.' que deja DataParallel.
    return {(k[7:] if k.startswith("module.") else k): v for k, v in obj.items()}


def load_model(path: str | Path, device: str | torch.device = "cpu",
               num_classes: int = len(CLASSES)) -> nn.Module:
    """Carga los pesos entrenados en las Actividades 3.3/3.4 y deja el modelo en eval()."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró el modelo en '{path}'. Copia ahí el archivo de pesos "
            "(p. ej. 'modelo_final_B.pt' generado por el notebook de la Actividad 3.4) "
            "o indica otra ruta con --model / la variable TSMR_MODEL_PATH."
        )
    # weights_only=True evita ejecutar código arbitrario al deserializar el archivo.
    raw = torch.load(path, map_location=device, weights_only=True)
    state = _extract_state_dict(raw)
    model = build_model(num_classes)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"Los pesos de '{path.name}' no corresponden a una ResNet-18 con "
            f"{num_classes} clases: {exc}"
        ) from exc
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
