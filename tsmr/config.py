"""Constantes y configuración por variables de entorno.

Las constantes de aquí DEBEN coincidir con las del entrenamiento (Actividades 3.3 y 3.4):
- Clases en orden alfabético, como las asigna ``torchvision.datasets.ImageFolder``:
  índice 0 = Derecha, índice 1 = Izquierda.
- Entrada 224x224 normalizada con la media/desviación de ImageNet.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

CLASSES: tuple[str, ...] = ("Derecha", "Izquierda")
POSITIVE_CLASS = "Izquierda"  # clase positiva para precisión/exhaustividad/ROC (igual que en la 3.4)
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

REJECT_LABEL = "indeterminada"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Raíz del repositorio (tsmr/ está un nivel por debajo).
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "modelo_final_B.pt"


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"La variable {name}={raw!r} debe ser un número.") from exc


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, default))


@dataclass(frozen=True)
class Settings:
    """Configuración del servicio. Se lee de variables de entorno ``TSMR_*``."""

    model_path: Path = DEFAULT_MODEL_PATH
    device: str = "cpu"
    min_confidence: float = 0.0  # 0 = sin rechazo; ver README (no está calibrado)
    max_upload_mb: float = 10.0
    max_batch_files: int = 32
    torch_threads: int = 0  # 0 = valor por omisión de PyTorch
    stats_window: int = 1000

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_path=Path(os.getenv("TSMR_MODEL_PATH", str(DEFAULT_MODEL_PATH))),
            device=os.getenv("TSMR_DEVICE", "cpu"),
            min_confidence=_env_float("TSMR_MIN_CONFIDENCE", 0.0),
            max_upload_mb=_env_float("TSMR_MAX_UPLOAD_MB", 10.0),
            max_batch_files=_env_int("TSMR_MAX_BATCH_FILES", 32),
            torch_threads=_env_int("TSMR_TORCH_THREADS", 0),
            stats_window=_env_int("TSMR_STATS_WINDOW", 1000),
        )
