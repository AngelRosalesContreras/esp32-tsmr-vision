"""Evaluación del modelo sobre una carpeta etiquetada (estructura ImageFolder):

    raiz/
      Derecha/*.jpg
      Izquierda/*.jpg
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import CLASSES, IMAGE_EXTENSIONS, POSITIVE_CLASS
from .metrics import summarize
from .pipeline import InferencePipeline


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def collect_labeled(root: str | Path, classes=CLASSES) -> tuple[list[Path], list[int]]:
    """Devuelve (rutas, índices de clase) leyendo las subcarpetas con nombre de clase."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"No existe la carpeta '{root}'.")
    subdirs = sorted(d.name for d in root.iterdir() if d.is_dir())
    unknown = [d for d in subdirs if d not in classes]
    if unknown:
        raise ValueError(
            f"Subcarpetas que no son clases conocidas: {unknown}. Se esperaban solo: {list(classes)}."
        )
    paths, labels = [], []
    for idx, name in enumerate(classes):
        for p in list_images(root / name):
            paths.append(p)
            labels.append(idx)
    if not paths:
        raise ValueError(f"No se encontraron imágenes en '{root}/<clase>/'.")
    return paths, labels


def evaluate_folder(pipeline: InferencePipeline, root: str | Path, batch_size: int = 16) -> dict:
    """Corre el pipeline sobre la carpeta y devuelve métricas + predicciones por imagen."""
    paths, labels = collect_labeled(root, pipeline.classes)
    preds, stats = pipeline.predict_batch(paths, batch_size=batch_size)

    keep = [i for i, p in enumerate(preds) if p.ok]
    skipped = [{"source": preds[i].source, "error": preds[i].error} for i in range(len(preds)) if not preds[i].ok]
    y_true = [labels[i] for i in keep]
    probs = np.array([[preds[i].probabilities[c] for c in pipeline.classes] for i in keep])

    metrics = summarize(y_true, probs, pipeline.classes, POSITIVE_CLASS)
    rows = []
    for i in keep:
        p = preds[i]
        rows.append({
            "image": str(paths[i]),
            "true": pipeline.classes[labels[i]],
            "pred": p.label,
            "decision": p.decision,
            "confidence": p.confidence,
            "p_" + POSITIVE_CLASS: p.probabilities[POSITIVE_CLASS],
            "correct": p.label == pipeline.classes[labels[i]],
            "total_ms": p.timings_ms["total"],
        })
    return {"metrics": metrics, "predictions": rows, "skipped": skipped, "batch_stats": stats.to_dict()}
