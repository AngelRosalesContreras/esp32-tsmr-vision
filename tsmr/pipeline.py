"""Pipeline de inferencia: carga -> preprocesamiento -> inferencia -> postprocesamiento.

Postprocesamiento: softmax sobre los dos logits, clase de mayor probabilidad y,
opcionalmente, rechazo por baja confianza (``min_confidence``). Con 2 clases la
confianza máxima siempre es >= 0.5, así que ``min_confidence`` <= 0.5 equivale a no rechazar.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import torch

from .config import CLASSES, REJECT_LABEL
from .model import load_model
from .preprocessing import ImageDecodeError, ImageSource, load_image, preprocess


@dataclass
class Prediction:
    source: Optional[str] = None
    label: Optional[str] = None            # clase de mayor probabilidad
    label_index: Optional[int] = None
    confidence: Optional[float] = None     # probabilidad de esa clase (softmax)
    probabilities: dict = field(default_factory=dict)
    accepted: Optional[bool] = None        # confianza >= min_confidence
    decision: Optional[str] = None         # label si se acepta; "indeterminada" si no
    image_size: Optional[tuple] = None     # (ancho, alto) de la imagen original
    timings_ms: dict = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["image_size"] is not None:
            d["image_size"] = list(d["image_size"])
        return d


@dataclass
class BatchStats:
    n_images: int
    n_ok: int
    n_errors: int
    batch_size: int
    total_ms: float
    throughput_img_s: float
    mean_ms_per_image: float

    def to_dict(self) -> dict:
        return asdict(self)


def _ms(seconds: float) -> float:
    return seconds * 1000.0


class InferencePipeline:
    def __init__(self, model: torch.nn.Module, device: str = "cpu",
                 classes: Sequence[str] = CLASSES, min_confidence: float = 0.0,
                 model_path: Optional[Path] = None):
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence debe estar entre 0 y 1.")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.classes = tuple(classes)
        self.min_confidence = float(min_confidence)
        self.model_path = Path(model_path) if model_path else None
        self._lock = threading.Lock()  # serializa el forward: tiempos predecibles y sin carreras

    # ------------------------------------------------------------------ carga
    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu",
                        min_confidence: float = 0.0, threads: int = 0) -> "InferencePipeline":
        if threads and threads > 0:
            torch.set_num_threads(threads)
        model = load_model(path, device=device, num_classes=len(CLASSES))
        return cls(model, device=device, classes=CLASSES,
                   min_confidence=min_confidence, model_path=Path(path))

    def info(self) -> dict:
        size_mb = None
        if self.model_path and self.model_path.is_file():
            size_mb = round(self.model_path.stat().st_size / 1e6, 2)
        return {
            "architecture": "resnet18",
            "classes": list(self.classes),
            "input_size": [224, 224],
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "device": str(self.device),
            "min_confidence": self.min_confidence,
            "model_path": str(self.model_path) if self.model_path else None,
            "model_file_mb": size_mb,
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
        }

    def warmup(self, n: int = 2) -> None:
        """Pasadas en vacío para que la primera petición real no pague la inicialización."""
        dummy = torch.zeros(1, 3, 224, 224)
        for _ in range(max(0, n)):
            self._forward(dummy)

    # -------------------------------------------------------------- etapas
    def _forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, float]:
        with self._lock, torch.inference_mode():
            t0 = time.perf_counter()
            logits = self.model(batch.to(self.device))
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            return logits, _ms(time.perf_counter() - t0)

    def _postprocess(self, logits: torch.Tensor) -> list[Prediction]:
        probs = torch.softmax(logits.detach().float().cpu(), dim=1)
        conf, idx = probs.max(dim=1)
        out = []
        for i in range(probs.shape[0]):
            label = self.classes[int(idx[i])]
            c = float(conf[i])
            accepted = c >= self.min_confidence
            out.append(Prediction(
                label=label, label_index=int(idx[i]), confidence=c,
                probabilities={k: float(probs[i, j]) for j, k in enumerate(self.classes)},
                accepted=accepted, decision=label if accepted else REJECT_LABEL,
            ))
        return out

    # ------------------------------------------------------------- una imagen
    def predict(self, source: ImageSource, name: Optional[str] = None) -> Prediction:
        """Inferencia sobre una imagen. Lanza ImageDecodeError si no es una imagen válida."""
        t0 = time.perf_counter()
        img = load_image(source)
        tensor = preprocess(img).unsqueeze(0)
        t1 = time.perf_counter()
        logits, infer_ms = self._forward(tensor)
        t2 = time.perf_counter()
        pred = self._postprocess(logits)[0]
        t3 = time.perf_counter()
        pred.source = name or (str(source) if isinstance(source, (str, Path)) else None)
        pred.image_size = img.size
        pred.timings_ms = {
            "preprocess": _ms(t1 - t0),
            "inference": infer_ms,
            "postprocess": _ms(t3 - t2),
            "total": _ms(t3 - t0),
        }
        return pred

    # ------------------------------------------------------------------ lote
    def predict_batch(self, sources: Sequence[ImageSource], batch_size: int = 16,
                      names: Optional[Sequence[Optional[str]]] = None
                      ) -> tuple[list[Prediction], BatchStats]:
        """Inferencia por lotes. Una imagen inválida no aborta el lote: queda con ``error``.

        Los tiempos de inferencia/postproceso de cada imagen son el tiempo del
        lote dividido entre las imágenes válidas que lo componen.
        """
        if batch_size < 1:
            raise ValueError("batch_size debe ser >= 1.")
        n = len(sources)
        names = list(names) if names is not None else [None] * n
        preds: list[Optional[Prediction]] = [None] * n
        wall0 = time.perf_counter()

        for start in range(0, n, batch_size):
            chunk = range(start, min(start + batch_size, n))
            tensors, idxs, pre_ms, sizes = [], [], [], []
            for i in chunk:
                label = names[i] or (str(sources[i]) if isinstance(sources[i], (str, Path)) else None)
                t0 = time.perf_counter()
                try:
                    img = load_image(sources[i])
                    tensors.append(preprocess(img))
                except (ImageDecodeError, FileNotFoundError) as exc:
                    preds[i] = Prediction(source=label, error=str(exc))
                    continue
                idxs.append(i)
                pre_ms.append(_ms(time.perf_counter() - t0))
                sizes.append(img.size)
            if not tensors:
                continue
            logits, infer_ms = self._forward(torch.stack(tensors))
            t_post = time.perf_counter()
            results = self._postprocess(logits)
            post_ms = _ms(time.perf_counter() - t_post)
            k = len(tensors)
            for j, i in enumerate(idxs):
                p = results[j]
                p.source = names[i] or (str(sources[i]) if isinstance(sources[i], (str, Path)) else None)
                p.image_size = sizes[j]
                p.timings_ms = {
                    "preprocess": pre_ms[j],
                    "inference": infer_ms / k,
                    "postprocess": post_ms / k,
                    "total": pre_ms[j] + infer_ms / k + post_ms / k,
                }
                preds[i] = p

        total_ms = _ms(time.perf_counter() - wall0)
        n_ok = sum(1 for p in preds if p is not None and p.ok)
        stats = BatchStats(
            n_images=n, n_ok=n_ok, n_errors=n - n_ok, batch_size=batch_size,
            total_ms=total_ms,
            throughput_img_s=(n_ok / (total_ms / 1000.0)) if total_ms > 0 else 0.0,
            mean_ms_per_image=(total_ms / n) if n else 0.0,
        )
        return [p for p in preds if p is not None], stats
