"""Simulación de inferencia en tiempo real.

Se ofrece una secuencia de cuadros a ``fps`` fijos (a partir de imágenes en disco) y
el pipeline los procesa con la política habitual de un sistema en vivo: si la
inferencia tarda más que el periodo del cuadro, los cuadros que llegaron mientras
tanto se DESCARTAN y se procesa el más reciente (no se acumula cola).

Es una simulación: no hay cámara. Sirve para medir si el modelo "alcanza" a un
ritmo de cuadros dado en el hardware donde se ejecuta.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .pipeline import InferencePipeline, Prediction


@dataclass
class StreamReport:
    target_fps: float
    realtime: bool
    frames_offered: int
    frames_processed: int
    frames_dropped: int
    duration_s: float
    achieved_fps: float
    processing_ms: dict      # mean / p50 / p95 / p99 / max del tiempo de procesar un cuadro
    end_to_end_ms: dict      # desde que "llega" el cuadro hasta tener su predicción
    deadline_misses: int     # cuadros cuya latencia de procesamiento superó el periodo
    decisions: dict          # conteo de decisiones emitidas

    def to_dict(self) -> dict:
        return asdict(self)


def _stats(values: Sequence[float]) -> dict:
    if len(values) == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def simulate_stream(pipeline: InferencePipeline, sources: Sequence[str | Path],
                    fps: float = 10.0, max_frames: Optional[int] = None,
                    realtime: bool = True,
                    on_frame=None) -> tuple[StreamReport, list[tuple[int, Prediction]]]:
    """Procesa ``max_frames`` cuadros (se reciclan ``sources`` si hacen falta).

    realtime=True : respeta el ritmo ``fps`` (duerme hasta que "llega" cada cuadro).
    realtime=False: procesa lo más rápido posible (mide capacidad máxima).
    on_frame(idx, pred, latency_ms): callback opcional para imprimir progreso.
    """
    if fps <= 0:
        raise ValueError("fps debe ser > 0.")
    if len(sources) == 0:
        raise ValueError("No hay imágenes para simular el flujo.")
    n_frames = int(max_frames) if max_frames is not None else len(sources)
    if n_frames < 1:
        raise ValueError("max_frames debe ser >= 1.")

    period = 1.0 / fps
    start = time.perf_counter()
    idx, dropped, misses = 0, 0, 0
    proc_ms: list[float] = []
    e2e_ms: list[float] = []
    results: list[tuple[int, Prediction]] = []
    decisions: dict[str, int] = {}

    while idx < n_frames:
        due = start + idx * period  # instante en que "llega" el cuadro idx
        if realtime:
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
        t0 = time.perf_counter()
        pred = pipeline.predict(sources[idx % len(sources)])
        t1 = time.perf_counter()

        p_ms = (t1 - t0) * 1000.0
        e_ms = (t1 - (due if realtime else t0)) * 1000.0
        proc_ms.append(p_ms)
        e2e_ms.append(e_ms)
        if realtime and p_ms > period * 1000.0:
            misses += 1
        decisions[pred.decision] = decisions.get(pred.decision, 0) + 1
        results.append((idx, pred))
        if on_frame:
            on_frame(idx, pred, e_ms)

        next_idx = idx + 1
        if realtime and next_idx < n_frames:
            latest_arrived = min(int((t1 - start) / period), n_frames - 1)
            if latest_arrived > next_idx:  # llegaron cuadros mientras se procesaba: se descartan
                dropped += latest_arrived - next_idx
                next_idx = latest_arrived
        idx = next_idx

    duration = time.perf_counter() - start
    processed = len(proc_ms)
    report = StreamReport(
        target_fps=fps, realtime=realtime, frames_offered=n_frames,
        frames_processed=processed, frames_dropped=dropped,
        duration_s=duration, achieved_fps=processed / duration if duration > 0 else 0.0,
        processing_ms=_stats(proc_ms), end_to_end_ms=_stats(e2e_ms),
        deadline_misses=misses, decisions=decisions,
    )
    return report, results
