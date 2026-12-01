"""Medición de rendimiento del pipeline (latencia, rendimiento, memoria).

Sirve tanto en la máquina local como dentro del contenedor; ejecutado con límites
(``docker run --cpus 1 --memory 512m``) simula un dispositivo de borde (edge).
Todas las cifras salen de una ejecución real: nada está tabulado de antemano.
"""

from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image

from .pipeline import InferencePipeline
from .preprocessing import load_image, preprocess


def _summary(values_ms: Sequence[float]) -> dict:
    a = np.asarray(values_ms, dtype=float)
    return {
        "mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": float(a.min()), "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def _read_first_line(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.readline().strip()
    except OSError:
        return None


def peak_rss_mb() -> Optional[float]:
    """Memoria residente máxima del proceso (MB). None si el sistema no lo permite."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1024.0  # macOS: bytes; Linux: KiB


def current_rss_mb() -> Optional[float]:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def system_info() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        # Límites de contenedor (cgroup v2). 'max' = sin límite. None = no disponible.
        "cgroup_cpu_max": _read_first_line("/sys/fs/cgroup/cpu.max"),
        "cgroup_memory_max": _read_first_line("/sys/fs/cgroup/memory.max"),
    }


def synthetic_image(size: int = 640, seed: int = 0) -> Image.Image:
    """Imagen de ruido determinista. Solo mide rendimiento: la predicción no tiene sentido."""
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8), "RGB")


def run_benchmark(pipeline: InferencePipeline, image: Optional[str | Path] = None,
                  iterations: int = 100, warmup: int = 10,
                  batch_sizes: Sequence[int] = (1, 4, 8, 16),
                  model_load_ms: Optional[float] = None) -> dict:
    if iterations < 1:
        raise ValueError("iterations debe ser >= 1.")
    source = load_image(image) if image else synthetic_image()
    used = str(image) if image else "sintética (ruido 640x640; solo mide rendimiento)"

    for _ in range(max(0, warmup)):
        pipeline.predict(source)

    # --- extremo a extremo, una imagen por vez
    stages = {"preprocess": [], "inference": [], "postprocess": [], "total": []}
    wall0 = time.perf_counter()
    for _ in range(iterations):
        p = pipeline.predict(source)
        for k in stages:
            stages[k].append(p.timings_ms[k])
    wall = time.perf_counter() - wall0
    single = {k: _summary(v) for k, v in stages.items()}
    single["throughput_img_s"] = iterations / wall

    # --- solo el forward del modelo, por tamaño de lote
    tensor = preprocess(source)
    by_batch = []
    for bs in batch_sizes:
        batch = tensor.unsqueeze(0).repeat(bs, 1, 1, 1)
        for _ in range(3):
            pipeline._forward(batch)
        reps = max(10, iterations // bs)
        times = [pipeline._forward(batch)[1] for _ in range(reps)]
        s = _summary(times)
        by_batch.append({
            "batch_size": bs, "repetitions": reps,
            "batch_latency_ms": s,
            "ms_per_image_mean": s["mean"] / bs,
            "throughput_img_s": bs / (s["mean"] / 1000.0),
        })

    info = pipeline.info()
    return {
        "image": used,
        "iterations": iterations,
        "warmup": warmup,
        "model": {k: info[k] for k in ("architecture", "parameters", "model_file_mb", "device")},
        "model_load_ms": model_load_ms,
        "system": system_info(),
        "single_image_ms": single,
        "forward_by_batch_size": by_batch,
        "memory": {"rss_now_mb": current_rss_mb(), "rss_peak_mb": peak_rss_mb()},
    }


def to_markdown(result: dict) -> str:
    """Tabla legible para pegar en el README o en el reporte."""
    s, sysi, mem = result["single_image_ms"], result["system"], result["memory"]
    lines = [
        f"**Imagen:** {result['image']}  ",
        f"**Equipo:** {sysi['platform']} ({sysi['machine']}), {sysi['cpu_count']} CPU visibles, "
        f"torch {sysi['torch']} con {sysi['torch_threads']} hilos; "
        f"cgroup cpu.max={sysi['cgroup_cpu_max']}, memory.max={sysi['cgroup_memory_max']}",
        "",
        f"Una imagen por vez ({result['iterations']} iteraciones tras {result['warmup']} de calentamiento):",
        "",
        "| Etapa | media (ms) | p50 | p95 | p99 | máx |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in ("preprocess", "inference", "postprocess", "total"):
        v = s[k]
        lines.append(f"| {k} | {v['mean']:.2f} | {v['p50']:.2f} | {v['p95']:.2f} | {v['p99']:.2f} | {v['max']:.2f} |")
    lines += ["", f"Rendimiento extremo a extremo: **{s['throughput_img_s']:.1f} img/s**.", "",
              "Solo el forward del modelo, por tamaño de lote:", "",
              "| Lote | latencia del lote (ms, media) | ms/imagen | img/s |", "|---:|---:|---:|---:|"]
    for b in result["forward_by_batch_size"]:
        lines.append(f"| {b['batch_size']} | {b['batch_latency_ms']['mean']:.2f} | "
                     f"{b['ms_per_image_mean']:.2f} | {b['throughput_img_s']:.1f} |")
    m = result["model"]
    lines += ["", f"Modelo: {m['architecture']}, {m['parameters']:,} parámetros, "
                  f"archivo de {m['model_file_mb']} MB; carga: "
                  f"{'%.0f ms' % result['model_load_ms'] if result['model_load_ms'] is not None else 'n/d'}.",
              f"Memoria (RSS): actual {mem['rss_now_mb']:.0f} MB, pico {mem['rss_peak_mb']:.0f} MB."
              if mem["rss_now_mb"] and mem["rss_peak_mb"] else "Memoria: no disponible en este sistema."]
    return "\n".join(lines)
