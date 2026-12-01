"""Conversión del dataset ESP32-TSMR (anotaciones YOLO) a carpetas por clase.

Cada imagen del dataset contiene un solo objeto, así que la clase de su caja se usa como
etiqueta de la imagen (misma conversión que en las Actividades 3.3 y 3.4). Se conservan
solo las clases Izquierda y Derecha; 'Alto' y las imágenes sin etiqueta o con varias
clases se descartan.

Entrada :  <src>/{train,valid,test}/{images,labels}/
Salida  :  <dst>/{train,val,test}/{Derecha,Izquierda}/
"""

from __future__ import annotations

import shutil
from pathlib import Path

# Índices de clase del archivo YOLO del dataset (según su README).
YOLO_CLASS_NAMES = {0: "Izquierda", 1: "Derecha", 2: "Alto"}
KEEP = {0, 1}
SPLITS = {"train": "train", "valid": "val", "test": "test"}  # carpeta origen -> destino


def prepare_dataset(src: str | Path, dst: str | Path, overwrite: bool = False) -> dict:
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        raise FileNotFoundError(
            f"No existe '{src}'. Clona el dataset: "
            "git clone https://github.com/AngelRosalesContreras/ESP32-TSMR.git")
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"'{dst}' ya existe. Usa --overwrite para regenerarla.")
        shutil.rmtree(dst)

    summary: dict[str, dict[str, int]] = {}
    discarded = 0
    for src_split, dst_split in SPLITS.items():
        labels_dir = src / src_split / "labels"
        if not labels_dir.is_dir():
            raise FileNotFoundError(f"Falta '{labels_dir}'. ¿Es la carpeta correcta del dataset?")
        for lab in sorted(labels_dir.glob("*.txt")):
            rows = [ln.split() for ln in lab.read_text().splitlines() if ln.strip()]
            classes = {int(r[0]) for r in rows}
            if len(classes) != 1 or next(iter(classes)) not in KEEP:
                discarded += 1
                continue
            name = YOLO_CLASS_NAMES[next(iter(classes))]
            matches = list((src / src_split / "images").glob(lab.stem + ".*"))
            if not matches:
                discarded += 1
                continue
            out = dst / dst_split / name
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(matches[0], out / matches[0].name)
            summary.setdefault(dst_split, {}).setdefault(name, 0)
            summary[dst_split][name] += 1
    return {"output": str(dst), "counts": summary, "discarded": discarded}
