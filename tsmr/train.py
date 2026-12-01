"""Reproduce el entrenamiento del modelo final de la Actividad 3.4 (configuración B).

ResNet-18 preentrenada en ImageNet, con ``layer4`` y la capa final entrenables; 10 épocas,
lote de 32, SGD (momento 0.9) con CyclicLR triangular2 entre 1e-4 y 1e-3, y aumento de datos
(rotación ±5° y brillo/contraste 0.3, SIN volteo horizontal). Se entrena con
entrenamiento + validación y se guardan los pesos de la última época.

Requiere internet SOLO para descargar los pesos de ImageNet (ResNet18_Weights.DEFAULT).
El resultado puede diferir ligeramente de los pesos originales según la versión de PyTorch
y el hardware; no se afirma reproducción bit a bit.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import CLASSES, IMAGE_EXTENSIONS, IMAGE_SIZE, MEAN, STD

TRAIN_TF = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


class FolderDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, y = self.items[i]
        return TRAIN_TF(Image.open(path).convert("RGB")), y


def collect_pool(dataset_dir: Path, splits=("train", "val")) -> list[tuple[Path, int]]:
    items = []
    for sp in splits:
        for idx, cls in enumerate(CLASSES):
            folder = dataset_dir / sp / cls
            items += [(p, idx) for p in sorted(folder.glob("*")) if p.suffix.lower() in IMAGE_EXTENSIONS]
    if not items:
        raise ValueError(f"No hay imágenes en '{dataset_dir}/{{train,val}}/{{Derecha,Izquierda}}/'. "
                         "Ejecuta antes: python -m tsmr prepare-dataset ...")
    return items


def train_model_b(dataset_dir: str | Path, out_path: str | Path, epochs: int = 10,
                  batch_size: int = 32, seed: int = 0, device: str = "cpu") -> dict:
    dataset_dir, out_path = Path(dataset_dir), Path(out_path)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.layer4.parameters():
        p.requires_grad = True
    model.fc = nn.Linear(512, len(CLASSES))
    model.to(device)

    items = collect_pool(dataset_dir)
    loader = DataLoader(FolderDataset(items), batch_size=batch_size, shuffle=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=1e-3, momentum=0.9)
    sched = torch.optim.lr_scheduler.CyclicLR(opt, base_lr=1e-4, max_lr=1e-3, step_size_up=5, mode="triangular2")
    crit = nn.CrossEntropyLoss()

    history, t0 = [], time.time()
    for ep in range(epochs):
        model.train()
        total, correct, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            z = model(x)
            loss = crit(z, y)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(y); correct += (z.argmax(1) == y).sum().item(); n += len(y)
        sched.step()
        history.append({"epoch": ep + 1, "loss": total / n, "accuracy": correct / n})
        print(f"Época {ep + 1:2d}/{epochs} | pérdida {total / n:.4f} | exactitud (entrenamiento) {correct / n:.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    log = {"images": len(items), "epochs": epochs, "seed": seed, "seconds": time.time() - t0,
           "history": history, "torch": torch.__version__}
    out_path.with_suffix(".train.json").write_text(json.dumps(log, indent=2))
    return log
