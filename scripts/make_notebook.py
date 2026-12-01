import nbformat as nbf
nb = nbf.v4.new_notebook()
M = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
C = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

M("""
# Práctica Tema 4 · Actividad 4.1 — Pipeline de inferencia (ESP32-TSMR)

Clasificación de señales de maniobra **Izquierda / Derecha** con el modelo final de la Actividad 3.3
(ResNet-18, configuración B: ajuste fino de `layer4`). El notebook usa el paquete `tsmr` del repositorio,
que es el mismo código que sirve la API y el contenedor Docker.

Contenido: (1) carga del modelo, (2) preprocesamiento, (3) inferencia individual, (4) inferencia por lote con
métricas, (5) tiempo real simulado, (6) rendimiento, (7) análisis de errores y umbral de rechazo, (8) resumen.

**Antes de ejecutar:** coloca `modelo_final_B.pt` en `models/` (ver `models/README.md`) y deja el dataset convertido
en `data/` (`python -m tsmr prepare-dataset --src <clon_ESP32-TSMR> --dst data`).
""")

C("""
import os, sys, json, subprocess
from pathlib import Path

# --- Configuración editable ---------------------------------------------------------------
REPO_URL   = "https://github.com/<usuario>/esp32-tsmr-vision.git"   # <-- cambia por tu repositorio (solo Colab)
MODEL_PATH = os.environ.get("TSMR_MODEL_PATH", "models/modelo_final_B.pt")
DATA_DIR   = os.environ.get("TSMR_DATA_DIR", "data")                 # carpeta con test/{Derecha,Izquierda}
# ------------------------------------------------------------------------------------------

def find_repo():
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "tsmr" / "pipeline.py").exists():
            return p
    return None

repo = find_repo()
if repo is None:                      # p. ej. Colab: clonar el repositorio
    subprocess.run(["git", "clone", REPO_URL, "esp32-tsmr-vision"], check=True)
    repo = Path("esp32-tsmr-vision").resolve()
os.chdir(repo); sys.path.insert(0, str(repo))
OUT_DIR = Path("evidencia/notebook"); OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Repositorio:", repo)
""")

C("""
import time, platform
import numpy as np, torch, matplotlib.pyplot as plt
from PIL import Image
from tsmr.config import CLASSES, IMAGE_SIZE, MEAN, STD
from tsmr.model import load_model
from tsmr.pipeline import InferencePipeline
from tsmr.preprocessing import load_image, preprocess
from tsmr.evaluation import evaluate_folder, collect_labeled
from tsmr.streaming import simulate_stream
from tsmr.benchmark import run_benchmark, system_info
from tsmr.metrics import roc_curve, auc, wilson_interval

print("Python", platform.python_version(), "| torch", torch.__version__, "| CPU hilos:", torch.get_num_threads())
print("Clases (índice 0, 1):", CLASSES)
""")

M("## 1. Carga del modelo")
C("""
t0 = time.perf_counter()
model = load_model(MODEL_PATH)               # ResNet-18 con fc 512->2, modo eval, sin gradientes
load_ms = (time.perf_counter() - t0) * 1000
pipe = InferencePipeline(model)
pipe.warmup()
info = pipe.info(); info["model_load_ms"] = round(load_ms, 1)
print(json.dumps(info, indent=2, ensure_ascii=False))
""")

M("""
## 2. Preprocesamiento
Se aplica exactamente lo mismo que en la evaluación de la Actividad 3.3/3.4: redimensionar a 224×224, convertir a tensor
y normalizar con la media y desviación de ImageNet. **No hay volteo horizontal** (Izquierda y Derecha se
invertirían). Las imágenes originales de ESP32-TSMR son 4:3 y el redimensionado directo las deforma ligeramente; es lo
que vio el modelo al entrenar, por eso se mantiene.
""")
C("""
test_imgs, test_lbls = collect_labeled(Path(DATA_DIR) / "test")
print(len(test_imgs), "imágenes de prueba")
sample = test_imgs[0]
orig = load_image(sample)
tensor = preprocess(orig)
print("original:", orig.size, "| tensor:", tuple(tensor.shape), tensor.dtype)
print("media por canal tras normalizar:", [round(v, 3) for v in tensor.mean((1, 2)).tolist()])

den = (tensor * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]).clamp(0, 1)
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(orig); ax[0].set_title(f"Original {orig.size[0]}×{orig.size[1]}")
ax[1].imshow(den.permute(1, 2, 0).numpy()); ax[1].set_title(f"Entrada del modelo {IMAGE_SIZE}×{IMAGE_SIZE}")
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig(OUT_DIR / "preprocesamiento.png", dpi=120); plt.show()
""")

M("## 3. Inferencia individual (preprocesar → modelo → softmax → decisión)")
C("""
rows = []
fig, axes = plt.subplots(2, 3, figsize=(11, 7))
idx = list(range(0, len(test_imgs), max(1, len(test_imgs) // 6)))[:6]
for ax, i in zip(axes.ravel(), idx):
    p = pipe.predict(test_imgs[i])
    true = CLASSES[test_lbls[i]]
    ax.imshow(load_image(test_imgs[i])); ax.axis("off")
    ax.set_title(f"real: {true}\\npred: {p.decision} ({p.confidence:.1%})", color="tab:green" if p.decision == true else "tab:red")
    rows.append((p.timings_ms["preprocess"], p.timings_ms["inference"], p.timings_ms["total"]))
plt.tight_layout(); plt.savefig(OUT_DIR / "inferencia_individual.png", dpi=120); plt.show()
print("Tiempos medios (ms) preprocess / modelo / total:", np.round(np.mean(rows, axis=0), 2))
""")

M("""
## 4. Inferencia por lote sobre el conjunto de prueba
Las métricas se calculan en NumPy puro (`tsmr.metrics`, contrastadas con scikit-learn en las pruebas unitarias).
La clase positiva para ROC/AUC es *Izquierda*, igual que en la Actividad 3.4.
""")
C("""
res = evaluate_folder(pipe, Path(DATA_DIR) / "test", batch_size=16)
m = res["metrics"]; cm = np.array(m["confusion_matrix"])
print(f"n = {m['n']} | exactitud = {m['accuracy']:.4f} | IC95% Wilson = [{m['accuracy_ci95_wilson'][0]:.4f}, {m['accuracy_ci95_wilson'][1]:.4f}] | AUC = {m['auc']:.4f}")
for c in CLASSES:
    pc = m["per_class"][c]; print(f"  {c:10s} precisión={pc['precision']:.3f} recall={pc['recall']:.3f} F1={pc['f1']:.3f} soporte={pc['support']}")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm): ax[0].text(j, i, int(v), ha="center", va="center", fontsize=14)
ax[0].set_xticks([0, 1], CLASSES); ax[0].set_yticks([0, 1], CLASSES); ax[0].set_xlabel("Predicha"); ax[0].set_ylabel("Real"); ax[0].set_title("Matriz de confusión (prueba)")
y = np.array([1 if r["true"] == "Izquierda" else 0 for r in res["predictions"]]); s = np.array([r["p_Izquierda"] for r in res["predictions"]])
fpr, tpr, _ = roc_curve(y, s)
ax[1].plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.3f}"); ax[1].plot([0, 1], [0, 1], "k--", lw=.8)
ax[1].set_xlabel("Tasa de falsos positivos"); ax[1].set_ylabel("Tasa de verdaderos positivos"); ax[1].set_title("ROC (positiva: Izquierda)"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "metricas_prueba.png", dpi=120); plt.show()
""")
M("""
**Comparación con la Actividad 3.4.** Reportada allí por validación cruzada estratificada con predicciones fuera de pliegue
(OOF). Escribe tus valores reales en la siguiente celda; esta prueba (un único conjunto de prueba pequeño) tiene un
intervalo de confianza amplio, por lo que una diferencia de uno o dos aciertos no es concluyente.
""")
C("""
CV_34 = {"accuracy": None, "auc": None}   # <-- completa con los valores de tu notebook 3.4 (p. ej. 0.93)
for k, v in CV_34.items():
    cur = m["accuracy"] if k == "accuracy" else m["auc"]
    print(f"{k:9s} prueba={cur:.4f} | 3.4 (CV)={'—' if v is None else f'{v:.4f}'}")
""")

M("""
## 5. Tiempo real simulado
Se emite un cuadro cada `1/fps` s. Si el modelo aún está ocupado, los cuadros que llegan se **descartan** (se procesa el
más reciente): así la latencia no crece sin límite, que es el comportamiento adecuado para un flujo en vivo.
""")
C("""
stream_rows = []
for fps in (5, 15, 60):
    rep, _ = simulate_stream(pipe, test_imgs, fps=fps, max_frames=60, realtime=True)
    d = rep.to_dict(); stream_rows.append(d)
    print(f"{fps:>3} fps objetivo -> procesados {d['frames_processed']:>2}/{d['frames_offered']} | descartados {d['frames_dropped']:>2} | "
          f"alcanzados {d['achieved_fps']:.1f} fps | proc. p95 {d['processing_ms']['p95']:.1f} ms | extremo a extremo p95 {d['end_to_end_ms']['p95']:.1f} ms")
""")

M("## 6. Rendimiento (latencia por etapa y rendimiento por tamaño de lote)")
C("""
bench = run_benchmark(pipe, image=test_imgs[0], iterations=100, warmup=10, batch_sizes=(1, 4, 8, 16), model_load_ms=load_ms)
print(json.dumps({k: bench[k] for k in bench if k not in ("system",)}, indent=2, ensure_ascii=False)[:2500])
print("Sistema:", json.dumps(bench.get("system", system_info()), ensure_ascii=False))
""")

M("""
## 7. Análisis de errores y umbral de rechazo
Con dos clases la confianza mínima es 0.5. Un umbral mayor convierte las predicciones dudosas en *indeterminada*:
se pierde cobertura pero sube la exactitud de lo que sí se decide.
""")
C("""
preds = res["predictions"]
wrong = [r for r in preds if not r["correct"]]
print(f"{len(wrong)} errores de {len(preds)}")
for r in sorted(wrong, key=lambda r: -r["confidence"])[:8]:
    print(f"  {Path(r['image']).name[:40]:40s} real={r['true']:9s} pred={r['pred']:9s} conf={r['confidence']:.3f}")

conf = np.array([r["confidence"] for r in preds]); ok = np.array([r["correct"] for r in preds])
print("\\numbral  cobertura  exactitud_aceptadas")
sweep = []
for th in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    acc = conf >= th
    a = ok[acc].mean() if acc.any() else float("nan")
    sweep.append({"threshold": th, "coverage": float(acc.mean()), "accuracy_accepted": None if not acc.any() else float(a)})
    print(f"{th:6.2f}  {acc.mean():8.2%}  {a:8.2%}" if acc.any() else f"{th:6.2f}  {0:8.2%}        —")

n_show = min(4, len(wrong))
if n_show:
    fig, axes = plt.subplots(1, n_show, figsize=(4 * n_show, 4), squeeze=False)
    for ax, r in zip(axes[0], sorted(wrong, key=lambda r: -r["confidence"])[:n_show]):
        ax.imshow(load_image(r["image"])); ax.axis("off"); ax.set_title(f"real {r['true']} / pred {r['pred']}\\n{r['confidence']:.1%}", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT_DIR / "errores.png", dpi=120); plt.show()
""")

M("## 8. Resumen guardado")
C("""
summary = {"modelo": info, "prueba": m, "stream": stream_rows, "benchmark": bench, "umbral_rechazo": sweep}
(OUT_DIR / "resumen_4_1.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print("Guardado en", OUT_DIR / "resumen_4_1.json")
""")

M("""
## Conclusiones (completar con tus números)
- El pipeline carga el modelo una sola vez, aplica el mismo preprocesamiento que en el entrenamiento y devuelve decisión, probabilidades y tiempos.
- Exactitud/AUC en prueba y su IC95% (sección 4), comparados con la validación cruzada de la 3.4.
- Latencia por imagen y rendimiento por lote (sección 6); fps sostenibles y cuadros descartados (sección 5).
- Limitaciones: dataset pequeño, solo dos clases (se excluye *Alto*), imágenes de un mismo entorno; el resultado en otras condiciones de luz o cámara no está medido.
""")
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "notebooks/Practica_Tema4_Pipeline_Inferencia.ipynb")
print("ok", len(nb.cells))
