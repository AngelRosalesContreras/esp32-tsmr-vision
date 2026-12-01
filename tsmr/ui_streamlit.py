"""Interfaz Streamlit del clasificador ESP32-TSMR (Izquierda / Derecha).

Ejecutar desde la raíz del repositorio:
    pip install -r requirements-ui.txt
    streamlit run tsmr/ui_streamlit.py
Variable opcional: TSMR_MODEL_PATH (ruta al .pt).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from tsmr import __version__
from tsmr.benchmark import run_benchmark
from tsmr.config import CLASSES, DEFAULT_MODEL_PATH, Settings
from tsmr.model import load_model
from tsmr.pipeline import InferencePipeline
from tsmr.preprocessing import ImageDecodeError, load_image, preprocess

ARROW = {"Izquierda": "⬅️", "Derecha": "➡️", "indeterminada": "❔"}

st.set_page_config(page_title="ESP32-TSMR · Clasificador", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Cargando modelo…")
def get_model(path: str):
    t0 = time.perf_counter()
    model = load_model(path)
    InferencePipeline(model).warmup()
    return model, (time.perf_counter() - t0) * 1000


def make_pipeline(path: str, min_conf: float) -> InferencePipeline:
    model, _ = get_model(path)
    return InferencePipeline(model, min_confidence=min_conf, model_path=Path(path))


def show_prediction(p, image=None):
    """Tarjeta de resultado de una predicción (usa solo texto, sin HTML)."""
    if image is not None:
        st.image(image, use_container_width=True)
    if not p.ok:
        st.error(f"No se pudo clasificar: {p.error}")
        return
    st.subheader(f"{ARROW.get(p.decision, '')} {p.decision}")
    if not p.accepted:
        st.warning(f"Confianza {p.confidence:.1%} por debajo del umbral mínimo.")
    for name, prob in p.probabilities.items():
        st.progress(float(prob), text=f"{name}: {prob:.1%}")
    t = p.timings_ms
    st.caption(f"Preprocesamiento {t['preprocess']:.1f} ms · modelo {t['inference']:.1f} ms · "
               f"**total {t['total']:.1f} ms** · confianza {p.confidence:.1%}")


# ----------------------------------------------------------------- barra lateral
with st.sidebar:
    st.title("🧭 ESP32-TSMR")
    st.caption(f"Señales de maniobra · v{__version__}")
    model_path = st.text_input("Ruta del modelo (.pt)", value=str(Settings.from_env().model_path or DEFAULT_MODEL_PATH))
    min_conf = st.slider("Confianza mínima", 0.5, 0.99, 0.5, 0.01,
                         help="Por debajo de este valor la decisión será «indeterminada». 0.5 = nunca rechaza (2 clases).")
    pipe, load_ms = None, 0.0
    try:
        _, load_ms = get_model(model_path)
        pipe = make_pipeline(model_path, min_conf)
        st.success("Modelo cargado")
        info = pipe.info()
        st.caption(f"{info['architecture']} · {info['parameters']:,} parámetros · {info['device']}")
        st.caption("Clases: " + " / ".join(info["classes"]))
    except FileNotFoundError as e:
        st.error(str(e))
    except Exception as e:  # pesos inválidos, etc.
        st.error(f"No se pudo cargar el modelo: {e}")
    st.divider()
    st.caption("El modelo solo distingue Izquierda y Derecha: cualquier otra imagen recibirá igualmente una de las dos.")

if pipe is None:
    st.info("Coloca `modelo_final_B.pt` en `models/` o indica la ruta en la barra lateral (ver `models/README.md`).")
    st.stop()

tab_img, tab_batch, tab_cam, tab_perf = st.tabs(["Imagen", "Lote", "Cámara", "Rendimiento"])

# ----------------------------------------------------------------- imagen
with tab_img:
    up = st.file_uploader("Sube una imagen (JPG, PNG, BMP, WEBP)", type=["jpg", "jpeg", "png", "bmp", "webp"], key="one")
    if up:
        left, right = st.columns([3, 2])
        data = up.getvalue()
        try:
            img = load_image(data)
            p = pipe.predict(data, name=up.name)
            with left:
                st.image(img, caption=f"{up.name} · {img.size[0]}×{img.size[1]}", use_container_width=True)
                with st.expander("Lo que ve el modelo (224×224, sin normalizar)"):
                    st.image(img.resize((224, 224)), width=224)
            with right:
                show_prediction(p)
        except ImageDecodeError as e:
            st.error(f"El archivo no es una imagen válida: {e}")

# ----------------------------------------------------------------- lote
with tab_batch:
    files = st.file_uploader("Sube varias imágenes", type=["jpg", "jpeg", "png", "bmp", "webp"],
                             accept_multiple_files=True, key="many")
    if files:
        with st.spinner("Clasificando…"):
            preds, stats = pipe.predict_batch([f.getvalue() for f in files], batch_size=16, names=[f.name for f in files])
        a, b, c, d = st.columns(4)
        a.metric("Imágenes", stats.n_images)
        b.metric("Correctas", stats.n_ok)
        c.metric("Con error", stats.n_errors)
        d.metric("Rendimiento", f"{stats.throughput_img_s:.1f} img/s")
        rows = [{"archivo": p.source, "decisión": p.decision if p.ok else "ERROR", "confianza": p.confidence,
                 **{f"p_{k}": v for k, v in p.probabilities.items()}, "error": p.error} for p in preds]
        df = pd.DataFrame(rows)
        if df["error"].isna().all():
            df = df.drop(columns="error")
        st.dataframe(df, use_container_width=True, hide_index=True,
                     column_config={"confianza": st.column_config.ProgressColumn("confianza", min_value=0, max_value=1, format="%.3f")})
        ok_df = df[df["decisión"] != "ERROR"]
        if not ok_df.empty:
            st.bar_chart(ok_df["decisión"].value_counts(), height=220)
        st.download_button("Descargar CSV", df.to_csv(index=False).encode("utf-8"), "predicciones.csv", "text/csv")
        with st.expander("Vista previa"):
            cols = st.columns(4)
            for i, (f, p) in enumerate(zip(files, preds)):
                with cols[i % 4]:
                    st.image(f, caption=f"{p.decision if p.ok else 'ERROR'}", use_container_width=True)

# ----------------------------------------------------------------- cámara
with tab_cam:
    st.caption("Toma una foto con la cámara del navegador (requiere `localhost` o HTTPS). La imagen no se refleja ni se guarda.")
    shot = st.camera_input("Cámara", key="cam")
    if shot:
        show_prediction(pipe.predict(shot.getvalue(), name="cámara"))

# ----------------------------------------------------------------- rendimiento
with tab_perf:
    st.caption("Mide el pipeline en este equipo con una imagen sintética o la que subas en la pestaña «Imagen».")
    iters = st.select_slider("Iteraciones", [20, 50, 100, 200], value=50)
    if st.button("Ejecutar benchmark"):
        with st.spinner("Midiendo…"):
            res = run_benchmark(pipe, iterations=iters, warmup=5, batch_sizes=(1, 4, 8), model_load_ms=load_ms)
        s = res["single_image_ms"]
        st.metric("Rendimiento (1 imagen por vez)", f"{s['throughput_img_s']:.1f} img/s")
        st.dataframe(pd.DataFrame({k: s[k] for k in ("preprocess", "inference", "postprocess", "total")}).T.round(2),
                     use_container_width=True)
        st.write("Solo el modelo, por tamaño de lote")
        st.dataframe(pd.DataFrame([{"lote": r["batch_size"], "ms/imagen": round(r["ms_per_image_mean"], 2),
                                    "img/s": round(r["throughput_img_s"], 1)} for r in res["forward_by_batch_size"]]),
                     hide_index=True)
        st.json(res["system"], expanded=False)
