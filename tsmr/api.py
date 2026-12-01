"""API REST (FastAPI) del pipeline de inferencia + interfaz web en ``/``.

Endpoints
    GET  /              Interfaz web (subir imagen, lote o cámara).
    GET  /health        Estado del servicio (200 si el modelo está cargado, 503 si no).
    GET  /info          Información del modelo y límites configurados.
    GET  /stats         Estadísticas de uso y latencias recientes.
    POST /predict       Una imagen (multipart, campo ``file``).
    POST /predict/batch Varias imágenes (multipart, campo ``files``, repetido).
    GET  /docs          Documentación interactiva (Swagger UI).

Nota: este módulo NO usa ``from __future__ import annotations`` a propósito; FastAPI
resuelve mejor las anotaciones de los endpoints sin ella.
"""

import collections
import functools
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import Settings
from .pipeline import InferencePipeline, Prediction
from .preprocessing import ImageDecodeError

logger = logging.getLogger("tsmr.api")
WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"


# ----------------------------------------------------------------- esquemas
class PredictionOut(BaseModel):
    filename: Optional[str] = None
    label: str
    label_index: int
    confidence: float
    probabilities: Dict[str, float]
    accepted: bool
    decision: str
    image_size: List[int]
    timings_ms: Dict[str, float]


class BatchItemOut(BaseModel):
    filename: Optional[str] = None
    ok: bool
    prediction: Optional[PredictionOut] = None
    error: Optional[str] = None


class BatchOut(BaseModel):
    count: int
    ok: int
    errors: int
    total_ms: float
    throughput_img_s: float
    results: List[BatchItemOut]


def _to_out(pred: Prediction, filename: Optional[str]) -> PredictionOut:
    return PredictionOut(
        filename=filename, label=pred.label, label_index=pred.label_index,
        confidence=pred.confidence, probabilities=pred.probabilities,
        accepted=pred.accepted, decision=pred.decision,
        image_size=list(pred.image_size), timings_ms=pred.timings_ms,
    )


# ------------------------------------------------------------- estadísticas
class RequestStats:
    """Contadores y latencias recientes (ventana deslizante) en memoria."""

    def __init__(self, window: int = 1000):
        self._lock = threading.Lock()
        self._lat = collections.deque(maxlen=max(1, window))
        self.started = time.time()
        self.requests = 0
        self.images = 0
        self.errors = 0

    def record(self, latency_ms: float, images: int = 1, ok: bool = True) -> None:
        with self._lock:
            self.requests += 1
            if ok:
                self.images += images
                self._lat.append(latency_ms)
            else:
                self.errors += 1

    def snapshot(self) -> dict:
        with self._lock:
            lat = np.asarray(self._lat, dtype=float)
            out = {
                "uptime_s": round(time.time() - self.started, 1),
                "requests_total": self.requests,
                "images_total": self.images,
                "errors_total": self.errors,
                "window": len(lat),
            }
            if len(lat):
                out["latency_ms"] = {
                    "mean": float(lat.mean()), "p50": float(np.percentile(lat, 50)),
                    "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99)),
                    "max": float(lat.max()),
                }
            return out


# --------------------------------------------------------------------- app
def create_app(pipeline: Optional[InferencePipeline] = None,
               settings: Optional[Settings] = None) -> FastAPI:
    """Crea la aplicación. Si no se pasa ``pipeline``, se carga al arrancar desde
    ``settings.model_path`` (variable TSMR_MODEL_PATH)."""
    settings = settings or Settings.from_env()
    max_bytes = int(settings.max_upload_mb * 1024 * 1024)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.load_error = None
        app.state.load_ms = None
        if app.state.pipeline is None:
            try:
                t0 = time.perf_counter()
                pipe = InferencePipeline.from_checkpoint(
                    settings.model_path, device=settings.device,
                    min_confidence=settings.min_confidence, threads=settings.torch_threads)
                pipe.warmup(2)
                app.state.pipeline = pipe
                app.state.load_ms = (time.perf_counter() - t0) * 1000.0
                logger.info("Modelo cargado desde %s en %.0f ms", settings.model_path, app.state.load_ms)
            except Exception as exc:  # el servicio arranca y reporta 503 en /health
                app.state.load_error = f"{type(exc).__name__}: {exc}"
                logger.error("No se pudo cargar el modelo: %s", app.state.load_error)
        yield

    app = FastAPI(
        title="ESP32-TSMR Vision API",
        description=("Clasificación de señales de maniobra (**Izquierda** / **Derecha**) con una "
                     "ResNet-18 afinada. Proyecto de Visión Inteligente, Unidad IV."),
        version=__version__, lifespan=lifespan,
    )
    app.state.pipeline = pipeline
    app.state.load_error = None
    app.state.load_ms = None
    app.state.stats = RequestStats(settings.stats_window)

    # Rechaza cuerpos enormes antes de que el parser multipart los guarde en disco.
    body_limit = max_bytes * settings.max_batch_files + 1024 * 1024

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > body_limit:
            return JSONResponse(status_code=413, content={"detail": "La petición excede el tamaño máximo permitido."})
        return await call_next(request)

    def get_pipeline() -> InferencePipeline:
        pipe = app.state.pipeline
        if pipe is None:
            raise HTTPException(
                status_code=503,
                detail=app.state.load_error or "El modelo no está cargado.")
        return pipe

    async def read_upload(upload: UploadFile) -> bytes:
        data = await upload.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"'{upload.filename}' excede el máximo de {settings.max_upload_mb:g} MB.")
        if not data:
            raise HTTPException(400, f"'{upload.filename}' está vacío.")
        return data

    # ------------------------------------------------------------ rutas
    @app.get("/", include_in_schema=False)
    def index():
        if not WEB_INDEX.is_file():
            raise HTTPException(404, "Interfaz web no encontrada.")
        return FileResponse(WEB_INDEX, media_type="text/html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @app.get("/health", tags=["Servicio"])
    def health():
        if app.state.pipeline is None:
            return JSONResponse(status_code=503, content={
                "status": "unavailable", "model_loaded": False,
                "detail": app.state.load_error or "El modelo no está cargado."})
        return {"status": "ok", "model_loaded": True, "version": __version__,
                "uptime_s": app.state.stats.snapshot()["uptime_s"]}

    @app.get("/info", tags=["Servicio"])
    def info():
        pipe = get_pipeline()
        return {**pipe.info(), "version": __version__, "model_load_ms": app.state.load_ms,
                "limits": {"max_upload_mb": settings.max_upload_mb,
                           "max_batch_files": settings.max_batch_files}}

    @app.get("/stats", tags=["Servicio"])
    def stats():
        return app.state.stats.snapshot()

    @app.post("/predict", response_model=PredictionOut, tags=["Inferencia"],
              summary="Clasifica una imagen")
    async def predict(file: UploadFile = File(..., description="Imagen JPG/PNG/BMP/WEBP")):
        pipe = get_pipeline()
        t0 = time.perf_counter()
        try:
            data = await read_upload(file)
        except HTTPException:
            app.state.stats.record(0.0, ok=False)
            raise
        try:
            pred = await run_in_threadpool(pipe.predict, data, file.filename)
        except ImageDecodeError as exc:
            app.state.stats.record(0.0, ok=False)
            raise HTTPException(400, str(exc))
        app.state.stats.record((time.perf_counter() - t0) * 1000.0)
        return _to_out(pred, file.filename)

    @app.post("/predict/batch", response_model=BatchOut, tags=["Inferencia"],
              summary="Clasifica varias imágenes en un solo lote")
    async def predict_batch(files: List[UploadFile] = File(..., description="Una o más imágenes")):
        pipe = get_pipeline()
        if not files:
            raise HTTPException(400, "No se enviaron archivos.")
        if len(files) > settings.max_batch_files:
            raise HTTPException(413, f"Máximo {settings.max_batch_files} imágenes por petición.")
        t0 = time.perf_counter()
        datas = [await read_upload(f) for f in files]
        names = [f.filename for f in files]
        preds, bstats = await run_in_threadpool(
            functools.partial(pipe.predict_batch, datas, batch_size=min(16, len(datas)), names=names))
        results = [
            BatchItemOut(filename=n, ok=True, prediction=_to_out(p, n)) if p.ok
            else BatchItemOut(filename=n, ok=False, error=p.error)
            for p, n in zip(preds, names)
        ]
        app.state.stats.record((time.perf_counter() - t0) * 1000.0, images=bstats.n_ok)
        return BatchOut(count=bstats.n_images, ok=bstats.n_ok, errors=bstats.n_errors,
                        total_ms=bstats.total_ms, throughput_img_s=bstats.throughput_img_s,
                        results=results)

    return app


app = create_app()
