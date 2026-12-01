# ESP32-TSMR · Pipeline de inferencia y servicio

Clasifica imágenes de señales de maniobra en **Izquierda** o **Derecha** con el modelo final de la Actividad 3.3
(ResNet-18 preentrenada, ajuste fino de `layer4`, configuración B). Incluye pipeline de inferencia, CLI, API REST,
interfaz web (HTML y Streamlit), colección de Postman, Dockerfile y pruebas automatizadas.

Dataset de origen: [ESP32-TSMR](https://github.com/AngelRosalesContreras/ESP32-TSMR) (formato YOLO; aquí se usa la clase
de la caja como etiqueta de la imagen y se excluye la clase *Alto*). Revisa la licencia del dataset antes de
redistribuir las imágenes de `samples/`.

## Estructura

```
tsmr/            paquete: config, model, preprocessing, pipeline, streaming, metrics, evaluation, benchmark, api, cli, web/
models/          aquí va modelo_final_B.pt (ver models/README.md)
samples/         6 imágenes de ejemplo (3 por clase)
tests/           56 pruebas (pytest)
notebooks/       Practica_Tema4_Pipeline_Inferencia.ipynb (Actividad 4.1)
postman/         colección con pruebas automáticas
scripts/         docker_evidence.sh, benchmark_api.py, make_notebook.py
Dockerfile, docker-compose.yml, requirements.txt, requirements-dev.txt
```

## Instalación local

Python 3.10+ (probado con 3.13 y PyTorch 2.15; el Dockerfile fija 3.11 con PyTorch 2.2.2 CPU).

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# coloca models/modelo_final_B.pt   (ver models/README.md)
```

## Uso por línea de comandos

```bash
python -m tsmr predict samples/Izquierda/<imagen>.jpg
python -m tsmr batch samples/ --csv salida.csv
python -m tsmr stream samples/ --fps 15 --max-frames 60          # tiempo real simulado
python -m tsmr evaluate data/test --out-dir out/                 # métricas con carpeta etiquetada
python -m tsmr benchmark --iterations 100 --markdown             # rendimiento
python -m tsmr serve --port 8000                                 # API + interfaz
```
Opciones comunes: `--model`, `--device`, `--min-confidence`, `--threads`. Si falta el modelo o la imagen, el programa
termina con código 2 y un mensaje claro.

## API REST

```bash
python -m tsmr serve            # o: uvicorn tsmr.api:app --port 8000
```

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/` | Interfaz web (imágenes y cámara en vivo) |
| GET | `/health` | 200 si el modelo está cargado, 503 si no |
| GET | `/info` | Modelo, clases, límites |
| GET | `/stats` | Contadores y latencias recientes (p50/p95/p99) |
| POST | `/predict` | `multipart/form-data`, campo `file` |
| POST | `/predict/batch` | `multipart/form-data`, campo `files` (varios) |
| GET | `/docs` | Swagger/OpenAPI |

```bash
curl -F "file=@samples/Izquierda/<imagen>.jpg" http://localhost:8000/predict
```
Códigos de error: 400 (archivo vacío o no es imagen), 413 (demasiado grande o demasiados archivos), 422 (falta el campo), 503 (sin modelo).
En el lote, una imagen inválida no tumba a las demás: aparece con `ok: false`.

Variables de entorno: `TSMR_MODEL_PATH`, `TSMR_DEVICE`, `TSMR_MIN_CONFIDENCE` (0 = nunca rechaza), `TSMR_MAX_UPLOAD_MB` (10),
`TSMR_MAX_BATCH_FILES` (32), `TSMR_TORCH_THREADS`, `TSMR_STATS_WINDOW`.

## Interfaz Streamlit

Alternativa a la interfaz web incluida: pestañas Imagen, Lote (tabla, gráfico y descarga CSV), Cámara y Rendimiento,
con ajuste de confianza mínima. Usa el pipeline directamente (no necesita la API encendida).

```bash
pip install -r requirements-ui.txt
streamlit run tsmr/ui_streamlit.py          # http://localhost:8501
# Docker: docker compose --profile ui up --build
```

## Postman

1. *Import* → `postman/ESP32-TSMR.postman_collection.json`. Variable `baseUrl` = `http://localhost:8000`.
2. En `Predict` elige en *Body → form-data* una imagen para el campo `file`; en `Predict batch` varias con la clave `files`; en la petición de archivo inválido sube un `.txt`.
3. *Run collection*: 7 peticiones, 15 aserciones. Por línea de comandos: `newman run postman/ESP32-TSMR.postman_collection.json` (tras fijar los archivos).

## Docker

```bash
# con models/modelo_final_B.pt presente
docker build -t esp32-tsmr:1.0.0 .
docker run --rm -p 8000:8000 esp32-tsmr:1.0.0
# simular un dispositivo edge limitado:
docker run --rm -p 8000:8000 --cpus 1 --memory 512m esp32-tsmr:1.0.0
# o con compose (monta ./models como volumen de solo lectura):
docker compose up --build
```
La imagen usa PyTorch solo-CPU, usuario no root y `HEALTHCHECK` sobre `/health`. Para generar la **evidencia** de la actividad
(construcción, tamaño de imagen, salud, predicción, benchmark HTTP y `docker stats`) ejecuta:

```bash
bash scripts/docker_evidence.sh      # guarda todo en evidencia/<fecha>/ ; CPUS y MEM configurables
```

## Pruebas

```bash
pip install -r requirements-dev.txt
pytest -q          # 56 pruebas: métricas contra scikit-learn, preprocesamiento, pipeline, streaming, API, conversión de dataset
```

## Cómo funciona el pipeline

1. **Entrada**: ruta, bytes o archivo; se corrige la orientación EXIF y se convierte a RGB.
2. **Preprocesamiento**: Resize 224×224 → tensor → normalización ImageNet (idéntico al de evaluación en 3.3/3.4; sin volteo horizontal).
3. **Modelo**: ResNet-18, `fc` 512→2, `eval()` y `inference_mode`.
4. **Postprocesamiento**: softmax, clase de mayor probabilidad y, si `min_confidence` > 0, rechazo como `indeterminada`.
5. **Salida**: decisión, probabilidades, confianza y tiempos por etapa (ms).

## Limitaciones y producción

- El modelo se entrenó con pocas imágenes de un entorno concreto: no hay garantía en otras cámaras, luz o encuadres.
- El redimensionado directo a 224×224 deforma imágenes 4:3; se mantiene para coincidir con el entrenamiento.
- Solo distingue Izquierda/Derecha; cualquier otra imagen recibirá igualmente una de las dos clases (usa `min_confidence` con cautela: la confianza de una red no es una probabilidad calibrada).
- Para exponerlo fuera de una red local faltan HTTPS (proxy inverso), autenticación y limitación de peticiones; `/stats` es en memoria y por proceso.
- La cámara web del navegador solo funciona en `localhost` o HTTPS.
