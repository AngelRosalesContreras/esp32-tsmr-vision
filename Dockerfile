FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TSMR_MODEL_PATH=/app/models/modelo_final_B.pt

WORKDIR /app

# PyTorch solo-CPU (imagen mucho más pequeña que la de CUDA). Para otro índice:
#   docker build --build-arg TORCH_INDEX_URL=https://pypi.org/simple .
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --index-url ${TORCH_INDEX_URL} "torch==2.2.2" "torchvision==0.17.2" "numpy<2"

COPY requirements.txt requirements-ui.txt ./
RUN pip install -r requirements.txt
# Interfaz Streamlit opcional:  docker build --build-arg WITH_UI=1 .
ARG WITH_UI=0
RUN if [ "$WITH_UI" = "1" ]; then pip install -r requirements-ui.txt; fi

COPY tsmr ./tsmr
COPY models ./models

RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status==200 else 1)"

CMD ["uvicorn", "tsmr.api:app", "--host", "0.0.0.0", "--port", "8000"]
