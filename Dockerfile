FROM python:3.14-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app

# Solo CPU: instalar torch desde el índice CPU reduce la imagen de ~3 GB (CUDA) a ~1.5 GB.
COPY requirements.txt ./
# Fijar la rueda CPU evita que un rebuild de hace meses baje CUDA (~3 GB).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 \
 && pip install -r requirements.txt

COPY server.py index.html ./
COPY vendor vendor
COPY scripts/preload_models.py scripts/preload_models.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS offline
ARG PRELOAD_MODELS="qwen2.5-0.5b-instruct mixtral-tiny"
RUN python scripts/preload_models.py ${PRELOAD_MODELS}
VOLUME ["/models"]
