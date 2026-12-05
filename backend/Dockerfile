# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# Avchon backend API (FastAPI): lung-sound + cough models on PANNs embeddings,
# log-mel fallbacks, and the video / sensor models.
#
#   docker build -t avchon-backend backend/
#   docker build --build-arg INCLUDE_PANNS=0 -t avchon-backend:lite backend/
#
# INCLUDE_PANNS=1 (default) bakes the 358 MB PANNs Cnn14 weights into the image
# (checksum-verified). With 0, the API uses the NumPy-only log-mel models.
# ─────────────────────────────────────────────────────────────────────────────

ARG PYTHON_VERSION=3.11

# ── Stage 1: Python dependencies in a virtualenv ─────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS deps

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
# CPU-only TensorFlow / PyTorch wheels (the CUDA builds add ~4 GB),
# headless OpenCV (no X11/GL libraries needed), torchvision is unused.
RUN sed -e 's/^tensorflow==/tensorflow-cpu==/' \
        -e 's/^opencv-python==/opencv-python-headless==/' \
        -e '/^torch==/d' -e '/^torchvision==/d' \
        requirements.txt > requirements-docker.txt \
    && TORCH_VERSION="$(grep '^torch==' requirements.txt | cut -d= -f3)" \
    && pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-docker.txt


# ── Stage 2: PANNs pretrained weights (optional) ─────────────────────────────
FROM deps AS panns
ARG INCLUDE_PANNS=1
WORKDIR /src
COPY . .
RUN mkdir -p ml_models/weights/panns \
    && if [ "$INCLUDE_PANNS" = "1" ]; then python prepare_datasets.py --download-panns; fi


# ── Stage 3: runtime ─────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="Avchon backend API" \
      org.opencontainers.image.description="Respiratory audio models (research use only, not a medical device)" \
      org.opencontainers.image.licenses="Models trained on CC BY 4.0 datasets; see ml_models/weights/TRAINING_REPORT.md"

# ffmpeg decodes webm/ogg/m4a uploads; libgomp is needed by scikit-learn/torch
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NUMBA_CACHE_DIR=/tmp/numba \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/.cache \
    TF_CPP_MIN_LOG_LEVEL=2 \
    OMP_NUM_THREADS=2 \
    LOG_LEVEL=info \
    WORKERS=1 \
    CORS_ORIGINS="http://localhost:3000,http://localhost:3001"

COPY --from=deps /opt/venv /opt/venv

WORKDIR /app
COPY --chown=appuser:appuser . .
COPY --from=panns --chown=appuser:appuser /src/ml_models/weights/panns ./ml_models/weights/panns
# config.py creates its data/ folders on import; do it now so the root
# filesystem can be mounted read-only at runtime
RUN python -c "import config" && chown -R appuser:appuser data

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# One worker per container: each worker holds the models in memory (~1.5 GB);
# scale with more containers / replicas instead.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port 8000 --workers ${WORKERS} --log-level ${LOG_LEVEL}"]
