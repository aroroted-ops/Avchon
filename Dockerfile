# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────────────────────
# Root multimodal fusion API (api.py + fusion_engine.py, Random Forest).
# The main Avchon API with the trained audio models is backend/Dockerfile;
# the web UI is Dockerfile.frontend.
#
#   docker build -t avchon-fusion .
# ─────────────────────────────────────────────────────────────────────────────

ARG PYTHON_VERSION=3.12

# ── Stage 1: dependencies, pinned from uv.lock ───────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN pip install uv
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.txt \
    && python -m venv /opt/venv \
    && /opt/venv/bin/pip install -r requirements.txt


# ── Stage 2: runtime ─────────────────────────────────────────────────────────
FROM python:${PYTHON_VERSION}-slim AS runtime

LABEL org.opencontainers.image.title="Avchon fusion API" \
      org.opencontainers.image.description="Multi-modal respiratory fusion engine (research use only)"

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    LOG_LEVEL=info \
    WORKERS=1

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=appuser:appuser *.py ./
# the engine writes model.joblib next to the code on first start
RUN chown appuser:appuser /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port 8000 --workers ${WORKERS} --log-level ${LOG_LEVEL}"]
