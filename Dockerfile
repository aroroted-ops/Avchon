# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# System packages needed only at build time (none required here, but kept as
# a placeholder for C-extension wheels like scipy on non-amd64 targets)
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: lean runtime image ───────────────────────────────────────────────
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="Respiratory Diagnostics API" \
      org.opencontainers.image.description="Multi-modal AI respiratory condition detector" \
      org.opencontainers.image.version="1.0.0"

# Non-root user for security
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY --chown=appuser:appuser *.py ./

# Health-check (mirrors the K8s liveness probe)
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

USER appuser

EXPOSE 8000

# Workers default to 1; override with WORKERS env var in K8s
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LOG_LEVEL=info \
    WORKERS=1

CMD ["sh", "-c", \
     "uvicorn api:app \
        --host 0.0.0.0 \
        --port 8000 \
        --workers ${WORKERS} \
        --log-level ${LOG_LEVEL}"]
