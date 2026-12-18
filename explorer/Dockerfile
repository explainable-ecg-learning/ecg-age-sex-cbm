# syntax=docker/dockerfile:1
FROM python:3.12-slim

ARG TORCH_VERSION=2.5.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# Minimal system deps for numpy/scipy/torch + Docker healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch (CPU by default; override TORCH_INDEX_URL for CUDA) + explorer deps
COPY explorer/requirements-explorer.txt /app/explorer/requirements-explorer.txt
RUN pip install --upgrade pip \
    && pip install --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}" \
    && pip install -r /app/explorer/requirements-explorer.txt

# Copy source, configs, explorer assets, and collected benchmark results (data/cache and runs mounted at runtime)
COPY src/ /app/src/
COPY configs/ /app/configs/
COPY explorer/ /app/explorer/
COPY assets/ /app/assets/
COPY experiments/ /app/experiments/

# Create runtime mount points and run as non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data/cache /app/runs \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8042

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8042/health || exit 1

CMD ["uvicorn", "explorer.app:app", "--host", "0.0.0.0", "--port", "8042"]
