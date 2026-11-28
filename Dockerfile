# ChurnMonk Production Container Image (CPU-only, Python 3.12 Slim)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHURNMONK_ENV=prod

# libgomp1 is required by LightGBM and XGBoost on Debian slim images
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy packaging metadata and source code
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/
COPY knowledge_base/ ./knowledge_base/
COPY scripts/ ./scripts/

# Install ChurnMonk package with ML, Causal/MILP, and API/UI dependencies
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -e ".[ml,causal,app]"

# Create non-root runtime user and writable directories for synthetic demo artifacts
RUN useradd --create-home --shell /bin/bash churnmonk \
    && mkdir -p /app/data/raw /app/data/processed /app/data/synthetic /app/data/external /app/artifacts \
    && chown -R churnmonk:churnmonk /app

USER churnmonk

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"

CMD ["python", "scripts/start_api.py"]