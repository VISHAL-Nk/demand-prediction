FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp: XGBoost's OpenMP runtime. curl: health check.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN useradd -m -u 1000 appuser && mkdir -p /app/models && chown -R appuser:appuser /app
USER appuser

ENV DEMAND_HOST=0.0.0.0 DEMAND_PORT=8004
EXPOSE 8004
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8004/health || exit 1

# Models live in /app/models (mount a volume). Train with: python train.py --skip-prophet
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8004"]
