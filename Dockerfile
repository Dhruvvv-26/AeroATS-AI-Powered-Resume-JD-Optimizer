# =============================================================================
# AeroATS — Dockerfile
# Multi-stage build for a lean, production-ready container image.
#
# Build:  docker build -t aeroats:latest .
# Run:    docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-xxx aeroats:latest
# =============================================================================

# ---------------------------------------------------------------------------
# Stage 1: Builder
# Install heavy dependencies (PyTorch, spaCy, sentence-transformers) here.
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

# Prevent Python from writing .pyc files and enable unbuffered stdout/stderr.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Install system dependencies required by PyMuPDF (libmupdf) and spaCy.
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libffi-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies.
COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt

# Download spaCy language model into the install prefix.
RUN python -m spacy download en_core_web_sm --target /install/lib/python3.11/site-packages

# Pre-download the SentenceTransformer model into the cache.
# This bakes the model weights into the image layer — no internet needed at runtime.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# ---------------------------------------------------------------------------
# Stage 2: Runtime
# Minimal final image — no build tools, just the runtime essentials.
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Scoring weights (override via docker run -e or Kubernetes ConfigMap).
    KEYWORD_WEIGHT=0.40 \
    SEMANTIC_WEIGHT=0.60 \
    MIN_JD_WORD_COUNT=30 \
    MAX_PDF_SIZE_MB=10 \
    # Uvicorn settings.
    UVICORN_HOST=0.0.0.0 \
    UVICORN_PORT=8000 \
    UVICORN_WORKERS=2

WORKDIR /app

# Copy installed packages from builder stage.
COPY --from=builder /install /usr/local

# Copy application source code.
COPY main.py .
COPY models.py .
COPY utils/ ./utils/

# Create a non-root user for security best practices.
RUN useradd --create-home --shell /bin/bash aeroats && \
    chown -R aeroats:aeroats /app
USER aeroats

EXPOSE 8000

# Healthcheck for Docker and container orchestrators.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Start the ASGI server.
# Use --workers 1 for CPU-bound NLP (avoids memory contention from model duplication).
# Scale horizontally with multiple container replicas instead.
CMD ["uvicorn", "main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "info", \
     "--access-log"]
