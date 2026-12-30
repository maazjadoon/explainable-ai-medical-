# ══════════════════════════════════════════════════════════════════════════════
#  MedXAI — Explainable Medical AI Web App
#  Base: Official PyTorch CUDA image (matches your RTX 4050 / CUDA 12.4 env)
# ══════════════════════════════════════════════════════════════════════════════

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

# ── Metadata ──────────────────────────────────────────────────────────────────
LABEL maintainer="MedXAI"
LABEL description="Explainable AI for Brain Tumor & Bone Fracture Detection"
LABEL version="1.0"

# ── System dependencies (OpenCV headless needs libGL) ─────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libsm6 \
        libxrender1 \
        libxext6 \
        libgomp1 \
        libgl1 \
        wget \
        curl \
    && rm -rf /var/lib/apt/lists/*
# ── Working directory ─────────────────────────────────────────────────────────
WORKDIR /app

# ── Install Python deps (pip cache layer — copy requirements first) ───────────
COPY webapp/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Copy the webapp source ────────────────────────────────────────────────────
COPY webapp/ /app/

# ── Copy trained model checkpoints ────────────────────────────────────────────
# These are large files (~75–100 MB each) and are baked into the image.
# If you prefer to mount them at runtime, comment this COPY line and use:
#   docker run -v /path/to/checkpoints:/app/checkpoints ...
COPY checkpoints/ /app/checkpoints/

# ── Create directories that the app writes to at runtime ──────────────────────
RUN mkdir -p /app/static/uploads /app/static/results

# ── Set environment variables ─────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    CHECKPOINT_DIR=/app/checkpoints \
    FLASK_ENV=production \
    FLASK_APP=app.py

# ── Expose Flask port ─────────────────────────────────────────────────────────
EXPOSE 5000

# ── Health check ──────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:5000/api/system || exit 1

# ── Run the app ───────────────────────────────────────────────────────────────
CMD ["python", "app.py"]
