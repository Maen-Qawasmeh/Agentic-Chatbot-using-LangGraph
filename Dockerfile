FROM python:3.12-slim-bookworm

# ================= Environment =================

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    HF_HOME=/home/appuser/.cache/huggingface

WORKDIR /app

# ================= System Dependencies =================

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

# ================= Python Dependencies =================

COPY requirements.txt .

# Install CPU-only PyTorch
RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch==2.15.0+cpu"

# Install the remaining project dependencies
RUN printf 'torch==2.15.0+cpu\n' > /tmp/cpu-constraints.txt \
    && python -m pip install --no-cache-dir \
    -r requirements.txt \
    -c /tmp/cpu-constraints.txt \
    && python -m pip check \
    && rm /tmp/cpu-constraints.txt

# ================= Non-root User =================

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 \
    --create-home appuser \
    && mkdir -p \
    /app/data \
    /app/vector_store/threads \
    /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /home/appuser

# ================= Application Source =================

COPY --chown=appuser:appuser backend/ ./backend/
COPY --chown=appuser:appuser frontend/ ./frontend/

USER appuser

# ================= Streamlit =================

EXPOSE 8501

# ================= Health Check =================

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"

# ================= Start Application =================

CMD ["python", "-m", "streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]