FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    espeak-ng \
    git \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_PREFERENCE=only-system \
    PROJECT_ROOT=/app \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_CACHE=/app/.cache/huggingface/hub \
    AVA_CACHE_DIR=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch \
    XDG_CACHE_HOME=/app/.cache/xdg \
    TMPDIR=/app/.cache/tmp \
    ASR_DEVICE=cpu \
    TTS_DEVICE=cpu \
    RUNNING_IN_DOCKER=1

COPY pyproject.toml uv.lock README.md AGENT.md ./
COPY src ./src
COPY scripts ./scripts

RUN mkdir -p /app/models /app/.cache/tmp \
    && uv sync --frozen --no-dev

EXPOSE 7860

CMD ["uv", "run", "--no-sync", "python", "-m", "persian_voice.pipeline", "--host", "0.0.0.0", "--port", "7860"]
