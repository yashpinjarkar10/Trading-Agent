# The whole site in one container: the backend also serves the built website.
FROM node:22-slim AS website
WORKDIR /site
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/ ./
COPY --from=website /site/dist ./static

# Everything the app writes goes in /app/data. Mount a disk there to keep it.
RUN useradd --create-home --uid 1000 app && mkdir -p data && chown -R app:app data
USER app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=7860 \
    TRADINGAGENTS_RESULTS_DIR=data/logs \
    TRADINGAGENTS_CACHE_DIR=data/cache \
    TRADINGAGENTS_MEMORY_LOG_PATH=data/memory/trading_memory.md
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s \
    CMD python -c "import os,urllib.request as u; u.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health')"
CMD ["python", "-m", "app.main"]
