FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
WORKDIR /app
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY backend/ ./
RUN useradd --create-home --uid 1000 app && mkdir -p data && chown -R app:app data
USER app
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=7860 \
    TRADINGAGENTS_RESULTS_DIR=data/logs \
    TRADINGAGENTS_CACHE_DIR=data/cache \
    TRADINGAGENTS_MEMORY_LOG_PATH=data/memory/trading_memory.md
EXPOSE 7860
CMD ["python", "-m", "app.main"]
