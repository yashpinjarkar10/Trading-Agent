import asyncio
import logging
import pathlib
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

from app.arena import demo
from app.arena.backup import keep_saving, open_backup
from app.arena.routes import router as arena_router
from app.config.settings import settings
from app.events.routes import router as events_router
from app.events.store import keep_fresh
from app.routes import analysis, chat, health, quote
from app.tradingagents.chat_graph import open_chat_graph

logging.basicConfig(
    level=settings.LOG_LEVEL.upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown events."""
    logger.info("Starting %s v%s...", settings.APP_TITLE, settings.APP_VERSION)
    # Before anything opens the database: it may have to come back from the copy.
    backup = await asyncio.to_thread(open_backup)
    async with open_chat_graph() as chat_graph:
        app.state.chat_graph = chat_graph
        tasks = [asyncio.create_task(keep_fresh())]
        if backup:
            tasks.append(asyncio.create_task(keep_saving(backup)))
        if settings.DEMO_PLAYERS:
            tasks.append(asyncio.create_task(demo.keep_playing()))
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            if backup:
                try:
                    await asyncio.to_thread(backup.save)
                except Exception:
                    logger.exception("Battle: the last backup failed")
    logger.info("Shutting down %s...", settings.APP_TITLE)


def create_app() -> FastAPI:
    """Application factory for FastAPI app instance."""
    application = FastAPI(
        title=settings.APP_TITLE,
        version=settings.APP_VERSION,
        debug=settings.DEBUG,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Accept",
            "Origin",
            "X-Requested-With",
            "X-Request-ID",
        ],
        max_age=600,
    )

    # Register Routers
    application.include_router(health.router)
    application.include_router(chat.router)
    application.include_router(analysis.router)
    application.include_router(quote.router)
    application.include_router(events_router)
    application.include_router(arena_router)

    # In production the backend also serves the built website, so one container
    # is the whole product.
    if pathlib.Path(settings.STATIC_DIR, "index.html").is_file():
        application.mount("/", StaticFiles(directory=settings.STATIC_DIR, html=True), name="website")
        return application

    @application.get("/")
    async def root():
        """Root status and metadata endpoint"""
        return {
            "message": settings.APP_TITLE,
            "version": settings.APP_VERSION,
            "docs": "/docs",
        }

    return application


app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=settings.BACKEND_PORT,
        reload=settings.DEBUG,
    )
