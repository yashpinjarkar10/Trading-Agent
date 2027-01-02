from functools import lru_cache
from typing import List, Union
from pydantic import Field, AliasChoices, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    GEMINI_API_KEY: str = ""
    # One model for every agent. Flash-Lite works on a free key and supports tools.
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    NEWS_API_KEY: str = ""
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_TRACING: bool = False

    BACKEND_PORT: int = Field(
        default=8000, 
        validation_alias=AliasChoices("PORT", "BACKEND_PORT")
    )
    
    CORS_ORIGINS_STR: str = Field(
        default="http://localhost:5173,http://localhost:3000",
        validation_alias="CORS_ORIGINS"
    )

    @property
    def CORS_ORIGINS(self) -> list[str]:
        return [i.strip() for i in self.CORS_ORIGINS_STR.split(",") if i.strip()]

    # Redis (cache + future job broker / rate-limiter store)
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_ENABLED: bool = False  # off: a cache inside the server is used

    # Cache TTLs (seconds)
    CACHE_TTL_OHLCV: int = 900           # 15 min
    CACHE_TTL_FUNDAMENTALS: int = 3600   # 1 hour
    CACHE_TTL_NEWS: int = 300            # 5 min
    CACHE_TTL_TICKER_VALIDATION: int = 604800  # 7 days

    # LangGraph persistent checkpoint store (SQLite — zero infra, survives restarts)
    LANGGRAPH_DB_PATH: str = "data/langgraph_checkpoints.sqlite"

    # World events: SQLite file, created on first start
    EVENTS_DB_PATH: str = "data/events.sqlite"

    # Battle: players, battles and ratings. Needs a disk that survives restarts
    ARENA_DB_PATH: str = "data/arena.sqlite"

    # A folder that survives restarts, for copies of that file. Empty: no copies
    BACKUP_DIR: str = ""
    # Sample players for showing the site before it has visitors. Keep off at launch
    DEMO_PLAYERS: bool = False

    # Sign in with Google. Empty: everyone plays as a guest
    GOOGLE_CLIENT_ID: str = ""

    # Daily AI allowance (see app/usage.py for what things cost)
    USAGE_DB_PATH: str = "data/usage.sqlite"
    VISITOR_DAILY_UNITS: int = 40
    SITE_DAILY_UNITS: int = 400
    # How many proxies the host puts in front of the app
    PROXY_HOPS: int = 1
    # Or the header the host fills with the visitor's address. Only name one the
    # host always overwrites, such as cf-connecting-ip behind Cloudflare (Render).
    CLIENT_IP_HEADER: str = ""

    # Optional: a free Reddit app, https://www.reddit.com/prefs/apps
    REDDIT_CLIENT_ID: str = ""
    REDDIT_CLIENT_SECRET: str = ""

    # Built website, served by the backend when this folder exists
    STATIC_DIR: str = "static"

    DEBUG: bool = False
    LOG_LEVEL: str = "info"

    APP_TITLE: str = "Trading Agent API"
    APP_VERSION: str = "1.0.0"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

@lru_cache
def get_settings() -> Settings:
    return Settings()

settings = get_settings()
