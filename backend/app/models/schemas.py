from typing import Any
from pydantic import BaseModel, Field, field_validator


class AnalysisRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=60)
    fresh: bool = False  # True skips a report written in the last half hour


class AnalysisResponse(BaseModel):
    success: bool
    analysis_type: str
    ticker: str
    timestamp: str
    result: Any


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    thread_id: str = Field(..., min_length=8, max_length=128)
    symbol: str | None = Field(None, max_length=60)  # the stock on screen

    @field_validator("thread_id")
    @classmethod
    def _no_default_thread(cls, v: str) -> str:
        if v.strip().lower() in {"default", "test", "shared", ""}:
            raise ValueError(
                "thread_id must be unique per user/session "
                "(reserved values like 'default' are not allowed)"
            )
        return v.strip()


class ChatResponse(BaseModel):
    response: str
    thread_id: str


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str
