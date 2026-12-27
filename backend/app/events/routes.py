"""World events API (read-only). Events live in a local SQLite file, see store.py."""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.events import store
from app.events.models import EventCategory, EventOut

router = APIRouter(prefix="/api/events", tags=["events"])


class EventList(BaseModel):
    items: list[EventOut]
    total: int
    loading: bool  # true while a source is still fetching for the first time


class StatsResponse(BaseModel):
    by_category: dict[str, int]
    last_24h: int
    total: int


@router.get("")
async def list_events(
    since: Optional[datetime] = Query(None),
    until: Optional[datetime] = Query(None),
    categories: Optional[list[EventCategory]] = Query(None),
    min_severity: int = Query(0, ge=0, le=10),
    min_market_impact: int = Query(0, ge=0, le=10),
    limit: int = Query(500, ge=1, le=2000),
) -> EventList:
    """Newest events first, with optional filters."""
    items, total, loading = await asyncio.to_thread(
        store.list_events, since, until, [c.value for c in categories or []],
        min_severity, min_market_impact, limit,
    )
    return EventList(items=items, total=total, loading=loading)


@router.get("/stats")
async def get_stats() -> StatsResponse:
    """Counts by category, for the last 24 hours, and in total."""
    return StatsResponse(**await asyncio.to_thread(store.stats))


@router.get("/{event_id}")
async def get_event(event_id: int) -> EventOut:
    event = await asyncio.to_thread(store.get_event, event_id)
    if event is None:
        raise HTTPException(status_code=404, detail=f"Event {event_id} not found")
    return event
