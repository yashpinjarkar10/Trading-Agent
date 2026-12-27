"""Event storage: one SQLite file on the server, filled by the free scrapers.

Each source refreshes on its own schedule. The schedule is saved too, so a
restart neither loses events nor downloads everything again. A source that
fails keeps the events it already has.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import pathlib
import sqlite3
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import datetime, timedelta, timezone

from app.config.settings import settings
from app.events.models import EventOut
from scraper.sources import forexfactory, gdacs, usgs, wikipedia

logger = logging.getLogger(__name__)

# GDELT is left out: its titles are assembled from codes and often describe
# conflicts that never happened.
# source -> (module, refresh seconds, most events to keep per refresh)
SOURCES = {
    "usgs": (usgs, 10 * 60, 200),
    "gdacs": (gdacs, 20 * 60, 200),
    "forexfactory": (forexfactory, 60 * 60, 100),
    "wikipedia": (wikipedia, 3 * 60 * 60, 100),  # uses Gemini, so refresh rarely
}
KEEP_DAYS = 30
RETRY_AFTER_FAILURE_S = 10 * 60
FIRST_LOAD_WAIT_S = 6
CHECK_EVERY_S = 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    source TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    category TEXT NOT NULL,
    severity INTEGER,
    market_impact INTEGER,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_occurred_at ON events (occurred_at DESC);
CREATE TABLE IF NOT EXISTS sources (name TEXT PRIMARY KEY, next_refresh REAL NOT NULL);
"""

_pool = ThreadPoolExecutor(max_workers=len(SOURCES), thread_name_prefix="events")
_lock = threading.Lock()
_running: dict[str, Future] = {}


def _connect() -> sqlite3.Connection:
    path = pathlib.Path(settings.EVENTS_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(_SCHEMA)
    return db


def _utc(value: datetime) -> str:
    """One fixed text format, so SQLite can compare times as text."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_out(ev, scraped_at: datetime) -> EventOut:
    raw = ev.raw or {}
    return EventOut(
        # 52 bits, so the id stays exact in JavaScript
        id=int(hashlib.sha256(f"{ev.source}:{ev.source_event_id}".encode()).hexdigest()[:13], 16),
        source=ev.source,
        source_url=ev.source_url,
        title=ev.title,
        description=ev.description,
        category=ev.category.value,
        subcategory=ev.subcategory,
        location_name=ev.location_name,
        country_iso2=ev.country_iso2,
        lat=ev.lat,
        lng=ev.lng,
        occurred_at=ev.occurred_at,
        scraped_at=scraped_at,
        severity=ev.severity_hint,
        market_impact=raw.get("market_impact"),
        affected_tickers=raw.get("affected_tickers") or [],
    )


def _refresh(name: str) -> None:
    module, ttl, keep = SOURCES[name]
    items: list[EventOut] = []
    try:
        now = datetime.now(timezone.utc)
        found = sorted(module.fetch_events(), key=lambda e: e.severity_hint or 0, reverse=True)
        unique: dict[int, EventOut] = {}
        for ev in found:
            out = _to_out(ev, now)
            unique.setdefault(out.id, out)  # most severe version first
        items = list(unique.values())[:keep]
        logger.info("Events: %s returned %d", name, len(items))
        if name == "wikipedia" and not items:
            ttl = RETRY_AFTER_FAILURE_S  # normally the AI was busy
    except Exception as exc:
        logger.warning("Events: %s failed (%s)", name, exc)
        ttl = RETRY_AFTER_FAILURE_S

    with closing(_connect()) as db, db:
        if name == "wikipedia" and items:
            # The AI words titles differently each time; replace the days it just re-read
            oldest = min(_utc(e.occurred_at) for e in items)
            db.execute("DELETE FROM events WHERE source = ? AND occurred_at >= ?", (name, oldest))
        db.executemany(
            "INSERT OR REPLACE INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(e.id, e.source, _utc(e.occurred_at), e.category.value, e.severity, e.market_impact, e.model_dump_json()) for e in items],
        )
        db.execute("DELETE FROM events WHERE occurred_at < ?", (_utc(datetime.now(timezone.utc) - timedelta(days=KEEP_DAYS)),))
        db.execute("INSERT OR REPLACE INTO sources VALUES (?, ?)", (name, time.time() + ttl))


def _start_due() -> list[Future]:
    """Start every source that is due. Returns jobs for sources never loaded before."""
    with _lock:
        with closing(_connect()) as db:
            due_at = dict(db.execute("SELECT name, next_refresh FROM sources"))
        for name in SOURCES:
            job = _running.get(name)
            if (job is None or job.done()) and time.time() >= due_at.get(name, 0):
                _running[name] = _pool.submit(_refresh, name)
        return [job for name, job in _running.items() if name not in due_at]


async def keep_fresh() -> None:
    """Runs while the server is up, so history builds even when nobody is looking."""
    while True:
        try:
            await asyncio.to_thread(_start_due)
        except Exception:
            logger.exception("Events: refresh check failed")
        await asyncio.sleep(CHECK_EVERY_S)


def list_events(since=None, until=None, categories=None, min_severity=0, min_market_impact=0, limit=500):
    """Return (events, total, still_loading)."""
    first_time = _start_due()
    if first_time:
        wait(first_time, timeout=FIRST_LOAD_WAIT_S)

    where, args = ["1 = 1"], []
    if since:
        where.append("occurred_at >= ?"); args.append(_utc(since))
    if until:
        where.append("occurred_at <= ?"); args.append(_utc(until))
    if categories:
        where.append(f"category IN ({','.join('?' * len(categories))})"); args.extend(categories)
    # Unrated events only drop out once a real minimum is chosen
    if min_severity > 1:
        where.append("severity >= ?"); args.append(min_severity)
    if min_market_impact > 1:
        where.append("market_impact >= ?"); args.append(min_market_impact)
    clause = " AND ".join(where)

    with closing(_connect()) as db:
        total = db.execute(f"SELECT count(*) FROM events WHERE {clause}", args).fetchone()[0]
        rows = db.execute(
            f"SELECT data FROM events WHERE {clause} ORDER BY occurred_at DESC, id DESC LIMIT ?", [*args, limit]
        ).fetchall()
    return [EventOut.model_validate_json(r[0]) for r in rows], total, any(not job.done() for job in first_time)


def get_event(event_id: int) -> EventOut | None:
    with closing(_connect()) as db:
        row = db.execute("SELECT data FROM events WHERE id = ?", (event_id,)).fetchone()
    return EventOut.model_validate_json(row[0]) if row else None


def stats() -> dict:
    day_ago = _utc(datetime.now(timezone.utc) - timedelta(hours=24))
    with closing(_connect()) as db:
        by_category = dict(db.execute("SELECT category, count(*) FROM events GROUP BY category"))
        recent = db.execute("SELECT count(*) FROM events WHERE occurred_at >= ?", (day_ago,)).fetchone()[0]
    return {"by_category": by_category, "last_24h": recent, "total": sum(by_category.values())}
