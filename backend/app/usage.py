"""Daily limits, so visitors can't use up the owner's Gemini quota.

Work costs units: a chat question 1, a new report 3, the full team 15. Each
visitor and the whole site have a daily allowance that resets at midnight UTC.
Counts sit in SQLite so a restart doesn't hand out a fresh allowance.
"""
from __future__ import annotations

import hashlib
import logging
import pathlib
import sqlite3
from contextlib import closing
from contextvars import ContextVar
from datetime import datetime, timezone

from fastapi import Request

from app.config.settings import settings

logger = logging.getLogger(__name__)

QUESTION, REPORT, FULL_TEAM = 1, 3, 15
_SITE = "site"

# Set per request. LangChain and asyncio carry it into their worker threads.
# None means the owner on this computer, who has no limit.
_visitor: ContextVar[str | None] = ContextVar("visitor", default=None)


class LimitReached(Exception):
    pass


def identify(request: Request) -> str | None:
    """An anonymous id for the visitor. The address itself is never stored."""
    address = request.client.host if request.client else "unknown"
    forwarded = [a.strip() for a in request.headers.get("x-forwarded-for", "").split(",") if a.strip()]
    named = request.headers.get(settings.CLIENT_IP_HEADER, "").strip() if settings.CLIENT_IP_HEADER else ""
    if named:
        address = named
    elif forwarded:
        # Visitors can invent the left end; only what our own proxies added counts.
        address = forwarded[-min(max(settings.PROXY_HOPS, 1), len(forwarded))]
    elif address in {"127.0.0.1", "::1"}:
        return None
    return hashlib.sha256(f"{_today()}|{address}".encode()).hexdigest()[:24]


def set_visitor(visitor: str | None) -> None:
    _visitor.set(visitor)


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def spend(units: int) -> None:
    """Take units from today's allowance, or raise LimitReached and take none."""
    visitor = _visitor.get()
    if visitor is None:
        return
    path = pathlib.Path(settings.USAGE_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    day = _today()
    with closing(sqlite3.connect(path, timeout=10, isolation_level=None)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS usage (day TEXT, who TEXT, units INTEGER, PRIMARY KEY (day, who))")
        db.execute("BEGIN IMMEDIATE")  # two requests can't both take the last unit
        try:
            used = dict(db.execute("SELECT who, units FROM usage WHERE day = ? AND who IN (?, ?)", (day, visitor, _SITE)))
            if used.get(_SITE, 0) + units > settings.SITE_DAILY_UNITS:
                raise LimitReached("The site’s free AI use for today is finished. Prices and charts still work. It resets at midnight UTC.")
            if used.get(visitor, 0) + units > settings.VISITOR_DAILY_UNITS:
                raise LimitReached("You’ve reached today’s free AI limit for this. It resets at midnight UTC.")
            for who in (visitor, _SITE):
                db.execute("INSERT INTO usage VALUES (?, ?, ?) ON CONFLICT (day, who) DO UPDATE SET units = units + excluded.units", (day, who, units))
            db.execute("DELETE FROM usage WHERE day < ?", (day,))
            db.execute("COMMIT")
            logger.info("AI use: %s took %d units", visitor[:8], units)
        except BaseException:
            db.execute("ROLLBACK")
            raise
