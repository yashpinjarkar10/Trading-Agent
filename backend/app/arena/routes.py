"""Battle API. The server plays the battle; the website only draws it."""
from __future__ import annotations

import json
import logging
import threading
from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator

from app import usage
from app.arena import market, signin, store
from app.arena.engine import OrderError
from app.config.settings import settings as config
from app.symbols import SymbolNotFound

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/arena", tags=["arena"])

Price = Annotated[float, Field(gt=0, lt=1e12, allow_inf_nan=False)]
NEW_PLAYERS_A_DAY = 200  # per address; phones on one network share an address
_new_players: dict[str, int] = {}
_lock = threading.Lock()


class Name(BaseModel):
    name: str = Field(max_length=60)


class GoogleSignIn(BaseModel):
    credential: str = Field(min_length=1, max_length=5000)  # what Google's button hands the page
    name: Optional[str] = Field(None, max_length=60)
    switch: bool = False


class Custom(BaseModel):
    bars: int = Field(ge=30, le=300)
    target: float = Field(ge=1, le=50)
    max_loss: float = Field(ge=1, le=20)
    risk: float = Field(ge=0.25, le=5)


Group = Literal["India", "US", "Crypto", "Forex and gold"]
Timeframe = Literal["5m", "15m", "1h", "1d"]
Preset = Literal["blitz", "standard", "marathon", "custom"]


class NewBattle(BaseModel):
    symbol: str = Field("", max_length=60)  # empty: a hidden random market. Named: practice
    group: Optional[Group] = None
    timeframe: Timeframe = "1h"
    preset: Preset = "standard"
    custom: Optional[Custom] = None
    daily: bool = False


class Market(BaseModel):
    symbol: str = Field(min_length=1, max_length=60)
    name: str = Field(max_length=200)


class Setup(BaseModel):
    """The choices on the New battle page, as the player left them."""
    mystery: bool
    group: Optional[Group]
    market: Market
    timeframe: Timeframe
    preset: Preset
    custom: Custom


class Settings(BaseModel):
    setup: Optional[Setup] = None
    sound: Optional[bool] = None
    layout: Optional[dict[str, Any]] = None  # the chart as the player left it: studies, chart type, drawings

    @field_validator("layout")
    @classmethod
    def _small(cls, value):
        if value is not None and len(json.dumps(value)) > 300_000:
            raise ValueError("That is too much to save.")
        return value


class Move(BaseModel):
    after: int = Field(ge=-1)  # the newest bar the browser has


class Close(Move):
    target: Optional[Literal["order", "trade"]] = None


class Step(Move):
    count: int = Field(1, ge=1, le=10)


class Order(Move):
    side: Literal["buy", "sell"]
    type: Literal["market", "limit", "stop"] = "market"
    price: Optional[Price] = None
    sl: Price
    tp: Optional[Price] = None
    risk: float = Field(gt=0, le=100, allow_inf_nan=False)


class Change(Move):
    price: Optional[Price] = None
    sl: Optional[Price] = None
    tp: Optional[Price] = None


def sent_key(authorization: str = Header("")):
    return authorization.removeprefix("Bearer ").strip()


def visitor(key=Depends(sent_key)):
    return store.find_player(key)


def player(found=Depends(visitor)):
    if found is None:
        raise HTTPException(401, "Choose a name first.")
    return found


def _try(work, *args):
    """Run a store call, turning refusals into honest status codes."""
    try:
        return work(*args)
    except store.Refused as exc:
        raise HTTPException(exc.status, str(exc))
    except OrderError as exc:
        raise HTTPException(422, str(exc))
    except SymbolNotFound as exc:
        raise HTTPException(404, str(exc))
    except market.NotEnoughHistory as exc:
        raise HTTPException(422, str(exc))


@router.get("/markets")
def markets():
    return {"markets": market.MARKETS, "groups": market.GROUPS, "timeframes": list(market.TIMEFRAMES), "presets": store.PRESETS}


@router.get("/lobby")
def lobby(me=Depends(visitor)):
    return store.lobby(me)


@router.get("/leaderboard")
def leaderboard(period: Literal["all", "season"] = Query("all")):
    return {"rows": store.leaderboard(period)}


@router.post("/players")
def join(body: Name, request: Request):
    who = usage.identify(request)  # None on this computer; changes every day
    if who:
        with _lock:
            if len(_new_players) > 50_000:
                _new_players.clear()
            if _new_players.get(who, 0) >= NEW_PLAYERS_A_DAY:
                raise HTTPException(429, "Too many new players from this network today.")
            _new_players[who] = _new_players.get(who, 0) + 1
    return _try(store.create_player, body.name)


@router.get("/account")
def account(me=Depends(visitor)):
    """Whether this visitor is signed in, and the id Google's button needs (null: signing in is off)."""
    return store.account(me) | {"google_client_id": config.GOOGLE_CLIENT_ID or None}


@router.post("/account/google")
def google_sign_in(body: GoogleSignIn, me=Depends(visitor)):
    if not config.GOOGLE_CLIENT_ID:
        raise HTTPException(503, "Signing in with Google isn’t switched on.")
    try:
        who = signin.google(body.credential)
    except signin.NotAccepted:
        raise HTTPException(401, "Google didn’t confirm that sign-in. Try again.")
    except signin.Unreachable:
        raise HTTPException(502, "Google isn’t answering right now. Try again in a minute.")
    return _try(store.sign_in, "google", who["subject"], who["email"], me, body.name, body.switch, who["picture"])


@router.post("/account/sign-out")
def sign_out(me=Depends(player), key=Depends(sent_key)):
    _try(store.sign_out, me, key)
    return {"ok": True}


@router.post("/players/me")
def rename(body: Name, me=Depends(player)):
    return _try(store.rename, me, body.name)


@router.post("/players/me/settings")
def settings(body: Settings, me=Depends(player)):
    return _try(store.save_settings, me, body.model_dump(exclude_none=True) | ({"setup": body.setup.model_dump()} if body.setup else {}))


@router.post("/battles")
def start(body: NewBattle, me=Depends(player)):
    if body.preset == "custom" and not body.daily and body.custom is None:
        raise HTTPException(422, "Set the custom rules.")
    try:
        return {"id": _try(store.start, me, body.symbol.strip() or None, body.group, body.timeframe, body.preset, body.custom and body.custom.model_dump(), body.daily)}
    except HTTPException:
        raise
    except Exception:
        logger.exception("Arena: no prices for %r", body.symbol or body.group)
        raise HTTPException(502, "Yahoo Finance isn’t answering right now. Try again in a minute.")


@router.get("/battles/{id}")
def battle(id: str, me=Depends(visitor)):
    return _try(store.get_battle, me, id)


@router.post("/battles/{id}/step")
def step(id: str, body: Step, me=Depends(player)):
    return _try(store.step, me, id, body.after, body.count)


@router.post("/battles/{id}/order")
def order(id: str, body: Order, me=Depends(player)):
    return _try(store.order, me, id, body.after, body.model_dump(exclude={"after"}))


@router.post("/battles/{id}/modify")
def modify(id: str, body: Change, me=Depends(player)):
    return _try(store.modify, me, id, body.after, body.model_dump(exclude={"after"}, exclude_unset=True))


@router.post("/battles/{id}/close")
def close(id: str, body: Close, me=Depends(player)):
    """Close the open trade, or cancel the waiting order."""
    return _try(store.close, me, id, body.after, body.target)


@router.post("/battles/{id}/give-up")
def give_up(id: str, me=Depends(player)):
    return _try(store.give_up, me, id)
