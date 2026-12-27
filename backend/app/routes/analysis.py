import asyncio
import logging
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, HTTPException, Request

from app.models.schemas import AnalysisRequest, AnalysisResponse
from app.symbols import resolve
from app.tradingagents.single_analyst_graph import run_single_analyst
from app.usage import LimitReached, identify, set_visitor
from app.utils.errors import explain

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/analysis", tags=["analysis"])


@router.post("/{analyst}", response_model=AnalysisResponse)
async def analysis(
    analyst: Literal["market", "fundamentals", "news", "sentiment"], request: AnalysisRequest, http_request: Request
):
    """Have one analyst write its report on a stock."""

    set_visitor(identify(http_request))

    def work():
        symbol = resolve(request.ticker)
        return symbol, run_single_analyst(symbol, analyst, fresh=request.fresh)

    try:
        # Slow and blocking, so it runs in a thread and other requests keep moving.
        symbol, report = await asyncio.to_thread(work)
    except LimitReached as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except Exception as exc:
        logger.exception("%s analysis failed for %s", analyst, request.ticker)
        status, message = explain(exc)
        raise HTTPException(status_code=status, detail=message)

    return AnalysisResponse(
        success=True,
        analysis_type=analyst,
        ticker=symbol,
        timestamp=datetime.now(timezone.utc).isoformat(),
        result=report,
    )
