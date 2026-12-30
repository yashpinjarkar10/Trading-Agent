"""Turn internal failures into a status code and a sentence people can act on."""
import re

from langgraph.types import RetryPolicy
from yfinance.exceptions import YFRateLimitError

from app.symbols import SymbolNotFound
from app.usage import LimitReached


def explain(exc: Exception) -> tuple[int, str]:
    if isinstance(exc, SymbolNotFound):
        return 404, str(exc)
    if isinstance(exc, LimitReached):
        return 429, str(exc)
    if isinstance(exc, YFRateLimitError):
        return 503, "Yahoo Finance is limiting requests. Try again in a few minutes."
    text = str(exc)
    if re.search(r"\b429\b|RESOURCE_EXHAUSTED|quota", text, re.I):
        return 429, "Gemini’s free limit is reached. Wait a minute, then try again."
    if re.search(r"\b503\b|UNAVAILABLE|overloaded|high demand", text, re.I):
        return 503, "Gemini is busy. Wait a minute, then try again."
    if re.search(r"API[_ ]key", text, re.I):
        return 500, "The Gemini key is missing or not accepted. Check GEMINI_API_KEY in backend/.env."
    return 500, "Something went wrong on the server. Try again."


def _gemini_busy(exc: Exception) -> bool:
    return explain(exc) == (503, "Gemini is busy. Wait a minute, then try again.")


# Google can accept a request and still give up partway with "high demand",
# which its own client doesn't retry. Used on the steps that call Gemini.
RETRY_WHEN_BUSY = RetryPolicy(max_attempts=4, initial_interval=1.5, retry_on=_gemini_busy)
