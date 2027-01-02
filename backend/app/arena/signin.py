"""Checks a Google sign-in. Google's own library verifies the signature, the
expiry and that the sign-in was made for this site."""
from __future__ import annotations

import requests
from google.auth import exceptions
from google.auth.transport.requests import Request
from google.oauth2 import id_token

from app.config.settings import settings


class NotAccepted(Exception):
    """The sign-in is expired, forged or meant for another site."""


class Unreachable(Exception):
    """Google's keys could not be fetched, so nothing can be checked."""


class _Request(Request):
    def __call__(self, *args, timeout=10, **kwargs):
        return super().__call__(*args, timeout=timeout, **kwargs)


def google(credential: str) -> dict:
    """Who signed in: Google's lasting id for them, their picture, and their email if Google has confirmed it."""
    try:
        with requests.Session() as session:
            found = id_token.verify_oauth2_token(credential, _Request(session), settings.GOOGLE_CLIENT_ID, clock_skew_in_seconds=10)
    except exceptions.TransportError as exc:
        raise Unreachable from exc
    except (exceptions.GoogleAuthError, ValueError) as exc:
        raise NotAccepted from exc
    return {"subject": found["sub"], "email": found.get("email") if found.get("email_verified") else None, "picture": found.get("picture")}
