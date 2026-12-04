"""Signed tokens for the digest's 👍/👎 match-feedback links.

Token format — MUST stay byte-identical to supabase/functions/match-feedback/
index.ts's verifyToken(), which validates what this module signs:

    payload = f"{match_id}.{user_id}.{exp_unix}"          # UTF-8
    sig     = HMAC-SHA256(MATCH_FEEDBACK_SECRET, payload)   # raw 32 bytes
    token   = b64url(payload) + "." + b64url(sig)           # no '=' padding

exp_unix is an integer Unix timestamp (seconds) — FEEDBACK_TOKEN_TTL_DAYS
after the digest is built. The cross-language contract is pinned by
tests/fixtures/match_feedback_token.json, which both tests/test_feedback_token.py
and supabase/functions/match-feedback/index_test.ts check against.

The token only authorises recording a rating for that one (match, user) pair;
the digest link itself (GET /rate?t=...&r=up|down) never records anything —
only the /rate page's browser POST to the match-feedback function does, so
link scanners that prefetch URLs can't cast ratings.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import time
from urllib.parse import urlencode

FEEDBACK_TOKEN_TTL_DAYS = 60
RATE_PAGE_URL = "https://truenorthjobsearch.org/rate"


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign_feedback_token(secret: str, match_id: str, user_id: str, exp_unix: int) -> str:
    payload = f"{match_id}.{user_id}.{int(exp_unix)}".encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
    return f"{_b64url(payload)}.{_b64url(sig)}"


def verify_feedback_token(secret: str, token: str, *, now_unix: int | None = None) -> tuple[str, str, int] | None:
    """(match_id, user_id, exp_unix) if *token* is authentic and unexpired,
    else None. Mirrors the Edge Function's check — used by tests and the
    verification script, never by the pipeline itself."""
    try:
        payload_b64, sig_b64 = token.split(".")
        payload = _b64url_decode(payload_b64)
        sig = _b64url_decode(sig_b64)
    except ValueError:
        return None
    expected = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        match_id, user_id, exp_text = payload.decode("utf-8").split(".")
        exp_unix = int(exp_text)
    except ValueError:
        return None
    if exp_unix <= (int(time.time()) if now_unix is None else now_unix):
        return None
    return match_id, user_id, exp_unix


def rate_links(secret: str, match_id: str, user_id: str, *, now_unix: int | None = None) -> dict[str, str]:
    """{'rate_up_url', 'rate_down_url'} for one digest entry — same token for
    both, differing only in r=up|down."""
    now = int(time.time()) if now_unix is None else now_unix
    token = sign_feedback_token(secret, match_id, user_id, now + FEEDBACK_TOKEN_TTL_DAYS * 86400)
    return {
        "rate_up_url": f"{RATE_PAGE_URL}?{urlencode({'t': token, 'r': 'up'})}",
        "rate_down_url": f"{RATE_PAGE_URL}?{urlencode({'t': token, 'r': 'down'})}",
    }
