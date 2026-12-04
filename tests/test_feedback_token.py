"""src/feedback_token.py — the Python half of the match-feedback token
contract. tests/fixtures/match_feedback_token.json is the shared fixture that
supabase/functions/match-feedback/index_test.ts verifies on the Deno side;
the HMAC is recomputed here independently of the module under test."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from src.feedback_token import (
    FEEDBACK_TOKEN_TTL_DAYS,
    rate_links,
    sign_feedback_token,
    verify_feedback_token,
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "match_feedback_token.json").read_text())
NOW = 1_800_000_000


def _b64url_decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def test_fixture_token_matches_signer():
    assert sign_feedback_token(FIXTURE["secret"], FIXTURE["match_id"], FIXTURE["user_id"], FIXTURE["exp_unix"]) == FIXTURE["token"]


def test_token_format_independent_recompute():
    """Re-derive the token from the spec alone, not via the module."""
    payload_b64, sig_b64 = FIXTURE["token"].split(".")
    assert "=" not in FIXTURE["token"]
    payload = _b64url_decode(payload_b64)
    assert payload == f"{FIXTURE['match_id']}.{FIXTURE['user_id']}.{FIXTURE['exp_unix']}".encode()
    expected_sig = hmac.new(FIXTURE["secret"].encode(), payload, hashlib.sha256).digest()
    assert _b64url_decode(sig_b64) == expected_sig


def test_verify_roundtrip():
    token = sign_feedback_token("s", "m-id", "u-id", NOW + 10)
    assert verify_feedback_token("s", token, now_unix=NOW) == ("m-id", "u-id", NOW + 10)


def test_verify_rejects_expired_wrong_secret_and_tampering():
    token = FIXTURE["token"]
    assert verify_feedback_token(FIXTURE["secret"], token, now_unix=FIXTURE["exp_unix"]) is None
    assert verify_feedback_token("other", token, now_unix=NOW) is None
    p, s = token.split(".")
    flip = lambda x: ("B" if x[0] == "A" else "A") + x[1:]  # noqa: E731
    assert verify_feedback_token(FIXTURE["secret"], f"{flip(p)}.{s}", now_unix=NOW) is None
    assert verify_feedback_token(FIXTURE["secret"], f"{p}.{flip(s)}", now_unix=NOW) is None
    assert verify_feedback_token(FIXTURE["secret"], "garbage", now_unix=NOW) is None


def test_rate_links_expire_after_ttl():
    links = rate_links("s", "m-id", "u-id", now_unix=NOW)
    token = parse_qs(urlparse(links["rate_up_url"]).query)["t"][0]
    _, _, exp = verify_feedback_token("s", token, now_unix=NOW)
    assert exp == NOW + FEEDBACK_TOKEN_TTL_DAYS * 86400
    assert parse_qs(urlparse(links["rate_down_url"]).query) == {"t": [token], "r": ["down"]}
