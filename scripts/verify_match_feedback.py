"""Live end-to-end check of the match-feedback Edge Function + migration.

Signs a token for one real matches_v2 row (use one of YOUR OWN matches —
the rows written are real, append-only feedback), then against the deployed
function:
  1. negative checks: GET -> 405, tampered token -> 401, expired -> 401,
     unknown reason -> 400 (none of these write anything)
  2. POST rating only            -> 200, new row
  3. POST same rating + reasons  -> 200, new row
  4. reads match_feedback_latest -> latest row has the reasons, source='email',
     and a server-filled score_snapshot
Optional --cleanup deletes the rows this run inserted (service role only).

Needs in .env: SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY, MATCH_FEEDBACK_SECRET
(same value as the function's secret).

Run from the repo root:
    .venv/bin/python scripts/verify_match_feedback.py --match-id <matches_v2.id> [--cleanup]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(sys.path[0])

import httpx  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(".env")

from src.feedback_token import FEEDBACK_TOKEN_TTL_DAYS, sign_feedback_token  # noqa: E402
from src.supabase_client import get_client  # noqa: E402

ORIGIN = "https://truenorthjobsearch.org"


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}{' — ' + detail if detail else ''}")
    if not ok:
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--cleanup", action="store_true", help="delete the rows this run inserted")
    args = ap.parse_args()

    secret = os.environ["MATCH_FEEDBACK_SECRET"]
    fn_url = os.environ["SUPABASE_URL"].rstrip("/") + "/functions/v1/match-feedback"
    client = get_client()

    match = client.table("matches_v2").select("id,user_id,tier1_score").eq("id", args.match_id).single().execute().data
    user_id = match["user_id"]
    now = int(time.time())
    token = sign_feedback_token(secret, match["id"], user_id, now + FEEDBACK_TOKEN_TTL_DAYS * 86400)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.gmtime(now - 1))
    headers = {"Origin": ORIGIN, "Content-Type": "application/json"}

    def post(body: dict) -> httpx.Response:
        return httpx.post(fn_url, json=body, headers=headers, timeout=20)

    print(f"match {match['id']} (tier1_score={match['tier1_score']})")
    print("negative checks (no writes):")
    r = httpx.get(fn_url, headers=headers, timeout=20)
    check("GET -> 405", r.status_code == 405, f"{r.status_code} {r.text}")
    r = httpx.options(fn_url, headers={**headers, "Access-Control-Request-Method": "POST"}, timeout=20)
    check("CORS preflight allows truenorthjobsearch.org",
          r.headers.get("access-control-allow-origin") == ORIGIN, str(dict(r.headers)))
    p, s = token.split(".")
    tampered = f"{p}.{('B' if s[0] == 'A' else 'A') + s[1:]}"
    r = post({"token": tampered, "rating": "up"})
    check("tampered token -> 401 invalid_token", r.status_code == 401 and r.json().get("error") == "invalid_token", r.text)
    expired = sign_feedback_token(secret, match["id"], user_id, now - 60)
    r = post({"token": expired, "rating": "up"})
    check("expired token -> 401 token_expired", r.status_code == 401 and r.json().get("error") == "token_expired", r.text)
    r = post({"token": token, "rating": "down", "reasons": ["not_a_reason"]})
    check("unknown reason -> 400 invalid_reasons", r.status_code == 400 and r.json().get("error") == "invalid_reasons", r.text)
    check("token never echoed", token not in r.text)

    print("writes:")
    r = post({"token": token, "rating": "down"})
    check("POST rating only -> 200", r.status_code == 200 and r.json() == {"ok": True}, r.text)
    r = post({"token": token, "rating": "down", "reasons": ["location", "other"], "reason_other": "verify script"})
    check("POST rating + reasons -> 200", r.status_code == 200 and r.json() == {"ok": True}, r.text)

    print("read back:")
    rows = (client.table("match_feedback").select("id,rating,reasons,source,created_at")
            .eq("match_id", match["id"]).eq("user_id", user_id).gte("created_at", started)
            .order("created_at").execute().data)
    check("2 new match_feedback rows", len(rows) == 2, str(rows))
    latest = (client.table("match_feedback_latest").select("*")
              .eq("match_id", match["id"]).eq("user_id", user_id).execute().data)
    check("exactly one latest row", len(latest) == 1, str(latest))
    row = latest[0]
    check("latest has the reasons", row["reasons"] == ["location", "other"] and row["reason_other"] == "verify script", str(row))
    check("source = email", row["source"] == "email")
    snap = row["score_snapshot"] or {}
    check("score_snapshot filled server-side",
          snap.get("tier1_score") == match["tier1_score"] and snap.get("pipeline_version") == "v2"
          and "arm" in snap and "match_status" in snap and "match_discarded" in snap, str(snap))

    if args.cleanup:
        client.table("match_feedback").delete().in_("id", [x["id"] for x in rows]).execute()
        print(f"cleanup: deleted {len(rows)} row(s)")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
