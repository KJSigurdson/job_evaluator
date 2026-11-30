"""Daily Anthropic API cost ingestion -> public.daily_api_cost.

    python -m src.ingest_costs                    # last 3 days through today (UTC)
    python -m src.ingest_costs --since 2026-11-01 # backfill from a given UTC day

Reads the Admin API cost report (GET /v1/organizations/cost_report, legacy
Usage and Cost API — not in the Anthropic SDK, so raw HTTP per the docs),
grouped by description so each result carries a parsed `model`, and
REPLACES each returned day's rows (delete that day's rows, insert fresh
per-(UTC day, model) aggregates). Re-running over the same window just
overwrites with the latest figures — the cost report for a recent day can
still move for a while after the fact, which is why the default window
re-fetches the last three days rather than only yesterday. The API omits the
current, still-in-progress day, so today is never touched.

Response shape (confirmed against the Cost API reference,
platform.claude.com/docs/en/api/beta/organization/cost_report/retrieve):
  {data: [{starting_at, ending_at, results: [{amount, currency, description,
   model, cost_type, token_type, service_tier, context_window, inference_geo,
   speed, workspace_id}]}], has_more, next_page}
`amount` is a decimal string in cents. `model` is null for non-token costs
(e.g. "Code Execution Usage", web search) — those fall back to `description`
as the row's model key. Model names have any -YYYYMMDD snapshot suffix
stripped (confirmed live: Haiku comes back as claude-haiku-4-5-20251001,
Sonnet as the undated claude-sonnet-4-6).

ANTHROPIC_ADMIN_KEY is read from env and only ever placed in the request
header — never logged, never included in an exception message raised here.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

import httpx

from src.supabase_client import _chunk_values, chunked_insert, get_client

log = logging.getLogger(__name__)

COST_REPORT_URL = "https://api.anthropic.com/v1/organizations/cost_report"
ANTHROPIC_VERSION = "2026-10-21"
DEFAULT_LOOKBACK_DAYS = 3
_PAGE_LIMIT = 31  # API max buckets per page (1d buckets)
_MAX_PAGES = 100  # safety ceiling on the has_more loop
_DATE_SUFFIX = re.compile(r"-\d{8}$")


def normalize_model(model: str) -> str:
    """Strip a trailing -YYYYMMDD snapshot suffix, so the API's
    'claude-haiku-4-5-20251001' and an undated alias land on one row."""
    return _DATE_SUFFIX.sub("", model)


def _utc_midnight(d: date) -> str:
    return datetime.combine(d, time.min, tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_window(since: date | None = None, *, today: date | None = None) -> tuple[str, str]:
    """(starting_at, ending_at) as RFC 3339 UTC midnights: since (default
    today-3 days) through tomorrow 00:00Z, so today's partial bucket is included."""
    today = today or datetime.now(timezone.utc).date()
    start = since or (today - timedelta(days=DEFAULT_LOOKBACK_DAYS))
    return _utc_midnight(start), _utc_midnight(today + timedelta(days=1))


def fetch_cost_buckets(admin_key: str, starting_at: str, ending_at: str, *, http_get=None) -> list[dict]:
    """Every time bucket in [starting_at, ending_at), following has_more/next_page."""
    http_get = http_get or httpx.get
    headers = {"x-api-key": admin_key, "anthropic-version": ANTHROPIC_VERSION}
    params: dict = {
        "starting_at": starting_at,
        "ending_at": ending_at,
        "bucket_width": "1d",
        "group_by[]": "description",
        "limit": _PAGE_LIMIT,
    }
    buckets: list[dict] = []
    for _ in range(_MAX_PAGES):
        resp = http_get(COST_REPORT_URL, headers=headers, params=params, timeout=60)
        if resp.status_code >= 400:
            # Body only — the request (and so the key header) is never echoed.
            raise RuntimeError(f"cost_report returned HTTP {resp.status_code}: {resp.text[:500]}")
        body = resp.json()
        buckets.extend(body.get("data") or [])
        if not body.get("has_more"):
            return buckets
        next_page = body.get("next_page")
        if not next_page:
            log.warning("cost_report: has_more=true but no next_page — stopping pagination")
            return buckets
        params = {**params, "page": next_page}
    raise RuntimeError(f"cost_report: still has_more after {_MAX_PAGES} pages — aborting")


def returned_days(buckets: list[dict]) -> list[str]:
    """UTC days the API actually returned a bucket for — empty buckets
    included (a returned day with zero cost must still clear stale rows), the
    in-progress current day never (the API omits it until it completes)."""
    return sorted({b["starting_at"][:10] for b in buckets})


def aggregate(buckets: list[dict]) -> list[dict]:
    """Sum cost results to one row per (UTC day, model), in USD."""
    totals: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
    for bucket in buckets:
        day = bucket["starting_at"][:10]
        for result in bucket.get("results") or []:
            currency = result.get("currency")
            if currency and currency != "USD":
                log.warning("cost_report: skipping non-USD result (%s) on %s", currency, day)
                continue
            model = normalize_model(result["model"]) if result.get("model") else (result.get("description") or "unknown")
            totals[(day, model)] += Decimal(str(result["amount"])) / 100
    return [
        {"day": day, "model": model, "cost_usd": float(round(total, 6))}
        for (day, model), total in sorted(totals.items())
    ]


def _log_sample_bucket(buckets: list[dict]) -> None:
    for bucket in buckets:
        if bucket.get("results"):
            sample = {**bucket, "results": bucket["results"][:1]}
            log.info("cost_report sample bucket structure: %s", json.dumps(sample, indent=2))
            return


def ingest_costs(client=None, *, since: date | None = None, admin_key: str | None = None,
                 http_get=None, today: date | None = None) -> int:
    """Fetch, aggregate and replace returned days. Returns the number of rows inserted."""
    admin_key = admin_key or os.environ.get("ANTHROPIC_ADMIN_KEY")
    if not admin_key:
        raise RuntimeError("ANTHROPIC_ADMIN_KEY is not set")

    starting_at, ending_at = compute_window(since, today=today)
    buckets = fetch_cost_buckets(admin_key, starting_at, ending_at, http_get=http_get)
    log.info("cost_report: %d bucket(s) for %s -> %s", len(buckets), starting_at, ending_at)
    _log_sample_bucket(buckets)

    days = returned_days(buckets)
    if not days:
        log.info("cost_report: no buckets returned in window — nothing to replace")
        return 0

    rows = aggregate(buckets)
    fetched_at = datetime.now(timezone.utc).isoformat()
    for row in rows:
        row["fetched_at"] = fetched_at

    # Replace, not upsert: per returned day, delete-then-insert, so a model
    # renamed (e.g. by normalize_model) or dropped from a day leaves no stale
    # row behind. Only days present in the response are touched. Not atomic
    # across the two statements — if the insert fails after the delete, those
    # days are empty until the next run (or a re-run) refills them.
    client = client or get_client()
    table = client.table("daily_api_cost")
    for chunk in _chunk_values(days):
        table.delete().in_("day", chunk).execute()
    chunked_insert(table, rows)
    log.info("daily_api_cost: replaced %d day(s) (%s -> %s) with %d row(s), total $%.2f",
             len(days), days[0], days[-1], len(rows), sum(r["cost_usd"] for r in rows))
    return len(rows)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # httpx logs full request URLs at INFO — harmless here (no key in the
    # URL), but keep the output to this module's own lines.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="Ingest daily Anthropic API cost into daily_api_cost")
    parser.add_argument("--since", type=date.fromisoformat, default=None,
                        help="UTC start day YYYY-MM-DD (default: 3 days ago)")
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    try:
        n = ingest_costs(since=args.since)
    except Exception as exc:  # noqa: BLE001 — report and exit non-zero; the workflow step is continue-on-error
        log.error("cost ingestion failed: %s", exc)
        sys.exit(1)
    print(f"inserted {n} row(s)")
