"""Unit tests for src.ingest_costs — no network (http_get injected)."""
from __future__ import annotations

from datetime import date

import pytest

from src import ingest_costs
from src.ingest_costs import aggregate, compute_window, fetch_cost_buckets, normalize_model, ingest_costs as run_ingest


class _Resp:
    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        return self._payload


def _bucket(day: str, results: list[dict]) -> dict:
    return {"starting_at": f"{day}T00:00:00Z", "ending_at": f"{day}T23:59:59Z", "results": results}


def _result(amount: str, model: str | None, description: str = "x") -> dict:
    return {"amount": amount, "currency": "USD", "model": model, "description": description}


def test_compute_window_defaults_to_three_days_ago_through_tomorrow():
    assert compute_window(today=date(2026, 11, 30)) == ("2026-11-27T00:00:00Z", "2026-12-01T00:00:00Z")


def test_compute_window_since_overrides_start():
    assert compute_window(date(2026, 11, 1), today=date(2026, 11, 30))[0] == "2026-11-01T00:00:00Z"


def test_fetch_paginates_with_next_page_as_page_param():
    calls = []
    pages = [
        {"data": [_bucket("2026-11-01", [])], "has_more": True, "next_page": "page_2"},
        {"data": [_bucket("2026-11-02", [])], "has_more": False, "next_page": None},
    ]

    def fake_get(url, *, headers, params, timeout):
        calls.append((headers, dict(params)))
        return _Resp(pages[len(calls) - 1])

    buckets = fetch_cost_buckets("sk-ant-admin-secret", "a", "b", http_get=fake_get)

    assert [b["starting_at"][:10] for b in buckets] == ["2026-11-01", "2026-11-02"]
    assert "page" not in calls[0][1]
    assert calls[1][1]["page"] == "page_2"
    headers, params = calls[0]
    assert headers == {"x-api-key": "sk-ant-admin-secret", "anthropic-version": "2026-10-21"}
    assert params["bucket_width"] == "1d"
    assert params["group_by[]"] == "description"


def test_fetch_error_message_never_contains_key():
    def fake_get(url, *, headers, params, timeout):
        return _Resp({"error": {"type": "authentication_error"}}, status_code=401)

    with pytest.raises(RuntimeError) as exc_info:
        fetch_cost_buckets("sk-ant-admin-secret", "a", "b", http_get=fake_get)
    assert "sk-ant-admin-secret" not in str(exc_info.value)
    assert "401" in str(exc_info.value)


def test_aggregate_sums_by_day_and_model_and_converts_cents():
    buckets = [
        _bucket("2026-11-01", [
            _result("150.5", "claude-haiku-4-5", "Haiku input"),
            _result("49.5", "claude-haiku-4-5", "Haiku output"),
            _result("1000", "claude-sonnet-4-6"),
        ]),
        _bucket("2026-11-02", [_result("25", "claude-haiku-4-5")]),
    ]

    rows = aggregate(buckets)

    assert rows == [
        {"day": "2026-11-01", "model": "claude-haiku-4-5", "cost_usd": 2.0},
        {"day": "2026-11-01", "model": "claude-sonnet-4-6", "cost_usd": 10.0},
        {"day": "2026-11-02", "model": "claude-haiku-4-5", "cost_usd": 0.25},
    ]


def test_aggregate_falls_back_to_description_when_model_null():
    rows = aggregate([_bucket("2026-11-01", [_result("300", None, "Code Execution Usage")])])
    assert rows == [{"day": "2026-11-01", "model": "Code Execution Usage", "cost_usd": 3.0}]


def test_aggregate_skips_empty_buckets():
    assert aggregate([_bucket("2026-11-01", [])]) == []


def test_ingest_inserts_rows_with_fetched_at(fake_client):
    def fake_get(url, *, headers, params, timeout):
        return _Resp({"data": [_bucket("2026-11-01", [_result("123.45", "claude-haiku-4-5-20251001")])],
                      "has_more": False, "next_page": None})

    n = run_ingest(fake_client, admin_key="k", http_get=fake_get, today=date(2026, 11, 2))

    assert n == 1
    table = fake_client.table("daily_api_cost")
    assert len(table.insert_calls) == 1
    assert table.upsert_calls == []
    row = table.insert_calls[0][0]
    assert (row["day"], row["model"], row["cost_usd"]) == ("2026-11-01", "claude-haiku-4-5", 1.2345)
    assert row["fetched_at"]


def test_ingest_is_idempotent_on_day_model(fake_client):
    def fake_get(url, *, headers, params, timeout):
        return _Resp({"data": [_bucket("2026-11-01", [_result("100", "m")])], "has_more": False})

    run_ingest(fake_client, admin_key="k", http_get=fake_get)
    run_ingest(fake_client, admin_key="k", http_get=fake_get)

    assert len(fake_client.table("daily_api_cost").rows) == 1


def test_ingest_replaces_returned_days_and_clears_stale_models(fake_client):
    fake_client.seed("daily_api_cost", [
        # Stale pre-normalisation row on a returned day -> must go.
        {"day": "2026-11-01", "model": "claude-haiku-4-5-20251001", "cost_usd": 9.0},
        # Model that dropped out of a returned day -> must go.
        {"day": "2026-11-02", "model": "claude-sonnet-4-6", "cost_usd": 5.0},
        # Days the API did NOT return (older, and today) -> untouched.
        {"day": "2026-10-31", "model": "claude-haiku-4-5", "cost_usd": 1.0},
        {"day": "2026-11-03", "model": "claude-haiku-4-5", "cost_usd": 2.0},
    ])

    def fake_get(url, *, headers, params, timeout):
        return _Resp({"data": [
            _bucket("2026-11-01", [_result("100", "claude-haiku-4-5-20251001")]),
            _bucket("2026-11-02", []),  # returned but empty: zero-cost day
        ], "has_more": False})

    run_ingest(fake_client, admin_key="k", http_get=fake_get, today=date(2026, 11, 3))

    rows = sorted((r["day"], r["model"], r["cost_usd"]) for r in fake_client.table("daily_api_cost").rows)
    assert rows == [
        ("2026-10-31", "claude-haiku-4-5", 1.0),
        ("2026-11-01", "claude-haiku-4-5", 1.0),
        ("2026-11-03", "claude-haiku-4-5", 2.0),
    ]


def test_ingest_touches_nothing_when_no_buckets_returned(fake_client):
    fake_client.seed("daily_api_cost", [{"day": "2026-11-01", "model": "m", "cost_usd": 1.0}])

    def fake_get(url, *, headers, params, timeout):
        return _Resp({"data": [], "has_more": False})

    assert run_ingest(fake_client, admin_key="k", http_get=fake_get) == 0
    table = fake_client.table("daily_api_cost")
    assert table.delete_calls == [] and len(table.rows) == 1


@pytest.mark.parametrize("raw,expected", [
    ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
    ("claude-sonnet-4-6", "claude-sonnet-4-6"),
    ("claude-3-5-sonnet-20241022", "claude-3-5-sonnet"),
    ("claude-opus-5-5", "claude-opus-5-5"),
])
def test_normalize_model_strips_date_suffix(raw, expected):
    assert normalize_model(raw) == expected


def test_aggregate_merges_dated_and_undated_model_ids():
    rows = aggregate([_bucket("2026-11-01", [
        _result("100", "claude-haiku-4-5-20251001"), _result("50", "claude-haiku-4-5"),
    ])])
    assert rows == [{"day": "2026-11-01", "model": "claude-haiku-4-5", "cost_usd": 1.5}]


def test_ingest_raises_without_admin_key(monkeypatch, fake_client):
    monkeypatch.delenv("ANTHROPIC_ADMIN_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_ADMIN_KEY"):
        run_ingest(fake_client)
