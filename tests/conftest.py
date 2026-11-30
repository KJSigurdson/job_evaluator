"""Shared fixtures and stub factory helpers."""
from __future__ import annotations

import json

import pytest

from src.schemas import DimensionScore, RawPosting, Tier1ScoreOutput
from src.user_store import _build_profile, _build_rubric

REPO_ROOT = __file__.rsplit("/tests/", 1)[0]


# ---------------------------------------------------------------------------
# Fake Supabase client — in-memory tables, enough of the query-builder surface
# for user_store.py / seen_store.py / matches_store.py to run against.
# ---------------------------------------------------------------------------

class _FakeResponse:
    def __init__(self, data: list[dict]):
        self.data = data


class _FakeQuery:
    def __init__(self, table: "_FakeTable", op: str, payload=None, on_conflict: str | None = None):
        self._table = table
        self._op = op
        self._payload = payload
        self._on_conflict = on_conflict
        self._filters: list[tuple[str, object]] = []
        self._range: tuple[int, int] | None = None
        self._order: tuple[str, bool] | None = None
        self._limit: int | None = None

    def select(self, _cols: str = "*") -> "_FakeQuery":
        return self

    def range(self, start: int, end: int) -> "_FakeQuery":
        # Mirrors postgrest-py's .range(start, end) — inclusive on both ends,
        # matching real PostgREST semantics (src.supabase_client.fetch_all relies
        # on this to paginate past the real API's default 1000-row response cap).
        self._range = (start, end)
        return self

    def order(self, col: str, *, desc: bool = False) -> "_FakeQuery":
        # Mirrors postgrest-py's .order(col, desc=...). Assumes col has no
        # None values among the rows actually reaching this sort (true for
        # every real caller today — e.g. matches_v2.created_at, never
        # null) — a bare sorted() on a column with real Nones would raise,
        # which is an acceptable gap for this fake.
        self._order = (col, desc)
        return self

    def limit(self, n: int) -> "_FakeQuery":
        self._limit = n
        return self

    def eq(self, col: str, val) -> "_FakeQuery":
        self._filters.append(("eq", col, val))
        return self

    def in_(self, col: str, values) -> "_FakeQuery":
        values = list(values)
        # Recorded on the TABLE (not just this query), regardless of op
        # (select/update) — real PostgREST URL-encodes .in_() filters for
        # both, and a chunking regression (e.g. src.closure.close_jobs's
        # real Cloudflare-520 incident: a single .in_("id", job_ids) with
        # 1,665 UUIDs) must be catchable from either path. See
        # src.supabase_client._IN_FILTER_CHUNK_SIZE/fetch_all_in.
        self._table.in_call_sizes.append((col, len(values)))
        self._filters.append(("in", col, values))
        return self

    def is_(self, col: str, val) -> "_FakeQuery":
        # Mirrors supabase-py's .is_(col, "null"/"true"/"false") — PostgREST's IS
        # operator, string-typed regardless of the column's real type.
        self._filters.append(("is", col, val))
        return self

    def gte(self, col: str, val) -> "_FakeQuery":
        # Recorded on the TABLE, same as in_call_sizes — real PostgREST
        # stringifies every filter value into the request URL regardless of
        # Python type, so a float threshold against an INTEGER column
        # becomes a literal like "72.5" in the query string, which Postgres
        # then rejects trying to parse as an integer (confirmed for real:
        # 22P02 invalid input syntax for type integer, tier1_verdicts.score).
        # This fake has no real schema/type-checking, so it can't catch that
        # on its own — a test must inspect gte_calls directly to verify the
        # VALUE, not just the row-filtering RESULT, is the right type.
        self._table.gte_calls.append((col, val))
        self._filters.append(("gte", col, val))
        return self

    def execute(self) -> _FakeResponse:
        # Opt-in failure injection: this fake has no real schema, so it can
        # never catch a drift bug like a missing column (PGRST204) on its
        # own — a test that needs to exercise "what happens when THIS
        # .insert()/.upsert()/.update() call fails against real Postgres"
        # must set this explicitly. See src.supabase_client.insert_run_metrics's
        # tests for the motivating real incident.
        exc = self._table.raise_on_execute.get(self._op)
        if exc is not None:
            raise exc
        if self._op == "select":
            rows = self._table.rows
            for kind, col, val in self._filters:
                if kind == "eq":
                    rows = [r for r in rows if r.get(col) == val]
                elif kind == "in":
                    rows = [r for r in rows if r.get(col) in val]
                elif kind == "gte":
                    rows = [r for r in rows if r.get(col) is not None and r.get(col) >= val]
                elif kind == "is":
                    if val == "null":
                        rows = [r for r in rows if r.get(col) is None]
                    elif val == "true":
                        rows = [r for r in rows if r.get(col) is True]
                    elif val == "false":
                        rows = [r for r in rows if r.get(col) is False]
                    else:
                        raise NotImplementedError(f"is_ value {val!r}")
            if self._order is not None:
                order_col, order_desc = self._order
                rows = sorted(rows, key=lambda r: r.get(order_col), reverse=order_desc)
            if self._limit is not None:
                rows = rows[: self._limit]
            if self._range is not None:
                start, end = self._range
                rows = rows[start:end + 1]
            return _FakeResponse([dict(r) for r in rows])

        if self._op == "upsert":
            # Supabase's real upsert() accepts either a single dict or a list of dicts
            # (a batch upsert in one HTTP call) — mirror both here.
            key_cols = (self._on_conflict or "").split(",")
            rows = self._payload if isinstance(self._payload, list) else [self._payload]
            self._table.upsert_calls.append(rows)  # one entry per .upsert().execute() — lets tests count round-trips
            upserted = []
            for row_payload in rows:
                match = next(
                    (r for r in self._table.rows if all(r.get(c) == row_payload.get(c) for c in key_cols)),
                    None,
                )
                if match is not None:
                    match.update(row_payload)
                else:
                    self._table.rows.append(dict(row_payload))
                upserted.append(dict(row_payload))
            return _FakeResponse(upserted)

        if self._op == "update":
            self._table.update_calls.append(dict(self._payload))  # payload only, for assertions
            rows = self._table.rows
            for kind, col, val in self._filters:
                if kind == "eq":
                    rows = [r for r in rows if r.get(col) == val]
                elif kind == "in":
                    rows = [r for r in rows if r.get(col) in val]
            for r in rows:
                r.update(self._payload)
            return _FakeResponse([dict(r) for r in rows])

        if self._op == "insert":
            # Real .insert() has no conflict handling at all — a duplicate on a
            # unique/PK column raises a real Postgres error, not a silent merge.
            # This fake mirrors that: it always appends, never matches/merges.
            rows = self._payload if isinstance(self._payload, list) else [self._payload]
            self._table.insert_calls.append(rows)  # one entry per .insert().execute() — lets tests count round-trips
            self._table.rows.extend(dict(r) for r in rows)
            return _FakeResponse([dict(r) for r in rows])

        if self._op == "delete":
            matched = self._table.rows
            for kind, col, val in self._filters:
                if kind == "eq":
                    matched = [r for r in matched if r.get(col) == val]
                elif kind == "in":
                    matched = [r for r in matched if r.get(col) in val]
                else:
                    raise NotImplementedError(f"delete filter {kind!r}")
            self._table.delete_calls.append(list(self._filters))
            ids = {id(r) for r in matched}
            self._table.rows = [r for r in self._table.rows if id(r) not in ids]
            return _FakeResponse([dict(r) for r in matched])

        raise NotImplementedError(self._op)


class _FakeTable:
    def __init__(self):
        self.rows: list[dict] = []
        self.upsert_calls: list[list[dict]] = []  # one entry (list of rows) per .upsert().execute() call
        self.update_calls: list[dict] = []  # one entry (payload dict) per .update().execute() call
        self.insert_calls: list[list[dict]] = []  # one entry (list of rows) per .insert().execute() call
        self.delete_calls: list[list[tuple]] = []  # one entry (the filters) per .delete().execute() call
        self.in_call_sizes: list[tuple[str, int]] = []  # (column, len(values)) per .in_() call, any op
        self.gte_calls: list[tuple[str, object]] = []  # (column, value) per .gte() call — value's TYPE matters, see .gte()
        self.raise_on_execute: dict[str, Exception] = {}  # op ("insert"/"upsert"/"update"/"select") -> exception to raise on .execute()

    def select(self, cols: str = "*") -> _FakeQuery:
        return _FakeQuery(self, "select").select(cols)

    def upsert(self, payload: dict, on_conflict: str | None = None) -> _FakeQuery:
        return _FakeQuery(self, "upsert", payload=payload, on_conflict=on_conflict)

    def update(self, payload: dict) -> _FakeQuery:
        return _FakeQuery(self, "update", payload=payload)

    def insert(self, payload: dict) -> _FakeQuery:
        return _FakeQuery(self, "insert", payload=payload)

    def delete(self) -> _FakeQuery:
        return _FakeQuery(self, "delete")


class _FakeRpcCall:
    def __init__(self, client: "FakeSupabaseClient", fn_name: str, params: dict):
        self._client = client
        self._fn_name = fn_name
        self._params = params

    def execute(self) -> _FakeResponse:
        self._client.rpc_calls.append((self._fn_name, self._params))
        handler = self._client.rpc_responses.get(self._fn_name)
        if handler is None:
            raise NotImplementedError(
                f"no rpc_responses['{self._fn_name}'] configured on this FakeSupabaseClient"
            )
        data = handler(self._params) if callable(handler) else handler
        return _FakeResponse(data)


class FakeSupabaseClient:
    """Minimal stand-in for a supabase.Client. Backs each table with an in-memory list.

    .rpc() is for Postgres functions (e.g. match_v2_top_jobs's pgvector <=> rerank,
    which genuinely can't be faked meaningfully in Python) — tests configure the
    canned response via rpc_responses[fn_name] = [...] or a callable(params) -> list,
    and can assert on rpc_calls to check the params a caller actually sent.
    """

    def __init__(self):
        self._tables: dict[str, _FakeTable] = {}
        self.rpc_calls: list[tuple[str, dict]] = []
        self.rpc_responses: dict[str, object] = {}

    def table(self, name: str) -> _FakeTable:
        return self._tables.setdefault(name, _FakeTable())

    def seed(self, name: str, rows: list[dict]) -> None:
        self.table(name).rows.extend(dict(r) for r in rows)

    def rpc(self, fn_name: str, params: dict) -> _FakeRpcCall:
        return _FakeRpcCall(self, fn_name, params)


@pytest.fixture
def fake_client() -> FakeSupabaseClient:
    return FakeSupabaseClient()


# ---------------------------------------------------------------------------
# profile / rubric — built the same way pipeline.py builds them at runtime,
# from fake `profiles` + `scoring_weights` rows, so test_gate.py/test_scoring.py
# exercise the real Supabase-row → dict mapping instead of a hand-rolled shape.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def profile_row() -> dict:
    return {
        "user_id": "u-test",
        "experience": {
            "core_strengths": ["Built a BI function from scratch", "Led multi-country rollout"],
            "technical": {"sql": "strong", "python": "working"},
        },
        "skills": ["data leadership", "analytics", "stakeholder management"],
        "career_goals": "Move into an EA-aligned data leadership role.",
        "cause_priorities": ["global health and development", "EA-aligned impact"],
        "location": "Sundsvall, Sweden",
        "seniority_level": "10+ years, director-level",
        "comp_needs": "Flag tjänstepension replicability when comp is discussed.",
        "values_notes": "GWWC pledge, HIP IAP completed, effective giving advocacy.",
    }


@pytest.fixture(scope="session")
def weights_row() -> dict:
    return {
        "user_id": "u-test",
        "cause_mission_fit": 0.25,
        "role_function_fit": 0.25,
        "location_compatibility": 0.15,
        "seniority_match": 0.10,
        "comp_adequacy": 0.10,
        "values_alignment": 0.10,
        "skill_growth": 0.05,
        # location_rule/seniority_rule are `text` columns in real Postgres — PostgREST
        # returns them as JSON strings, not parsed objects. Stored as strings here to
        # match that and exercise user_store._parse_rule end-to-end.
        "location_rule": json.dumps({
            "accept_fully_remote": True,
            "accept_hybrid_in": ["Sweden", "Sundsvall"],
            "accept_onsite_in": ["Sundsvall"],
        }),
        # 10+ years, director-level candidate — doesn't want intern/junior-level roles.
        "seniority_rule": json.dumps({"accept_levels": ["mid", "senior", "director"]}),
        "insert_threshold": 0.75,
        "near_miss_floor": 0.65,
    }


@pytest.fixture(scope="session")
def profile(profile_row: dict, weights_row: dict) -> dict:
    return _build_profile(profile_row, weights_row)


@pytest.fixture(scope="session")
def rubric(weights_row: dict) -> dict:
    return _build_rubric(weights_row)


# ---------------------------------------------------------------------------
# Posting / Tier 1 score stub factories
# ---------------------------------------------------------------------------

def make_posting(**kwargs) -> RawPosting:
    defaults = dict(
        url="https://example.org/job/123",
        title="Head of Data",
        org="GiveDirectly",
        source="80k",
        location=None,
        seniority=None,
        comp=None,
        deadline=None,
        raw_text="Full job description text.",
    )
    defaults.update(kwargs)
    return RawPosting(**defaults)


def make_tier1(
    cause_mission_fit: float = 0.8,
    role_function_fit: float = 0.8,
    location_compatibility: float = 0.8,
    seniority_match: float = 0.8,
    comp_adequacy: float = 0.8,
    values_alignment: float = 0.8,
    skill_growth: float = 0.8,
) -> Tier1ScoreOutput:
    def dim(score: float) -> DimensionScore:
        return DimensionScore(score=score, rationale="stub")

    return Tier1ScoreOutput(
        cause_mission_fit=dim(cause_mission_fit),
        role_function_fit=dim(role_function_fit),
        location_compatibility=dim(location_compatibility),
        seniority_match=dim(seniority_match),
        comp_adequacy=dim(comp_adequacy),
        values_alignment=dim(values_alignment),
        skill_growth=dim(skill_growth),
    )
