# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A daily, serverless, **multi-user** pipeline (project name "True North") that ingests EA-aligned job boards (80,000 Hours, Probably Good, IAP referral doc) into a **persistent** Supabase `jobs` table, enriches each posting once with structured LLM output, and matches that shared pool against every registered user's profile embedding + hard constraints, upserting high-fit roles into `matches_v2` with LLM-generated reasoning. Deployed via GitHub Actions cron — no server. Sends a per-user match-digest email (reused unchanged from v1) and supports a cost-capped manual single-user run (`--only-user-id`).

**v2 (`src/pipeline_v2.py`) is the active production pipeline** — wired into `.github/workflows/daily.yml`'s "Run pipeline v2" step. **v1 (`src/pipeline.py`) is disabled** in that same workflow via `if: false` on its step (not deleted — one-line revert to roll back; see "v1 — legacy/disabled" below). v1's scrapers (`src/sources/*.py`) stay alive as the shared fetch code v2's adapters wrap unchanged.

## Commands

```bash
# Activate venv (Python 3.14)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the v2 pipeline (active path)
python -m src.pipeline_v2                              # scheduled/cron mode: scrape+ingest+enrich+match+digest
python -m src.pipeline_v2 --only-user-id <uuid>         # manual DB-only mode: match+digest for one user, no scraping/enrichment (~$0.03)
python -m src.pipeline_v2 --dry-run                     # compute gate/vector for real (free); skip Tier 1/Tier 2/writes

# Run all tests
python -m pytest tests/

# Run a single test file
python -m pytest tests/test_gate_v2.py -v

# "Why am I not getting matches?" — read-only per-user funnel (runs, eligibility, gate, Tier 1 verdicts, matches)
python -m scripts.diagnose_matches --user-id <uuid> [--days 30] [--job "<title/org substring or URL>"]
```

## Architecture — v2 (active)

```
src/
  adapters/                       # SourceAdapter wrappers — reuse src/sources/*.py's fetch code UNCHANGED, add a
                                   # second, independent parse step producing JobPosting (not v1's RawPosting)
    base.py                       # JobPosting dataclass + SourceAdapter ABC
    eighty_thousand_hours.py      # wraps src.sources.eightyk.fetch_raw_hits()
    probably_good.py              # wraps src.sources.probablygood.fetch_raw_hits()
    iap.py                        # wraps src.sources.iap.fetch_raw_rows()
    ea_board.py                   # EA Opportunities Board (GET /api/opportunities, one JSON array). SECONDARY
                                   # board (SourceAdapter.secondary=True, registered LAST): ingest treats a
                                   # sighting of a job another board owns (URL or org/title) as a full no-op —
                                   # no last_seen bump, no reopen, no content change, no alias. Filters by type/
                                   # deadline/180-day staleness in the adapter; sets JobPosting.source_hints
                                   # (-> jobs.source_hints, written in ingest's own last upsert; not yet read
                                   # by enrichment)
  ingest.py                       # dedup/alias JobPostings into `jobs`/`job_aliases` (canonical_url exact match ->
                                   # update-in-place on content change; org/title fuzzy match -> job_aliases row,
                                   # not a new jobs row); a URL that isn't a jobs.canonical_url but IS a known
                                   # job_aliases.alias_url (live table, paginated, + this run's new aliases)
                                   # resolves to that alias's job and continues as a URL match. A primary board
                                   # matching a secondary-owned (ea_board) row takes it over in place (same id;
                                   # stays 'enriched' + reenrich_requested_at on content change); writes
                                   # run_metrics per-board counts
  models/
    job_enrichment.py             # JobEnrichment/WorkArrangement/SalaryRange — strict (extra="forbid") schema for
                                   # jobs.enrichment jsonb, incl. posting_type (job/internship/fellowship/volunteer/
                                   # funding/program/speculative)
    tier1_rerank.py                # JobScore/Tier1RerankOutput — strict schema for the Tier 1 rerank LLM output
  enrich_jobs.py                  # Haiku Batches API: JobEnrichment (incl. posting_type) + Voyage title+summary
                                   # embedding, for jobs.status='pending_enrich' only (new/content-changed jobs —
                                   # steady-state stays small since the pool persists across runs)
  profile_embed.py                # embeds profiles (career_goals/cause_priorities/experience/skills/values_notes —
                                   # deliberately NOT location/comp_needs, which gate_v2 already enforces), re-embeds
                                   # only on profile_content_hash change; only_user_id scopes to one user
  gate_v2.py                      # hard-constraint gate against a jobs row's structured enrichment (not raw text):
                                   # location (work_arrangement mode/remote_scope/eligible_regions, falling back to
                                   # location_field text for hybrid/onsite), seniority (enrichment.seniority buckets),
                                   # posting_type (excludes volunteer/funding by default, null treated as job).
                                   # Remote region_restricted jobs: _region_overlap resolves BOTH sides to ISO codes
                                   # via regions.py and intersects; a job region resolving to nothing keeps the old
                                   # raw word-boundary match
  regions.py                      # static data, no dependency: COUNTRY_NAMES (ISO alpha-2 -> names; "UK" -> GB),
                                   # REGION_GROUPS (EU/EEA/Europe/Nordics/EMEA/LATAM/APAC/...), codes_for_region()
                                   # (job eligible_regions entry) and codes_for_user_token() (user free text).
                                   # DELIBERATE, do not "fix": bare 2-letter codes in user text are NOT countries
                                   # ("Cambridge, MA" is not Morocco); a trailing ", <US state code>" or "Washington
                                   # DC" -> US only when no country was named — so "Berlin, DE" reads as Delaware
                                   # -> US (indistinguishable; only ever ADDS US jobs). Full state names -> US
                                   # except "Georgia" (stays GE). Job code "LA" -> LATAM ∪ Laos, "AS" -> Asia ∪
                                   # American Samoa (dataset usage; union so a wrong guess only widens)
  match_v2.py                     # gate_v2 survivors -> pgvector cosine rerank to TOP_N=40 via the match_v2_top_jobs()
                                   # SQL RPC (similarity computed in Postgres, not Python); fetch_matched_job_ids()
                                   # for the already-matched skip-set (see Data flow)
  tier1_rerank.py                 # one Haiku Batches call per user, scoring all TOP_N job cards 0-100 in one prompt;
                                   # gate constraints included as context only (explicit instruction not to re-apply)
  tier2_enrich.py                 # one Sonnet Batches call per (user,job) pair with tier1_score >= that user's OWN
                                   # scoring_weights.insert_threshold (0-1 in storage, scaled x100 to match
                                   # tier1_score's 0-100 range — see pipeline_v2._match_and_notify_user); no
                                   # near-miss tier — anything below is dropped, never written anywhere. Reuses v1's
                                   # exact Tier2EnrichmentOutput shape (org_summary/why_fits/why_not_fits/
                                   # emphasize_in_cv/deemphasize) so the frontend's existing renderer is untouched
  pipeline_v2.py                  # orchestration — see Data flow below
  supabase_client.py              # get_client(); fetch_all() (paginates past PostgREST's 1000-row response cap —
                                   # a plain .execute() silently truncates, confirmed for real); chunked_upsert()/
                                   # chunked_insert() (500-row chunks — an oversized single upsert hit a Postgres
                                   # statement timeout for real, losing the whole batch atomically); batch lifecycle:
                                   # record_batch_submitted/record_batch_retrieved/find_outstanding_batch/
                                   # persist_batch_results (crash-safety, see Reliability requirements)
  notify.py                       # send_match_digest() — REUSED UNCHANGED from v1, same Edge Function/payload contract
  quota_store.py                  # set_status() — REUSED UNCHANGED from v1, same search_quota semantics
  user_store.py                   # fetch_users() — from v1 (profiles+scoring_weights -> profile/rubric dicts). CV text is
                                   # assembled PER SECTION: Work = user_experience (onboarding) else legacy experiences
                                   # work rows; Education = user_education else experiences education rows;
                                   # Extracurricular/Publications = experiences only; all empty -> profiles.experience.
                                   # profile["cause_priorities"] = cause_areas labels (+ "Other: {cause_areas_other}")
                                   # else legacy profiles.cause_priorities. UserContext.has_cv drives the no_cv skip
                                   # Cause Compass "Rather not" answers (quiz rows only, cause_compass_runs.motivation)
                                   # go to UserContext.causes_rather_not, NEVER into the profile or prompt; see job_causes.py.
                                   # Check cause wording changes with
                                   # scripts/shadow_cause_rules_compare.py; keep its output out of git
  job_causes.py                   # job tags -> cause_catalog ids (untagged jobs take their org's causes) and the fixed
                                   # -12 for jobs only in "Rather not" causes: computed at request time, stored in the
                                   # batch manifest, taken off in tier1_rerank._write_verdicts (rationale keeps model_score).
                                   # In code on purpose: told to take off 10-15 points, Haiku took off 25-55
  career_paths.py                 # path_preferences_current (Goals; tables created by the FRONT-END repo's migration
                                   # 20261231090000_path_preferences.sql, applied) -> profile["career_paths_wanted"] /
                                   # ["career_paths_not_for_me"]. Keys exist ONLY for users who picked paths, so everyone
                                   # else's prompt/embedding/hash is byte-identical. Tier 1 adds its CAREER PATHS paragraph
                                   # when a key is present. "Not for me" is in the profile hash but NEVER in the embedding
                                   # text (naming a type of work pulls the vector towards it). Check wording changes with
                                   # scripts/shadow_path_compare.py; keep its output out of git (public repo, user data)
tests/
supabase/migrations/              # SQL applied by hand via the Supabase dashboard (no Supabase CLI in this workflow)
.github/workflows/daily.yml       # v1 step: if: false (disabled). v2 step: active, timeout-minutes: 350.
```

## Architecture — v1 (legacy/disabled)

`src/pipeline.py` and everything it alone depends on (`src/gate.py`, `src/scoring.py`, `src/enrich.py`, `src/matches_store.py`, `src/seen_store.py`, `src/run_store.py`) are untouched, fully functional, and still tested — just not invoked by the cron anymore. `src/sources/*.py` (`eightyk.py`, `probablygood.py`, `iap.py`) are shared: v1 calls them directly, v2's adapters wrap the same `fetch_raw_hits()`/`fetch_raw_rows()` functions unchanged. No v1 table (`matches`, `seen`, `pipeline_runs`, `pipeline_run_users`) is read or written by any v2 module. Rollback is a one-line edit to `daily.yml`: remove `if: false` from v1's "Run pipeline" step, add it to v2's "Run pipeline v2" step instead.

### Data flow — v2

**Scheduled/cron mode** (`python -m src.pipeline_v2`, no `--only-user-id`):
1. Adapters (80k, ProbablyGood, IAP) fetch once, each wrapped in its own try/except (graceful per-source failure) → `ingest.ingest()` dedupes/aliases into `jobs`/`job_aliases`.
2. `enrich_jobs.enrich_jobs()` — only `status='pending_enrich'` rows (new or content-changed since last ingest); Haiku Batches call, JobEnrichment + Voyage embedding.
3. `profile_embed.backfill_profile_embeddings()` — only users whose rendered embedding text hash changed since last embed.
4. Per active user with a non-empty profile, a CV and a `profile_embedding` (all checked; missing any skips that user with a logged reason — `empty_profile` / `no_cv` / `no_profile_embedding` — never crashes the run). "CV" = work experience from any source (`user_experience` rows, legacy `experiences` work rows, free-text `profiles.experience`) OR non-empty skills (`user_store._has_cv`); a `no_cv` user is still embedded, just never gated/Tier 1/Tier 2'd or written to `matches_v2`: fetch that user's already-matched `job_id`s (`match_v2.fetch_matched_job_ids`) and exclude them from the candidate pool **before** gating — without this, a user's existing matches would keep winning top-40 vector-rerank slots indefinitely, permanently starving new jobs from ever reaching Tier 1, on top of re-spending Tier 2 and re-emailing the same jobs every run. Then: `gate_v2.check` survivors → `match_v2.vector_rerank` top-40 → `tier1_rerank.rerank_tier1` (one Haiku call, all 40 cards) → `tier2_enrich.tier2_enrich` (one Sonnet call per pair with tier1_score ≥ that user's own `scoring_weights.insert_threshold` ×100 — no near-miss tier, anything below is dropped, never written anywhere) → rows land in `matches_v2` (`tier2_enrich`'s own write, `upsert` on `(user_id, job_id)`).
5. Digest (`pipeline_v2._send_queued_digest`, only if `profile["email_on_match"]` and not `--dry-run`): reads the user's WHOLE `matches_v2.notified_at IS NULL` backlog (paginated — not just this run's writes, so a failed/never-attempted send resurfaces next run). Rows whose job is closed/missing are stamped `notified_at` + `notified_skip_reason='job_closed'`/`'job_missing'` unconditionally and never take a slot. The remaining rows are ranked `tier1_score DESC, created_at DESC`; the top `_DIGEST_BATCH_CAP` (**10**) are mapped into v1's digest payload shape (`{title, org, location, fit_score, why_fits, url}` + `summary`/rate links) and sent via `notify.send_match_digest(..., total_new=<sendable count before the cap>)`. On a confirmed 2xx ONLY: sent rows get `notified_at`; the overflow gets `notified_at` + `notified_skip_reason='digest_cap'` — it stays in `matches_v2` (the app shows it), it's just never emailed. A failed send stamps nothing beyond the dead-job skips. The Edge Function shows "Your top N of {total_new} new matches. See all in True North →" only when `total_new` > matches sent, so a normal small digest renders exactly as before. Every stamp goes through `_stamp_matches` (chunked `.in_()`).

**Manual DB-only mode** (`--only-user-id X`): skips steps 1–3 entirely — no scraping, no job enrichment, no job embedding. Refreshes just that user's own profile embedding if changed (free when unchanged), then steps 4–5 for that user only. Wrapped in the same `running`→`complete`/`failed` `search_quota` bookkeeping v1's `--only-user-id` path already used (`quota_store.set_status`, unchanged). Deliberate cost cap confirmed in production: ~$0.03–0.05/run vs. a full scheduled run's ~$0.90+. Since 2026-11-05: if that one user's own Tier 2 batch is left `pending` past its poll budget, the run reports `status='incomplete'` (not `'complete'`) and `search_quota` is set to `'failed'` — not a crash, just the nearest honest terminal state `quota_store`'s fixed vocabulary offers, since manual mode has no automatic retry (re-running `--only-user-id` resumes the same outstanding batch via `resume_or_submit`).

**Continuation mode** (`--skip-fetch`, daily.yml's `mode=continue` dispatch input): skips ONLY adapters/ingest/`close_jobs` (step 1/1b) — `enrich_jobs()`/`backfill_profile_embeddings()` (steps 2–3) and the normal per-user matching/digest path (steps 4–5) all still run for every active user. Stamps `pipeline_runs.is_continuation=true` (the only place that column is set). Exists to close the "digests slip a day" gap: if a daily run ends `'incomplete'` (enrichment or Tier 1 batch pending past budget — Tier 2 pending marks the run `'incomplete'` too since 2026-11-05, but per-user, not whole-run-blocking) and `src/drain_batches.py`'s hourly check later retrieves/resolves that batch, nothing used to continue on to matching/Tier 2/digest until the next day's scheduled run. `drain_batches.py` now triggers `gh workflow run daily.yml -f mode=continue` itself after a drain pass, but only when ALL of: the latest daily `pipeline_runs` row (`trigger` in `scheduled`/`manual` — excludes the drainer's own `trigger='drain'` bookkeeping rows) is `'incomplete'`; none is currently `'running'`; fewer than 3 `is_continuation` runs started today (UTC); and either this drain pass actually retrieved ≥1 enrich/Tier 1 batch, or an outstanding `tier2_enrich`/`tier2_enrich_retry` batch reports `processing_status='ended'` at Anthropic (a status-only lookup — `tier2_enrich` has no `apply_drained_batch`; a continuation run resumes it itself via `resume_or_submit`, same as any run). The trigger decision is isolated in its own try/except — a failure there is logged and swallowed, never turns a successful drain cycle into a failed one.

`--dry-run` still computes `gate_v2`/vector rerank for real (free — no LLM cost) but skips Tier 1/Tier 2 and every write; `ingest`/`enrich_jobs` have their own native dry-run (compute-without-writing).

### Critical invariant: matches_v2 upsert never touches user-owned columns

Same principle as v1's `matches` table: `tier2_enrich.py`'s upsert payload is `{user_id, job_id, tier1_score, tier2, created_at}` — structurally no `status`/`user_notes`/`discarded` fields. The already-matched skip-set (step 4 above) means an existing `matches_v2` row is never re-processed, let alone re-upserted, by a later run.

### Ingest ownership rules (`src/ingest.py`)

- **URL resolution order:** an incoming posting's canonical URL is resolved against `jobs.canonical_url` first, then `job_aliases.alias_url` (the live table, read through `fetch_all()`, plus aliases created earlier in the same run). An alias hit resolves to that alias's job and then follows the normal URL-match branches for the incoming board. For an open row it counts as an alias sighting (`aliased`, owner's `last_seen` bumped), never a content comparison. Only after both miss does the org/title key get a chance.
- **Secondary boards never bump, reopen or update another board's row.** A board with `SourceAdapter.secondary=True` (today `ea_board`) that sees a job owned by any other board — by URL, alias or org/title — is a full no-op: no `last_seen`, no reopen, no content change, no alias row. It only inserts genuinely new postings and maintains its own rows.
- **Primary boards take ownership of secondary-owned rows** in place (same `jobs.id`, so `matches_v2` references survive): board, org, title, description, location and hash are replaced; `first_seen`/`source_hints`/`enrichment` kept; closed rows reopened. Re-enrichment uses the restricted-board upgrade pattern — an enriched row **stays `status='enriched'`** and gets `reenrich_requested_at` set when `content_hash` changed. It must **not** flip to `pending_enrich`: matching only reads `status='enriched'`, and `enrich_jobs`' 7-day re-enrich cooldown would hide the job from every user for up to a week. At most one transfer per row per run (first primary in registry order wins).

## Secrets

Required in `.env` / GitHub Actions secrets:
- `ANTHROPIC_API_KEY`
- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- `GOOGLE_SERVICE_ACCOUNT_JSON`
- `VOYAGE_API_KEY` — job/profile embeddings (voyage-3.5). No `voyageai` package; `enrich_jobs.embed_texts`/`profile_embed` call Voyage's REST API directly via `httpx` to avoid an unused dependency. Unset = embedding step skipped, not an error (embeddings backfill later once the key exists).

Optional (degrade gracefully when unset — see `.env.example`):
- `MATCH_DIGEST_URL` / `PIPELINE_SHARED_SECRET` — match-digest email, same contract as v1. The 401 noted here previously is **stale**: checked every `daily.yml` run's logs from 2026-10-27 through the latest scheduled run (2026-11-02T14:36Z) via `gh run view --log` — every one logs `src.notify: Sent match digest for user ... (N match(es))`, which `notify.send_match_digest()` only reaches after a confirmed 2xx. No 401 evidence found in any real production run (2026-11-03). `notify.send_match_digest()` now returns `bool` (True only on a confirmed 2xx) instead of unconditionally letting the caller assume success — `pipeline_v2.py`'s `notified` field reflects that return value, not just "was it called". Local `.env` deliberately has no `MATCH_DIGEST_URL` (only GitHub Actions secrets do) — a local/manual script therefore always hits the "not configured" skip branch, never the real endpoint; do not add it to `.env`, since that would make local test runs email real users.
- `ANTHROPIC_ADMIN_KEY` — Admin API key read only by `src/ingest_costs.py` (`python -m src.ingest_costs [--since YYYY-MM-DD]`), which pulls the Admin API cost report (`/v1/organizations/cost_report`, raw HTTP — not in the SDK) and upserts per-(UTC day, model) USD totals into `daily_api_cost`. Runs as `daily.yml`'s last step with `if: always()` + `continue-on-error: true` — a cost-ingestion failure never fails the pipeline run. Unset = that step exits non-zero (logged, ignored).
- `CLICK_LINK_SECRET` — HMAC key for tracked digest-click links (`_build_digest_payload`'s `url` field). Unset = digest links fall back to the raw `canonical_url` (logged once per digest at WARNING, never breaks the digest itself). The SAME value must also be set as the `supabase/functions/track-click` Edge Function's own secret (separately, in its own dashboard config — not read from this repo's `.env`/GitHub secrets) — a mismatch there makes every link look "invalid" (indistinguishable from a forged one, since that function logs nothing on a bad token by design).
- `MATCH_FEEDBACK_SECRET` — HMAC key for the digest's 👍/👎 match-feedback links (`src/feedback_token.py`, token = `b64url("<match_id>.<user_id>.<exp_unix>") + "." + b64url(HMAC-SHA256 raw bytes)`, no padding, 60-day expiry). Unset = digest sent without rating links (logged once per digest at WARNING). The SAME value must be set as the `supabase/functions/match-feedback` Edge Function's secret; `tests/fixtures/match_feedback_token.json` pins the cross-language format (checked by both `tests/test_feedback_token.py` and the Deno test). Links open `truenorthjobsearch.org/rate` (frontend), which records nothing on GET — only its browser POST to `match-feedback` writes to `match_feedback` (append-only; `match_feedback_latest` = newest per user/match). Capture only: nothing in the pipeline reads it.

## LLM usage

- **Enrichment (`enrich_jobs.py`):** Haiku, structured JSON tool output, one Batches API call per pending job. Validated against `JobEnrichment` (strict). On validation failure: one retry with the error appended to the prompt, then `status='stale'` — never partial.
- **Tier 1 (`tier1_rerank.py`):** Haiku, one Batches API call per user, scoring all of that user's top-40 job cards 0–100 in a single prompt (not per-job — amortizes the static prompt prefix the same way v1's batched Tier 1 did).
- **Tier 2 (`tier2_enrich.py`):** Sonnet, one Batches API call per (user, job) pair above the Tier 1 threshold. Reuses v1's exact `Tier2EnrichmentOutput` shape and the same defensive `emphasize_in_cv`/`deemphasize` list-coercion.
- All three stages use the **Anthropic Message Batches API** (not synchronous calls) — cron-appropriate, ~50% of synchronous pricing, but each call polls up to `_POLL_TIMEOUT_SECONDS` (3600s) and a batch can legitimately take up to 24h server-side — see Reliability requirements below for how this is made crash-safe.
- All LLM outputs validated against Pydantic schemas (strict, `extra="forbid"`). On parse failure: retry once (enrichment/Tier 1/Tier 2 each independently), then log-and-skip — never crash the run.

## Reliability requirements

- **Idempotency:** re-running the same day → no duplicate `jobs`/`matches_v2` rows (upsert on canonical_url / (user_id,job_id)), no re-enrichment of unchanged content, no re-matching of already-matched jobs.
- **Graceful per-source failure:** one adapter erroring must not abort the others (each wrapped independently in `pipeline_v2.py`).
- **Graceful per-user failure:** a user with no `scoring_weights` row, an empty profile, or no `profile_embedding` yet is skipped with a logged reason — never crashes the run.
- **Pagination:** any Supabase read that could plausibly exceed 1000 rows MUST go through `supabase_client.fetch_all()`, not a plain `.execute()` — PostgREST silently truncates at `db.max_rows` with no error. Confirmed for real once `jobs` crossed 1000 rows.
- **Bulk-write chunking:** any bulk `.upsert()`/`.insert()` that could plausibly exceed a few hundred rows MUST go through `chunked_upsert()`/`chunked_insert()` (500-row chunks) — an oversized single statement hit a real Postgres statement timeout, losing the *entire* batch atomically (not just rows past some cutoff), including already-paid-for LLM output.
- **`.in_()` filter chunking:** PostgREST encodes every filter — `.in_()` included — in the request URL's query string, for GET *and* for PATCH/UPDATE alike (only the row payload goes in the body). An unbounded id/user_id list therefore makes an unbounded URL, which fails as a **proxy-level 5xx (e.g. Cloudflare 520), not a clear PostgREST/Postgres error** — there is no helpful stack trace pointing at the real cause. Confirmed for real: `closure.close_jobs()` re-fetched 1,665 job_ids via a single `.in_("id", job_ids)` (~65KB GET URL) and got a 520; ingest had already completed, so closure silently wrote nothing and enrich/matching never ran that day. Any `.in_()` call whose list can grow with the data (job backlogs, a user's accumulated verdicts, registered users) MUST go through `supabase_client.fetch_all_in()`, which chunks at `_IN_FILTER_CHUNK_SIZE` (100 — deliberately much smaller than `_WRITE_CHUNK_SIZE`'s 500, since that constant bounds POST-body size/statement-timeout risk, a different limit entirely, not URL length).
- **Batch crash-safety** (the core reliability design of this pipeline — confirmed to have actually lost ~$2.65 of paid Anthropic output before this was built): each Batches-API module (`enrich_jobs.py`/`tier1_rerank.py`/`tier2_enrich.py`) tracks its batch through `batch_submissions` (`submitted`→`retrieved`) and stages every raw result to `batch_results` *immediately on retrieval*, before any parsing or final write. `run_metrics` is written right after usage is tallied — **before** the final table write — so a crash in that write no longer loses the cost record. `find_outstanding_batch()` is checked before submitting new work, so a run that resumes after a runner timeout/crash mid-poll resumes the same in-flight (already-paid-for) batch instead of duplicating it. `reprocess_staged(client, batch_id)` (one per module) replays unprocessed staged results without any new API call — response parsing operates on plain dicts (`result.model_dump(mode="json")`, staged immediately) specifically so the live path and the recovery-replay path share identical code, no dual-shape handling.
- **Batches API `custom_id` constraints — length AND charset, and the fake client enforces neither:** confirmed for real (August) that custom_id is capped at 64 characters — `tier2_enrich.py`'s original `f"{user_id}:{job_id}"` design (two joined UUIDs, 73 chars) got "String should have at most 64 characters" back from the API, which is why that module's custom_id is a plain anonymous enumeration index instead (see its module docstring). Confirmed for real AGAIN later that length isn't the only constraint: custom_id must also match `^[a-zA-Z0-9_-]{1,64}$` — `tier1_rerank.py`'s `f"{user_id}:{chunk_index}"` put a `:` in every id, well under 64 chars, and the Batches API still rejected the ENTIRE `.create()` call with a 400 `invalid_request_error` (not just the one bad request). `tests/conftest.py`'s `FakeSupabaseClient`/fake Anthropic clients enforce NEITHER the length nor the charset — both failures only ever surface against the real API. Every Batches module (`enrich_jobs.py`/`tier1_rerank.py`/`tier2_enrich.py`) now calls `batch_poll.validate_custom_id()` inside its own `_batch_request()` (the one chokepoint both the live and retry paths already funnel through) so a bad id raises locally, at request-build time, before spending a network round trip — see `tests/test_batch_poll.py`'s `test_validate_custom_id_*`.
- **Match-digest email:** same never-raise contract as v1 — `notify.send_match_digest()` never raises, and `pipeline_v2.py`'s call site wraps it in try/except as a second layer of defense.
- **Already-matched skip-set:** `match_v2.fetch_matched_job_ids()` must be applied before `gate_v2`/vector rerank in every per-user matching call — omitting this both wastes Tier 2 spend on already-matched jobs and, since vector rerank is capped at `TOP_N`, can permanently starve new jobs from ever reaching Tier 1 for an active user with several existing matches.
- **`run_metrics` writes must never abort a run:** every `run_metrics` insert goes through `supabase_client.insert_run_metrics()` (never raises — logs the full payload at ERROR on failure and returns), not a raw `.table("run_metrics").insert().execute()`. Confirmed for real: `closure.close_jobs()` closed 1,665 jobs for real (every chunked upsert 200 OK), then its own run_metrics insert 400'd with PGRST204 — a migration that existed in the repo but hadn't actually been applied to the live schema — and that exception aborted the run before enrich/matching ever started, even though the closure work itself had already fully committed. Observability must never be able to undo or block on real work that already succeeded. This applies to run_metrics specifically because it's the only *pure*-metrics table in this codebase — `batch_submissions`/`batch_results`/`tier1_verdicts`/`matches_v2`/`jobs`/`job_aliases` are real pipeline state (losing those writes silently would be a correctness bug, not a telemetry gap) and `source_fetch_log` feeds real downstream decisions (closure's rule (a), the loud source-health check) — none of those should get this treatment.
- **Schema drift — a new column written by code needs a migration in the SAME change, and the fake test client won't catch a missing one:** `tests/conftest.py`'s `FakeSupabaseClient` has no real schema — it happily accepts `.insert()`/`.upsert()` with any keys at all, so a column the live Postgres schema doesn't have yet will pass every test and 400 with `PGRST204` ("Could not find the '<col>' column") only against production. When adding a column a write touches, write the migration in the same commit, and verify it was actually APPLIED (not just committed to `supabase/migrations/`) before relying on it in a scheduled run — a migration file existing in the repo is not evidence it was pasted into the dashboard. `tests/conftest.py`'s `_FakeTable.raise_on_execute` (op → exception) exists specifically so a test CAN simulate this failure mode deliberately when it matters (e.g. verifying `insert_run_metrics()`'s never-raise contract) — the fake still won't catch an unannounced drift on its own.
- **Standing rule — reporting migrations:** every report to the user that includes a new or changed file under `supabase/migrations/` MUST list each such file and include its full SQL under a "PASTE REQUIRED" heading — even if the file was committed in an earlier change (the closure_summary incident happened specifically because a migration was committed once, flagged once, and then never re-surfaced; by the time it mattered, "did I actually paste this?" had no clear answer). A migration committed to the repo is not evidence it was applied to the live schema — only a "PASTE REQUIRED" callout that the user acts on (or an explicit live-schema check, e.g. a `.select()` probe against production) closes that gap.
- **Unit tests are required on:** `gate_v2` logic (location/seniority/posting_type, rejection_reason categorisation), `match_v2` (gate filtering, vector-rerank RPC wiring, already-matched exclusion), Tier 1/Tier 2 batch parsing (dict-based, shared between live and recovery paths), the full batch lifecycle (submission tracking, resumption, staging, `reprocess_staged`), `fetch_all`/`fetch_all_in`/`chunked_upsert`/`chunked_insert`/`insert_run_metrics`/`validate_custom_id`, `pipeline_v2.py`'s scheduled vs. manual-mode wiring and digest-payload mapping, and the `posting_type` exclusion default.
