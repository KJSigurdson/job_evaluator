"""Read-only match-funnel diagnostic for ONE user. Never writes to Supabase,
never calls Anthropic.

Answers "why am I not getting matches?" stage by stage, using the pipeline's
own code (user_store.fetch_users, gate_v2.check, the validity rule from
tier1_rerank.fetch_valid_verdict_job_ids) so it sees what pipeline_v2 sees:

  1. Recent pipeline_runs (did runs complete?)
  2. User eligibility (excluded / no_cv / no embedding, threshold, gates)
  3. Gate rejections recorded per run (run_metrics stage='match')
  4. Live gate recompute against today's enriched pool
  5. Tier 1 verdicts: valid vs stale, score distribution vs threshold,
     highest scorers (the near-misses)
  6. matches_v2 history
  7. Optional per-job trace (--job, repeatable: URL or title/org substring)

Usage:
    python -m scripts.diagnose_matches --email you@example.com
    python -m scripts.diagnose_matches --user-id <uuid> --days 30 \
        --job "Programme MEL Lead" --job https://jobs.example.org/123
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta, timezone

TOP_N_VERDICTS = 15


def _resolve_user_id(client, email: str) -> str:
    page = 1
    while True:
        users = client.auth.admin.list_users(page=page, per_page=1000)
        if not users:
            break
        for u in users:
            if (u.email or "").lower() == email.lower():
                return u.id
        page += 1
    raise SystemExit(f"No auth user with email {email}")


def _h(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 70 - len(title)))


def _short(value, n: int = 300) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= n else text[: n - 1] + "…"


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(".env")

    from src import gate_v2
    from src.match_v2 import fetch_matched_job_ids
    from src.pipeline_v2 import _fetch_enriched_jobs_pool
    from src.supabase_client import fetch_all, get_client
    from src.user_store import fetch_users

    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--email")
    g.add_argument("--user-id")
    ap.add_argument("--days", type=int, default=21)
    ap.add_argument("--job", action="append", default=[], help="URL or title/org substring (repeatable)")
    args = ap.parse_args()

    client = get_client()
    uid = args.user_id or _resolve_user_id(client, args.email)
    since = (datetime.now(timezone.utc) - timedelta(days=args.days)).isoformat()
    print(f"user_id={uid}  window={args.days}d (since {since[:10]})")

    # 1. Runs ---------------------------------------------------------------
    _h("1. pipeline_runs")
    runs = fetch_all(client.table("pipeline_runs").select("*").gte("started_at", since))
    runs.sort(key=lambda r: r["started_at"])
    for r in runs:
        print(f"  {r['started_at'][:16]}  {r.get('status'):<11} trigger={r.get('trigger')}"
              f"  cont={r.get('is_continuation')}  users={r.get('user_count')}")
    print(f"  status counts: {dict(Counter(r.get('status') for r in runs))}")

    # 2. Eligibility --------------------------------------------------------
    _h("2. Eligibility")
    users, excluded = fetch_users(client, only_user_id=uid)
    for ex in excluded:
        print(f"  EXCLUDED: field={ex.field} reason={ex.reason}")
    if not users:
        print("  User not loaded (no profiles row, no scoring_weights row, or bad gate config). Stop here.")
        return
    user = users[0]
    prof = user.profile
    prow = (client.table("profiles").select("profile_embedding,profile_content_hash,archived_at")
            .eq("user_id", uid).execute().data or [{}])[0]
    threshold = user.rubric["threshold"]
    print(f"  has_cv={user.has_cv}  embedding={'yes' if prow.get('profile_embedding') else 'NO'}"
          f"  archived_at={prow.get('archived_at')}  email_on_match={prof.get('email_on_match')}")
    print(f"  insert_threshold={threshold}  (Tier 1 score needed: >= {threshold * 100:g})")
    print(f"  location={prof.get('location')!r}  seniority_level={prof.get('seniority_level')!r}")
    print(f"  opportunity_types={prof.get('opportunity_types')}")
    print(f"  hard_constraints={_short(prof.get('hard_constraints'), 600)}")
    current_hash = prow.get("profile_content_hash")

    # 3. Recorded gate rejections --------------------------------------------
    _h("3. Gate rejections recorded per run (run_metrics stage=match)")
    rm = fetch_all(client.table("run_metrics").select("run_at,gate_rejections")
                   .eq("stage", "match").gte("run_at", since))
    rm.sort(key=lambda r: r["run_at"])
    for r in rm:
        mine = (r.get("gate_rejections") or {}).get(uid)
        if mine:
            print(f"  {r['run_at'][:16]}  {mine}")
    if not any((r.get("gate_rejections") or {}).get(uid) for r in rm):
        print("  (none recorded for this user in window — either nothing rejected, or user was skipped before gating)")

    # 4. Live gate recompute -------------------------------------------------
    _h("4. Gate, recomputed now against the enriched pool")
    pool = _fetch_enriched_jobs_pool(client)
    matched_ids = fetch_matched_job_ids(client, uid)
    candidates = [j for j in pool if j["id"] not in matched_ids]
    results = {j["id"]: gate_v2.check(j, prof) for j in candidates}
    survivors = [j for j in candidates if results[j["id"]].passed]
    reasons = Counter(r.rejection_reason for r in results.values() if not r.passed)
    print(f"  enriched pool={len(pool)}  already matched={len(matched_ids)}  candidates={len(candidates)}")
    print(f"  gate survivors={len(survivors)}  rejections={dict(reasons)}")
    by_board = Counter(j["source_board"] for j in survivors)
    print(f"  survivors by board={dict(by_board)}")

    # 5. Tier 1 verdicts ------------------------------------------------------
    _h("5. Tier 1 verdicts")
    verdicts = fetch_all(client.table("tier1_verdicts")
                         .select("job_id,score,rationale,job_enriched_at,profile_content_hash,scored_at")
                         .eq("user_id", uid))
    jobs_by_id = {j["id"]: j for j in pool}
    def _valid(v):
        job = jobs_by_id.get(v["job_id"])
        return (job is not None and current_hash and v.get("profile_content_hash") == current_hash
                and v.get("job_enriched_at") and job.get("enriched_at")
                and datetime.fromisoformat(v["job_enriched_at"]) == datetime.fromisoformat(job["enriched_at"]))
    valid = [v for v in verdicts if _valid(v)]
    recent = [v for v in verdicts if v["scored_at"] >= since]
    print(f"  total={len(verdicts)}  valid now={len(valid)}  scored in window={len(recent)}")
    if verdicts:
        print(f"  last scored_at={max(v['scored_at'] for v in verdicts)[:16]}")
    bins = Counter(min(v["score"] // 10 * 10, 90) for v in valid)
    print("  valid score histogram: " + "  ".join(f"{b}-{b + 9}:{bins[b]}" for b in range(0, 100, 10)))
    need = threshold * 100
    print(f"  valid >= threshold ({need:g}): {sum(v['score'] >= need for v in valid)}")
    unmatched_valid = [v for v in valid if v["job_id"] not in matched_ids]
    print(f"  Top {TOP_N_VERDICTS} valid, unmatched verdicts (the near-misses):")
    for v in sorted(unmatched_valid, key=lambda v: -v["score"])[:TOP_N_VERDICTS]:
        j = jobs_by_id.get(v["job_id"], {})
        print(f"   {v['score']:>3}  {(j.get('title') or '?')[:55]:<55} | {(j.get('org') or '?')[:30]}")

    # 6. matches_v2 -----------------------------------------------------------
    _h("6. matches_v2")
    matches = fetch_all(client.table("matches_v2").select("job_id,tier1_score,created_at").eq("user_id", uid))
    matches.sort(key=lambda m: m["created_at"])
    print(f"  total={len(matches)}")
    for m in matches[-5:]:
        print(f"   {m['created_at'][:16]}  score={m['tier1_score']}  job={m['job_id']}")

    # 7. Per-job trace --------------------------------------------------------
    if args.job:
        _h("7. Job trace")
        verdict_by_job = {v["job_id"]: v for v in verdicts}
        for needle in args.job:
            q = client.table("jobs").select("id,title,org,canonical_url,source_board,status,first_seen,enriched_at")
            if needle.startswith("http"):
                rows = q.eq("canonical_url", needle).execute().data or []
                if not rows:
                    alias = (client.table("job_aliases").select("job_id").eq("alias_url", needle).execute().data or [])
                    if alias:
                        rows = (client.table("jobs").select("id,title,org,canonical_url,source_board,status,first_seen,enriched_at")
                                .eq("id", alias[0]["job_id"]).execute().data or [])
            else:
                rows = (q.ilike("title", f"%{needle}%").execute().data or []) + \
                       (q.ilike("org", f"%{needle}%").execute().data or [])
            print(f"\n  [{needle}]")
            if not rows:
                print("    NOT IN jobs — never ingested (source not scraped, or filtered at adapter/ingest)")
                continue
            seen = set()
            for j in rows[:10]:
                if j["id"] in seen:
                    continue
                seen.add(j["id"])
                print(f"    {j['title']} | {j['org']} | {j['source_board']} | status={j['status']}"
                      f" | first_seen={str(j['first_seen'])[:10]} | enriched_at={str(j['enriched_at'])[:16]}")
                if j["status"] != "enriched":
                    print("      -> not in matching pool (status != enriched)")
                    continue
                if j["id"] in matched_ids:
                    print("      -> already in matches_v2")
                    continue
                gr = results.get(j["id"])
                if gr and not gr.passed:
                    print(f"      -> GATE REJECT: {gr.rejection_reason}  ({gr.reason})")
                    print(f"         enrichment.work_arrangement={_short((pool_job := jobs_by_id[j['id']]).get('enrichment', {}).get('work_arrangement'))}")
                    print(f"         location_field={pool_job.get('location_field')!r}  posting_type={pool_job.get('enrichment', {}).get('posting_type')!r}"
                          f"  seniority={_short(pool_job.get('enrichment', {}).get('seniority'))}")
                    continue
                v = verdict_by_job.get(j["id"])
                if not v:
                    print("      -> passed gate, NO Tier 1 verdict yet (not in top-40 by vector similarity on any run)")
                    continue
                print(f"      -> Tier 1 score={v['score']} (need {need:g}) valid={_valid(v)} scored_at={v['scored_at'][:16]}")
                print(f"         rationale={_short(v.get('rationale'), 900)}")


if __name__ == "__main__":
    main()
