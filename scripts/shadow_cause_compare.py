"""Shadow comparison of Tier 1 scores: legacy cause text vs cause_preferences.

READ-ONLY against Supabase — writes no tier1_verdicts, matches_v2 or profiles
rows. Calls Voyage (2 embeddings per user) and Anthropic synchronously (Haiku,
temperature 0, the exact Tier 1 tool/prompt) — about $0.15 per scored user.

Arms, per user:
  old   cause_priorities = user_store._render_causes(profiles row) (legacy
        text), cause_rules=False — the pre-cause_preferences prompt.
  new   what the pipeline builds now: fetch_users' profile + apply_cause_rules.
        --simulate-manual instead builds an in-memory MANUAL row from the
        user's current picks (rank-1 causes of their current row, tied at rank
        1, equal weight; every other catalog cause excluded = "Never") — what a
        migrated user becomes by opening the editor and saving it unchanged.

If the two arms' prompts are byte-identical for a user (e.g. a migrated user
without --simulate-manual) that is reported and NO LLM call is made.

Jobs: gate_v2 survivors of the enriched pool minus matches_v2 jobs, vector-
ranked under a fresh embedding of each arm's text; the union of both top-40s.
Each arm is scored in two batch orders (vector order, and a seeded shuffle),
same chunking as Tier 1. Per job: spread = max(|old_A - old_B|, |new_A -
new_B|); delta = mean(new) - mean(old). |delta| < spread counts as noise.

Groups: a job's causes = its enrichment cause_area tags mapped onto
cause_catalog ids (TAG_RULES — a keyword heuristic over free-text tags); a job
with no mapped tag inherits its ORGANISATION's causes (ids found on >= half of
that org's tagged jobs in the pool), so a tagless ops role at an AI-safety org
groups as AI safety. First match wins:
  pick             maps to a weighted (ranked) cause
  never            maps to an excluded cause
  seen-not-picked  migrated rows only: an original sign-up option not picked
  new/neutral      maps to a weight-0 ("Not asked about yet") cause
  none/agnostic    nothing maps
"Other" picks are free text and are not matched against job tags.

Run from the repo root:
    python -m scripts.shadow_cause_compare --user-id <uuid> [...] [--simulate-manual] [--out r.md] [--json r.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict

TOP = 40
SHUFFLE_SEED = 20261206
GROUPS = ("pick", "never", "seen-not-picked", "new/neutral", "none/agnostic")
# profiles.cause_areas options before cause_catalog (2026-12-06).
ORIGINAL_OPTIONS = {"global_health", "ai_safety", "animal_welfare", "biosecurity"}

# tag (lowercased) -> catalog ids. A tag may map to several ids.
TAG_RULES: list[tuple[str, re.Pattern]] = [
    ("ai_safety", re.compile(r"\bai\b|artificial intelligence|alignment|machine learning|frontier model")),
    ("biosecurity", re.compile(r"biosecurity|biodefen|pandemic|biological risk|biorisk")),
    ("nuclear_security", re.compile(r"nuclear")),
    ("climate_change", re.compile(r"climate|clean energy|renewable|energy|environment|sustainab|carbon|air quality")),
    ("broad_society", re.compile(r"democra|institution|public policy|evidence-based policy|human rights|accountab"
                                 r"|journalism|education|economic policy|(?<!ai )governance")),
    ("ea_community", re.compile(r"effective altruism|community building|effective giving|\bea\b")),
    ("global_health", re.compile(r"global health|public health|global development|international development"
                                 r"|poverty|malaria|nutrition|reproductive health|water and sanitation"
                                 r"|humanitarian|economic development|infectious disease|maternal|vaccin")),
    ("mental_health", re.compile(r"mental health|wellbeing|well-being")),
    ("animal_welfare", re.compile(r"animal|alternative protein|factory farm|vegan|farmed|cultivated meat")),
]


def _tags(job: dict) -> list[str]:
    tags = (job.get("enrichment") or {}).get("cause_area") or []
    return tags if isinstance(tags, list) else [tags]


def tag_ids(tags) -> set[str]:
    ids: set[str] = set()
    for tag in tags or []:
        t = str(tag).strip().lower()
        ids.update(cid for cid, rx in TAG_RULES if rx.search(t))
    return ids


def org_cause_ids(pool: list[dict]) -> dict[str, set[str]]:
    """org -> catalog ids found on at least half of that org's tagged jobs."""
    counts: dict[str, Counter] = defaultdict(Counter)
    tagged: Counter = Counter()
    for job in pool:
        ids = tag_ids(_tags(job))
        if ids:
            tagged[job.get("org")] += 1
            counts[job.get("org")].update(ids)
    return {org: {cid for cid, n in c.items() if n * 2 >= tagged[org]} for org, c in counts.items()}


def job_cause_ids(job: dict, org_ids: dict[str, set[str]]) -> tuple[set[str], str]:
    ids = tag_ids(_tags(job))
    if ids:
        return ids, "tags"
    ids = org_ids.get(job.get("org"), set())
    return ids, ("org" if ids else "none")


def group_for(ids: set[str], pref: dict) -> str:
    ranking = [e for e in pref.get("ranking") or [] if isinstance(e, dict)]
    picks = {e["cause"] for e in ranking if float(e.get("weight") or 0) > 0}
    neutral = {e["cause"] for e in ranking if float(e.get("weight") or 0) <= 0}
    never = set(pref.get("excluded") or [])
    seen = (ORIGINAL_OPTIONS - picks - neutral - never) if pref.get("source") == "migrated" else set()
    if ids & picks:
        return "pick"
    if ids & never:
        return "never"
    if ids & seen:
        return "seen-not-picked"
    if ids & neutral:
        return "new/neutral"
    return "none/agnostic"


def simulated_manual_row(pref: dict, catalog_ids: list[str]) -> dict:
    """The user's current rank-1 picks tied at rank 1 with equal weight;
    every other catalog cause excluded (unranked = Never for manual rows)."""
    picks = [e["cause"] for e in pref.get("ranking") or []
             if e.get("rank") == 1 and float(e.get("weight") or 0) > 0]
    weight = round(1 / len(picks), 4) if picks else 0
    return {
        "user_id": pref["user_id"], "source": "manual", "other_label": pref.get("other_label"),
        "ranking": [{"cause": c, "rank": 1, "weight": weight} for c in picks],
        "excluded": [c for c in catalog_ids if c not in picks],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-id", action="append", required=True)
    ap.add_argument("--simulate-manual", action="store_true")
    ap.add_argument("--out", help="write the full markdown report here (also printed)")
    ap.add_argument("--json", help="write raw per-job results here")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(".env")
    import anthropic

    from src import tier1_rerank as t1
    from src.enrich_jobs import embed_texts
    from src.match_v2 import fetch_matched_job_ids, gate_survivors_with_rejections, vector_rerank
    from src.pipeline_v2 import _fetch_enriched_jobs_pool
    from src.profile_embed import build_embedding_text
    from src.supabase_client import get_client
    from src.user_store import _fetch_cause_preferences, _render_cause_preferences, _render_causes, fetch_users

    client = get_client()
    ac = anthropic.Anthropic()
    pool = _fetch_enriched_jobs_pool(client)
    org_ids = org_cause_ids(pool)
    prefs, labels = _fetch_cause_preferences(client)
    usage = {"in": 0, "out": 0}

    def prompt_for(profile, cards, cause_rules):
        return t1.build_prompt(profile=profile, gate_constraints=profile["hard_constraints"],
                               job_cards=cards, cause_rules=cause_rules)

    def score(profile, cards, cause_rules):
        scores = {}
        for i in range(0, len(cards), t1._CHUNK_SIZE):
            msg = ac.messages.create(**t1._batch_request(
                "shadow", prompt_for(profile, cards[i:i + t1._CHUNK_SIZE], cause_rules))["params"])
            usage["in"] += msg.usage.input_tokens
            usage["out"] += msg.usage.output_tokens
            scores.update({s.job_id: s.score for s in t1._parse_scores(msg.model_dump(mode="json")).scores})
        return scores

    report: list[str] = ["# Shadow comparison: legacy cause text vs cause_preferences (Tier 1)", ""]
    raw = []
    for uid in args.user_id:
        users, _ = fetch_users(client, only_user_id=uid)
        if not users:
            print(f"skip {uid}: no profile+weights row", file=sys.stderr)
            continue
        user = users[0]
        prow = client.table("profiles").select("*").eq("user_id", uid).execute().data[0]
        old_p = copy.deepcopy(user.profile)
        old_p["cause_priorities"] = _render_causes(prow)
        pref = prefs.get(uid)
        if args.simulate_manual and pref:
            pref = simulated_manual_row(pref, list(labels))
            new_p = copy.deepcopy(user.profile)
            new_p["cause_priorities"] = _render_cause_preferences(pref, labels)
            new_rules, arm = True, "simulated manual row"
        else:
            new_p, new_rules, arm = user.profile, user.apply_cause_rules, "pipeline as built"
        pref = pref or {"ranking": [], "excluded": [], "source": None}

        # Free check: does the new arm change anything at all for this user?
        probe = [{"id": "probe", "title": "t", "org": "o", "enrichment": {}}]
        same_prompt = prompt_for(old_p, probe, False) == prompt_for(new_p, probe, new_rules)
        same_embed = build_embedding_text(old_p) == build_embedding_text(new_p)
        report += [f"## User {uid[:8]} — {arm} (source={pref.get('source')}, cause_rules={new_rules})", "",
                   f"Prompt identical to legacy: {same_prompt}; embedding text identical: {same_embed}", ""]
        if same_prompt and same_embed:
            report += ["No change for this user — nothing scored.", ""]
            raw.append({"user_id": uid, "identical": True})
            continue

        matched = fetch_matched_job_ids(client, uid)
        survivors, _ = gate_survivors_with_rejections([j for j in pool if j["id"] not in matched], user.profile)
        ids = [j["id"] for j in survivors]
        v_old, v_new = embed_texts([build_embedding_text(old_p), build_embedding_text(new_p)])
        top_old = [r["id"] for r in vector_rerank(client, profile_embedding=v_old, candidate_job_ids=ids, top_n=TOP)]
        top_new = [r["id"] for r in vector_rerank(client, profile_embedding=v_new, candidate_job_ids=ids, top_n=TOP)]
        by_id = {j["id"]: j for j in survivors}
        cards_a = [{"id": i, "title": by_id[i]["title"], "org": by_id[i]["org"], "enrichment": by_id[i]["enrichment"]}
                   for i in dict.fromkeys(top_old + top_new)]
        cards_b = cards_a[:]
        random.Random(SHUFFLE_SEED).shuffle(cards_b)

        s = {
            "old_a": score(old_p, cards_a, False), "old_b": score(old_p, cards_b, False),
            "new_a": score(new_p, cards_a, new_rules), "new_b": score(new_p, cards_b, new_rules),
        }
        thr = math.ceil(user.rubric["threshold"] * 100)
        rows = []
        for c in cards_a:
            v = {k: s[k].get(c["id"]) for k in s}
            causes, via = job_cause_ids(by_id[c["id"]], org_ids)
            row = {"job_id": c["id"], "title": c["title"], "org": c["org"], "tags": _tags(by_id[c["id"]]),
                   "via": via, "group": group_for(causes, pref), **v,
                   "top": ("old" if c["id"] in top_old else "—") + "/" + ("new" if c["id"] in top_new else "—")}
            if None not in v.values():
                old, new = (v["old_a"] + v["old_b"]) / 2, (v["new_a"] + v["new_b"]) / 2
                spread = max(abs(v["old_a"] - v["old_b"]), abs(v["new_a"] - v["new_b"]))
                row.update(old=old, new=new, delta=new - old, spread=spread, noise=abs(new - old) < spread,
                           cross="UP" if old < thr <= new else "DOWN" if new < thr <= old else "")
            rows.append(row)
        raw.append({"user_id": uid, "threshold": thr, "rows": rows})

        scored = [r for r in rows if "delta" in r]
        real = [r for r in scored if not r["noise"]]
        report += [
            f"Threshold {thr}; top-40 overlap {len(set(top_old) & set(top_new))}/40; {len(cards_a)} jobs, "
            f"{len(rows) - len(scored)} missing a score in some pass",
            f"Batch-order spread per job: mean {statistics.mean(r['spread'] for r in scored):.1f}, "
            f"max {max(r['spread'] for r in scored)}; {len(scored) - len(real)} of {len(scored)} deltas are "
            f"within their spread (noise)",
            f"Mean Δ {statistics.mean(r['delta'] for r in scored):+.1f}; crossings UP "
            f"{sum(r['cross'] == 'UP' for r in scored)} ({sum(r['cross'] == 'UP' and not r['noise'] for r in scored)} "
            f"beyond noise), DOWN {sum(r['cross'] == 'DOWN' for r in scored)} "
            f"({sum(r['cross'] == 'DOWN' and not r['noise'] for r in scored)} beyond noise)",
            "",
            "| Group | Jobs | Mean Δ | Mean spread | Real up / real down / noise |",
            "|---|---:|---:|---:|---|",
        ]
        for g in GROUPS:
            gr = [r for r in scored if r["group"] == g]
            if gr:
                report.append(
                    f"| {g} | {len(gr)} | {statistics.mean(r['delta'] for r in gr):+.1f} | "
                    f"{statistics.mean(r['spread'] for r in gr):.1f} | "
                    f"{sum(not r['noise'] and r['delta'] > 0 for r in gr)} / "
                    f"{sum(not r['noise'] and r['delta'] < 0 for r in gr)} / {sum(r['noise'] for r in gr)} |")
        report += ["", "| Old A/B | New A/B | Δ | Spread | Cross | Group | Causes via | Cause tags | Title — Org |",
                   "|---|---|---:|---:|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: (GROUPS.index(r["group"]), r.get("delta", 999))):
            fmt = lambda a, b: f"{'—' if a is None else a}/{'—' if b is None else b}"  # noqa: E731
            delta = f"{r['delta']:+.1f}" + (" (noise)" if r["noise"] else "") if "delta" in r else ""
            report.append(
                f"| {fmt(r['old_a'], r['old_b'])} | {fmt(r['new_a'], r['new_b'])} | {delta} | "
                f"{r.get('spread', '')} | {r.get('cross', '')} | {r['group']} | {r['via']} | "
                f"{', '.join(map(str, r['tags'])) or '—'} | {r['title']} — {r['org']} |")
        report.append("")
        print(f"done {uid[:8]} ({len(cards_a)} jobs) — tokens so far {usage}", file=sys.stderr, flush=True)

    cost = (usage["in"] * t1._HAIKU_SYNC_INPUT_USD_PER_MTOK + usage["out"] * t1._HAIKU_SYNC_OUTPUT_USD_PER_MTOK) / 1e6
    report.append(f"Tier 1 tokens: in {usage['in']}, out {usage['out']} — about ${cost:.2f} (synchronous Haiku)")
    text = "\n".join(report)
    print(text)
    if args.out:
        open(args.out, "w").write(text + "\n")
    if args.json:
        json.dump(raw, open(args.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f}s", file=sys.stderr)
