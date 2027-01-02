"""Shadow comparison of Tier 1 scores: the cause rules before and after the
"Rather not" change (1 Jan 2027).

READ-ONLY against Supabase: writes no verdicts, matches or profiles. Calls Voyage
(1 embedding per user) and Anthropic synchronously (Haiku, the exact Tier 1
prompt), roughly $0.15 to $0.30 per user.

Arms, per user who set cause priorities (manual or quiz):
  before  the old CAUSE PRIORITIES paragraph, no "Rather not" penalty
  after   what the pipeline does now: the new paragraph, then the fixed penalty
          (src/job_causes.py). "Model only" is the change without the penalty.

Jobs: the top 40 by similarity, plus the user's existing matches
that are still open, so you can see what would have happened to those. Each arm is
scored in two batch orders; a change smaller than the spread between them is noise.

Targets (judgement calls): "rather not" between -20 and -8; "top cause", "other ranked" and
"no cause" within +/-5. "never" should not rise.

The report holds people's matches. This repository is public: keep --out outside it.

    python -m scripts.shadow_cause_rules_compare --user-id <uuid> [...] --out ~/cause-rules.md
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import sys

from scripts.shadow_path_compare import title_path
from src.job_causes import job_cause_ids, org_cause_ids, rather_not_penalties

TOP = 40
SHUFFLE_SEED = 7
GROUPS = ["rather not", "never", "top cause", "other ranked", "no cause"]
TARGETS = {
    "rather not": lambda d: -20 <= d <= -8,
    "never": lambda d: d <= 2,
    "top cause": lambda d: abs(d) <= 5,
    "other ranked": lambda d: abs(d) <= 5,
    "no cause": lambda d: abs(d) <= 5,
}

OLD_PARAGRAPH = (
    "CAUSE PRIORITIES: the profile's cause_priorities may list ranked causes "
    "with a share of weight. Cause fit is one factor alongside skills, "
    "experience, seniority and practical constraints; it should move a score "
    "moderately, not dominate it. Score cause alignment by how strongly the "
    "job's cause areas match the higher-weighted causes. A cause on the "
    "\"Never\" line counts against a job ONLY if every cause area the job is "
    "tagged with is on that line. A job also tagged with a ranked cause is "
    "scored on that ranked cause, without penalty for the never-tagged one. "
    "Cause-agnostic roles (e.g. operations, finance or people roles at "
    "multi-cause organisations) and jobs with no cause tag get no cause "
    "penalty. Causes on the \"Not asked about yet (neutral)\" line are "
    "neither a preference nor a mismatch: score a job in one of them as you "
    "would a cause-agnostic role.\n\n"
)


def group_for(causes: set[str], pref: dict) -> str:
    never = set(pref.get("excluded") or [])
    rather = set(pref.get("rather_not") or []) - never
    ranks = {e["cause"]: e.get("rank") or 99 for e in pref.get("ranking") or []
             if float(e.get("weight") or 0) > 0 and e["cause"] not in rather}
    liked = [ranks[c] for c in causes if c in ranks]
    if liked:
        return "top cause" if min(liked) == min(ranks.values()) else "other ranked"
    if causes & rather and causes <= rather | never:
        return "rather not"
    return "never" if causes and causes <= never else "no cause"


def compare(before: list[int], after: list[int], threshold: int) -> dict:
    b, a = statistics.mean(before), statistics.mean(after)
    spread = max(abs(before[0] - before[1]), abs(after[0] - after[1]))
    return {"before": b, "after": a, "delta": a - b, "noise": abs(a - b) < spread,
            "bar": "falls below" if a < threshold <= b else "rises above" if b < threshold <= a else ""}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-id", action="append", required=True)
    ap.add_argument("--out", help="write the report here (also printed); keep it outside this repository")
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
    from src.user_store import _fetch_cause_preferences, fetch_users

    client, ac = get_client(), anthropic.Anthropic()
    pool = _fetch_enriched_jobs_pool(client)
    org_ids = org_cause_ids(pool)
    new_paragraph = t1._CAUSE_PRIORITIES_PARAGRAPH
    usage = {"in": 0, "out": 0}

    def score(profile: dict, cards: list[dict], paragraph: str) -> dict[str, int]:
        scores: dict[str, int] = {}
        t1._CAUSE_PRIORITIES_PARAGRAPH = paragraph
        try:
            for i in range(0, len(cards), t1._CHUNK_SIZE):
                prompt = t1.build_prompt(profile=profile, gate_constraints=profile["hard_constraints"],
                                         job_cards=cards[i:i + t1._CHUNK_SIZE], cause_rules=True)
                msg = ac.messages.create(**t1._batch_request("shadow", prompt)["params"])
                usage["in"] += msg.usage.input_tokens
                usage["out"] += msg.usage.output_tokens
                try:
                    parsed = t1._parse_scores(msg.model_dump(mode="json"))
                except Exception as exc:  # one bad answer must not lose the paid-for rest
                    print(f"skipping a chunk, unreadable scores: {exc}", file=sys.stderr)
                    continue
                scores.update({s.job_id: s.score for s in parsed.scores})
        finally:
            t1._CAUSE_PRIORITIES_PARAGRAPH = new_paragraph
        return scores

    report = ["# Cause rules: Tier 1 scores before and after", ""]
    for uid in args.user_id:
        users, _ = fetch_users(client, only_user_id=uid)
        if not users or not users[0].apply_cause_rules:
            print(f"skip {uid}: no profile, or no cause priorities of their own", file=sys.stderr)
            continue
        user = users[0]
        pref = _fetch_cause_preferences(client, uid)[0][uid]
        profile = user.profile
        survivors, _ = gate_survivors_with_rejections(pool, profile)
        by_id = {j["id"]: j for j in survivors}
        [vector] = embed_texts([build_embedding_text(profile)])
        ranked = [r["id"] for r in vector_rerank(client, profile_embedding=vector, candidate_job_ids=list(by_id), top_n=TOP)]
        matched = [i for i in fetch_matched_job_ids(client, uid) if i in by_id]
        cards_a = [{k: by_id[i][k] for k in ("id", "title", "org", "enrichment")}
                   for i in dict.fromkeys(ranked + sorted(matched))]
        cards_b = cards_a[:]
        random.Random(SHUFFLE_SEED).shuffle(cards_b)
        before = [score(profile, c, OLD_PARAGRAPH) for c in (cards_a, cards_b)]
        after = [score(profile, c, new_paragraph) for c in (cards_a, cards_b)]

        penalties = rather_not_penalties([by_id[c["id"]] for c in cards_a], org_ids,
                                         rather_not=user.causes_rather_not, never=user.causes_never)
        threshold = math.ceil(user.rubric["threshold"] * 100)
        rows = []
        for card in cards_a:
            b, a = [s.get(card["id"]) for s in before], [s.get(card["id"]) for s in after]
            if None in b + a:
                continue
            model_only = statistics.mean(a) - statistics.mean(b)
            a = [max(0, x - penalties.get(card["id"], 0)) for x in a]
            causes, _ = job_cause_ids(by_id[card["id"]], org_ids)
            rows.append({**compare(b, a, threshold), "model_only": model_only, "group": group_for(causes, pref),
                         "ops": title_path(card["title"]) == "operations", "matched": card["id"] in matched,
                         "title": card["title"], "org": card["org"]})
        report += [f"## User {uid[:8]} ({pref['source']}, minimum score {threshold})", "",
                   f"{len(rows)} jobs scored, {len(cards_a) - len(rows)} without a score in some pass.", "",
                   "| Group | Jobs | Before | After | Change | Model only | Target | At or above minimum |",
                   "|---|---:|---:|---:|---:|---:|---|---|"]
        for g in GROUPS:
            for name, gr in ((g, [r for r in rows if r["group"] == g]),
                             (f"{g}, operations roles", [r for r in rows if r["group"] == g and r["ops"]])):
                if not gr:
                    continue
                b, a = (statistics.mean(r[k] for r in gr) for k in ("before", "after"))
                verdict = ("met" if TARGETS[g](a - b) else "CHECK") if name == g else ""
                n_before, n_after = (sum(r[k] >= threshold for r in gr) for k in ("before", "after"))
                report.append(f"| {name} | {len(gr)} | {b:.0f} | {a:.0f} | {a - b:+.1f} | "
                              f"{statistics.mean(r['model_only'] for r in gr):+.1f} | {verdict} | "
                              f"{n_before} -> {n_after} |")
        report += ["", "| Before | After | Change | Minimum score | Group | Matched already | Job |",
                   "|---:|---:|---:|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: (GROUPS.index(r["group"]), r["delta"])):
            report.append(f"| {r['before']:.0f} | {r['after']:.0f} | {r['delta']:+.1f}{' (noise)' if r['noise'] else ''} | "
                          f"{r['bar']} | {r['group']} | {'yes' if r['matched'] else ''} | {r['title']}, {r['org']} |")
        report.append("")
        print(f"done {uid[:8]}, tokens so far {usage}", file=sys.stderr, flush=True)

    cost = (usage["in"] * t1._HAIKU_SYNC_INPUT_USD_PER_MTOK + usage["out"] * t1._HAIKU_SYNC_OUTPUT_USD_PER_MTOK) / 1e6
    report.append(f"Cost: about ${cost:.2f}")
    text = "\n".join(report)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
