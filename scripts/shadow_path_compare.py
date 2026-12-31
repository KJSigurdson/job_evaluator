"""Shadow comparison of Tier 1 scores with and without career paths.

READ-ONLY against Supabase: writes no tier1_verdicts, matches_v2 or profiles
rows. Calls Voyage (2 embeddings per comparison) and Anthropic synchronously
(Haiku, temperature 0, the exact Tier 1 tool/prompt): about $0.15-0.20 per
comparison.

Arms, per user and scenario:
  without  the profile with the career path keys removed: today's prompt.
  with     what the pipeline builds with paths: src.career_paths text in the
           profile, embedding and prompt.
Both arms keep the user's cause priorities and cause rules unchanged.

Scenarios: the user's own saved paths by default. --scenario simulates paths
for users who have none, or a career change, and can be repeated:
    --scenario "want=technology,data not=fundraising"
Path ids: src/career_paths.py.

Jobs: gate_v2 survivors minus matches_v2 jobs, vector-ranked under each arm's
embedding; the union of both top-40s is scored in two batch orders (vector
order and a seeded shuffle), chunked as in Tier 1. Per job: spread = the larger
A/B difference within an arm; delta = mean(with) - mean(without). |delta| <
spread counts as noise. "Reach" compares how many jobs of each group make the
top-200 candidate list Tier 1 scores in production (no LLM cost).

Groups come from TITLE_RULES, a keyword guess at a job's path from its title;
"unclear" titles are reported separately. Read the per-job table before
trusting a group mean.

Checks (thresholds are judgment calls, not statistics):
  not for me   mean delta <= -10
  wanted       mean delta >= 0
  other        mean delta between -4 and +4 (unlisted must stay neutral)

The output holds job titles and a user's preferences: keep it out of git (the
repo is public). Run from the repo root:
    python -m scripts.shadow_path_compare --user-id <uuid> [--scenario "..."] [--out /tmp/r.md] [--json /tmp/r.json]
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

from src.career_paths import PATHS, path_profile_fields

TOP = 40
SHUFFLE_SEED = 20261231
GROUPS = ("wanted", "not for me", "other", "unclear")
PATH_KEYS = ("career_paths_wanted", "career_paths_not_for_me")

# First match wins, most specific first.
TITLE_RULES: list[tuple[str, re.Pattern]] = [(path, re.compile(rx)) for path, rx in [
    ("policy", r"policy officer|programme policy"),
    ("grantmaking", r"grantmak|\bgrants?\b(?!.*(writ|account))|program(me)? officer"),
    ("fundraising", r"fundrais|philanthrop|donor|partnership|major gift"
                    r"|development (officer|manager|director|associate|coordinator)|business development"),
    ("data", r"monitoring|evaluation|\bmel\b|m&e|measurement|\bdata\b|analytics|statistic"),
    ("leadership", r"chief executive|\bceo\b|executive director|founder|founding (?!engineer)|chief of staff"
                   r"|managing director|country director"),
    ("policy", r"policy|government|advoca|legislat|lobby|public affairs|campaign|governance|counsel|attorney"
               r"|legal|lawyer|litigation|regulatory"),
    ("research", r"research|scientist|postdoc|economist|professor|phd|fellow"),
    ("communications", r"communicat|marketing|media|content|writer|editor|journalis|brand|video|copy"),
    ("technology", r"engineer|developer|software|machine learning|devops|architect|security|product|\bux\b"
                   r"|designer|\bit\b"),
    ("community", r"community (?!health)|training|trainer|teacher|instructor|facilitat|events?\b|outreach"
                  r"|organi[sz]er|education|curriculum|volunteer|coach"),
    ("operations", r"operations|financ|account|\bhr\b|people|human resources|talent|recruit|\boffice\b|assistant"
                   r"|administrat|logistic|supply|procure|compliance|\bcoo\b|payroll|audit"),
    ("delivery", r"program|project|physician|nurse|clinic|medical|veterinar|health|therap|field|implementation"),
]]


def title_path(title: str | None) -> str | None:
    text = (title or "").lower()
    return next((path for path, rx in TITLE_RULES if rx.search(text)), None)


def group_for(title: str | None, prefs: dict) -> str:
    path = title_path(title)
    if path is None:
        return "unclear"
    if path in prefs["wanted"]:
        return "wanted"
    return "not for me" if path in prefs["not_for_me"] else "other"


def parse_scenario(text: str) -> dict:
    """"want=a,b not=c" -> the shape of a path_preferences_current row."""
    prefs: dict[str, list[str]] = {"wanted": [], "not_for_me": []}
    for part in text.split():
        key, _, ids = part.partition("=")
        if key not in ("want", "not") or not ids:
            raise ValueError(f"can't read {part!r}: use \"want=id,id not=id\"")
        prefs["wanted" if key == "want" else "not_for_me"] = ids.split(",")
    unknown = {i for ids in prefs.values() for i in ids} - PATHS.keys()
    if unknown:
        raise ValueError(f"unknown path id(s) {sorted(unknown)}; known: {', '.join(PATHS)}")
    if not any(prefs.values()):
        raise ValueError("a scenario needs at least one path")
    if len(prefs["wanted"]) > 3 or set(prefs["wanted"]) & set(prefs["not_for_me"]):
        raise ValueError("at most three wanted paths, and none in both lists")
    return prefs


def arm_profiles(profile: dict, prefs: dict) -> tuple[dict, dict]:
    without = {k: v for k, v in copy.deepcopy(profile).items() if k not in PATH_KEYS}
    return without, {**without, **path_profile_fields(prefs)}


def checks(rows: list[dict]) -> list[tuple[str, str, float, int]]:
    """(group, PASS/CHECK, mean delta, jobs) for each group with scored jobs."""
    ok = {"wanted": lambda d: d >= 0, "not for me": lambda d: d <= -10, "other": lambda d: -4 <= d <= 4}
    out = []
    for group, test in ok.items():
        deltas = [r["delta"] for r in rows if r["group"] == group and "delta" in r]
        if deltas:
            mean = statistics.mean(deltas)
            out.append((group, "PASS" if test(mean) else "CHECK", mean, len(deltas)))
    return out


def job_row(job: dict, scores: dict[str, dict], threshold: int, prefs: dict) -> dict:
    v = {k: s.get(job["id"]) for k, s in scores.items()}
    row = {"job_id": job["id"], "title": job["title"], "org": job["org"],
           "path": title_path(job["title"]), "group": group_for(job["title"], prefs), **v}
    if None not in v.values():
        before, after = (v["without_a"] + v["without_b"]) / 2, (v["with_a"] + v["with_b"]) / 2
        spread = max(abs(v["without_a"] - v["without_b"]), abs(v["with_a"] - v["with_b"]))
        row.update(before=before, after=after, delta=after - before, spread=spread,
                   noise=abs(after - before) < spread,
                   cross="UP" if before < threshold <= after else "DOWN" if after < threshold <= before else "")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-id", action="append", required=True)
    ap.add_argument("--scenario", action="append", type=parse_scenario, default=[])
    ap.add_argument("--out", help="write the markdown report here (also printed)")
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
    from src.user_store import _fetch_path_preferences, fetch_users

    client = get_client()
    ac = anthropic.Anthropic()
    pool = _fetch_enriched_jobs_pool(client)
    usage = {"in": 0, "out": 0}

    def score(profile, cards, cause_rules):
        scores = {}
        for i in range(0, len(cards), t1._CHUNK_SIZE):
            prompt = t1.build_prompt(profile=profile, gate_constraints=profile["hard_constraints"],
                                     job_cards=cards[i:i + t1._CHUNK_SIZE], cause_rules=cause_rules)
            msg = ac.messages.create(**t1._batch_request("shadow", prompt)["params"])
            usage["in"] += msg.usage.input_tokens
            usage["out"] += msg.usage.output_tokens
            try:
                parsed = t1._parse_scores(msg.model_dump(mode="json"))
            except Exception as exc:  # one bad answer must not lose the paid-for rest; its jobs show as "-"
                print(f"skipping {len(cards[i:i + t1._CHUNK_SIZE])} jobs, unreadable scores: {exc}", file=sys.stderr)
                continue
            scores.update({s.job_id: s.score for s in parsed.scores})
        return scores

    report = ["# Shadow comparison: Tier 1 with and without career paths", ""]
    raw = []
    for uid in args.user_id:
        users, _ = fetch_users(client, only_user_id=uid)
        if not users:
            print(f"skip {uid}: no profile+weights row", file=sys.stderr)
            continue
        user = users[0]
        saved = _fetch_path_preferences(client, uid).get(uid)
        scenarios = args.scenario or ([saved] if saved and path_profile_fields(saved) else [])
        if not scenarios:
            print(f"skip {uid}: no saved paths; pass --scenario", file=sys.stderr)
            continue
        matched = fetch_matched_job_ids(client, uid)
        survivors, _ = gate_survivors_with_rejections([j for j in pool if j["id"] not in matched], user.profile)
        by_id = {j["id"]: j for j in survivors}
        threshold = math.ceil(user.rubric["threshold"] * 100)

        for prefs in scenarios:
            prefs = {"wanted": list(prefs.get("wanted") or []), "not_for_me": list(prefs.get("not_for_me") or [])}
            without, with_ = arm_profiles(user.profile, prefs)
            vectors = embed_texts([build_embedding_text(without), build_embedding_text(with_)])
            ranked = [[r["id"] for r in vector_rerank(client, profile_embedding=v, candidate_job_ids=list(by_id),
                                                      top_n=t1.TIER1_MAX_PER_USER)] for v in vectors]
            cards_a = [{k: by_id[i][k] for k in ("id", "title", "org", "enrichment")}
                       for i in dict.fromkeys(ranked[0][:TOP] + ranked[1][:TOP])]
            cards_b = cards_a[:]
            random.Random(SHUFFLE_SEED).shuffle(cards_b)
            rules = user.apply_cause_rules
            scores = {"without_a": score(without, cards_a, rules), "without_b": score(without, cards_b, rules),
                      "with_a": score(with_, cards_a, rules), "with_b": score(with_, cards_b, rules)}
            rows = [job_row(c, scores, threshold, prefs) for c in cards_a]
            scored = [r for r in rows if "delta" in r]
            label = f"want={','.join(prefs['wanted']) or '-'} not={','.join(prefs['not_for_me']) or '-'}"
            raw.append({"user_id": uid, "scenario": label, "threshold": threshold, "rows": rows})
            report += [f"## User {uid[:8]}: {label}", ""]
            if not scored:
                report += ["No job was scored in every pass.", ""]
                continue
            report += [f"- **{g}: {verdict}** (mean {mean:+.1f} over {n} jobs)" for g, verdict, mean, n in checks(rows)]
            missing = [g for g in GROUPS[:3] if not any(r["group"] == g for r in scored)]
            if missing:
                report.append(f"- Not tested, no such jobs in either top {TOP}: {', '.join(missing)}")
            ups = [r for r in scored if r["cross"] == "UP"]
            downs = [r for r in scored if r["cross"] == "DOWN"]
            report += [
                f"- Match bar {threshold}: {len(ups)} jobs rise above it ({sum(not r['noise'] for r in ups)} beyond "
                f"noise), {len(downs)} fall below ({sum(not r['noise'] for r in downs)} beyond noise)",
                f"- Mean spread between batch orders {statistics.mean(r['spread'] for r in scored):.1f}; "
                f"{len(rows) - len(scored)} of {len(rows)} jobs missed a score in some pass",
                "",
                f"| Group | Jobs | Mean change | Real up / real down / noise | Reach: top {t1.TIER1_MAX_PER_USER} "
                "without -> with |",
                "|---|---:|---:|---|---|",
            ]
            for g in GROUPS:
                gr = [r for r in scored if r["group"] == g]
                reach = " -> ".join(str(sum(group_for(by_id[i]["title"], prefs) == g for i in ids)) for ids in ranked)
                mean = f"{statistics.mean(r['delta'] for r in gr):+.1f}" if gr else "-"
                report.append(f"| {g} | {len(gr)} | {mean} | {sum(not r['noise'] and r['delta'] > 0 for r in gr)} / "
                              f"{sum(not r['noise'] and r['delta'] < 0 for r in gr)} / "
                              f"{sum(r['noise'] for r in gr)} | {reach} |")
            report += ["", "| Without A/B | With A/B | Change | Spread | Bar | Group | Path from title | Title, org |",
                       "|---|---|---:|---:|---|---|---|---|"]
            for r in sorted(rows, key=lambda r: (GROUPS.index(r["group"]), r.get("delta", 999))):
                pair = lambda arm: "/".join("-" if r[f"{arm}_{x}"] is None else str(r[f"{arm}_{x}"]) for x in "ab")  # noqa: E731
                change = f"{r['delta']:+.1f}{' (noise)' if r['noise'] else ''}" if "delta" in r else ""
                report.append(f"| {pair('without')} | {pair('with')} | {change} | {r.get('spread', '')} | "
                              f"{r.get('cross', '')} | {r['group']} | {r['path'] or '-'} | {r['title']}, {r['org']} |")
            report.append("")
            print(f"done {uid[:8]} {label} ({len(rows)} jobs), tokens so far {usage}", file=sys.stderr, flush=True)

    cost = (usage["in"] * t1._HAIKU_SYNC_INPUT_USD_PER_MTOK + usage["out"] * t1._HAIKU_SYNC_OUTPUT_USD_PER_MTOK) / 1e6
    report.append(f"Tier 1 tokens: in {usage['in']}, out {usage['out']}, about ${cost:.2f} (synchronous Haiku)")
    text = "\n".join(report)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(raw, f, indent=1, default=str)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f}s", file=sys.stderr)
