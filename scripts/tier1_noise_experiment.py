"""Tier 1 batch-noise experiment: does a job's score depend on its batch-mates?

READ-ONLY against Supabase (writes no verdicts, matches or profiles). Calls
Anthropic synchronously (Haiku 4.5, temperature 0, the exact production Tier 1
tool and prompt). Costs are REPORTED at Batches API + prompt-caching prices,
which is what production would pay.

Per user: a fixed set of N (default 80) candidates = every job they rated in
match_feedback_latest, filled up with their top gate survivors by vector
similarity (already-verdicted and already-matched jobs included). The user's
real current profile and cause rules (UserContext.apply_cause_rules).

Arms (each in 3 orders: vector order + two fixed seeded shuffles, except E):
  A  current prompt                 chunks of 40   (production today)
  B  current + anchored rubric      chunks of 40
  C  current prompt                 chunks of 10
  D  current + anchored rubric      chunks of 10
  E  current + anchored rubric      single-job calls, one order (reference)
C, D and E send the shared prefix (instructions, profile, constraints) as its
own content block marked for prompt caching; A and B are sent as production
sends them (one text block, no caching). The text the model sees is identical
either way.

Every API response is appended to --cache (JSONL) as soon as it arrives; a
rerun with the same --cache replays those instead of paying again.

  python -m scripts.tier1_noise_experiment --estimate --user-id ... [--user-id ...]
  python -m scripts.tier1_noise_experiment --user-id ... --cache c.jsonl --out r.md --json r.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

N_JOBS = 80
SEEDS = (20261207, 20261208)
ORDERS = ("vector", "shuffle1", "shuffle2")
ARMS = {  # name: (rubric, chunk size, cached prefix)
    "A": (False, 40, False),
    "B": (True, 40, False),
    "C": (False, 10, True),
    "D": (True, 10, True),
    "E": (True, 1, True),
}
WORKERS = 8

# Haiku 4.5, USD per million tokens. Batches API = 50% of these; cache writes
# (5-minute TTL) 1.25x input, cache reads 0.1x input, both also halved in a batch.
IN_USD, OUT_USD = 1.00, 5.00
BATCH = 0.5
CACHE_WRITE, CACHE_READ = 1.25, 0.10
CACHE_MIN_TOKENS = 4096  # Haiku 4.5's minimum cacheable prefix

RUBRIC = (
    "Use this fixed scale. A score means the same thing whatever other jobs are listed: "
    "90–100: excellent fit. Role, skills, seniority and cause all match closely; a strong "
    "recommendation to apply. 75–89: good fit. Clear match on most of these, with minor gaps; "
    "worth applying. 60–74: plausible. A meaningful gap in skills, seniority or cause; applying "
    "would be a stretch. 40–59: weak. A major mismatch on one key dimension. 0–39: poor. "
    "Mismatched on several dimensions.\n\n"
)
SCORE_LINE_OLD = (
    "  - score: integer 0-100 — holistic fit considering cause alignment, "
    "role/skill match, seniority fit, and soft friction per the note above\n"
)
SCORE_LINE_NEW = "  - score: integer 0-100 on the fixed scale above\n"
OUTPUT_SPEC = "For each job, return:\n"
JOBS_HEADER = "JOBS ("


def with_rubric(prompt: str) -> str:
    """The production prompt with the anchored rubric inserted just before the
    output spec and the score line's 'holistic fit …' wording replaced."""
    assert prompt.count(OUTPUT_SPEC) == 1 and prompt.count(SCORE_LINE_OLD) == 1
    return prompt.replace(OUTPUT_SPEC, RUBRIC + OUTPUT_SPEC).replace(SCORE_LINE_OLD, SCORE_LINE_NEW)


def split_prefix(prompt: str) -> tuple[str, str]:
    """(shared prefix, per-chunk part): everything before 'JOBS (n):' is the same
    for every chunk of one user and arm."""
    i = prompt.rindex(JOBS_HEADER)
    return prompt[:i], prompt[i:]


def chunks_for(order: list[dict], size: int) -> list[list[dict]]:
    return [order[i:i + size] for i in range(0, len(order), size)]


def orders_for(cards: list[dict]) -> dict[str, list[dict]]:
    out = {"vector": list(cards)}
    for name, seed in zip(ORDERS[1:], SEEDS):
        shuffled = list(cards)
        random.Random(seed).shuffle(shuffled)
        out[name] = shuffled
    return out


def batch_cost(usage: dict) -> float:
    """USD at Batches API + caching prices for one response's usage."""
    return BATCH * (
        usage["input_tokens"] * IN_USD
        + usage.get("cache_creation_input_tokens", 0) * IN_USD * CACHE_WRITE
        + usage.get("cache_read_input_tokens", 0) * IN_USD * CACHE_READ
        + usage["output_tokens"] * OUT_USD
    ) / 1e6


def sync_cost(usage: dict) -> float:
    """USD actually paid for the experiment's synchronous call."""
    return (
        usage["input_tokens"] * IN_USD
        + usage.get("cache_creation_input_tokens", 0) * IN_USD * CACHE_WRITE
        + usage.get("cache_read_input_tokens", 0) * IN_USD * CACHE_READ
        + usage["output_tokens"] * OUT_USD
    ) / 1e6


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def corr(a, b):
    try:
        return st.correlation(a, b)
    except st.StatisticsError:
        return float("nan")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_user(client, uid: str, n_jobs: int) -> dict | None:
    from src.match_v2 import gate_survivors_with_rejections, vector_rerank
    from src.pipeline_v2 import _JOBS_POOL_COLUMNS, _fetch_enriched_jobs_pool
    from src.supabase_client import fetch_all, fetch_all_in
    from src.user_store import fetch_users

    users, _ = fetch_users(client, only_user_id=uid)
    if not users:
        return None
    user = users[0]
    prow = client.table("profiles").select("profile_embedding").eq("user_id", uid).execute().data[0]

    ratings = fetch_all(client.table("match_feedback_latest").select("match_id,rating").eq("user_id", uid).order("match_id"))
    matches = fetch_all_in(client.table("matches_v2"), "id", [r["match_id"] for r in ratings], select_cols="id,job_id")
    job_of_match = {m["id"]: m["job_id"] for m in matches}
    rated = {job_of_match[r["match_id"]]: r["rating"] for r in ratings if r["match_id"] in job_of_match}

    pool = _fetch_enriched_jobs_pool(client)
    survivors, _ = gate_survivors_with_rejections(pool, user.profile)  # NOT excluding matched/verdicted jobs
    jobs = {j["id"]: j for j in survivors}
    missing_rated = [j for j in rated if j not in jobs]
    for j in fetch_all_in(client.table("jobs"), "id", missing_rated, select_cols=_JOBS_POOL_COLUMNS):
        if j.get("enrichment"):
            jobs[j["id"]] = j  # rated jobs are kept even if closed or no longer gate-passing

    ranked = vector_rerank(client, profile_embedding=prow["profile_embedding"],
                           candidate_job_ids=list(jobs), top_n=len(jobs))
    sim = {r["id"]: r["similarity"] for r in ranked}
    chosen = [j for j in rated if j in sim]
    for r in ranked:
        if len(chosen) >= n_jobs:
            break
        if r["id"] not in chosen:
            chosen.append(r["id"])
    chosen.sort(key=lambda j: -sim[j])  # vector order
    cards = [{"id": j, "title": jobs[j]["title"], "org": jobs[j]["org"], "enrichment": jobs[j]["enrichment"]}
             for j in chosen]
    return {
        "user_id": uid, "profile": user.profile, "cause_rules": user.apply_cause_rules,
        "threshold": math.ceil(user.rubric["threshold"] * 100), "cards": cards,
        "rated": {j: r for j, r in rated.items() if j in set(chosen)}, "sim": {j: sim[j] for j in chosen},
        "survivors": len(survivors),
    }


def prompt_for(u: dict, arm: str, cards: list[dict]) -> str:
    from src import tier1_rerank as t1
    p = t1.build_prompt(profile=u["profile"], gate_constraints=u["profile"]["hard_constraints"],
                        job_cards=cards, cause_rules=u["cause_rules"])
    return with_rubric(p) if ARMS[arm][0] else p


def params_for(u: dict, arm: str, cards: list[dict]) -> dict:
    from src import tier1_rerank as t1
    params = dict(t1._batch_request("noise", prompt_for(u, arm, cards))["params"])
    if ARMS[arm][2]:
        prefix, rest = split_prefix(params["messages"][0]["content"])
        params["messages"] = [{"role": "user", "content": [
            {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": rest},
        ]}]
    return params


def plan(u: dict) -> list[dict]:
    """Every call for one user: key, arm, order, chunk index, cards."""
    calls = []
    orders = orders_for(u["cards"])
    for arm, (_, size, _) in ARMS.items():
        for order in (["vector"] if arm == "E" else ORDERS):
            for i, ch in enumerate(chunks_for(orders[order], size)):
                calls.append({"key": f"{u['user_id']}|{arm}|{order}|{i}", "arm": arm, "order": order,
                              "chunk": i, "cards": ch})
    return calls


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def estimate(ac, users: list[dict], out_per_job: float = 93.0) -> float:
    """Free: count_tokens on one request per (user, arm, chunk shape); output
    tokens assumed at production's per-job average. Returns sync USD."""
    total = 0.0
    for u in users:
        calls = plan(u)
        shapes: dict[tuple, int] = {}
        for c in calls:
            k = (c["arm"], len(c["cards"]))
            if k not in shapes:
                p = params_for(u, c["arm"], c["cards"])
                shapes[k] = ac.messages.count_tokens(model=p["model"], messages=p["messages"],
                                                     tools=p["tools"], tool_choice=p["tool_choice"]).input_tokens
        prefix_tokens = shapes[("E", 1)]
        cost = 0.0
        for c in calls:
            n_in = shapes[(c["arm"], len(c["cards"]))]
            cost += (n_in * IN_USD + len(c["cards"]) * out_per_job * OUT_USD) / 1e6
        total += cost
        print(f"{u['user_id'][:8]}: {len(u['cards'])} jobs ({len(u['rated'])} rated), {len(calls)} calls, "
              f"single-job request {prefix_tokens} tokens (caches only if prefix ≥ {CACHE_MIN_TOKENS}), "
              f"40-job request {shapes.get(('A', 40))} tokens -> ~${cost:.2f} uncached sync", file=sys.stderr)
    return total


def run_calls(ac, u: dict, cache_path: str, done: dict) -> None:
    from src import tier1_rerank as t1
    lock = threading.Lock()

    def one(c):
        if c["key"] in done:
            return
        msg = ac.messages.create(**params_for(u, c["arm"], c["cards"])).model_dump(mode="json")
        try:
            scores = {s.job_id: s.score for s in t1._parse_scores(msg).scores}
            error = None
        except Exception as e:  # noqa: BLE001 — recorded, counted as missing scores
            scores, error = {}, repr(e)[:300]
        rec = {"key": c["key"], "usage": msg["usage"], "scores": scores, "error": error,
               "sent": [x["id"] for x in c["cards"]]}
        with lock:
            done[c["key"]] = rec
            with open(cache_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    calls = plan(u)
    # Cached arms: the first call of each (arm, order) writes the cache before the rest read it.
    groups = defaultdict(list)
    for c in calls:
        groups[(c["arm"], c["order"])].append(c)
    firsts = [g[0] for g in groups.values() if ARMS[g[0]["arm"]][2]]
    rest = [c for c in calls if c not in firsts]
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(one, firsts))
        list(pool.map(one, rest))


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyse(u: dict, done: dict) -> dict:
    """scores[arm][order][job] plus positions, usage and per-arm metrics for one user."""
    calls = plan(u)
    scores = defaultdict(lambda: defaultdict(dict))
    pos = defaultdict(list)       # arm -> [(rel position, job, order)]
    missing_pos = defaultdict(list)
    usage = defaultdict(list)
    errors = defaultdict(int)
    for c in calls:
        rec = done.get(c["key"])
        if rec is None:
            continue
        usage[c["arm"]].append((len(c["cards"]), rec["usage"]))
        errors[c["arm"]] += rec["error"] is not None
        n = len(c["cards"])
        for i, card in enumerate(c["cards"]):
            rel = i / (n - 1) if n > 1 else 0.0
            s = rec["scores"].get(card["id"])
            if s is None:
                missing_pos[c["arm"]].append((i + 1, n))
            else:
                scores[c["arm"]][c["order"]][card["id"]] = s
                pos[c["arm"]].append((rel, card["id"], c["order"]))
    return {"scores": scores, "pos": pos, "missing_pos": missing_pos, "usage": usage, "errors": errors}


def arm_metrics(u: dict, a: dict, arm: str) -> dict:
    thr = u["threshold"]
    by_order = a["scores"][arm]
    jobs = [c["id"] for c in u["cards"]]
    per_job = {j: [by_order[o][j] for o in by_order if j in by_order[o]] for j in jobs}
    mean_job = {j: st.mean(v) for j, v in per_job.items() if v}
    multi = {j: v for j, v in per_job.items() if len(v) >= 2}
    swings = [max(v) - min(v) for v in multi.values()]
    flips = [len({s >= thr for s in v}) > 1 for v in multi.values()]
    devs = [(rel, by_order[o][j] - mean_job[j]) for rel, j, o in a["pos"][arm] if j in multi]
    above_per_order = [sum(s >= thr for s in by_order[o].values()) for o in by_order]
    all_scores = [s for o in by_order for s in by_order[o].values()]
    e = a["scores"]["E"].get("vector", {})
    dist = [abs(mean_job[j] - e[j]) for j in mean_job if j in e]
    signed = [mean_job[j] - e[j] for j in mean_job if j in e]
    up = [mean_job[j] for j, r in u["rated"].items() if r == "up" and j in mean_job]
    down = [mean_job[j] for j, r in u["rated"].items() if r == "down" and j in mean_job]
    sent = sum(len(o_jobs) for o_jobs in by_order.values()) + len(a["missing_pos"][arm])
    return {
        "n_jobs": len(mean_job), "swings": swings, "flips": flips, "devs": devs,
        "mean": st.mean(all_scores) if all_scores else float("nan"),
        "share_above": sum(s >= thr for s in all_scores) / len(all_scores) if all_scores else float("nan"),
        "matches": st.mean(above_per_order) if above_per_order else float("nan"),
        "dist_e": dist, "signed_e": signed, "up": up, "down": down,
        "missing": len(a["missing_pos"][arm]), "sent": sent, "missing_pos": a["missing_pos"][arm],
        "mean_job": mean_job, "per_job": per_job,
    }


def fmt(x, spec=".1f"):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def project_costs(users: list[dict], analyses: dict, recent_chunks: list[tuple[str, int]] | None) -> dict:
    """Per arm: measured batch-priced USD per 100 scored jobs (from this
    experiment's own usage), plus a daily-run projection that re-chunks the
    last 14 days' real per-user Tier 1 volume at the arm's chunk size, using a
    per-user prefix/card token model fitted from this experiment."""
    out = {}
    for arm in ARMS:
        cost = n = 0
        for u in users:
            for size, us in analyses[u["user_id"]]["usage"][arm]:
                cost += batch_cost(us)
                n += size
        out[arm] = {"per100": 100 * cost / n if n else float("nan")}
    # token model per arm: input = P + n*c ; output per job o
    model = {}
    for arm in ARMS:
        ins, outs, sizes, cached = [], [], [], []
        for u in users:
            for size, us in analyses[u["user_id"]]["usage"][arm]:
                ins.append(us["input_tokens"] + us.get("cache_creation_input_tokens", 0) + us.get("cache_read_input_tokens", 0))
                outs.append(us["output_tokens"]); sizes.append(size)
                cached.append(us.get("cache_read_input_tokens", 0))
        model[arm] = {"in_per_call": st.mean(ins) if ins else 0, "size": st.mean(sizes) if sizes else 1,
                      "out_per_job": sum(outs) / sum(sizes) if sizes else 0,
                      "cache_hit_share": sum(cached) / sum(ins) if ins else 0}
    # prefix P and per-card c from arms A (40) and E (1), same prompt family modulo rubric
    pa, pe = model["A"], model["E"]
    c = (pa["in_per_call"] - pe["in_per_call"]) / (pa["size"] - 1) if pa["size"] > 1 else 250
    p = pe["in_per_call"] - c
    out["_model"] = {"prefix": p, "card": c, **{a: model[a] for a in ARMS}}
    if recent_chunks:
        days = 14
        for arm, (_, size, cached_prefix) in ARMS.items():
            total = 0.0
            for _, n in recent_chunks:
                calls = math.ceil(n / size)
                for k in range(calls):
                    m = min(size, n - k * size)
                    uncached_prefix = p
                    if cached_prefix and p >= CACHE_MIN_TOKENS:
                        uncached_prefix = 0
                        total += BATCH * p * IN_USD * (CACHE_WRITE if k == 0 else CACHE_READ) / 1e6
                    total += BATCH * ((uncached_prefix + m * c) * IN_USD + m * model[arm]["out_per_job"] * OUT_USD) / 1e6
            out[arm]["per_day"] = total / days
    return out


def report(users, analyses, costs, part0_jobs_per_day) -> tuple[str, dict]:
    lines = ["# Tier 1 batch-noise experiment", ""]
    m = {u["user_id"]: {arm: arm_metrics(u, analyses[u["user_id"]], arm) for arm in ARMS} for u in users}

    def pooled(arm, key):
        return [x for u in users for x in m[u["user_id"]][arm][key]]

    a_share = {u["user_id"]: m[u["user_id"]]["A"]["share_above"] for u in users}
    lines += ["## Summary (all users pooled)", "",
              "| Arm | Swing mean | Swing p90 | Flip rate | Position r | Missing | Mean score | ≥ thr | ≥ thr vs A (pts) "
              "| Matches/user (of 80) | |Δ| vs E | Δ vs E (signed) | Good − poor (n) | $/100 jobs | $/day (14-day volume) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    for arm in ARMS:
        sw, fl, dv = pooled(arm, "swings"), pooled(arm, "flips"), pooled(arm, "devs")
        up, down = pooled(arm, "up"), pooled(arm, "down")
        means = [m[u["user_id"]][arm]["mean"] for u in users]
        shares = [m[u["user_id"]][arm]["share_above"] for u in users]
        delta_a = [m[u["user_id"]][arm]["share_above"] - a_share[u["user_id"]] for u in users]
        matches = [m[u["user_id"]][arm]["matches"] for u in users]
        miss = sum(m[u["user_id"]][arm]["missing"] for u in users)
        sent = sum(m[u["user_id"]][arm]["sent"] for u in users)
        r = corr([d[0] for d in dv], [d[1] for d in dv]) if len(dv) > 2 else float("nan")
        gp = (st.mean(up) - st.mean(down)) if up and down else float("nan")
        s = {
            "swing_mean": st.mean(sw) if sw else None, "swing_p90": pct(sw, 0.9) if sw else None,
            "flip": sum(fl) / len(fl) if fl else None, "pos_r": r, "missing": f"{miss}/{sent}",
            "mean": st.mean(means), "share": st.mean(shares), "vs_a": 100 * st.mean(delta_a),
            "matches": st.mean(matches), "dist_e": st.mean(pooled(arm, "dist_e")) if arm != "E" else None,
            "signed_e": st.mean(pooled(arm, "signed_e")) if arm != "E" else None,
            "good_poor": gp, "n_up": len(up), "n_down": len(down),
            "per100": costs[arm]["per100"], "per_day": costs[arm].get("per_day"),
        }
        summary[arm] = s
        lines.append(
            f"| {arm} | {fmt(s['swing_mean'])} | {fmt(s['swing_p90'])} | {fmt(s['flip'], '.1%')} | {fmt(r, '+.2f')} "
            f"| {s['missing']} | {fmt(s['mean'])} | {fmt(s['share'], '.1%')} | {fmt(s['vs_a'], '+.1f')} "
            f"| {fmt(s['matches'])} | {fmt(s['dist_e'])} | {fmt(s['signed_e'], '+.1f')} "
            f"| {fmt(gp, '+.1f')} ({len(up)}/{len(down)}) | {fmt(s['per100'], '.3f')} | {fmt(s['per_day'], '.3f')} |")
    lines += ["", "Swing = a job's max − min score across the 3 orders. Flip = the job's above/below-threshold "
              "decision differs between orders. Position r = correlation between relative position in its chunk "
              "(0 first, 1 last) and the job's deviation from its own mean across orders. Matches/user = mean over "
              "orders of jobs ≥ the user's threshold among their 80. Δ vs E = arm's per-job mean (over orders) − "
              "the single-job anchored score. Good − poor = mean score of jobs rated up minus rated down "
              "(n up/n down). E is single-order, so it has no swing or flip.", ""]

    lines += ["## Per user", ""]
    for u in users:
        uid = u["user_id"]
        lines += [f"### {uid[:8]} — threshold {u['threshold']}, cause_rules={u['cause_rules']}, "
                  f"{len(u['cards'])} jobs ({len(u['rated'])} rated), {u['survivors']} gate survivors", "",
                  "| Arm | Swing mean | Swing p90 | Flip rate | Position r | Missing | Mean | ≥ thr | Matches | |Δ| vs E | Good − poor (n) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            x = m[uid][arm]
            dv = x["devs"]
            r = corr([d[0] for d in dv], [d[1] for d in dv]) if len(dv) > 2 else float("nan")
            gp = (st.mean(x["up"]) - st.mean(x["down"])) if x["up"] and x["down"] else float("nan")
            lines.append(
                f"| {arm} | {fmt(st.mean(x['swings']) if x['swings'] else None)} | "
                f"{fmt(pct(x['swings'], 0.9) if x['swings'] else None)} | "
                f"{fmt(sum(x['flips']) / len(x['flips']) if x['flips'] else None, '.1%')} | {fmt(r, '+.2f')} | "
                f"{x['missing']}/{x['sent']} | {fmt(x['mean'])} | {fmt(x['share_above'], '.1%')} | {fmt(x['matches'])} | "
                f"{fmt(st.mean(x['dist_e']) if x['dist_e'] and arm != 'E' else None)} | "
                f"{fmt(gp, '+.1f')} ({len(x['up'])}/{len(x['down'])}) |")
        lines.append("")

    # Missing by position
    lines += ["## Missing scores by position in chunk", ""]
    for arm in ARMS:
        mp = [p for u in users for p in m[u["user_id"]][arm]["missing_pos"]]
        errs = sum(analyses[u["user_id"]]["errors"][arm] for u in users)
        lines.append(f"- {arm}: {len(mp)} missing, {errs} unparseable responses; (position, chunk size): {sorted(mp)}")
    lines.append("")

    # Top swings in A
    rows = []
    for u in users:
        xa = m[u["user_id"]]["A"]
        title = {c["id"]: f"{c['title']} — {c['org']}" for c in u["cards"]}
        for j, v in xa["per_job"].items():
            if len(v) >= 2:
                rows.append((max(v) - min(v), u, j, title[j]))
    rows.sort(key=lambda r: -r[0])
    lines += ["## 10 largest swings in arm A (scores per order: vector/shuffle1/shuffle2)", "",
              "| User | Job | Thr | A | B | C | D | E | Rated |", "|---|---|---:|---|---|---|---|---:|---|"]
    for swing, u, j, title in rows[:10]:
        cells = []
        for arm in "ABCD":
            so = analyses[u["user_id"]]["scores"][arm]
            cells.append("/".join(str(so[o].get(j, "—")) for o in ORDERS))
        e = analyses[u["user_id"]]["scores"]["E"].get("vector", {}).get(j, "—")
        lines.append(f"| {u['user_id'][:8]} | {title} | {u['threshold']} | {' | '.join(cells)} | {e} | {u['rated'].get(j, '')} |")
    lines.append("")

    mod = costs["_model"]
    lines += ["## Cost model", "",
              f"Fitted prefix ≈ {mod['prefix']:.0f} tokens, ≈ {mod['card']:.0f} input tokens per job card "
              f"(Haiku 4.5 caches only prefixes ≥ {CACHE_MIN_TOKENS} tokens).",
              *[f"- {a}: output {mod[a]['out_per_job']:.0f} tokens/job; cache-read share of input "
                f"{mod[a]['cache_hit_share']:.0%}" for a in ARMS],
              f"Daily projection re-chunks the last 14 days' Tier 1 volume ({part0_jobs_per_day:.0f} jobs/day) "
              "at each arm's chunk size, priced at Batches + caching. Batches give no cache-hit guarantee "
              "(requests run in any order), so cached arms' projections are a best case.", ""]
    return "\n".join(lines), {"summary": summary}


def recent_tier1_chunks(client, days: int = 14) -> list[tuple[str, int]]:
    from datetime import datetime, timedelta, timezone
    from src.supabase_client import fetch_all
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    subs = fetch_all(client.table("batch_submissions").select("batch_id,manifest,created_at")
                     .eq("module", "tier1_rerank").gte("created_at", since).order("created_at"))
    per_user_run = defaultdict(int)
    for s in subs:
        for m in (s.get("manifest") or {}).values():
            per_user_run[(s["batch_id"], m["user_id"])] += len(m["jobs"])
    return [(f"{b}|{uid}", n) for (b, uid), n in per_user_run.items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-id", action="append", required=True)
    ap.add_argument("--jobs", type=int, default=N_JOBS)
    ap.add_argument("--estimate", action="store_true", help="free token count + cost estimate, no scoring")
    ap.add_argument("--cache", help="JSONL of API responses (appended live; replayed on rerun)")
    ap.add_argument("--out")
    ap.add_argument("--json")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(".env")
    import anthropic

    from src.supabase_client import get_client

    client = get_client()
    ac = anthropic.Anthropic()
    users = [u for uid in args.user_id if (u := load_user(client, uid, args.jobs))]

    if args.estimate:
        total = estimate(ac, users)
        print(f"Estimated total (sync, uncached, ~93 output tokens/job): ${total:.2f}", file=sys.stderr)
        return

    assert args.cache, "--cache is required for a paid run"
    done = {}
    try:
        with open(args.cache) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec
    except FileNotFoundError:
        pass
    for u in users:
        run_calls(ac, u, args.cache, done)
        spent = sum(sync_cost(r["usage"]) for r in done.values())
        print(f"done {u['user_id'][:8]} — spent so far ${spent:.2f}", file=sys.stderr, flush=True)

    analyses = {u["user_id"]: analyse(u, done) for u in users}
    recent = recent_tier1_chunks(client)
    costs = project_costs(users, analyses, recent)
    text, summary = report(users, analyses, costs, sum(n for _, n in recent) / 14)
    spent = sum(sync_cost(r["usage"]) for k, r in done.items() if k.split("|")[0] in {u["user_id"] for u in users})
    text += f"\nExperiment spend (synchronous, actual): ${spent:.2f}\n"
    print(text)
    if args.out:
        open(args.out, "w").write(text)
    if args.json:
        json.dump({"summary": summary["summary"], "users": [
            {"user_id": u["user_id"], "threshold": u["threshold"], "rated": u["rated"],
             "cards": [{"id": c["id"], "title": c["title"], "org": c["org"]} for c in u["cards"]],
             "scores": {arm: {o: d for o, d in analyses[u["user_id"]]["scores"][arm].items()} for arm in ARMS}}
            for u in users]}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
