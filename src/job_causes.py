"""Which cause_catalog causes a job belongs to, and the fixed Tier 1 penalty for
jobs only in causes the user answered "Rather not" to (Cause Compass).

The penalty is arithmetic, not a prompt instruction. Asked to score such jobs 10
to 15 points lower, Haiku took off 25 to 55, also marked down jobs that shared a
tag with a wanted cause, and missed untagged jobs (shadow comparison, 2027-01-02).
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

RATHER_NOT_PENALTY = 12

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


def rather_not_penalties(
    jobs: list[dict], org_ids: dict[str, set[str]], *, rather_not: list[str], never: list[str],
) -> dict[str, int]:
    """{job_id: points to take off} for jobs whose every known cause is "Rather
    not" or "Never", with at least one "Rather not". Any other cause on the job,
    wanted or neutral, means no penalty. Jobs only in "Never" causes are left to
    the prompt's own rule."""
    rather = set(rather_not) - set(never)
    unwanted = rather | set(never)
    penalties = {}
    for job in jobs:
        causes, _ = job_cause_ids(job, org_ids)
        if causes & rather and causes <= unwanted:
            penalties[job["id"]] = RATHER_NOT_PENALTY
    return penalties
