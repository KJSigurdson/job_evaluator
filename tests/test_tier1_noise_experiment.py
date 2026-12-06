import json
from pathlib import Path

from scripts.tier1_noise_experiment import (
    ARMS, RUBRIC, batch_cost, chunks_for, orders_for, split_prefix, with_rubric,
)
from src.tier1_rerank import build_prompt

LEGACY = json.loads((Path(__file__).parent / "fixtures" / "tier1_prompt_legacy.json").read_text())


def _prompt(cause_rules=False):
    p = LEGACY["profile"]
    return build_prompt(profile=p, gate_constraints=p["hard_constraints"], job_cards=LEGACY["job_cards"],
                        cause_rules=cause_rules)


def test_with_rubric_inserts_scale_before_output_spec_and_replaces_score_line():
    for rules in (False, True):
        base = _prompt(rules)
        out = with_rubric(base)
        assert RUBRIC + "For each job, return:\n" in out
        assert "holistic fit" not in out and "  - score: integer 0-100 on the fixed scale above\n" in out
        assert out.index("Use this fixed scale") > out.index("a job solely for something the hard gate")
        # nothing else changes
        assert out.replace(RUBRIC, "").replace(
            "  - score: integer 0-100 on the fixed scale above\n",
            "  - score: integer 0-100 — holistic fit considering cause alignment, role/skill match, "
            "seniority fit, and soft friction per the note above\n") == base


def test_split_prefix_keeps_everything_but_the_jobs_section_shared():
    prefix, rest = split_prefix(with_rubric(_prompt()))
    assert prefix + rest == with_rubric(_prompt())
    assert rest.startswith("JOBS (2):") and "CANDIDATE PROFILE" in prefix and "=== JOB 11111111" not in prefix


def test_orders_are_deterministic_permutations_and_chunks_cover_all():
    cards = [{"id": str(i)} for i in range(80)]
    a, b = orders_for(cards), orders_for(cards)
    assert a == b and a["vector"] == cards
    for order in a.values():
        assert sorted(c["id"] for c in order) == sorted(c["id"] for c in cards)
    assert a["shuffle1"] != a["shuffle2"] != a["vector"]
    for arm, (_, size, _) in ARMS.items():
        chunks = chunks_for(a["vector"], size)
        assert sum(map(len, chunks)) == 80 and max(map(len, chunks)) == size


def test_batch_cost_halves_and_prices_cache_tokens():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000,
             "cache_creation_input_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000}
    assert abs(batch_cost(usage) - 0.5 * (1 + 1.25 + 0.1 + 5)) < 1e-9
