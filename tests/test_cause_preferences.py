"""cause_preferences_current -> profile["cause_priorities"] (user_store) and the
Tier 1 CAUSE PRIORITIES instruction."""
from __future__ import annotations

import json
from pathlib import Path

from src.job_normalize import content_hash
from src.profile_embed import build_embedding_text, profile_hash
from src.tier1_rerank import build_prompt, build_retry_prompt
from src.user_store import (
    _fetch_cause_preferences,
    _largest_remainder_percentages,
    _render_cause_preferences,
    _render_causes,
    _render_causes_rather_not,
    fetch_users,
)

# cause_catalog exactly as 20261206120000_cause_preferences.sql seeds it.
CATALOG = [
    {"id": "ai_safety", "label": "AI safety & governance", "sort_order": 1},
    {"id": "biosecurity", "label": "Biosecurity & pandemics", "sort_order": 2},
    {"id": "nuclear_security", "label": "Nuclear security", "sort_order": 3},
    {"id": "climate_change", "label": "Climate change", "sort_order": 4},
    {"id": "broad_society", "label": "Broad improvements to society", "sort_order": 5},
    {"id": "ea_community", "label": "EA community building", "sort_order": 6},
    {"id": "global_health", "label": "Global health & development", "sort_order": 7},
    {"id": "mental_health", "label": "Mental health & wellbeing", "sort_order": 8},
    {"id": "animal_welfare", "label": "Animal welfare", "sort_order": 9},
    {"id": "other", "label": "Other", "sort_order": 10},
]
LABELS = {row["id"]: row["label"] for row in CATALOG}
HEADER = "Ranked cause priorities (share of weight; equal numbers are ties):"


def _r(cause, rank, weight):
    return {"cause": cause, "rank": rank, "weight": weight}


# ---------------------------------------------------------------- rendering

def test_render_ties_sorted_by_rank_then_weight_then_catalog_order():
    row = {
        "ranking": [
            _r("animal_welfare", 2, 0.2),
            _r("mental_health", 1, 0.4),   # same rank + weight as global_health: catalog order decides
            _r("global_health", 1, 0.4),
        ],
        "excluded": ["nuclear_security", "ai_safety"],
        "source": "manual",
    }
    assert _render_cause_preferences(row, LABELS) == "\n".join([
        HEADER,
        "1. Global health & development (40%)",
        "1. Mental health & wellbeing (40%)",
        "2. Animal welfare (20%)",
        "Never: AI safety & governance, Nuclear security",
    ])


def test_render_higher_weight_first_within_a_rank():
    row = {"ranking": [_r("biosecurity", 1, 0.3), _r("climate_change", 1, 0.7)], "excluded": []}
    lines = _render_cause_preferences(row, LABELS).split("\n")
    assert lines[1:] == ["1. Climate change (70%)", "1. Biosecurity & pandemics (30%)"]


def test_render_thirds_sum_to_exactly_100():
    row = {"ranking": [_r("global_health", 1, 1 / 3), _r("ai_safety", 1, 1 / 3), _r("animal_welfare", 1, 1 / 3)]}
    lines = _render_cause_preferences(row, LABELS).split("\n")
    # equal weight + rank -> catalog order; the leftover point goes to the first
    assert lines[1:] == [
        "1. AI safety & governance (34%)",
        "1. Global health & development (33%)",
        "1. Animal welfare (33%)",
    ]


def test_largest_remainder_awkward_weights():
    # naive rounding: 17+17+17+50 = 101 / 14.3*7 = 98 — both must come out at 100
    assert sum(_largest_remainder_percentages([1 / 6, 1 / 6, 1 / 6, 0.5])) == 100
    assert sum(_largest_remainder_percentages([1 / 7] * 7)) == 100
    assert _largest_remainder_percentages([0.125, 0.125, 0.75]) == [13, 12, 75]
    assert _largest_remainder_percentages([0.5, 0.5000001]) == [50, 50]
    assert _largest_remainder_percentages([0, 0]) == [50, 50]
    assert _largest_remainder_percentages([]) == []


def test_render_other_label():
    row = {"ranking": [_r("other", 1, 0.6), _r("climate_change", 2, 0.4)], "other_label": " Wild animal suffering "}
    lines = _render_cause_preferences(row, LABELS).split("\n")
    assert lines[1] == "1. Other: Wild animal suffering (60%)"


def test_render_other_label_multiline_collapsed_to_one_line():
    row = {"ranking": [_r("other", 1, 1.0)], "other_label": "decision making\n\n  workplace\thealth "}
    assert _render_cause_preferences(row, LABELS).split("\n")[1:] == ["1. Other: decision making workplace health (100%)"]


NEW_SINCE_SIGNUP = ("nuclear_security", "climate_change", "broad_society", "ea_community", "mental_health")
NEUTRAL_LINE = ("Not asked about yet (neutral): Nuclear security, Climate change, "
                "Broad improvements to society, EA community building, Mental health & wellbeing")


def test_render_fixed_migrated_row_picks_then_neutral_line():
    # fix migration shape for picks [global_health, ai_safety, animal_welfare]: picks at rank 1
    # split equally; biosecurity (an old option, not picked) left out; the five causes added
    # since sign-up at rank 2, weight 0
    row = {
        "ranking": [_r("ai_safety", 1, 0.3333), _r("global_health", 1, 0.3333), _r("animal_welfare", 1, 0.3334)]
        + [_r(c, 2, 0) for c in NEW_SINCE_SIGNUP],
        "excluded": [],
        "other_label": None,
        "source": "migrated",
    }
    assert _render_cause_preferences(row, LABELS) == "\n".join([
        HEADER,
        "1. Animal welfare (34%)",
        "1. AI safety & governance (33%)",
        "1. Global health & development (33%)",
        NEUTRAL_LINE,
    ])


def test_render_fixed_migrated_row_with_other_pick():
    row = {
        "ranking": [_r("global_health", 1, 0.5), _r("other", 1, 0.5)] + [_r(c, 2, 0.0) for c in NEW_SINCE_SIGNUP],
        "excluded": [],
        "other_label": "Wild animal suffering",
        "source": "migrated",
    }
    text = _render_cause_preferences(row, LABELS)
    lines = text.split("\n")
    assert lines[1:] == ["1. Global health & development (50%)", "1. Other: Wild animal suffering (50%)", NEUTRAL_LINE]
    assert "(0%)" not in text and "Never:" not in text
    assert sum(int(line.rsplit("(", 1)[1].rstrip("%)")) for line in lines[1:3]) == 100


def test_render_zero_weight_goes_to_neutral_line_for_any_source_ranks_dense():
    # neutral line sits after the ranked lines and before Never:, in catalog order;
    # ranks are renumbered over the weighted causes only
    row = {
        "ranking": [_r("mental_health", 1, 0), _r("climate_change", 2, 0.75), _r("ai_safety", 3, 0),
                    _r("biosecurity", 4, 0.25)],
        "excluded": ["nuclear_security"],
        "source": "manual",
    }
    assert _render_cause_preferences(row, LABELS) == "\n".join([
        HEADER,
        "1. Climate change (75%)",
        "2. Biosecurity & pandemics (25%)",
        "Not asked about yet (neutral): AI safety & governance, Mental health & wellbeing",
        "Never: Nuclear security",
    ])


def test_render_manual_row_with_seven_excluded():
    excluded = ["ea_community", "nuclear_security", "ai_safety", "biosecurity", "climate_change", "broad_society", "other"]
    row = {"ranking": [_r("global_health", 1, 0.6), _r("animal_welfare", 2, 0.4)],
           "excluded": excluded, "other_label": None, "source": "manual"}
    assert _render_cause_preferences(row, LABELS) == "\n".join([
        HEADER,
        "1. Global health & development (60%)",
        "2. Animal welfare (40%)",
        "Never: AI safety & governance, Biosecurity & pandemics, Nuclear security, Climate change, "
        "Broad improvements to society, EA community building, Other",
    ])


def test_render_unknown_cause_id_still_renders():
    row = {"ranking": [_r("wild_animals", 1, 1.0)]}
    assert _render_cause_preferences(row, LABELS).split("\n")[1] == "1. Wild animals (100%)"


# ---------------------------------------------------------------- fetch_users precedence

def _profile(uid, **kw):
    row = dict(user_id=uid, experience=["x"], skills=["sql"], career_goals="g", location="Berlin",
               cause_areas=["global_health", "ai_safety"], cause_areas_other=None, cause_priorities=None)
    row.update(kw)
    return row


def _weights(uid):
    return dict(
        user_id=uid, cause_mission_fit=0.25, role_function_fit=0.25, location_compatibility=0.15,
        seniority_match=0.10, comp_adequacy=0.10, values_alignment=0.10, skill_growth=0.05,
        location_rule=json.dumps({"accept_fully_remote": True}), seniority_rule=json.dumps({}),
        insert_threshold=0.7, near_miss_floor=0.5,
    )


def _seed(fake_client, uids, prefs):
    fake_client.seed("profiles", [_profile(u) for u in uids])
    fake_client.seed("scoring_weights", [_weights(u) for u in uids])
    fake_client.seed("cause_catalog", list(reversed(CATALOG)))  # order comes from sort_order, not row order
    fake_client.seed("cause_preferences_current", prefs)


PREF_U1 = {"user_id": "u1", "ranking": [_r("animal_welfare", 1, 1.0)], "excluded": ["nuclear_security"],
           "other_label": None, "source": "manual"}


def test_fetch_users_current_row_wins_over_cause_areas(fake_client):
    _seed(fake_client, ["u1"], [PREF_U1])
    users, _ = fetch_users(fake_client)
    assert users[0].profile["cause_priorities"] == "\n".join(
        [HEADER, "1. Animal welfare (100%)", "Never: Nuclear security"])


def test_fetch_users_migrated_row_keeps_legacy_text_and_no_cause_rules(fake_client):
    migrated = {"user_id": "u1", "source": "migrated", "excluded": [], "other_label": None,
                "ranking": [_r("global_health", 1, 0.5), _r("ai_safety", 1, 0.5)]
                + [_r(c, 2, 0) for c in NEW_SINCE_SIGNUP]}
    _seed(fake_client, ["u1"], [migrated])
    [user], _ = fetch_users(fake_client)
    prow = fake_client.table("profiles").rows[0]
    assert user.profile["cause_priorities"] == _render_causes(prow) == "Global health, AI safety"
    assert user.apply_cause_rules is False
    assert "apply_cause_rules" not in user.profile and "cause_rules" not in user.profile


def test_fetch_users_manual_and_quiz_rows_get_new_text_and_cause_rules(fake_client):
    quiz = {**PREF_U1, "user_id": "u2", "source": "quiz", "ranking": [_r("climate_change", 1, 1.0)], "excluded": []}
    _seed(fake_client, ["u1", "u2"], [PREF_U1, quiz])
    users = {u.user_id: u for u in fetch_users(fake_client)[0]}
    assert users["u1"].profile["cause_priorities"].startswith(HEADER) and users["u1"].apply_cause_rules
    assert users["u2"].profile["cause_priorities"] == f"{HEADER}\n1. Climate change (100%)"
    assert users["u2"].apply_cause_rules is True


def test_fetch_users_falls_back_to_cause_areas_without_a_row(fake_client):
    _seed(fake_client, ["u1", "u2"], [PREF_U1])
    users = {u.user_id: u for u in fetch_users(fake_client)[0]}
    assert users["u2"].profile["cause_priorities"] == "Global health, AI safety"  # legacy _render_causes
    assert users["u2"].apply_cause_rules is False
    assert users["u1"].profile["cause_priorities"].startswith(HEADER)


def test_fetch_users_only_user_id_scopes_cause_preferences(fake_client):
    pref_u2 = {**PREF_U1, "user_id": "u2", "ranking": [_r("climate_change", 1, 1.0)], "excluded": []}
    _seed(fake_client, ["u1", "u2"], [PREF_U1, pref_u2])
    users, _ = fetch_users(fake_client, only_user_id="u2")
    assert [u.user_id for u in users] == ["u2"]
    assert users[0].profile["cause_priorities"] == f"{HEADER}\n1. Climate change (100%)"
    # the view read itself is scoped (not fetched whole and filtered later)
    prefs, labels = _fetch_cause_preferences(fake_client, only_user_id="u2")
    assert list(prefs) == ["u2"]
    assert list(labels) == [row["id"] for row in CATALOG]  # sort_order, not seed order
    prefs_all, _ = _fetch_cause_preferences(fake_client)
    assert sorted(prefs_all) == ["u1", "u2"]


# ---------------------------------------------------------------- "Rather not" answers (quiz rows)

QUIZ_ROW = {"user_id": "u1", "source": "quiz", "quiz_run_id": "run-1", "excluded": [], "other_label": None,
            "ranking": [_r("animal_welfare", 1, 0.6), _r("global_health", 2, 0.3), _r("ai_safety", 3, 0.1)]}
RUN = {"id": "run-1", "user_id": "u1",
       "motivation": {"animal_welfare": "excited", "global_health": "open", "ai_safety": "rather"}}


def test_quiz_rather_not_leaves_the_ranking_and_gets_its_own_key(fake_client):
    _seed(fake_client, ["u1"], [dict(QUIZ_ROW)])
    fake_client.seed("cause_compass_runs", [RUN])
    [user], _ = fetch_users(fake_client)
    assert user.profile["cause_priorities"] == "\n".join(
        [HEADER, "1. Animal welfare (67%)", "2. Global health & development (33%)"])
    assert user.profile["causes_rather_not"] == "AI safety & governance"
    prompt = build_prompt(profile=user.profile, gate_constraints={}, job_cards=[], cause_rules=True)
    assert "causes_rather_not: AI safety & governance" in prompt


def test_rather_not_changes_the_hash_but_is_never_embedded(fake_client):
    _seed(fake_client, ["u1"], [dict(QUIZ_ROW)])
    fake_client.seed("cause_compass_runs", [RUN])
    [user], _ = fetch_users(fake_client)
    without = {k: v for k, v in user.profile.items() if k != "causes_rather_not"}
    assert "AI safety" not in build_embedding_text(user.profile)
    assert build_embedding_text(user.profile) == build_embedding_text(without)
    assert profile_hash(user.profile) != profile_hash(without) == content_hash(build_embedding_text(without))


def test_manual_rows_never_get_a_rather_not_key(fake_client):
    # edited after the quiz: the run is still linked to the older quiz row, not to this one
    _seed(fake_client, ["u1"], [{**QUIZ_ROW, "source": "manual"}])
    fake_client.seed("cause_compass_runs", [RUN])
    [user], _ = fetch_users(fake_client)
    assert "causes_rather_not" not in user.profile
    assert "AI safety & governance (10%)" in user.profile["cause_priorities"]


def test_quiz_row_without_rather_not_answers_is_unchanged(fake_client):
    _seed(fake_client, ["u1"], [dict(QUIZ_ROW)])
    fake_client.seed("cause_compass_runs", [{**RUN, "motivation": {"ai_safety": "open"}}])
    [user], _ = fetch_users(fake_client)
    assert "causes_rather_not" not in user.profile
    assert "3. AI safety & governance (10%)" in user.profile["cause_priorities"]


def test_never_wins_over_rather_not_and_all_rather_not_leaves_no_header():
    both = {**QUIZ_ROW, "rather_not": ["ai_safety", "nuclear_security"], "excluded": ["nuclear_security"]}
    assert _render_causes_rather_not(both, LABELS) == "AI safety & governance"
    assert _render_cause_preferences(both, LABELS).endswith("Never: Nuclear security")
    everything = {**QUIZ_ROW, "rather_not": ["animal_welfare", "global_health", "ai_safety"]}
    assert _render_cause_preferences(everything, LABELS) == ""


# ---------------------------------------------------------------- Tier 1 prompt

LEGACY = json.loads((Path(__file__).parent / "fixtures" / "tier1_prompt_legacy.json").read_text())

PARAGRAPH = (
    "CAUSE PRIORITIES: the profile's cause_priorities may list ranked causes with a share of weight. "
    "Cause fit is one factor alongside skills, experience, seniority and practical constraints; it should "
    "move a score moderately, not dominate it. "
    "Score cause alignment by how strongly the job's cause areas match the higher-weighted causes. "
    "A low-weighted cause is a weak interest at most: never use it as a reason to raise a score. "
    "A cause on the \"Never\" line counts against a job ONLY if every cause area the job is tagged with "
    "is on that line. A job also tagged with a ranked cause is scored on that ranked cause, without "
    "penalty for the never-tagged one. causes_rather_not, if present, lists causes the candidate said "
    "they would rather not work on. If every cause area the job is tagged with is listed there or on the "
    "\"Never\" line, score the job 10 to 15 points lower than you would for the same job in a cause they "
    "have no opinion about; an exceptional fit can still score high. For this rule, ignore tags that name "
    "a field or activity rather than a cause (e.g. philanthropy, research). "
    "The type of work does not change a job's cause: an operations, finance, people or recruiting role at "
    "an organisation working on one cause counts as that cause. Only roles at organisations working on "
    "several causes are cause-agnostic; those, and jobs with no cause tag, get no cause penalty. Causes on the "
    "\"Not asked about yet (neutral)\" line are neither a preference nor a mismatch: score a job "
    "in one of them as you would a cause-agnostic role."
)


def test_build_prompt_without_cause_rules_is_byte_identical_to_pre_change():
    kw = dict(profile=LEGACY["profile"], gate_constraints=LEGACY["profile"]["hard_constraints"],
              job_cards=LEGACY["job_cards"])
    assert build_prompt(**kw) == LEGACY["prompt"]
    assert build_prompt(**kw, cause_rules=False) == LEGACY["prompt"]
    assert build_retry_prompt(**kw, validation_error=LEGACY["validation_error"]) == LEGACY["retry_prompt"]


def test_build_prompt_with_cause_rules_adds_softened_paragraph_only():
    kw = dict(profile=LEGACY["profile"], gate_constraints=LEGACY["profile"]["hard_constraints"],
              job_cards=LEGACY["job_cards"])
    prompt = build_prompt(**kw, cause_rules=True)
    assert PARAGRAPH in prompt
    # placed after the hard-constraints paragraph, before the output spec — and nothing else changes
    assert prompt.index("a job solely for something the hard gate") < prompt.index("CAUSE PRIORITIES") \
        < prompt.index("For each job, return:")
    assert prompt.replace(PARAGRAPH + "\n\n", "") == LEGACY["prompt"]
    assert PARAGRAPH in build_retry_prompt(**kw, validation_error="x", cause_rules=True)
