"""path_preferences_current -> career path profile keys, embedding/hash and the
Tier 1 CAREER PATHS instruction; plus the shadow script's pure helpers."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.shadow_path_compare import arm_profiles, checks, group_for, job_row, parse_scenario, title_path
from src.career_paths import PATHS, has_paths, path_profile_fields
from src.job_normalize import content_hash
from src.profile_embed import build_embedding_text, profile_hash
from src.tier1_rerank import build_prompt, build_retry_prompt
from src.tier2_enrich import build_prompt as build_tier2_prompt
from src.user_store import fetch_users
from tests.test_cause_preferences import _weights

LEGACY = json.loads((Path(__file__).parent / "fixtures" / "tier1_prompt_legacy.json").read_text())
KW = dict(profile=LEGACY["profile"], gate_constraints=LEGACY["profile"]["hard_constraints"],
          job_cards=LEGACY["job_cards"])


def _with(profile, **row):
    return {**profile, **path_profile_fields(row)}


# ---------------------------------------------------------------- profile keys

@pytest.mark.parametrize("row", [None, {}, {"wanted": [], "not_for_me": []}, {"wanted": None, "not_for_me": None}])
def test_no_paths_adds_no_keys(row):
    assert path_profile_fields(row) == {}
    assert not has_paths(path_profile_fields(row))


def test_fields_use_a_fixed_order_and_name_the_work():
    a = path_profile_fields({"wanted": ["data", "research"], "not_for_me": ["fundraising"]})
    b = path_profile_fields({"wanted": ["research", "data"], "not_for_me": ["fundraising"]})
    assert a == b
    assert a["career_paths_wanted"].startswith("Research (") and "; Data & impact measurement (" in a["career_paths_wanted"]
    assert a["career_paths_not_for_me"] == "Fundraising & partnerships (bring in money and allies)"


def test_unknown_ids_are_ignored_with_a_warning(caplog):
    assert path_profile_fields({"wanted": ["astronaut"], "not_for_me": ["policy"]}).keys() == {"career_paths_not_for_me"}
    assert "astronaut" in caplog.text


def test_paths_match_the_front_end_ids():
    assert list(PATHS) == ["research", "operations", "technology", "policy", "delivery", "communications",
                           "data", "fundraising", "leadership", "community", "grantmaking"]


def test_fetch_users_attaches_each_users_own_paths(fake_client):
    for uid in ("u1", "u2"):
        fake_client.seed("profiles", [{"user_id": uid, "career_goals": "g", "skills": "s"}])
        fake_client.seed("scoring_weights", [_weights(uid)])
    fake_client.seed("path_preferences_current", [{"user_id": "u1", "wanted": ["data"], "not_for_me": ["policy"]}])
    users = {u.user_id: u.profile for u in fetch_users(fake_client)[0]}
    assert has_paths(users["u1"])
    assert not any(k.startswith("career_paths") for k in users["u2"])
    assert has_paths(fetch_users(fake_client, only_user_id="u1")[0][0].profile)


# ---------------------------------------------------------------- embedding and hash

def test_without_paths_embedding_and_hash_are_unchanged():
    text = build_embedding_text(LEGACY["profile"])
    assert "Type of work wanted" not in text
    assert profile_hash(LEGACY["profile"]) == content_hash(text)


def test_not_for_me_changes_the_hash_but_never_the_embedding():
    base = _with(LEGACY["profile"], wanted=["data"])
    more = _with(LEGACY["profile"], wanted=["data"], not_for_me=["fundraising"])
    assert "Type of work wanted: Data & impact measurement" in build_embedding_text(base)
    assert build_embedding_text(more) == build_embedding_text(base)
    assert "Fundraising" not in build_embedding_text(_with({}, wanted=["data"], not_for_me=["fundraising"]))
    assert len({profile_hash(LEGACY["profile"]), profile_hash(base), profile_hash(more)}) == 3


# ---------------------------------------------------------------- prompts

def test_prompt_without_paths_is_byte_identical():
    assert build_prompt(**KW) == LEGACY["prompt"]
    assert build_retry_prompt(**KW, validation_error=LEGACY["validation_error"]) == LEGACY["retry_prompt"]


@pytest.mark.parametrize("cause_rules", [False, True])
@pytest.mark.parametrize("row", [{"wanted": ["data"]}, {"not_for_me": ["policy"]}])
def test_prompt_with_paths_adds_the_paragraph_before_the_output_spec(row, cause_rules):
    kw = {**KW, "profile": _with(LEGACY["profile"], **row), "cause_rules": cause_rules}
    for prompt in (build_prompt(**kw), build_retry_prompt(**kw, validation_error="x")):
        assert prompt.count("CAREER PATHS:") == 1
        assert prompt.index("already let through") < prompt.index("CAREER PATHS:") < prompt.index("For each job, return:")
        assert ("CAUSE PRIORITIES:" in prompt) is cause_rules
        assert f"career_paths_{'wanted' if 'wanted' in row else 'not_for_me'}:" in prompt


def test_tier2_sees_the_paths():
    job = {"title": "t", "org": "o", "raw_description": "d", "enrichment": {}}
    prompt = build_tier2_prompt(profile=_with(LEGACY["profile"], wanted=["data"]), job=job, tier1_score=80, tier1_reason="r")
    assert "career_paths_wanted" in prompt


# ---------------------------------------------------------------- shadow script helpers

def test_title_path():
    assert title_path("Senior Program Officer, Malaria") == "grantmaking"
    assert title_path("Program Manager") == "delivery"
    assert title_path("Monitoring and Evaluation Lead") == "data"
    assert title_path("Head of Finance") == "operations"
    assert title_path("Office Manager") == "operations" and title_path("Chief Growth Officer") is None
    assert title_path("Wizard") is None and title_path(None) is None


def test_parse_scenario():
    assert parse_scenario("want=technology,data not=fundraising") == {
        "wanted": ["technology", "data"], "not_for_me": ["fundraising"]}
    for bad in ("", "want=", "want=wizard", "like=data", "want=data not=data", "want=data,policy,research,delivery"):
        with pytest.raises(ValueError):
            parse_scenario(bad)


def test_arms_differ_only_in_the_path_keys():
    profile = _with(LEGACY["profile"], wanted=["policy"])
    without, with_ = arm_profiles(profile, {"wanted": ["data"], "not_for_me": []})
    assert without == LEGACY["profile"]
    assert {k: v for k, v in with_.items() if k != "career_paths_wanted"} == without
    assert "Data" in with_["career_paths_wanted"] and "policy" in profile["career_paths_wanted"].lower()


def test_job_row_and_checks():
    prefs = {"wanted": ["data"], "not_for_me": ["fundraising"]}
    assert group_for("Wizard", prefs) == "unclear" and group_for("Head of Finance", prefs) == "other"

    def row(jid, title, before, after):
        job = {"id": jid, "title": title, "org": "o"}
        return job_row(job, {"without_a": {jid: before}, "without_b": {jid: before + 2},
                             "with_a": {jid: after}, "with_b": {jid: after + 2}}, 75, prefs)

    rows = [row("1", "Data Analyst", 70, 80), row("2", "Fundraising Manager", 80, 60), row("3", "Head of Finance", 60, 50)]
    assert [(r["group"], r["cross"], r["noise"]) for r in rows] == [
        ("wanted", "UP", False), ("not for me", "DOWN", False), ("other", "", False)]
    assert [(g, v) for g, v, _, _ in checks(rows)] == [("wanted", "PASS"), ("not for me", "PASS"), ("other", "CHECK")]
    missing = job_row({"id": "4", "title": "Data", "org": "o"},
                      {"without_a": {}, "without_b": {}, "with_a": {}, "with_b": {}}, 75, prefs)
    assert "delta" not in missing and checks([missing]) == []
