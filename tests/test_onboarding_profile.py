"""Onboarding schema reaches the pipeline: user_experience / user_education /
cause_areas are read by user_store (per-section precedence over the legacy
experiences tables and free-text columns), and the "no_cv" matching
eligibility rule in pipeline_v2."""
from __future__ import annotations

import json

from src.job_normalize import content_hash
from src.pipeline_v2 import _prepare_tier1_request
from src.profile_embed import build_embedding_text
from src.user_store import _build_profile, _render_causes, _render_experience_text, fetch_users


def _profile_row(**kwargs) -> dict:
    """An onboarding-era profile: no legacy free text at all by default."""
    defaults = dict(
        user_id="u1", experience=None, skills=None, career_goals=None,
        cause_priorities=None, cause_areas=None, cause_areas_other=None,
        values_notes=None, location=None, comp_needs=None, email_on_match=False,
        profile_embedding=None, profile_content_hash=None,
    )
    defaults.update(kwargs)
    return defaults


def _weights_row(**kwargs) -> dict:
    defaults = dict(
        user_id="u1", cause_mission_fit=0.25, role_function_fit=0.25, location_compatibility=0.15,
        seniority_match=0.10, comp_adequacy=0.10, values_alignment=0.10, skill_growth=0.05,
        location_rule=json.dumps({"accept_fully_remote": True}),
        seniority_rule=json.dumps({"accept_levels": ["mid", "senior"]}),
        insert_threshold=0.75, near_miss_floor=0.65,
    )
    defaults.update(kwargs)
    return defaults


def _work(**kwargs) -> dict:
    defaults = dict(id="w1", user_id="u1", title="Analyst", organization="OrgA",
                    start_date="2021-03", end_date="2023-06", description="Built dashboards.", sort_order=0)
    defaults.update(kwargs)
    return defaults


def _edu(**kwargs) -> dict:
    defaults = dict(id="ed1", user_id="u1", institution="Uppsala University", degree="MSc",
                    field="Economics", start_year="2016", end_year="2018", sort_order=0)
    defaults.update(kwargs)
    return defaults


def _legacy(**kwargs) -> dict:
    defaults = dict(id="x1", user_id="u1", kind="work", title="Legacy Role", organization="OldOrg",
                    start_date="2019-01-01", end_date=None, proficiency=None, notes=None, sort_order=0)
    defaults.update(kwargs)
    return defaults


def _job(job_id="job-1") -> dict:
    return dict(
        id=job_id, title="Head of Data", org="GiveDirectly", canonical_url=f"https://example.org/{job_id}",
        location_field="Remote", raw_description="text", source_board="80000_hours",
        enriched_at="2026-10-01T00:00:00+00:00",
        enrichment={"summary": "Lead data.", "seniority": ["senior"], "cause_area": ["global health"],
                    "skill_tags": ["SQL"],
                    "work_arrangement": {"mode": "remote", "remote_scope": "global", "eligible_regions": [],
                                         "timezone_constraint": None, "restriction_type": None}},
    )


def _seed(fake_client, *, experiences=(), achievements=(), work=(), education=(), **profile):
    fake_client.seed("profiles", [_profile_row(**profile)])
    fake_client.seed("scoring_weights", [_weights_row()])
    fake_client.seed("experiences", list(experiences))
    fake_client.seed("experience_achievements", list(achievements))
    fake_client.seed("user_experience", list(work))
    fake_client.seed("user_education", list(education))


# ---------------------------------------------------------------------------
# experience_inventory: per-section precedence
# ---------------------------------------------------------------------------

def test_user_experience_and_education_render_as_work_and_education():
    text = _render_experience_text([], {}, user_experience=[_work()], user_education=[_edu()])
    assert text == (
        "Work:\n- Analyst — OrgA (2021-03–2023-06)\n  Built dashboards."
        "\n\nEducation:\n- MSc, Economics — Uppsala University (2016–2018)"
    )


def test_user_experience_beats_legacy_work_rows_but_legacy_publications_stay():
    """The b504e364 case: onboarding work rows AND legacy publication rows."""
    legacy = [_legacy(), _legacy(id="p1", kind="publication", title="A Paper", organization="J", start_date="2023-01-01")]
    text = _render_experience_text(legacy, {}, user_experience=[_work()])
    assert "Analyst — OrgA" in text
    assert "Legacy Role" not in text
    assert "Publications & Writing:\n- A Paper — J (2023-01-01)" in text
    assert text.index("Work:") < text.index("Publications & Writing:")


def test_precedence_is_per_section():
    """Onboarding work rows but no onboarding education -> legacy education used."""
    legacy = [_legacy(), _legacy(id="e1", kind="education", title="BSc", organization="KTH")]
    text = _render_experience_text(legacy, {}, user_experience=[_work()])
    assert "Analyst — OrgA" in text and "Legacy Role" not in text
    assert "Education:\n- BSc — KTH" in text


def test_legacy_only_user_renders_byte_identical_to_before():
    """No onboarding rows -> exactly the legacy rendering (achievements included)."""
    legacy = [_legacy(), _legacy(id="x2", kind="extracurricular", title="Volunteer", organization="EA Group")]
    achievements = {"x1": [{"description": "Shipped X", "sort_order": 0}]}
    text = _render_experience_text(legacy, achievements)
    assert text == (
        "Work:\n- Legacy Role — OldOrg (2019-01-01–Present)\n  * Shipped X"
        "\n\nExtracurricular:\n- Volunteer — EA Group (2019-01-01–Present)"
    )


def test_missing_dates_and_fields_render_cleanly():
    text = _render_experience_text(
        [], {},
        user_experience=[_work(start_date=None, end_date=None, organization=None, description="  ")],
        user_education=[_edu(degree=None, field=None, start_year=None, end_year=None)],
    )
    assert text == "Work:\n- Analyst\n\nEducation:\n- Uppsala University"
    assert "None" not in text


def test_start_without_end_renders_present():
    text = _render_experience_text([], {}, user_experience=[_work(end_date=None)])
    assert "(2021-03–Present)" in text


def test_entries_follow_sort_order():
    rows = [_work(id="b", title="Second", sort_order=1), _work(id="a", title="First", sort_order=0)]
    text = _render_experience_text([], {}, user_experience=rows)
    assert text.index("First") < text.index("Second")


def test_free_text_fallback_only_when_every_section_is_empty():
    profile = _build_profile(_profile_row(experience="Free text CV"), _weights_row())
    assert profile["experience_inventory"] == "Free text CV"
    profile = _build_profile(_profile_row(experience="Free text CV"), _weights_row(), user_education=[_edu()])
    assert profile["experience_inventory"].startswith("Education:")


# ---------------------------------------------------------------------------
# causes
# ---------------------------------------------------------------------------

def test_cause_areas_render_as_labels_with_other_text():
    row = _profile_row(cause_areas=["global_health", "ai_safety", "other"], cause_areas_other=" climate adaptation ")
    assert _render_causes(row) == "Global health, AI safety, Other: climate adaptation"


def test_other_slug_without_text_is_dropped_and_unknown_slug_still_renders():
    assert _render_causes(_profile_row(cause_areas=["other", "nuclear_security"])) == "Nuclear security"


def test_cause_areas_other_alone():
    assert _render_causes(_profile_row(cause_areas=[], cause_areas_other="Mental health")) == "Other: Mental health"


def test_cause_priorities_fallback_for_legacy_users():
    assert _render_causes(_profile_row(cause_priorities="1. Global health")) == "1. Global health"
    assert _render_causes(_profile_row(cause_areas=["other"], cause_priorities="legacy")) == "legacy"


def test_profile_keeps_cause_priorities_key():
    profile = _build_profile(_profile_row(cause_areas=["animal_welfare"]), _weights_row())
    assert profile["cause_priorities"] == "Animal welfare"
    assert "cause_areas" not in profile


# ---------------------------------------------------------------------------
# fetch_users wiring + eligibility flag
# ---------------------------------------------------------------------------

def test_fetch_users_reads_onboarding_tables_bulk_and_single(fake_client):
    _seed(fake_client, work=[_work()], education=[_edu()], cause_areas=["biosecurity"])
    for kwargs in ({}, {"only_user_id": "u1"}):
        [user] = fetch_users(fake_client, **kwargs)[0]
        assert "Analyst — OrgA" in user.profile["experience_inventory"]
        assert "Uppsala University" in user.profile["experience_inventory"]
        assert user.profile["cause_priorities"] == "Biosecurity"
        assert user.has_cv is True


def test_fetch_users_ignores_other_users_onboarding_rows(fake_client):
    _seed(fake_client, work=[_work(user_id="u2", title="Not mine")])
    [user] = fetch_users(fake_client)[0]
    assert user.profile["experience_inventory"] is None
    assert user.has_cv is False


def test_has_cv_sources(fake_client):
    cases = [
        (dict(work=[_work()]), True),
        (dict(experiences=[_legacy()]), True),                                  # legacy work row
        (dict(experience="Free-text CV"), True),                               # profiles.experience
        (dict(skills="SQL, Python"), True),                                    # skills only
        (dict(experiences=[_legacy(kind="software_skill", title="dbt")]), True),  # legacy skill rows
        (dict(education=[_edu()], cause_areas=["ai_safety"]), False),           # education + causes
        (dict(experiences=[_legacy(kind="publication")]), False),              # publications only
        (dict(skills="   ", experience=""), False),
    ]
    for seed_kwargs, expected in cases:
        client = type(fake_client)()  # fresh, empty fake per case
        _seed(client, **seed_kwargs)
        [user] = fetch_users(client)[0]
        assert user.has_cv is expected, seed_kwargs


# ---------------------------------------------------------------------------
# pipeline eligibility: no_cv
# ---------------------------------------------------------------------------

def test_causes_only_user_is_skipped_as_no_cv(fake_client):
    _seed(fake_client, cause_areas=["global_health", "other"], cause_areas_other="Climate",
          profile_embedding="[0.1]", profile_content_hash="h")
    rpc_calls = []
    fake_client.rpc_responses["match_v2_top_jobs"] = lambda params: rpc_calls.append(params) or []
    [user] = fetch_users(fake_client)[0]
    assert build_embedding_text(user.profile)  # embeddable — only matching is skipped

    gate_rejections: dict = {}
    result = _prepare_tier1_request(fake_client, user, [_job()], gate_rejections_out=gate_rejections)

    assert result["skipped"] == "no_cv"
    assert result["job_cards"] == [] and result["gate_survivor_count"] == 0
    assert rpc_calls == [] and gate_rejections == {}


def test_skills_only_user_is_matched(fake_client):
    _seed(fake_client, skills="SQL (expert), Python", profile_embedding="[0.1]", profile_content_hash="h")
    fake_client.rpc_responses["match_v2_top_jobs"] = lambda params: [
        {"id": jid, "similarity": 0.9} for jid in params["candidate_job_ids"]
    ]
    [user] = fetch_users(fake_client)[0]

    result = _prepare_tier1_request(fake_client, user, [_job()])

    assert result["skipped"] is None
    assert [c["id"] for c in result["job_cards"]] == ["job-1"]


def test_no_cv_user_without_embedding_reports_no_cv(fake_client):
    """no_cv is checked before the embedding lookup — the reported reason is
    the actionable one (add a CV), not a transient one."""
    _seed(fake_client, cause_areas=["ai_safety"])
    [user] = fetch_users(fake_client)[0]
    assert _prepare_tier1_request(fake_client, user, [_job()])["skipped"] == "no_cv"


def test_onboarding_cv_changes_embedding_text_and_hash():
    """The 215aa952 shape: empty under the old read path, embeddable now, so
    profile_embed's hash comparison (stored hash NULL) selects it next run."""
    prow = _profile_row(cause_areas=["global_health", "animal_welfare"])
    old_profile = _build_profile(prow, _weights_row())
    old_profile["cause_priorities"] = prow["cause_priorities"]  # what the old code read
    assert build_embedding_text(old_profile) == ""

    new_profile = _build_profile(prow, _weights_row(), user_experience=[_work()], user_education=[_edu()])
    text = build_embedding_text(new_profile)
    assert text.startswith("Cause priorities: Global health, Animal welfare")
    assert "Experience: Work:" in text
    assert content_hash(text) != prow["profile_content_hash"]


def test_user_context_requires_has_cv():
    """No default: a construction path that forgets has_cv must fail loudly
    rather than silently match a user without a CV."""
    import pytest
    from pydantic import ValidationError
    from src.schemas import UserContext
    with pytest.raises(ValidationError, match="has_cv"):
        UserContext(user_id="u1", profile={}, rubric={})
