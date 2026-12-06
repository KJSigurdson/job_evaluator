"""Pure helpers of scripts/shadow_cause_compare.py (no API calls)."""
from scripts.shadow_cause_compare import group_for, tag_ids

MIGRATED = {
    "source": "migrated", "excluded": [],
    "ranking": [{"cause": "global_health", "rank": 1, "weight": 0.5}, {"cause": "other", "rank": 1, "weight": 0.5}]
    + [{"cause": c, "rank": 2, "weight": 0} for c in
       ("nuclear_security", "climate_change", "broad_society", "ea_community", "mental_health")],
}


def test_tag_ids_keyword_rules():
    assert tag_ids(["AI safety", "AI governance"]) == {"ai_safety"}   # "ai governance" is not broad_society
    assert tag_ids(["governance"]) == {"broad_society"}
    assert tag_ids(["pandemic preparedness"]) == {"biosecurity"}
    assert tag_ids(["Effective Altruism"]) == {"ea_community"}
    assert tag_ids(["alternative proteins", "climate change"]) == {"animal_welfare", "climate_change"}
    assert tag_ids(["cybersecurity", "philanthropy"]) == set()
    assert tag_ids(None) == set()


def test_group_for_migrated_row():
    assert group_for({"global_health", "ai_safety"}, MIGRATED) == "pick"           # pick wins
    assert group_for({"ai_safety"}, MIGRATED) == "seen-not-picked"                 # old option, not picked
    assert group_for({"animal_welfare", "climate_change"}, MIGRATED) == "seen-not-picked"
    assert group_for({"mental_health"}, MIGRATED) == "new/neutral"
    assert group_for(set(), MIGRATED) == "none/agnostic"


def test_group_for_manual_row_has_never_and_no_seen_group():
    manual = {"source": "manual", "excluded": ["ai_safety"],
              "ranking": [{"cause": "animal_welfare", "rank": 1, "weight": 1.0}]}
    assert group_for({"ai_safety"}, manual) == "never"
    assert group_for({"biosecurity"}, manual) == "none/agnostic"   # unranked + not excluded: no seen group


def test_org_causes_fill_in_for_tagless_jobs():
    from scripts.shadow_cause_compare import job_cause_ids, org_cause_ids
    pool = [
        {"org": "Kairos", "enrichment": {"cause_area": ["AI safety"]}},
        {"org": "Kairos", "enrichment": {"cause_area": ["AI safety", "education"]}},
        {"org": "Kairos", "enrichment": {"cause_area": []}},
        {"org": "Mixed", "enrichment": {"cause_area": ["animal welfare"]}},
        {"org": "Mixed", "enrichment": {"cause_area": ["global health"]}},
        {"org": "Mixed", "enrichment": {"cause_area": ["climate change"]}},
    ]
    org_ids = org_cause_ids(pool)
    assert org_ids["Kairos"] == {"ai_safety", "broad_society"}   # each on >= half of Kairos's tagged jobs
    assert org_ids["Mixed"] == set()                              # no cause on >= half
    assert job_cause_ids({"org": "Kairos", "enrichment": {}}, org_ids) == ({"ai_safety", "broad_society"}, "org")
    assert job_cause_ids({"org": "Kairos", "enrichment": {"cause_area": ["animal welfare"]}}, org_ids) \
        == ({"animal_welfare"}, "tags")                           # own tags win over the org's
    assert job_cause_ids({"org": "Unknown", "enrichment": {}}, org_ids) == (set(), "none")


def test_simulated_manual_row_ties_picks_and_excludes_the_rest():
    from scripts.shadow_cause_compare import simulated_manual_row
    catalog = ["ai_safety", "biosecurity", "global_health", "mental_health", "other"]
    row = simulated_manual_row({**MIGRATED, "user_id": "u", "other_label": "x"}, catalog)
    assert row["source"] == "manual"
    assert row["ranking"] == [{"cause": "global_health", "rank": 1, "weight": 0.5},
                              {"cause": "other", "rank": 1, "weight": 0.5}]
    assert row["excluded"] == ["ai_safety", "biosecurity", "mental_health"]
    assert group_for({"ai_safety"}, row) == "never"
