from scripts.shadow_cause_rules_compare import OLD_PARAGRAPH, TARGETS, compare, group_for
from src.tier1_rerank import _CAUSE_PRIORITIES_PARAGRAPH

PREF = {"ranking": [{"cause": "animal_welfare", "rank": 1, "weight": 0.6}, {"cause": "global_health", "rank": 2, "weight": 0.3},
                    {"cause": "ai_safety", "rank": 3, "weight": 0.1}],
        "excluded": ["nuclear_security"], "rather_not": ["ai_safety"]}


def test_group_for():
    assert group_for({"ai_safety"}, PREF) == "rather not"
    assert group_for({"ai_safety", "nuclear_security"}, PREF) == "rather not"
    assert group_for({"nuclear_security"}, PREF) == "never"
    assert group_for({"ai_safety", "animal_welfare"}, PREF) == "top cause"
    assert group_for({"ai_safety", "global_health"}, PREF) == "other ranked"
    assert group_for(set(), PREF) == group_for({"ai_safety", "climate_change"}, PREF) == "no cause"


def test_compare_marks_noise_and_the_minimum_score():
    assert compare([80, 78], [66, 68], 75) == {"before": 79, "after": 67, "delta": -12, "noise": False, "bar": "falls below"}
    assert compare([70, 80], [72, 74], 75)["noise"] is True


def test_the_two_arms_use_different_paragraphs_and_the_target_has_two_sides():
    assert OLD_PARAGRAPH != _CAUSE_PRIORITIES_PARAGRAPH
    assert "rather not" not in _CAUSE_PRIORITIES_PARAGRAPH.lower()   # the penalty is in code, not in the prompt
    assert TARGETS["rather not"](-12) and not TARGETS["rather not"](-33) and not TARGETS["rather not"](-2)
