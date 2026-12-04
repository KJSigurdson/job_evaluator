"""src/regions.py — static country/region-group resolution for gate_v2."""
from __future__ import annotations

import pytest

from src.regions import COUNTRY_NAMES, REGION_GROUPS, codes_for_region, codes_for_user_token


def test_eu_has_exactly_27_members():
    assert len(REGION_GROUPS["eu"]) == 27
    assert "GB" not in REGION_GROUPS["eu"]


def test_eea_is_eu_plus_is_li_no():
    assert REGION_GROUPS["eea"] == REGION_GROUPS["eu"] | {"IS", "LI", "NO"}


def test_every_group_code_is_a_known_country():
    for name, codes in REGION_GROUPS.items():
        assert codes, name
        unknown = codes - COUNTRY_NAMES.keys()
        assert not unknown, f"{name}: {sorted(unknown)}"


def test_country_names_are_lowercase_and_codes_two_letters():
    for code, names in COUNTRY_NAMES.items():
        assert len(code) == 2 and code.isupper()
        assert names and all(n == n.lower() for n in names)


def test_group_nesting():
    g = REGION_GROUPS
    assert g["eu"] < g["eea"] < g["europe"] < g["emea"]
    assert g["nordics"] <= g["eea"]
    assert g["mena"] <= g["emea"] and g["africa"] <= g["emea"]
    assert g["north america"] == {"US", "CA", "MX"}
    assert g["asia"] < g["apac"]


@pytest.mark.parametrize("region,expected", [
    ("SE", {"SE"}), ("se", {"SE"}), ("UK", {"GB"}), ("GB", {"GB"}), ("Sweden", {"SE"}),
    ("NA", {"NA"}),  # Namibia in this data
    ("Global South", set()), ("", set()), ("Atlantis", set()),
])
def test_codes_for_region_exact(region, expected):
    assert codes_for_region(region) == expected


@pytest.mark.parametrize("region,group", [
    ("EU", "eu"), ("European Union", "eu"), ("eea", "eea"), ("Europe", "europe"), ("Nordics", "nordics"),
    ("EMEA", "emea"), ("Western Europe", "western europe"), ("Eastern Europe", "eastern europe"),
    ("Sub-Saharan Africa", "sub saharan africa"), ("sub-Saharan Africa", "sub saharan africa"),
    ("Asia-Pacific", "asia pacific"), ("LATAM", "latam"), ("Latin America", "latin america"),
    ("North America", "north america"), ("DACH", "dach"), ("Benelux", "benelux"),
])
def test_codes_for_region_groups_case_insensitive(region, group):
    assert codes_for_region(region) == REGION_GROUPS[group]


def test_la_and_as_job_codes_widen_not_replace():
    assert REGION_GROUPS["latam"] <= codes_for_region("LA") and "LA" in codes_for_region("LA")
    assert REGION_GROUPS["asia"] <= codes_for_region("AS") and "AS" in codes_for_region("AS")


@pytest.mark.parametrize("token,expected", [
    ("Sundsvall, Sweden", {"SE"}), ("Sundsvall", set()), ("London, UK", {"GB"}), ("Boston, USA", {"US"}),
    ("Miami, US", {"US"}), ("Scotland", {"GB"}), ("Northern Ireland", {"GB"}), ("Ireland", {"IE"}),
    ("Czech Republic", {"CZ"}), ("Czechia", {"CZ"}), ("Côte d'Ivoire", {"CI"}), ("Türkiye", {"TR"}),
    ("Guinea-Bissau", {"GW"}), ("Papua New Guinea", {"PG"}), ("South Sudan", {"SS"}),
    ("Santa Fe, New Mexico", {"US"}), ("George Town, Cayman Islands", {"KY"}),
    # Bare two-letter codes inside free text are NOT read as countries...
    ("No", set()), ("Rio de Janeiro", set()), ("MA", set()),
    # ...but a trailing ", <US state code>" is read as the US when nothing else resolved.
    ("San Francisco, CA", {"US"}), ("Cambridge, MA", {"US"}), ("Washington, DC", {"US"}),
    ("Washington DC", {"US"}), ("Washington, D.C.", {"US"}), ("Atlanta, GA", {"US"}),
    ("Austin, TX.", {"US"}),
    # An explicit country always wins over the state suffix.
    ("Mumbai, India", {"IN"}), ("Mumbai, IN, India", {"IN"}), ("Toronto, CA, Canada", {"CA"}),
    # Documented, accepted: ", DE" with no country reads as Delaware.
    ("Berlin, DE", {"US"}), ("Berlin, Germany", {"DE"}),
    # Full state names -> US, except Georgia (the country).
    ("California", {"US"}), ("Boston, Massachusetts", {"US"}), ("West Virginia", {"US"}),
    ("Tbilisi, Georgia", {"GE"}), ("Indianapolis, Indiana", {"US"}),
    ("Ottawa, ON", set()),  # not a US state code
])
def test_codes_for_user_token(token, expected):
    assert codes_for_user_token(token) == expected


def test_user_token_group_names():
    assert codes_for_user_token("Europe") == REGION_GROUPS["europe"]
    assert codes_for_user_token("EU") == REGION_GROUPS["eu"]
    assert codes_for_user_token("South Africa") == {"ZA"}  # not the AFRICA group
    assert codes_for_user_token("Latin America") == REGION_GROUPS["latin america"]  # not "america" -> US
    assert codes_for_user_token("Sweden or Germany") == {"SE", "DE"}
