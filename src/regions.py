"""Static country / region-group data for v2's location gate (src/gate_v2.py).

Resolves BOTH sides of a remote, region-restricted match to ISO 3166-1
alpha-2 country codes so they can be intersected:

  * a job's enrichment.work_arrangement.eligible_regions entry ("EU", "SE",
    "Sub-Saharan Africa", "Sweden") -> codes_for_region()
  * a user's free-text location token ("Sundsvall, Sweden", "London, UK",
    "Europe") -> codes_for_user_token()

No dependency — plain data. Names are lowercase ASCII (diacritics are stripped
from input before matching, so "Türkiye"/"Côte d'Ivoire" still resolve).

Deliberate choices:
  * "UK" is an alias code for GB (the enricher writes both — 57 UK vs 21 GB
    rows on 2026-12-04).
  * Bare two-letter codes are NOT matched inside user free text (only a few
    unambiguous abbreviations — uk/us/usa/uae — are listed as names): user
    tokens like "Cambridge, MA" (Massachusetts, not Morocco), "No" (not
    Norway) or "San Francisco, CA" (California, not Canada) would otherwise
    resolve to the wrong country.
  * US states whose names contain a country name ("new mexico", "new jersey")
    are listed under US so longest-match-first scanning claims them before
    "mexico"/"jersey" can.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# ISO 3166-1 alpha-2 (plus XK, Kosovo — user-assigned, but in common use) ->
# lowercase names/aliases. First entry is the canonical short name.
COUNTRY_NAMES: dict[str, tuple[str, ...]] = {
    "AD": ("andorra",),
    "AE": ("united arab emirates", "uae", "emirates"),
    "AF": ("afghanistan",),
    "AG": ("antigua and barbuda", "antigua"),
    "AI": ("anguilla",),
    "AL": ("albania",),
    "AM": ("armenia",),
    "AO": ("angola",),
    "AQ": ("antarctica",),
    "AR": ("argentina",),
    "AS": ("american samoa",),
    "AT": ("austria",),
    "AU": ("australia",),
    "AW": ("aruba",),
    "AX": ("aland islands", "aland"),
    "AZ": ("azerbaijan",),
    "BA": ("bosnia and herzegovina", "bosnia & herzegovina", "bosnia"),
    "BB": ("barbados",),
    "BD": ("bangladesh",),
    "BE": ("belgium",),
    "BF": ("burkina faso",),
    "BG": ("bulgaria",),
    "BH": ("bahrain",),
    "BI": ("burundi",),
    "BJ": ("benin",),
    "BL": ("saint barthelemy", "st barthelemy"),
    "BM": ("bermuda",),
    "BN": ("brunei", "brunei darussalam"),
    "BO": ("bolivia",),
    "BQ": ("caribbean netherlands", "bonaire"),
    "BR": ("brazil", "brasil"),
    "BS": ("bahamas", "the bahamas"),
    "BT": ("bhutan",),
    "BV": ("bouvet island",),
    "BW": ("botswana",),
    "BY": ("belarus",),
    "BZ": ("belize",),
    "CA": ("canada",),
    "CC": ("cocos islands", "cocos (keeling) islands"),
    "CD": ("democratic republic of the congo", "democratic republic of congo", "dr congo", "drc", "congo-kinshasa"),
    "CF": ("central african republic",),
    "CG": ("republic of the congo", "republic of congo", "congo-brazzaville", "congo"),
    "CH": ("switzerland",),
    "CI": ("cote d'ivoire", "cote divoire", "ivory coast"),
    "CK": ("cook islands",),
    "CL": ("chile",),
    "CM": ("cameroon",),
    "CN": ("china", "people's republic of china", "prc", "mainland china"),
    "CO": ("colombia",),
    "CR": ("costa rica",),
    "CU": ("cuba",),
    "CV": ("cape verde", "cabo verde"),
    "CW": ("curacao",),
    "CX": ("christmas island",),
    "CY": ("cyprus",),
    "CZ": ("czechia", "czech republic"),
    "DE": ("germany", "deutschland"),
    "DJ": ("djibouti",),
    "DK": ("denmark",),
    "DM": ("dominica",),
    "DO": ("dominican republic",),
    "DZ": ("algeria",),
    "EC": ("ecuador",),
    "EE": ("estonia",),
    "EG": ("egypt",),
    "EH": ("western sahara",),
    "ER": ("eritrea",),
    "ES": ("spain", "espana"),
    "ET": ("ethiopia",),
    "FI": ("finland",),
    "FJ": ("fiji",),
    "FK": ("falkland islands", "falklands"),
    "FM": ("micronesia", "federated states of micronesia"),
    "FO": ("faroe islands", "faroes"),
    "FR": ("france",),
    "GA": ("gabon",),
    "GB": ("united kingdom", "uk", "great britain", "britain", "england", "scotland", "wales",
           "northern ireland"),
    "GD": ("grenada",),
    "GE": ("georgia",),
    "GF": ("french guiana",),
    "GG": ("guernsey",),
    "GH": ("ghana",),
    "GI": ("gibraltar",),
    "GL": ("greenland",),
    "GM": ("gambia", "the gambia"),
    "GN": ("guinea",),
    "GP": ("guadeloupe",),
    "GQ": ("equatorial guinea",),
    "GR": ("greece",),
    "GS": ("south georgia and the south sandwich islands",),
    "GT": ("guatemala",),
    "GU": ("guam",),
    "GW": ("guinea-bissau", "guinea bissau"),
    "GY": ("guyana",),
    "HK": ("hong kong",),
    "HM": ("heard island and mcdonald islands",),
    "HN": ("honduras",),
    "HR": ("croatia",),
    "HT": ("haiti",),
    "HU": ("hungary",),
    "ID": ("indonesia",),
    "IE": ("ireland", "republic of ireland", "eire"),
    "IL": ("israel",),
    "IM": ("isle of man",),
    "IN": ("india",),
    "IO": ("british indian ocean territory",),
    "IQ": ("iraq",),
    "IR": ("iran",),
    "IS": ("iceland",),
    "IT": ("italy", "italia"),
    "JE": ("jersey",),
    "JM": ("jamaica",),
    "JO": ("jordan",),
    "JP": ("japan",),
    "KE": ("kenya",),
    "KG": ("kyrgyzstan",),
    "KH": ("cambodia",),
    "KI": ("kiribati",),
    "KM": ("comoros",),
    "KN": ("saint kitts and nevis", "st kitts and nevis", "st. kitts and nevis"),
    "KP": ("north korea",),
    "KR": ("south korea", "republic of korea", "korea"),
    "KW": ("kuwait",),
    "KY": ("cayman islands",),
    "KZ": ("kazakhstan",),
    "LA": ("laos", "lao pdr"),
    "LB": ("lebanon",),
    "LC": ("saint lucia", "st lucia", "st. lucia"),
    "LI": ("liechtenstein",),
    "LK": ("sri lanka",),
    "LR": ("liberia",),
    "LS": ("lesotho",),
    "LT": ("lithuania",),
    "LU": ("luxembourg",),
    "LV": ("latvia",),
    "LY": ("libya",),
    "MA": ("morocco",),
    "MC": ("monaco",),
    "MD": ("moldova",),
    "ME": ("montenegro",),
    "MF": ("saint martin",),
    "MG": ("madagascar",),
    "MH": ("marshall islands",),
    "MK": ("north macedonia", "macedonia"),
    "ML": ("mali",),
    "MM": ("myanmar", "burma"),
    "MN": ("mongolia",),
    "MO": ("macao", "macau"),
    "MP": ("northern mariana islands",),
    "MQ": ("martinique",),
    "MR": ("mauritania",),
    "MS": ("montserrat",),
    "MT": ("malta",),
    "MU": ("mauritius",),
    "MV": ("maldives",),
    "MW": ("malawi",),
    "MX": ("mexico",),
    "MY": ("malaysia",),
    "MZ": ("mozambique",),
    "NA": ("namibia",),
    "NC": ("new caledonia",),
    "NE": ("niger",),
    "NF": ("norfolk island",),
    "NG": ("nigeria",),
    "NI": ("nicaragua",),
    "NL": ("netherlands", "the netherlands", "holland"),
    "NO": ("norway",),
    "NP": ("nepal",),
    "NR": ("nauru",),
    "NU": ("niue",),
    "NZ": ("new zealand", "aotearoa"),
    "OM": ("oman",),
    "PA": ("panama",),
    "PE": ("peru",),
    "PF": ("french polynesia",),
    "PG": ("papua new guinea",),
    "PH": ("philippines", "the philippines"),
    "PK": ("pakistan",),
    "PL": ("poland",),
    "PM": ("saint pierre and miquelon",),
    "PN": ("pitcairn islands", "pitcairn"),
    "PR": ("puerto rico",),
    "PS": ("palestine", "palestinian territories", "west bank", "gaza"),
    "PT": ("portugal",),
    "PW": ("palau",),
    "PY": ("paraguay",),
    "QA": ("qatar",),
    "RE": ("reunion",),
    "RO": ("romania",),
    "RS": ("serbia",),
    "RU": ("russia", "russian federation"),
    "RW": ("rwanda",),
    "SA": ("saudi arabia",),
    "SB": ("solomon islands",),
    "SC": ("seychelles",),
    "SD": ("sudan",),
    "SE": ("sweden", "sverige"),
    "SG": ("singapore",),
    "SH": ("saint helena",),
    "SI": ("slovenia",),
    "SJ": ("svalbard and jan mayen", "svalbard"),
    "SK": ("slovakia",),
    "SL": ("sierra leone",),
    "SM": ("san marino",),
    "SN": ("senegal",),
    "SO": ("somalia",),
    "SR": ("suriname",),
    "SS": ("south sudan",),
    "ST": ("sao tome and principe", "sao tome"),
    "SV": ("el salvador",),
    "SX": ("sint maarten",),
    "SY": ("syria",),
    "SZ": ("eswatini", "swaziland"),
    "TC": ("turks and caicos islands", "turks and caicos"),
    "TD": ("chad",),
    "TF": ("french southern territories",),
    "TG": ("togo",),
    "TH": ("thailand",),
    "TJ": ("tajikistan",),
    "TK": ("tokelau",),
    "TL": ("timor-leste", "east timor", "timor leste"),
    "TM": ("turkmenistan",),
    "TN": ("tunisia",),
    "TO": ("tonga",),
    "TR": ("turkey", "turkiye"),
    "TT": ("trinidad and tobago", "trinidad"),
    "TV": ("tuvalu",),
    "TW": ("taiwan",),
    "TZ": ("tanzania",),
    "UA": ("ukraine",),
    "UG": ("uganda",),
    "UM": ("united states minor outlying islands",),
    "US": ("united states", "united states of america", "usa", "us", "america", "new mexico", "new jersey"),
    "UY": ("uruguay",),
    "UZ": ("uzbekistan",),
    "VA": ("vatican city", "vatican", "holy see"),
    "VC": ("saint vincent and the grenadines", "st vincent and the grenadines"),
    "VE": ("venezuela",),
    "VG": ("british virgin islands",),
    "VI": ("us virgin islands", "u.s. virgin islands"),
    "VN": ("vietnam", "viet nam"),
    "VU": ("vanuatu",),
    "WF": ("wallis and futuna",),
    "WS": ("samoa",),
    "XK": ("kosovo",),
    "YE": ("yemen",),
    "YT": ("mayotte",),
    "ZA": ("south africa",),
    "ZM": ("zambia",),
    "ZW": ("zimbabwe",),
}

# Codes the enricher writes that aren't ISO alpha-2 for the intended country.
_CODE_ALIASES: dict[str, str] = {"UK": "GB"}

_EU = frozenset({
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
    "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
})
_EEA = _EU | {"IS", "LI", "NO"}
_EUROPE = _EEA | {
    "GB", "CH", "UA", "MD", "AL", "BA", "ME", "MK", "RS", "XK", "BY",
    "AD", "MC", "SM", "VA", "GI", "IM", "JE", "GG", "FO", "AX",
}
_EASTERN_EUROPE = frozenset({
    "PL", "CZ", "SK", "HU", "RO", "BG", "UA", "MD", "BY", "EE", "LV", "LT",
    "SI", "HR", "BA", "RS", "ME", "MK", "AL", "XK",
})
_NORDICS = frozenset({"SE", "NO", "DK", "FI", "IS"})
_MENA = frozenset({
    "DZ", "BH", "EG", "IR", "IQ", "IL", "JO", "KW", "LB", "LY", "MA", "OM", "PS",
    "QA", "SA", "SY", "TN", "AE", "YE",
})
_AFRICA = frozenset({
    "DZ", "AO", "BJ", "BW", "BF", "BI", "CV", "CM", "CF", "TD", "KM", "CD", "CG", "CI",
    "DJ", "EG", "GQ", "ER", "SZ", "ET", "GA", "GM", "GH", "GN", "GW", "KE", "LS", "LR",
    "LY", "MG", "MW", "ML", "MR", "MU", "MA", "MZ", "NA", "NE", "NG", "RW", "ST", "SN",
    "SC", "SL", "SO", "ZA", "SS", "SD", "TZ", "TG", "TN", "UG", "ZM", "ZW",
    "EH", "RE", "YT", "SH",
})
_NORTH_AFRICA = frozenset({"DZ", "EG", "LY", "MA", "TN", "EH"})
_FRANCOPHONE_AFRICA = frozenset({
    "BJ", "BF", "BI", "CM", "CF", "TD", "KM", "CD", "CG", "CI", "DJ", "GA", "GN", "MG",
    "ML", "MR", "NE", "RW", "SN", "SC", "TG", "DZ", "MA", "TN", "GQ", "RE", "YT",
})
_LATAM = frozenset({
    "MX", "GT", "BZ", "SV", "HN", "NI", "CR", "PA",
    "CO", "VE", "EC", "PE", "BO", "CL", "AR", "UY", "PY", "BR", "GY", "SR", "GF",
    "CU", "DO", "HT", "PR", "JM", "TT", "BS", "BB", "AG", "DM", "GD", "KN", "LC", "VC",
})
_NORTH_AMERICA = frozenset({"US", "CA", "MX"})
_ASIA = frozenset({
    "CN", "JP", "KR", "KP", "MN", "TW", "HK", "MO",
    "IN", "PK", "BD", "LK", "NP", "BT", "MV", "AF",
    "MM", "TH", "VN", "LA", "KH", "MY", "SG", "ID", "PH", "BN", "TL",
    "KZ", "UZ", "TM", "KG", "TJ",
})
_OCEANIA = frozenset({"AU", "NZ", "PG", "FJ", "SB", "VU", "WS", "TO", "KI", "FM", "MH", "PW", "NR", "TV"})

# Group name (normalised: lowercase, '-'/'_' -> space) -> member codes. Keys
# are matched case-insensitively on the job side and as whole words inside a
# user's free text.
REGION_GROUPS: dict[str, frozenset[str]] = {
    "eu": _EU,
    "european union": _EU,
    "eea": _EEA,
    "european economic area": _EEA,
    "europe": _EUROPE,
    "western europe": _EUROPE - _EASTERN_EUROPE,
    "eastern europe": _EASTERN_EUROPE,
    "nordics": _NORDICS,
    "nordic countries": _NORDICS,
    "nordic": _NORDICS,
    "scandinavia": _NORDICS,
    "dach": frozenset({"DE", "AT", "CH"}),
    "benelux": frozenset({"BE", "NL", "LU"}),
    "mena": _MENA,
    "middle east": _MENA,
    "africa": _AFRICA,
    "sub saharan africa": _AFRICA - _NORTH_AFRICA,
    "north africa": _NORTH_AFRICA,
    "francophone africa": _FRANCOPHONE_AFRICA,
    "emea": _EUROPE | _MENA | _AFRICA | {"TR"},
    "latam": _LATAM,
    "latin america": _LATAM,
    "north america": _NORTH_AMERICA,
    "americas": _NORTH_AMERICA | _LATAM,
    # Listed mainly so they claim their span before the "america" -> US alias.
    "south america": frozenset({"CO", "VE", "EC", "PE", "BO", "CL", "AR", "UY", "PY", "BR", "GY", "SR", "GF"}),
    "central america": frozenset({"GT", "BZ", "SV", "HN", "NI", "CR", "PA"}),
    "caribbean": frozenset({"CU", "DO", "HT", "PR", "JM", "TT", "BS", "BB", "AG", "DM", "GD", "KN", "LC", "VC",
                            "AI", "AW", "BQ", "CW", "KY", "MQ", "GP", "MS", "SX", "MF", "BL", "TC", "VG", "VI"}),
    "asia": _ASIA,
    "apac": _ASIA | _OCEANIA,
    "asia pacific": _ASIA | _OCEANIA,
    "oceania": _OCEANIA,
}

# Two-letter job-side codes that this dataset uses for something other than
# the ISO country. Union (not replace) with the ISO country, because the gate
# is biased toward false positives — a wrong guess must only ever widen a match:
#   LA — the spec reads it as Latin America (Shrimp Welfare Project's
#        ["EU","IN","LA"]); that row's location_field says "Southeast Asia",
#        so it may well be Laos. LATAM ∪ {LA} covers both readings.
#   AS — ISO American Samoa, but every 2026-12-04 occurrence is Asia
#        (PETA Asia, SASH "Remote, Asia").
# NA stays Namibia (Youth Impact's ["IN","PH","BW","NA","ZA"] is African).
_JOB_CODE_OVERRIDES: dict[str, frozenset[str]] = {
    "LA": _LATAM | {"LA"},
    "AS": _ASIA | {"AS"},
}


def _normalise(text: str) -> str:
    stripped = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in stripped if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped.lower().replace("’", "'")).strip()


def _dehyphen(text: str) -> str:
    """User-side matching treats '-' as a space, so "Sub-Saharan Africa",
    "Guinea-Bissau" and "Timor-Leste" match their spaced forms."""
    return re.sub(r"\s+", " ", text.replace("-", " ")).strip()


def _group_key(text: str) -> str:
    return re.sub(r"\s+", " ", _normalise(text).replace("-", " ").replace("_", " ")).strip()


# US states for user tokens like "Cambridge, MA" / "California". Users in the
# US often write city + state and never the country, so without this they
# could never pass a US-restricted remote job (318 of 405 remote
# region-restricted jobs include US, 2026-12-04).
#
# Full state names resolve to US like any country alias — EXCEPT "georgia",
# which stays the country GE ("Tbilisi, Georgia"); a US Georgia user is
# covered by the ", GA" suffix rule instead. "new mexico"/"new jersey" were
# already US aliases in COUNTRY_NAMES.
_US_STATE_NAMES: tuple[str, ...] = (
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware",
    "florida", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky", "louisiana",
    "maine", "maryland", "massachusetts", "michigan", "minnesota", "mississippi", "missouri",
    "montana", "nebraska", "nevada", "new hampshire", "new york", "north carolina", "north dakota",
    "ohio", "oklahoma", "oregon", "pennsylvania", "rhode island", "south carolina", "south dakota",
    "tennessee", "texas", "utah", "vermont", "virginia", "washington", "west virginia", "wisconsin",
    "wyoming", "district of columbia",
)

# Postal codes for the trailing ", XX" rule (all 50 + DC).
_US_STATE_CODES = frozenset(
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
    "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split()
)
_TRAILING_STATE = re.compile(r",\s*([a-z]{2})\.?\s*$", re.IGNORECASE)
_WASHINGTON_DC = re.compile(r"\bwashington,?\s*d\.?\s*c\b\.?", re.IGNORECASE)


@lru_cache(maxsize=1)
def _name_index() -> dict[str, frozenset[str]]:
    index: dict[str, set[str]] = {}
    for code, names in COUNTRY_NAMES.items():
        for name in names:
            index.setdefault(name, set()).add(code)
    for name in _US_STATE_NAMES:
        index.setdefault(name, set()).add("US")
    return {name: frozenset(codes) for name, codes in index.items()}


@lru_cache(maxsize=1)
def _user_phrases() -> tuple[re.Pattern, dict[str, frozenset[str]]]:
    """One alternation over every country name and group name, longest first,
    so finditer's non-overlapping scan lets "northern ireland", "papua new
    guinea", "south africa", "new mexico" claim their span before the shorter
    name inside them ("ireland", "guinea", "africa", "mexico") can."""
    phrases: dict[str, frozenset[str]] = {}
    for name, codes in list(_name_index().items()) + list(REGION_GROUPS.items()):
        key = _dehyphen(name)
        phrases[key] = phrases.get(key, frozenset()) | codes
    ordered = sorted(phrases, key=len, reverse=True)
    pattern = re.compile(
        r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in ordered) + r")(?![a-z0-9])"
    )
    return pattern, phrases


def codes_for_region(token: str) -> frozenset[str]:
    """A job's eligible_regions entry -> country codes. Accepts an ISO code
    ("SE"), the UK alias, a group ("EU", "Sub-Saharan Africa", any case), or a
    country name ("Sweden"). Unknown -> empty set (the gate then falls back to
    raw text matching)."""
    if not token or not token.strip():
        return frozenset()
    raw = token.strip()
    upper = raw.upper()
    if upper in _JOB_CODE_OVERRIDES:
        return _JOB_CODE_OVERRIDES[upper]
    upper = _CODE_ALIASES.get(upper, upper)
    if upper in COUNTRY_NAMES:
        return frozenset({upper})
    key = _group_key(raw)
    if key in REGION_GROUPS:
        return REGION_GROUPS[key]
    return _name_index().get(_normalise(raw), frozenset())


def codes_for_user_token(token: str) -> frozenset[str]:
    """A user's free-text location token -> country codes, from every country
    name/alias, US state name and group name found in it as whole words
    ("Sundsvall, Sweden" -> {SE}; "Europe" -> the EUROPE set; "California"
    -> {US}). City-only tokens -> empty set.

    US-state suffix rule: if NOTHING resolved from the token above, a token
    ending in ", <US state postal code>" (50 states + DC) or containing
    "Washington DC"/"Washington, D.C." resolves to {US}. Only as a last
    resort, so an explicit country always wins: "Toronto, CA, Canada" -> {CA},
    "Mumbai, IN, India" -> {IN}, while "San Francisco, CA" -> {US}.
    Known consequence, accepted: "Berlin, DE" also reads as Delaware -> {US}
    (a bare ", DE" is indistinguishable from the state). The gate is biased
    toward false positives, and "Berlin" alone resolves to nothing, so this
    only ever adds US-restricted jobs, never removes any.
    """
    if not token:
        return frozenset()
    pattern, phrases = _user_phrases()
    codes: set[str] = set()
    for m in pattern.finditer(_dehyphen(_normalise(token))):
        codes |= phrases[m.group(0)]
    if not codes:
        trailing = _TRAILING_STATE.search(token.strip())
        if (trailing and trailing.group(1).upper() in _US_STATE_CODES) or _WASHINGTON_DC.search(token):
            codes.add("US")
    return frozenset(codes)
