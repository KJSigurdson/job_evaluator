"""Career paths a user picked in Goals (path_preferences_current) as profile text.

The tables come from the front-end repo (mindful-match-tool,
supabase/migrations/20261231090000_path_preferences.sql): append-only rows, a
view with the newest one per user. wanted holds at most three ids, not_for_me
any number. A path is a TYPE OF WORK; causes live in cause_preferences.

PATHS mirrors PATHS in the front end's src/lib/pathQuiz.ts (ids are also
checked by the table). Its text reaches the profile embedding and hash, so
changing a label or description re-embeds and rescores every user with paths.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

# id -> (label, description), in display order.
PATHS: dict[str, tuple[str, str]] = {
    "research": ("Research", "find out what's true or what works, in science, social science or policy"),
    "operations": ("Operations, finance & HR", "keep an organisation running, from budgets and hiring to systems and logistics"),
    "technology": ("Technology & product", "build software, hardware or products"),
    "policy": ("Policy, law & advocacy", "change the rules through laws, regulation or campaigns"),
    "delivery": ("Programmes & frontline work", "run projects on the ground or give care directly, including health work and animal care"),
    "communications": ("Communications & media", "reach people through writing, media, marketing or journalism"),
    "data": ("Data & impact measurement", "use data to show what's working, including monitoring, evaluation and learning"),
    "fundraising": ("Fundraising & partnerships", "bring in money and allies"),
    "leadership": ("Founding & leading organisations", "start an organisation or run one, for example as founder, director or chief of staff"),
    "community": ("Community, training & events", "bring people together and help them grow through teaching, events or mentoring"),
    "grantmaking": ("Grantmaking", "decide which projects and organisations get funded"),
}


def _known(ids) -> list[str]:
    """Known ids in PATHS order, so the order of clicks never changes the text
    (and with it the profile hash)."""
    picked = set(ids or [])
    unknown = picked - PATHS.keys()
    if unknown:
        log.warning("path_preferences: ignoring unknown path id(s) %s", sorted(unknown))
    return [path for path in PATHS if path in picked]


def _describe(ids: list[str]) -> str:
    return "; ".join(f"{PATHS[path][0]} ({PATHS[path][1]})" for path in ids)


def path_profile_fields(row: dict | None) -> dict:
    """Extra profile keys for one path_preferences_current row. EMPTY when the
    user picked nothing: no key at all, so the prompts, embedding text and hash
    of users without paths stay byte-identical to before."""
    if not row:
        return {}
    fields = {}
    wanted, not_for_me = _known(row.get("wanted")), _known(row.get("not_for_me"))
    if wanted:
        fields["career_paths_wanted"] = _describe(wanted)
    if not_for_me:
        fields["career_paths_not_for_me"] = _describe(not_for_me)
    return fields


def has_paths(profile: dict) -> bool:
    return bool(profile.get("career_paths_wanted") or profile.get("career_paths_not_for_me"))
