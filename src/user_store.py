"""Fetch users from Supabase and build the profile/rubric dicts gate.py, scoring.py,
and enrich.py expect (they take plain dicts — previously loaded from profile.yaml /
rubric.yaml, now built from `profiles` + `scoring_weights` rows, enriched with
structured CV rows where available: onboarding's `user_experience` /
`user_education`, and the legacy `experiences` / `experience_achievements`).

Cause priorities: `cause_preferences_current` (latest ranked, weighted
cause_preferences row per user; labels from `cause_catalog`) is the source of
truth ONLY for users who actively set priorities (source 'manual' or 'quiz').
A 'migrated' row (the 2026-12-06 backfill) or no row keeps the LEGACY text
from profiles.cause_areas / cause_areas_other (then free-text
profiles.cause_priorities) — byte-identical to before, so those users are not
re-embedded or re-scored; migrated rows are read only by the UI editor.
UserContext.apply_cause_rules carries the choice. Nothing here writes any of
these.

A user is only processed if they have BOTH a `profiles` row and a `scoring_weights`
row — scoring is impossible without weights, so a profile with no weights row is
skipped (logged, not fatal). A user whose stored gate config (location_rule/
seniority_rule) is present but fails to parse is ALSO excluded — see
GateConfigError and fetch_users' docstring — since a broken gate config falling
back to {} would silently pass every posting for that user while looking healthy.
"""
from __future__ import annotations

import json
import logging

from src.career_paths import path_profile_fields
from src.schemas import ExcludedUser, UserContext
from src.supabase_client import fetch_all, fetch_all_in

log = logging.getLogger(__name__)


class GateConfigError(Exception):
    """Raised by _parse_rule() when a user's stored location_rule/seniority_rule is
    PRESENT but malformed — not the same as an absent/empty value (None, or an
    empty/whitespace string), which is a legitimate "constraint unstated" case and
    stays permissive (an empty dict, per gate.py's bias-toward-false-positives
    design). A malformed non-empty value is different: silently falling back to {}
    there would make a broken gate config indistinguishable from an intentionally
    unrestricted one — every posting would pass the gate for that user while the
    run looked completely healthy. fetch_users() catches this, excludes the
    affected user from the run entirely, and logs an end-of-run summary."""

    def __init__(self, user_id, field, raw_value, reason):
        self.user_id = user_id
        self.field = field
        self.raw_value = raw_value
        self.reason = reason
        super().__init__(f"user {user_id}: {field} is malformed ({reason}): {raw_value!r}")

_WORK_KINDS = ("work", "education", "extracurricular", "publication")
_SKILL_KINDS = ("skill", "software_skill", "language")

_EXPERIENCE_HEADERS = {
    "work": "Work", "education": "Education", "extracurricular": "Extracurricular",
    "publication": "Publications & Writing",
}
_SKILL_HEADERS = {"skill": "Skills", "software_skill": "Software", "language": "Languages"}

_DIMENSIONS = (
    "cause_mission_fit",
    "role_function_fit",
    "location_compatibility",
    "seniority_match",
    "comp_adequacy",
    "values_alignment",
    "skill_growth",
)

# Static prompt text for each dimension — shared across all users' Tier 1 LLM calls.
# Deliberately user-agnostic (unlike the old single-user rubric.yaml, which hardcoded
# Sweden-specific phrasing); per-user weighting comes from scoring_weights, per-user
# constraints from the profile itself.
_DIMENSION_DESCRIPTIONS = {
    "cause_mission_fit": "Alignment with the candidate's EA-aligned cause priorities.",
    "role_function_fit": "Match on job function to the candidate's skills and career goals.",
    "location_compatibility": "Remote/hybrid/on-site compatibility with the candidate's location constraints.",
    "seniority_match": "Role seniority consistent with the candidate's experience level.",
    "comp_adequacy": "Compensation adequacy relative to the candidate's stated comp needs.",
    "values_alignment": "Org culture and mission alignment with the candidate's values.",
    "skill_growth": "Opportunity to close the candidate's acknowledged skill gaps.",
}


def _parse_rule(value, *, user_id=None, field=None) -> dict:
    """Parse a scoring_weights rule column (location_rule / seniority_rule) into a dict.

    These are `text` columns holding JSON — PostgREST returns them as plain strings, not
    parsed objects. gate.py calls `.get()` on the parsed result, so an unparsed string
    crashes with AttributeError. An empty dict is the correct permissive default for a
    genuinely UNSTATED constraint (None, or an empty/whitespace string) — the gate
    treats unstated/empty constraints as a pass (see gate._check_location/_check_seniority).

    A value that IS present but fails to parse (invalid JSON, or valid JSON that isn't
    an object) is a different case: that's malformed data, not an unstated constraint,
    and raises GateConfigError rather than silently degrading to the same permissive
    {} — see GateConfigError's docstring for why silently swallowing this would be
    worse than raising. Logged at ERROR (not the old WARNING) with the user_id and raw
    stored value, since this is now a run-affecting condition, not just a data quirk.

    One deliberate exception: the JSON literal `null` (the four-character string
    "null", not a missing/None value) parses to Python None, not a dict — but it's a
    conventional way to explicitly encode "no rule configured" into a JSON-typed text
    column, not corrupted data, so it stays in the permissive-{} bucket alongside a
    real None and an empty string, rather than raising.
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            log.error(
                "scoring_weights for user %s: %s is not valid JSON — excluding user from "
                "this run: %r",
                user_id, field, value,
            )
            raise GateConfigError(user_id, field, value, f"invalid JSON: {exc}") from exc
        if parsed is None:
            return {}  # JSON literal `null` — conventional "unset", not malformed
        if not isinstance(parsed, dict):
            log.error(
                "scoring_weights for user %s: %s parsed to non-object JSON — excluding "
                "user from this run: %r",
                user_id, field, value,
            )
            raise GateConfigError(user_id, field, value, "parsed to non-object JSON")
        return parsed
    log.error(
        "scoring_weights for user %s: %s has unexpected type %s — excluding user from "
        "this run: %r",
        user_id, field, type(value).__name__, value,
    )
    raise GateConfigError(user_id, field, value, f"unexpected type {type(value).__name__}")


def fetch_users(
    client, only_user_id: str | None = None,
) -> tuple[list[UserContext], list[ExcludedUser]]:
    """Fetch every user with a profile row and matching scoring_weights row.

    only_user_id — scope every per-user query (profiles, scoring_weights,
    experiences, experience_achievements, user_experience, user_education,
    cause_preferences_current, path_preferences_current) to a single user, for a one-off single-user run.
    cause_catalog (static labels) is always read whole. When
    set, that user is fetched regardless of archived_at — an explicit request
    overrides archived status, the same way only_user_id already overrides every
    other cron default.

    On the daily-cron path (only_user_id=None), profiles rows with a non-null
    archived_at are excluded at the query level (not filtered in Python afterward):
    archived users must not spend gate/scoring cycles, and filtering at source also
    keeps _fetch_experiences from pulling data for a user who's about to be dropped
    anyway.

    Returns (users, excluded) — excluded lists every user dropped because their
    stored location_rule/seniority_rule failed to parse (see GateConfigError). This
    is a data-integrity problem, not a normal skip, so it's surfaced separately from
    the quieter "no scoring_weights row" skip (which stays a warning-only, no-entry
    case) so callers can log a run-level summary and — for --only-user-id — raise a
    clear error instead of the generic "no row found" message.
    """
    profiles_query = client.table("profiles").select("*")
    weights_query = client.table("scoring_weights").select("*")
    if only_user_id is not None:
        profiles_query = profiles_query.eq("user_id", only_user_id)
        weights_query = weights_query.eq("user_id", only_user_id)
    else:
        profiles_query = profiles_query.is_("archived_at", "null")

    profile_rows = profiles_query.execute().data or []
    weights_rows = weights_query.execute().data or []
    weights_by_user = {row["user_id"]: row for row in weights_rows}

    processed_ids = [prow["user_id"] for prow in profile_rows if prow["user_id"] in weights_by_user]
    experiences_by_user, achievements_by_experience = _fetch_experiences(client, processed_ids, only_user_id)
    work_by_user = _fetch_rows_by_user(client, "user_experience", processed_ids, only_user_id)
    education_by_user = _fetch_rows_by_user(client, "user_education", processed_ids, only_user_id)
    cause_prefs_by_user, cause_labels = _fetch_cause_preferences(client, only_user_id)
    path_prefs_by_user = _fetch_path_preferences(client, only_user_id)

    users: list[UserContext] = []
    excluded: list[ExcludedUser] = []
    for prow in profile_rows:
        uid = prow["user_id"]
        wrow = weights_by_user.get(uid)
        if wrow is None:
            log.warning("Skipping user %s: profile row with no scoring_weights row", uid)
            continue
        try:
            profile = _build_profile(
                prow, wrow,
                experiences_by_user.get(uid, []),
                achievements_by_experience,
                user_experience=work_by_user.get(uid, []),
                user_education=education_by_user.get(uid, []),
                cause_preference=cause_prefs_by_user.get(uid),
                cause_labels=cause_labels,
                path_preference=path_prefs_by_user.get(uid),
            )
        except GateConfigError as exc:
            excluded.append(ExcludedUser(user_id=exc.user_id, field=exc.field, reason=exc.reason))
            continue
        has_cv = _has_cv(prow, experiences_by_user.get(uid, []), work_by_user.get(uid, []), profile)
        users.append(UserContext(
            user_id=uid, profile=profile, rubric=_build_rubric(wrow), has_cv=has_cv,
            apply_cause_rules=_uses_cause_preferences(cause_prefs_by_user.get(uid)),
        ))

    log.info("Loaded %d user(s) with profile + weights", len(users))
    if excluded:
        log.error(
            "Excluded %d user(s) from this run due to malformed gate config: %s",
            len(excluded),
            ", ".join(f"{e.user_id} ({e.field}: {e.reason})" for e in excluded),
        )
    return users, excluded


def _fetch_experiences(
    client,
    user_ids: list[str],
    only_user_id: str | None = None,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Bulk-fetch `experiences` + `experience_achievements` for *user_ids*, grouped in
    memory — one query per table, not one per user. When *only_user_id* is set, both
    queries are scoped to that single user (.eq) rather than the bulk (.in_) filter."""
    if not user_ids:
        return {}, {}

    if only_user_id is not None:
        experience_rows = client.table("experiences").select("*").eq("user_id", only_user_id).execute().data or []
        achievement_rows = client.table("experience_achievements").select("*").eq("user_id", only_user_id).execute().data or []
    else:
        # user_ids grows with every registered user — chunk the .in_() via
        # fetch_all_in rather than one request per table with every id (see
        # src.supabase_client._IN_FILTER_CHUNK_SIZE).
        experience_rows = fetch_all_in(client.table("experiences"), "user_id", user_ids)
        achievement_rows = fetch_all_in(client.table("experience_achievements"), "user_id", user_ids)

    experiences_by_user: dict[str, list[dict]] = {}
    for row in experience_rows:
        experiences_by_user.setdefault(row["user_id"], []).append(row)

    achievements_by_experience: dict[str, list[dict]] = {}
    for row in achievement_rows:
        achievements_by_experience.setdefault(row["experience_id"], []).append(row)
    for rows in achievements_by_experience.values():
        rows.sort(key=lambda r: r.get("sort_order", 0))

    return experiences_by_user, achievements_by_experience


def _fetch_rows_by_user(
    client, table: str, user_ids: list[str], only_user_id: str | None = None,
) -> dict[str, list[dict]]:
    """Bulk-fetch one per-user table (`user_experience` / `user_education` —
    onboarding's structured CV rows) grouped by user_id. Same scoping as
    _fetch_experiences: .eq for a single-user run, chunked fetch_all_in otherwise."""
    if not user_ids:
        return {}
    if only_user_id is not None:
        rows = client.table(table).select("*").eq("user_id", only_user_id).execute().data or []
    else:
        rows = fetch_all_in(client.table(table), "user_id", user_ids)
    by_user: dict[str, list[dict]] = {}
    for row in rows:
        by_user.setdefault(row["user_id"], []).append(row)
    return by_user


def _fetch_cause_preferences(
    client, only_user_id: str | None = None,
) -> tuple[dict[str, dict], dict[str, str]]:
    """(cause_preferences_current rows by user_id, cause_catalog id -> label).

    The view holds one row per user, so it grows with registered users — read
    through fetch_all (paginated), scoped by .eq for a single-user run. The
    label dict is built in cause_catalog.sort_order order; _render_cause_
    preferences uses that insertion order as its final tie-break."""
    query = client.table("cause_preferences_current").select("*")
    if only_user_id is not None:
        query = query.eq("user_id", only_user_id)
    pref_rows = fetch_all(query.order("user_id"))
    catalog_rows = client.table("cause_catalog").select("*").execute().data or []
    catalog_rows = sorted(catalog_rows, key=lambda r: (r.get("sort_order") is None, r.get("sort_order") or 0))
    labels = {row["id"]: row.get("label") or row["id"] for row in catalog_rows}
    _attach_rather_not(client, pref_rows)
    return {row["user_id"]: row for row in pref_rows}, labels


def _attach_rather_not(client, pref_rows: list[dict]) -> None:
    """Sets row["rather_not"] on quiz rows: the causes the user answered
    "Rather not" to in the Cause Compass (cause_compass_runs.motivation). The
    saved ranking only shows them as low-ranked causes, which Tier 1 read as a
    weak preference FOR them. Manual and migrated rows have no such answer. A
    failed read raises, like the path read: carrying on without the answers
    would silently rescore those users."""
    quiz_rows = [r for r in pref_rows if r.get("source") == "quiz" and r.get("quiz_run_id")]
    if not quiz_rows:
        return
    runs = fetch_all_in(client.table("cause_compass_runs"), "id", sorted({r["quiz_run_id"] for r in quiz_rows}))
    motivation = {run["id"]: run.get("motivation") or {} for run in runs}
    for row in quiz_rows:
        answers = motivation.get(row["quiz_run_id"], {})
        row["rather_not"] = [cause for cause, answer in answers.items() if answer == "rather"]


def _fetch_path_preferences(client, only_user_id: str | None = None) -> dict[str, dict]:
    """path_preferences_current rows (career paths, src/career_paths.py) by user_id.
    One row per user, paginated like _fetch_cause_preferences. A failed read
    raises: treating it as "no paths" would silently rescore those users."""
    query = client.table("path_preferences_current").select("*")
    if only_user_id is not None:
        query = query.eq("user_id", only_user_id)
    return {row["user_id"]: row for row in fetch_all(query.order("user_id"))}


# cause_preferences sources that mean "the user actively set priorities".
_ACTIVE_CAUSE_SOURCES = frozenset({"manual", "quiz"})


def _uses_cause_preferences(pref_row: dict | None) -> bool:
    """True iff this current row should drive cause_priorities + the Tier 1
    CAUSE PRIORITIES paragraph: a manual or quiz row. A 'migrated' row (or
    none) keeps the legacy text and the pre-change prompt."""
    return pref_row is not None and pref_row.get("source") in _ACTIVE_CAUSE_SOURCES


def _has_cv(prow: dict, experiences: list[dict], user_experience: list[dict], profile: dict) -> bool:
    """Matching eligibility: work experience from ANY source (user_experience
    rows, legacy `experiences` work rows, non-empty free-text profiles.experience)
    OR non-empty resolved skills. Causes/education/goals alone don't qualify —
    a causes-only embedding produces weak first matches, and the frontend tells
    no-CV users they aren't matching yet. Embedding is unaffected; only
    pipeline_v2's matching step skips (reason "no_cv")."""
    if user_experience:
        return True
    if any(row.get("kind") == "work" for row in experiences):
        return True
    return _non_empty(prow.get("experience")) or _non_empty(profile.get("skills"))


def _non_empty(value) -> bool:
    """Whitespace-only strings and empty/blank lists count as empty."""
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return any(_non_empty(v) for v in value)
    return bool(value)


def _build_profile(
    prow: dict,
    wrow: dict,
    experiences: list[dict] = (),
    achievements_by_experience: dict[str, list[dict]] | None = None,
    *,
    user_experience: list[dict] = (),
    user_education: list[dict] = (),
    cause_preference: dict | None = None,
    cause_labels: dict[str, str] | None = None,
    path_preference: dict | None = None,
) -> dict:
    """Map `profiles` + `scoring_weights` (+ `experiences`/`experience_achievements`)
    rows onto the shape gate.py / scoring.py / enrich.py expect.

    gate.py reads profile["hard_constraints"]["location"] as
    {accept_fully_remote, accept_sweden_hybrid, accept_onsite_locations} — that's the
    shape scoring_weights.location_rule holds (the gate's structured pass/fail config).
    This structured rule is also the only location-preference context reaching the LLM
    prompts: it rides the wholesale profile dict dump in scoring.py/enrich.py, so
    profiles.location_constraints (a free-text field the frontend no longer writes) is
    not read here — it would be redundant with hard_constraints["location"]. Same split
    for seniority: scoring_weights.seniority_rule is the structured rule
    gate._check_seniority reads — {accept_levels: [...]}, a subset of
    intern/junior/mid/senior/director — while profiles.seniority_level remains
    descriptive LLM context, not consumed by the gate.

    location_rule/seniority_rule are `text` columns holding JSON — PostgREST returns
    them as plain strings, not parsed objects — so both are run through _parse_rule()
    before being handed to gate.py, which calls .get() on them and would otherwise
    crash on a raw string.

    "experience_inventory" is assembled PER SECTION (see _render_experience_text):
    Work = user_experience rows, else legacy `experiences` work rows (with
    achievements); Education = user_education rows, else `experiences` education
    rows; Extracurricular and Publications = always `experiences` (onboarding's
    tables have no equivalent). Only if every section is empty does it fall back
    to free-text profiles.experience. "skills" prefers `experiences` skill-kind
    rows, else free-text profiles.skills (onboarding writes the latter).

    "cause_priorities" (key name kept — profile_embed, Tier 1 and Tier 2 all
    consume it) has this precedence:
      1. a cause_preferences_current row with source 'manual' or 'quiz'
         (cause_preference), rendered by _render_cause_preferences as a ranked
         list with weight shares and a "Never:" line;
      2. a 'migrated' row, or no row -> LEGACY profiles.cause_areas slugs
         rendered as labels, "other" replaced by "Other: {cause_areas_other}"
         (_render_causes) — byte-identical to the pre-cause_preferences text;
      3. both empty -> the legacy free-text profiles.cause_priorities.
    fetch_users sets UserContext.apply_cause_rules to match case 1.

    "career_paths_wanted" / "career_paths_not_for_me" (src/career_paths.py) exist
    ONLY for users who picked paths in Goals; Tier 1 adds its CAREER PATHS
    paragraph when either is present.

    "email_on_match" is the opt-in flag pipeline.py checks before sending a match-
    digest email (src/notify.py) — normalised to a strict bool so a missing/null
    column defaults to no email, not an error.

    "opportunity_types" (profiles.opportunity_types, text[], PostingType vocabulary,
    null = unanswered) and "open_to_part_time" (profiles.open_to_part_time, boolean,
    nullable) are passed through unparsed — both are native Postgres array/boolean
    columns, PostgREST already returns them as a plain Python list/bool (or None),
    unlike location_rule/seniority_rule's text-holding-JSON columns above, which
    need _parse_rule(). gate_v2.check() reads profile["opportunity_types"] directly
    (a top-level profile key, NOT nested under hard_constraints — see gate_v2.py's
    own docstring for why) to replace its global posting_type exclusion with this
    user's explicit allow-list when they've answered; open_to_part_time isn't read
    by the gate at all yet, only carried through as LLM context (same category as
    career_goals: reaches Tier 1/Tier 2 via the wholesale profile dict dump, not
    consumed structurally).
    """
    achievements_by_experience = achievements_by_experience or {}
    experience_text = _render_experience_text(
        experiences, achievements_by_experience,
        user_experience=user_experience, user_education=user_education,
    )
    skills_text = _render_skills_text(experiences)
    uses_cause_preferences = _uses_cause_preferences(cause_preference)
    rather_not = _render_causes_rather_not(cause_preference, cause_labels or {}) if uses_cause_preferences else None

    return {
        "location": prow.get("location"),
        "seniority_level": prow.get("seniority_level"),
        "comp_needs": prow.get("comp_needs"),
        "cause_priorities": (
            _render_cause_preferences(cause_preference, cause_labels or {})
            if uses_cause_preferences else _render_causes(prow)
        ),
        # Key only when there is one, so everyone else's prompt and hash stay byte-identical.
        **({"causes_rather_not": rather_not} if rather_not else {}),
        "values_notes": prow.get("values_notes"),
        "career_goals": prow.get("career_goals"),
        **path_profile_fields(path_preference),
        "email_on_match": bool(prow.get("email_on_match")),
        "skills": skills_text if skills_text is not None else prow.get("skills"),
        "experience_inventory": experience_text if experience_text is not None else prow.get("experience"),
        "opportunity_types": prow.get("opportunity_types"),
        "open_to_part_time": prow.get("open_to_part_time"),
        "hard_constraints": {
            "location": _parse_rule(wrow.get("location_rule"), user_id=wrow.get("user_id"), field="location_rule"),
            "seniority": _parse_rule(wrow.get("seniority_rule"), user_id=wrow.get("user_id"), field="seniority_rule"),
        },
    }


def _format_experience_entry(row: dict) -> str:
    title = row["title"]
    org = row.get("organization")
    start = row.get("start_date")
    end = row.get("end_date") or "Present"
    header = f"{title} — {org}" if org else title
    return f"{header} ({start}–{end})"


def _format_publication_entry(row: dict) -> str:
    """A publication is a point in time, not a range — venue (organization) and a
    single date, no end_date/"Present"."""
    title = row["title"]
    venue = row.get("organization")
    date = row.get("start_date")
    header = f"{title} — {venue}" if venue else title
    return f"{header} ({date})"


def _sort_key(row: dict):
    return row.get("sort_order") or 0


def _date_range(start, end) -> str:
    """" (start–end)" for onboarding's text date columns; "" when both are
    missing (never "(None–Present)"). A null end with a known start = current."""
    if not start and not end:
        return ""
    return f" ({start or '?'}–{end or 'Present'})"


def _render_legacy_section(
    kind: str, rows: list[dict], achievements_by_experience: dict[str, list[dict]],
) -> str | None:
    """One `experiences` kind-group as a section (header + entries by sort_order,
    achievements and notes indented underneath). None if no rows."""
    entries = sorted(rows, key=_sort_key)
    if not entries:
        return None
    lines = [f"{_EXPERIENCE_HEADERS[kind]}:"]
    for entry in entries:
        entry_line = _format_publication_entry(entry) if kind == "publication" else _format_experience_entry(entry)
        lines.append(f"- {entry_line}")
        for achievement in achievements_by_experience.get(entry["id"], []):
            lines.append(f"  * {achievement['description']}")
        if entry.get("notes"):
            lines.append(f"  {entry['notes']}")
    return "\n".join(lines)


def _render_user_experience_section(rows: list[dict]) -> str | None:
    """`user_experience` rows (onboarding) as the Work section — same entry
    shape as the legacy work rows, with `description` in place of achievements."""
    entries = sorted(rows, key=_sort_key)
    if not entries:
        return None
    lines = [f"{_EXPERIENCE_HEADERS['work']}:"]
    for entry in entries:
        title = (entry.get("title") or "").strip()
        org = (entry.get("organization") or "").strip()
        header = f"{title} — {org}" if title and org else (title or org)
        lines.append(f"- {header}{_date_range(entry.get('start_date'), entry.get('end_date'))}")
        description = (entry.get("description") or "").strip()
        if description:
            lines.append(f"  {description}")
    return "\n".join(lines)


def _render_user_education_section(rows: list[dict]) -> str | None:
    """`user_education` rows (onboarding) as the Education section:
    "- {degree}, {field} — {institution} ({start_year}–{end_year})"."""
    entries = sorted(rows, key=_sort_key)
    if not entries:
        return None
    lines = [f"{_EXPERIENCE_HEADERS['education']}:"]
    for entry in entries:
        qualification = ", ".join(
            part.strip() for part in (entry.get("degree"), entry.get("field")) if part and part.strip()
        )
        institution = (entry.get("institution") or "").strip()
        header = f"{qualification} — {institution}" if qualification and institution else (qualification or institution)
        lines.append(f"- {header}{_date_range(entry.get('start_year'), entry.get('end_year'))}")
    return "\n".join(lines)


def _render_experience_text(
    experiences: list[dict],
    achievements_by_experience: dict[str, list[dict]],
    *,
    user_experience: list[dict] = (),
    user_education: list[dict] = (),
) -> str | None:
    """experience_inventory, assembled per section in fixed order:
      Work            — user_experience rows, else `experiences` work rows
      Education       — user_education rows, else `experiences` education rows
      Extracurricular — `experiences` only (no onboarding equivalent)
      Publications    — `experiences` only (no onboarding equivalent)
    Precedence is per section, not per user: a user with onboarding work rows
    still keeps their legacy publications. Returns None if every section is
    empty (triggers the free-text profiles.experience fallback).
    """
    by_kind: dict[str, list[dict]] = {}
    for row in experiences:
        if row["kind"] in _WORK_KINDS:
            by_kind.setdefault(row["kind"], []).append(row)

    sections = [
        _render_user_experience_section(user_experience)
        or _render_legacy_section("work", by_kind.get("work", []), achievements_by_experience),
        _render_user_education_section(user_education)
        or _render_legacy_section("education", by_kind.get("education", []), achievements_by_experience),
        _render_legacy_section("extracurricular", by_kind.get("extracurricular", []), achievements_by_experience),
        _render_legacy_section("publication", by_kind.get("publication", []), achievements_by_experience),
    ]
    sections = [s for s in sections if s]
    return "\n\n".join(sections) if sections else None


# profiles.cause_areas slugs (onboarding) -> labels for the embedding/prompts.
# An unknown slug still renders (underscores -> spaces, capitalised) rather
# than being dropped, so a new frontend option never silently disappears.
_CAUSE_AREA_LABELS = {
    "global_health": "Global health",
    "ai_safety": "AI safety",
    "animal_welfare": "Animal welfare",
    "biosecurity": "Biosecurity",
}


def _render_causes(prow: dict) -> str | None:
    """profiles.cause_areas (+ cause_areas_other) as one line, e.g.
    "Global health, AI safety, Other: climate adaptation"; the "other" slug is
    replaced by the free-text answer (dropped if that's empty). Falls back to
    the legacy free-text profiles.cause_priorities when both are empty."""
    labels = [
        _CAUSE_AREA_LABELS.get(slug, slug.replace("_", " ").strip().capitalize())
        for slug in (prow.get("cause_areas") or [])
        if slug and slug != "other"
    ]
    other = (prow.get("cause_areas_other") or "").strip()
    if other:
        labels.append(f"Other: {other}")
    if labels:
        return ", ".join(labels)
    return prow.get("cause_priorities")


_CAUSE_PREFERENCES_HEADER = "Ranked cause priorities (share of weight; equal numbers are ties):"
_CAUSE_NEUTRAL_PREFIX = "Not asked about yet (neutral): "


def _cause_label(cause: str, catalog_labels: dict[str, str], other_label: str | None) -> str:
    if cause == "other":
        # Free text: collapse newlines/runs of whitespace so a multi-line
        # answer can't break the one-cause-per-line format.
        other = " ".join((other_label or "").split())
        return f"Other: {other}" if other else "Other"
    if cause in catalog_labels:
        return catalog_labels[cause]
    return cause.replace("_", " ").strip().capitalize()


def _largest_remainder_percentages(weights: list[float]) -> list[int]:
    """Whole percentages summing to exactly 100 (largest-remainder method),
    proportional to *weights* (normalised, so a sum slightly off 1 is fine).
    Leftover points go to the largest fractional parts; ties go to the
    earlier entry. All-zero/negative weights -> equal shares."""
    if not weights:
        return []
    clean = [max(float(w or 0), 0.0) for w in weights]
    total = sum(clean)
    if total <= 0:
        clean, total = [1.0] * len(weights), float(len(weights))
    exact = [w / total * 100 for w in clean]
    floors = [int(x) for x in exact]
    leftover = 100 - sum(floors)
    order = sorted(range(len(exact)), key=lambda i: (-(exact[i] - floors[i]), i))
    for i in order[:leftover]:
        floors[i] += 1
    return floors


def _render_cause_preferences(pref_row: dict, catalog_labels: dict[str, str]) -> str:
    """A cause_preferences_current row as the cause_priorities text, e.g.

        Ranked cause priorities (share of weight; equal numbers are ties):
        1. Global health & development (50%)
        1. Mental health & wellbeing (50%)
        2. Animal welfare (17%)
        Not asked about yet (neutral): Climate change, EA community building
        Never: AI safety & governance, Nuclear security

    ranking = [{cause, rank, weight}]: weighted items (weight > 0) are the
    ranked lines, sorted by rank, then weight desc, then cause_catalog
    sort_order (catalog_labels' insertion order); their ranks are renumbered
    densely (1, 2, 3 … ties share a number) and their percentages are whole
    numbers summing to exactly 100 (largest remainder). Weight-0 items are
    NOT ranked lines: they go on one "Not asked about yet (neutral):" line
    (catalog order) after the ranked lines — for any source, though only
    migrated rows produce them (the causes added after the user signed up).
    "other" renders as "Other: {other_label}" (whitespace collapsed). The
    neutral and "Never:" (excluded, catalog order) lines are omitted when
    empty; migrated rows never have a "Never:" line. Causes in "rather_not"
    (quiz rows, _attach_rather_not) are left out here and the other percentages
    add up to 100 without them; see _render_causes_rather_not."""
    order = {cause: i for i, cause in enumerate(catalog_labels)}
    other_label = pref_row.get("other_label")
    rather_not = set(pref_row.get("rather_not") or [])
    items = [e for e in (pref_row.get("ranking") or [])
             if isinstance(e, dict) and e.get("cause") and e["cause"] not in rather_not]
    entries = [e for e in items if float(e.get("weight") or 0) > 0]
    neutral = sorted(
        {e["cause"] for e in items if float(e.get("weight") or 0) <= 0},
        key=lambda c: (order.get(c, len(order)), c),
    )
    entries.sort(key=lambda e: (
        e.get("rank") if e.get("rank") is not None else float("inf"),
        -float(e.get("weight") or 0),
        order.get(e["cause"], len(order)),
        e["cause"],
    ))
    pcts = _largest_remainder_percentages([e.get("weight") for e in entries])
    dense_rank = {r: i for i, r in enumerate(sorted({e.get("rank") for e in entries},
                                                    key=lambda r: (r is None, r or 0)), start=1)}
    lines = [_CAUSE_PREFERENCES_HEADER] if entries else []
    for entry, pct in zip(entries, pcts):
        label = _cause_label(entry["cause"], catalog_labels, other_label)
        lines.append(f"{dense_rank[entry.get('rank')]}. {label} ({pct}%)")
    if neutral:
        lines.append(_CAUSE_NEUTRAL_PREFIX + ", ".join(_cause_label(c, catalog_labels, other_label) for c in neutral))
    excluded = sorted(
        (c for c in (pref_row.get("excluded") or []) if c),
        key=lambda c: (order.get(c, len(order)), c),
    )
    if excluded:
        lines.append("Never: " + ", ".join(_cause_label(c, catalog_labels, other_label) for c in excluded))
    return "\n".join(lines)


def _render_causes_rather_not(pref_row: dict, catalog_labels: dict[str, str]) -> str | None:
    """profile["causes_rather_not"], e.g. "AI safety & governance, Nuclear
    security" (catalog order), or None. "Never" wins if a cause is in both."""
    order = {cause: i for i, cause in enumerate(catalog_labels)}
    causes = set(pref_row.get("rather_not") or []) - set(pref_row.get("excluded") or [])
    return ", ".join(
        _cause_label(c, catalog_labels, pref_row.get("other_label"))
        for c in sorted(causes, key=lambda c: (order.get(c, len(order)), c))
    ) or None


def _render_skills_text(experiences: list[dict]) -> str | None:
    """Render `skill`/`software_skill`/`language` experiences rows into readable text,
    grouped under fixed headers in a fixed order, entries ordered by sort_order.
    Returns None if the user has no rows of these kinds (triggers the free-text fallback).
    """
    by_kind: dict[str, list[dict]] = {}
    for row in experiences:
        if row["kind"] in _SKILL_KINDS:
            by_kind.setdefault(row["kind"], []).append(row)
    if not by_kind:
        return None

    sections: list[str] = []
    for kind in _SKILL_KINDS:
        entries = sorted(by_kind.get(kind, []), key=lambda r: r.get("sort_order", 0))
        if not entries:
            continue
        lines = [f"{_SKILL_HEADERS[kind]}:"]
        for entry in entries:
            lines.append(f"- {entry['title']} ({entry.get('proficiency')})")
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


def _build_rubric(row: dict) -> dict:
    """Map a `scoring_weights` row onto the shape scoring.py expects."""
    weight_sum = sum(float(row[dim]) for dim in _DIMENSIONS)
    if abs(weight_sum - 1.0) > 0.01:
        log.warning(
            "scoring_weights for user %s: dimension weights sum to %.3f, expected 1.0",
            row.get("user_id"), weight_sum,
        )

    return {
        "threshold": row["insert_threshold"],
        "near_miss_min": row["near_miss_floor"],
        "dimensions": {
            dim: {"weight": row[dim], "description": _DIMENSION_DESCRIPTIONS[dim]}
            for dim in _DIMENSIONS
        },
    }
