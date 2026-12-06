"""Read-only check after pasting 20261206120000_cause_preferences.sql.

Prints:
  - row counts: cause_catalog (expect 10), cause_preferences by source,
    cause_preferences_current
  - profiles with non-empty cause_areas / cause_areas_other but NO current row
    (expect 0, except profiles whose only slugs aren't in cause_catalog)
  - one sample migrated row
  - every cause_preferences row whose ranking weights don't sum to 1 (±0.01)

Writes nothing. Run from the repo root:
    python -m scripts.verify_cause_preferences
"""
from __future__ import annotations

import json
from collections import Counter

WEIGHT_TOLERANCE = 0.01


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(".env")
    from src.supabase_client import fetch_all, get_client

    client = get_client()

    catalog = client.table("cause_catalog").select("*").execute().data or []
    catalog_ids = {row["id"] for row in catalog}
    prefs = fetch_all(client.table("cause_preferences").select("*").order("id"))
    current = fetch_all(client.table("cause_preferences_current").select("*").order("user_id"))
    profiles = fetch_all(
        client.table("profiles").select("user_id,cause_areas,cause_areas_other").order("user_id")
    )

    print("== Row counts")
    print(f"cause_catalog:             {len(catalog)} (expected 10)")
    print(f"cause_preferences:         {len(prefs)}")
    for source, n in sorted(Counter(row.get("source") for row in prefs).items(), key=lambda kv: str(kv[0])):
        print(f"  source={source}: {n}")
    print(f"cause_preferences_current: {len(current)}")

    print("\n== Profiles with old cause_areas but no current row (expected 0)")
    current_ids = {row["user_id"] for row in current}
    missing_known, missing_unknown_only = [], []
    for p in profiles:
        slugs = [s for s in (p.get("cause_areas") or []) if s]
        other = (p.get("cause_areas_other") or "").strip()
        if not slugs and not other:
            continue
        if p["user_id"] in current_ids:
            continue
        if not other and slugs and not any(s in catalog_ids for s in slugs):
            missing_unknown_only.append((p["user_id"], slugs))
        else:
            missing_known.append((p["user_id"], slugs, bool(other)))
    print(f"missing (unexpected):      {len(missing_known)}")
    for uid, slugs, has_other in missing_known:
        print(f"  {uid} cause_areas={slugs} cause_areas_other={'set' if has_other else 'empty'}")
    print(f"missing (only unknown slugs, expected): {len(missing_unknown_only)}")
    for uid, slugs in missing_unknown_only:
        print(f"  {uid} cause_areas={slugs}")

    print("\n== Sample migrated row")
    migrated = [row for row in current if row.get("source") == "migrated"]
    print(json.dumps(migrated[0], indent=2, default=str) if migrated else "(none)")

    print(f"\n== Weight sums outside 1 ± {WEIGHT_TOLERANCE} (all cause_preferences rows)")
    bad = []
    for row in prefs:
        ranking = row.get("ranking") or []
        total = sum(float(e.get("weight") or 0) for e in ranking if isinstance(e, dict))
        if abs(total - 1.0) > WEIGHT_TOLERANCE:
            bad.append((row.get("id"), row.get("user_id"), row.get("source"), round(total, 4)))
    print(f"rows failing: {len(bad)}")
    for row_id, uid, source, total in bad:
        print(f"  id={row_id} user={uid} source={source} sum={total}")


if __name__ == "__main__":
    main()
