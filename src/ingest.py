"""True North v2 ingest: adapter output -> the `jobs`/`job_aliases` tables, with
dedup and content-change detection. Additive only — writes exclusively to the v2
tables (jobs, job_aliases, run_metrics); nothing here reads or writes any v1 table
(profiles, scoring_weights, matches, seen, search_quota, pipeline_runs,
pipeline_run_users), and v1's own pipeline.py is not called from here.

Dedup has two layers:
  1. Exact canonical_url match (after job_normalize.normalize_job_url) -> the same
     posting seen again.
       - Different source_board than what's stored, and NEITHER board is
         restricted (see _RESTRICTED_SOURCE_BOARDS), or BOTH are: this is a
         cross-board rediscovery of an already-known job (the same posting
         legitimately cross-listed on two boards under one URL), NOT a content
         update — each board formats `description` completely differently
         (80k/ProbablyGood: LLM-prose bullets; IAP: a terse "org | title |
         location | comp | cause_area" string), so comparing content_hash
         across boards here would flag nearly every shared posting as
         "changed" every single run forever, regardless of whether the
         posting itself ever changed (confirmed for real: 314/827 of one
         board's postings on a single day resolved to a `jobs` row already
         stamped with a DIFFERENT source_board, entirely explaining that
         day's ~320 "updated" count). Only last_seen is touched;
         raw_description/content_hash/source_board are left as whichever
         board's version is already stored.
       - Different source_board, and the STORED board is restricted while the
         INCOMING one isn't: a permitted board's sighting of a URL currently
         attributed to a restricted board always wins — the stored
         raw_description/content_hash/source_board are overwritten with the
         incoming (permitted) posting's, same enrichment-preserving status
         logic as a same-board real content change below (confirmed live:
         72 of 85 still-active IAP-sourced jobs also appear, same URL, in
         80k's current feed — IAP simply got ingested first, historically,
         and nothing until now ever let a later permitted-board sighting
         correct that).
       - Same source_board, same content_hash -> just touch last_seen.
       - Same source_board, different content_hash -> a real same-source change.
         If the normalized-text similarity to the stored text is still at/above
         RE_ENRICH_SIMILARITY_THRESHOLD (job_normalize.text_similarity), treat it
         as cosmetic: refresh the stored text/hash but do NOT reset status (no
         re-enrich spend for a one-word tweak). Otherwise, update the stored
         text/hash and reset status to 'pending_enrich' so it gets re-enriched.
  2. No URL match, but (normalized org, normalized title) matches an existing job
     (dedup.org_title_key — the same key the v1 pipeline already uses for its own
     re-post fallback) -> this is very likely the same role re-posted under a new
     URL (a fresh listing, a redirected/renamed board URL, cross-posting).
       - If the matched job's stored board is restricted and the incoming
         posting's board isn't: same "permitted wins" precedence as above, but
         the URL itself also changed, so this ALSO re-points the job's
         canonical_url to the incoming (permitted) URL and demotes the OLD
         (restricted-board) URL to a job_aliases row instead of the reverse —
         the matched job keeps its id (so matches_v2/batch_results references
         stay valid), only canonical_url/source_board/raw_description/
         content_hash/location_field change.
       - Otherwise: recorded as a job_aliases row pointing at the existing job,
         NOT a new jobs row — the org/title index used for this check is
         updated as new jobs are decided within the SAME run, so two re-posts
         of a role that both arrive as "new" in one run still correctly
         resolve to one job + one alias, not two job rows. The MATCHED job's
         own last_seen is also bumped (see the post-loop alias_matched_job_ids
         step) — without this, a job only ever rediscovered via alias would
         never have its own row's last_seen touched at all, and
         src/closure.py's last_seen-based rules would wrongly treat it as gone.

A canonical_url match whose stored row is status='closed' (see src/closure.py)
reopens instead of going through the comparisons above: 'enriched' if an
enrichment already exists (plus reenrich_requested_at if the content ALSO
changed since closing — same as the real-change branch below), else
'pending_enrich'. Checked first, before the cross-board/hash comparisons,
since "it's back" matters more here than which board revived it.

Writes are batched into a small, FIXED number of round trips regardless of pool
size (the v1 seen-cache lesson: uncapped per-row writes blew the GitHub Actions
time budget once already). The batching itself follows a stricter rule learned
from that same incident: a single bulk upsert whose rows have HETEROGENEOUS key
sets gets NULL-filled for any column a given row didn't include — so "new job"
inserts, "content changed" updates, and "last_seen only" touches are each their
own call with a UNIFORM payload shape, never mixed into one heterogeneous upsert.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from src.adapters.base import JobPosting
from src.dedup import org_title_key
from src.job_normalize import RE_ENRICH_SIMILARITY_THRESHOLD, content_hash, normalize_job_url, text_similarity
from src.supabase_client import chunked_insert, chunked_upsert, fetch_all, insert_run_metrics

log = logging.getLogger(__name__)

# Boards True North isn't permitted to pull postings' CONTENT from going
# forward (the board itself may still legitimately be the one that first
# surfaced a given URL/org-title, historically) — a permitted board's
# sighting of the same job always overrides a restricted board's stored
# version, never the other way round. IAP specifically: the referral sheet
# is fine to use for discovery/dedup, just not as the board of record for a
# job's own description once a permitted board also carries it.
_RESTRICTED_SOURCE_BOARDS = frozenset({"iap"})

# URLs per touch_jobs_last_seen RPC call (see _write_unchanged_last_seen) —
# deliberately NOT chunked_upsert's _WRITE_CHUNK_SIZE=500 convention: that
# limit bounds a full-row upsert payload (jsonb enrichment blobs etc.) against
# Postgres's statement timeout, whereas this call's payload is a single
# text[] of bare canonical_urls with no other per-row columns — far smaller
# per entry, so a larger chunk is safe.
_TOUCH_CHUNK_SIZE = 1000


@dataclass
class IngestCounts:
    ingested: int = 0
    new: int = 0
    updated: int = 0       # content changed (same source board) -> re-enrich
    unchanged: int = 0     # same content -> last_seen touch only
    aliased: int = 0
    cross_board: int = 0   # same canonical_url, different source board, neither/both restricted -> last_seen
                           # touch only, no re-enrich
    minor_update: int = 0  # content_hash changed but normalized-text similarity is above threshold -> text
                           # refreshed, no re-enrich (see RE_ENRICH_SIMILARITY_THRESHOLD)
    reopened: int = 0      # status='closed' seen again -> 'enriched' or 'pending_enrich' (see src/closure.py)
    board_upgraded: int = 0  # a permitted board's sighting overrode a restricted board's stored version
                             # (same URL or, via org/title match, a different one) -> re-enrich queued
    secondary_overlap_noop: int = 0  # secondary board saw a job (by URL or org/title) another board owns
                                     # -> nothing written at all (see secondary_boards on ingest())
    secondary_closed_noop: int = 0   # ...and that other board's row is status='closed' -> NOT reopened
    hints_written: int = 0           # jobs rows whose source_hints this run writes (see hint_updates)
    secondary_ownership_transfers: int = 0  # a PRIMARY board's posting took over a secondary-owned row
                                            # in place (see transfer_updates)
    # Diagnostics only (compare=False: excluded from IngestCounts equality, so
    # tests asserting the outcome counters above aren't coupled to them).
    alias_hits: int = field(default=0, compare=False)  # incoming URL resolved via job_aliases, not jobs.canonical_url
    secondary_noop_via_url: int = field(default=0, compare=False)        # split of secondary_overlap_noop +
    secondary_noop_via_alias: int = field(default=0, compare=False)      # secondary_closed_noop by how the
    secondary_noop_via_org_title: int = field(default=0, compare=False)  # owning row was matched

    def as_dict(self) -> dict:
        return {
            "ingested": self.ingested, "new": self.new, "updated": self.updated,
            "unchanged": self.unchanged, "aliased": self.aliased,
            "cross_board": self.cross_board, "minor_update": self.minor_update,
            "reopened": self.reopened, "board_upgraded": self.board_upgraded,
            "secondary_overlap_noop": self.secondary_overlap_noop,
            "secondary_closed_noop": self.secondary_closed_noop,
            "hints_written": self.hints_written,
            "secondary_ownership_transfers": self.secondary_ownership_transfers,
            "alias_hits": self.alias_hits,
            "secondary_noop_via_url": self.secondary_noop_via_url,
            "secondary_noop_via_alias": self.secondary_noop_via_alias,
            "secondary_noop_via_org_title": self.secondary_noop_via_org_title,
        }


def _fetch_existing_jobs(client) -> tuple[dict[str, dict], dict[str, str], dict[str, dict]]:
    """Return (by_canonical_url, by_org_title, by_id) — one (possibly paginated)
    query over `jobs`. source_board is needed to detect a cross-board same-URL
    collision (see the module docstring's "layer 1" note); raw_description is
    needed to compute normalized-text similarity when content_hash differs (see
    RE_ENRICH_SIMILARITY_THRESHOLD). enrichment (presence only, not its
    contents) decides whether a real content change keeps a job matchable
    (see the real-change branch below); reenrich_requested_at is read so that
    branch only ever sets it when it's currently null, never bumping an
    already-pending request. embedding is still excluded, not needed by this
    step. by_id (job_id -> row) backs the alias-sighting last_seen bump below
    — a job matched via org/title (no URL in by_url for IT specifically) still
    needs its OWN stored row's canonical_url/source_board/content_hash to
    build that touch-only update. Uses fetch_all(), not a plain .execute():
    PostgREST silently truncates a response at db.max_rows (1000) with no
    error, and an incomplete read here means every row past that cutoff gets
    wrongly decided "new" on this run — a real duplicate-insert/duplicate-alias
    bug, not just an incomplete report (confirmed for real once `jobs` crossed
    1000 rows)."""
    rows = fetch_all(client.table("jobs").select(
        "id,canonical_url,content_hash,org,title,source_board,raw_description,enrichment,reenrich_requested_at,status"
    ))
    by_url = {row["canonical_url"]: row for row in rows}
    by_org_title = {org_title_key(row["org"] or "", row["title"] or ""): row["id"] for row in rows}
    by_id = {row["id"]: row for row in rows}
    return by_url, by_org_title, by_id


def _fetch_alias_job_ids(client) -> dict[str, str]:
    """{alias_url: job_id} for every job_aliases row — paginated via
    fetch_all() (PostgREST's silent 1000-row cap, same as
    _fetch_existing_jobs). Read so an incoming posting whose URL is already a
    KNOWN alias of a job resolves to that job directly, instead of relying on
    the org/title key matching again (it often doesn't: the alias was usually
    created by a different board whose org name differs, e.g. "FAR.AI" vs
    "FAR AI")."""
    rows = fetch_all(client.table("job_aliases").select("alias_url,job_id"))
    return {row["alias_url"]: row["job_id"] for row in rows}


def _write_unchanged_last_seen(client, canonical_urls: list[str], seen_at: str) -> None:
    """Bump last_seen for every URL in *canonical_urls* via the
    touch_jobs_last_seen(urls text[], seen_at timestamptz) RPC — chunked at
    _TOUCH_CHUNK_SIZE, not chunked_upsert. This replaces a full-row upsert
    whose only REAL effect was ever last_seen: unchanged_updates' other keys
    (source_board/content_hash) are always set back to their own already-
    stored value (see unchanged_updates' two call sites) — carried only
    because upsert's INSERT branch validates NOT NULL columns even when the
    ON CONFLICT DO UPDATE branch is the one that actually fires, not because
    they ever change here. A dedicated RPC skips writing/validating those
    columns at all.

    touch_jobs_last_seen is expected to return a bare integer — the count of
    rows actually touched (e.g. `select count(*) from updated` over a
    `returning` CTE) — logged as-is per chunk, not substituted with
    len(chunk) on a shape mismatch, so a real SQL-side discrepancy (e.g. a
    URL deleted between this run's read and write) stays visible instead of
    silently reporting as "fully touched"."""
    for i in range(0, len(canonical_urls), _TOUCH_CHUNK_SIZE):
        chunk = canonical_urls[i:i + _TOUCH_CHUNK_SIZE]
        start = time.monotonic()
        response = client.rpc("touch_jobs_last_seen", {"urls": chunk, "seen_at": seen_at}).execute()
        elapsed_ms = (time.monotonic() - start) * 1000
        log.info(
            "touch_jobs_last_seen: touched=%r chunk_size=%d elapsed_ms=%.1f",
            response.data, len(chunk), elapsed_ms,
        )


def ingest(
    postings: list[JobPosting], *, client, dry_run: bool = False,
    run_id: str | None = None, trigger: str | None = None,
    secondary_boards: frozenset[str] = frozenset(),
) -> IngestCounts:
    """Ingest *postings* into `jobs`/`job_aliases`, batched, with dedup as described
    in this module's docstring. dry_run=True computes and returns the same
    IngestCounts without writing anything — no jobs/job_aliases/run_metrics call is
    made at all (mirrors this codebase's existing dry_run convention: log/return
    what WOULD happen, skip every network write).

    run_id/trigger are stamped onto the run_metrics row this call writes
    (stage='ingest') — run_id ties every stage of one pipeline_v2 run together;
    trigger is 'scheduled' or 'manual' (see pipeline_v2.py). Both are optional
    (written as NULL) for standalone/CLI use outside pipeline_v2.

    secondary_boards: source_boards whose adapters set SourceAdapter.secondary
    (today: ea_board). A posting from one of these that matches a job OWNED BY
    A DIFFERENT BOARD — by canonical_url or by org/title — is a complete no-op:
    no last_seen bump, no reopen of a closed row, no content/board change, no
    alias row (an alias would bump the owner's last_seen via the post-loop
    alias touch below). Checked before every other branch, so it also
    pre-empts the restricted-board upgrade. A secondary board's postings for
    jobs it owns itself (or genuinely new ones) take the normal paths. Empty
    by default, so every existing caller/board behaves exactly as before.

    The reverse direction is an OWNERSHIP TRANSFER: a PRIMARY (non-secondary,
    non-restricted) board's posting that matches a row a secondary board owns
    — by canonical_url or by org/title — takes that row over IN PLACE (same
    jobs.id, so matches_v2 and every other reference stay valid): source_board,
    raw_description, title, org, location_field and content_hash become the
    primary posting's; first_seen and source_hints are kept; last_seen=now.
    Status: content changed -> 'pending_enrich' (picked up by the next batch
    enrichment); unchanged and open -> left as-is; unchanged and closed ->
    reopened exactly like the normal reopen branch. canonical_url follows the
    restricted-board upgrade convention: a URL match keeps it (it IS the same
    URL); an org/title match re-points it to the primary posting's URL and
    demotes the secondary board's URL to a job_aliases row (collision-free:
    that branch is only reached when the incoming URL is not already any jobs
    row's canonical_url, this run's inserts included). At most one transfer
    per row per run: the in-memory state flips to the primary owner at once,
    so a second primary board's sighting later in the batch (registry order:
    80k before PG) takes the ordinary primary-to-primary cross-board path.

    ALIAS-AWARE URL LOOKUP (all boards): an incoming canonical_url that is not
    any jobs row's canonical_url is looked up in job_aliases (the live table,
    plus aliases created earlier in this same run). A hit resolves to the
    alias's job and continues as a URL match against THAT row's
    canonical_url: secondary no-op / secondary->primary transfer / restricted
    upgrade / reopen of a closed row exactly as for a direct URL match. For an
    OPEN row not being upgraded or transferred, the sighting is an alias
    sighting (counted `aliased`, owner's last_seen bumped via the post-loop
    alias touch) — never a content comparison, so two URLs of one job can't
    flip-flop its description. No new job_aliases row is written (it exists).
    """
    by_url, by_org_title, by_id = _fetch_existing_jobs(client)
    alias_job_ids = _fetch_alias_job_ids(client)  # alias_url -> job_id; extended with this run's new aliases

    now = datetime.now(timezone.utc).isoformat()
    counts = IngestCounts()
    per_board_counts: dict[str, IngestCounts] = {}

    new_jobs: list[dict] = []
    # Keyed by their upsert's conflict-target column (canonical_url / alias_url), not
    # plain lists: a source board can list the exact same canonical_url 2+ times in
    # one fetch (observed for real against 80,000 Hours), so a naive list-append lets
    # the SAME key appear twice in one bulk upsert call, which Postgres rejects
    # ("ON CONFLICT DO UPDATE command cannot affect row a second time" — confirmed
    # the hard way against production). Keying by conflict-target gives free
    # last-write-wins de-duplication: a later occurrence just overwrites the dict
    # entry for that key instead of appending a second one.
    unchanged_updates: dict[str, dict] = {}  # canonical_url -> {canonical_url, source_board, content_hash, last_seen} only
    changed_updates: dict[str, dict] = {}    # canonical_url -> {canonical_url, raw_description, content_hash, last_seen, status}
    minor_updates: dict[str, dict] = {}      # canonical_url -> same shape as changed_updates minus status (no re-enrich)
    reopened_updates: dict[str, dict] = {}   # canonical_url -> same shape as changed_updates, status='enriched'/'pending_enrich'
                                              # (never 'closed') — kept separate from changed_updates so this
                                              # module's counts distinguish a genuine content edit from a revival.
    new_aliases: dict[str, dict] = {}        # alias_url -> {alias_url, job_id, source_board}
    board_upgrade_by_id: dict[str, dict] = {}  # job_id -> {id, canonical_url, source_board, raw_description,
                                                # location_field, content_hash, last_seen, status,
                                                # reenrich_requested_at?} — a permitted board's org/title match
                                                # against a restricted-board-sourced job re-points that job's
                                                # OWN canonical_url, unlike every other bucket here which is
                                                # keyed by canonical_url and upserted on_conflict="canonical_url"
                                                # (this one is upserted on_conflict="id" instead, since the url
                                                # itself is what's changing).
    id_by_url: dict[str, str] = {canonical_url: row["id"] for canonical_url, row in by_url.items()}
                                              # canonical_url -> jobs.id, kept current through this run's
                                              # inserts and transfers (by_url entries are rebuilt without an
                                              # id by several branches below, so the id lives here instead).
    transfer_updates: dict[str, dict] = {}   # job_id -> full in-place takeover payload, upserted on_conflict="id".
                                              # Its OWN bucket (not changed_updates): the cross-board branch pops
                                              # changed_updates[canonical] when a second primary board sees the
                                              # same URL later in the batch, which must not undo a transfer.
    canonical_by_id: dict[str, str] = {job_id: row["canonical_url"] for job_id, row in by_id.items()}
                                              # job_id -> its CURRENT canonical_url (kept current through this
                                              # run's inserts and transfers) — resolves an alias hit to the row.
    new_job_boards: dict[str, str] = {}      # job_id -> source_board for rows inserted THIS run (absent from
                                              # by_id by design — see the alias last_seen bump), so the
                                              # secondary-board org/title check can still see their owner.
    alias_matched_job_ids: set[str] = set()  # job_ids the alias branch below resolved to this run — see
                                              # the post-loop last_seen bump: without it, a job only ever
                                              # seen via alias match (re-posted under a new URL every time)
                                              # never gets its OWN last_seen touched, and a closure step
                                              # keyed on last_seen would wrongly treat it as gone stale.

    def _transfer_ownership(
        posting: JobPosting, board_counts: IngestCounts, job_id: str, owner: dict,
        old_canonical: str, new_canonical: str, this_hash: str, match_type: str,
    ) -> None:
        """Primary board takes over a secondary-owned row in place — see the
        docstring's OWNERSHIP TRANSFER paragraph. *owner* is the stored row
        (by_url entry for a URL match, by_id entry for an org/title match)."""
        # Status follows the restricted-board upgrade's pattern, not a flip
        # to pending_enrich: an already-enriched row STAYS 'enriched' (so it
        # never drops out of the matching pool, which reads status='enriched'
        # only — enrich_jobs' 7-day re-enrich cooldown could otherwise hide it
        # for up to a week) and reenrich_requested_at records that the new
        # content is owed a re-enrich (set only when currently null, same as
        # the real-change branch). Not yet enriched -> keeps its own status
        # (pending_enrich). A closed row reopens: 'enriched' if it has an
        # enrichment, else 'pending_enrich'.
        content_changed = owner.get("content_hash") != this_hash
        was_closed = owner.get("status") == "closed"
        has_enrichment = owner.get("enrichment") is not None
        if has_enrichment:
            status = "enriched"
        elif was_closed:
            status = "pending_enrich"
        else:
            status = owner.get("status")
        reenrich_requested_at = owner.get("reenrich_requested_at")
        if content_changed and has_enrichment and reenrich_requested_at is None:
            reenrich_requested_at = now
        transfer_updates[job_id] = {
            "id": job_id,
            "canonical_url": new_canonical,
            "source_board": posting.source_board,
            "org": posting.org,
            "title": posting.title,
            "raw_description": posting.description,
            "location_field": posting.location_field,
            "content_hash": this_hash,
            "last_seen": now,
            "status": status,
            "reenrich_requested_at": reenrich_requested_at,
        }
        if new_canonical != old_canonical:
            new_aliases[old_canonical] = {
                "alias_url": old_canonical, "job_id": job_id, "source_board": owner["source_board"],
            }
            alias_job_ids[old_canonical] = job_id
            by_url.pop(old_canonical, None)
            id_by_url.pop(old_canonical, None)
        log.info(
            "Ownership transfer: job %s from_board=%s to_board=%s match_type=%s",
            job_id, owner["source_board"], posting.source_board, match_type,
        )
        counts.secondary_ownership_transfers += 1
        board_counts.secondary_ownership_transfers += 1
        by_url[new_canonical] = {
            "content_hash": this_hash, "source_board": posting.source_board,
            "raw_description": posting.description, "enrichment": owner.get("enrichment"),
            "reenrich_requested_at": reenrich_requested_at, "status": status,
        }
        id_by_url[new_canonical] = job_id
        canonical_by_id[job_id] = new_canonical
        # Old org/title key keeps pointing here too, so a later secondary
        # sighting under the secondary board's own org/title is a no-op.
        by_org_title[org_title_key(posting.org, posting.title)] = job_id
        if job_id in by_id:
            by_id[job_id] = {
                **by_id[job_id], "canonical_url": new_canonical, "source_board": posting.source_board,
                "content_hash": this_hash, "org": posting.org, "title": posting.title, "status": status,
            }

    for posting in postings:
        counts.ingested += 1
        board_counts = per_board_counts.setdefault(posting.source_board, IngestCounts())
        board_counts.ingested += 1

        canonical = normalize_job_url(posting.url)
        this_hash = content_hash(posting.description)

        existing = by_url.get(canonical)
        via_alias = False
        if existing is None:
            alias_job_id = alias_job_ids.get(canonical)
            owner_canonical = canonical_by_id.get(alias_job_id) if alias_job_id is not None else None
            if owner_canonical is not None and by_url.get(owner_canonical) is not None:
                # Known alias of an existing job: continue as a URL match
                # against the OWNING row (see ALIAS-AWARE URL LOOKUP above).
                via_alias = True
                counts.alias_hits += 1
                board_counts.alias_hits += 1
                canonical = owner_canonical
                existing = by_url[owner_canonical]
        if existing is not None:
            if posting.source_board in secondary_boards and existing["source_board"] != posting.source_board:
                # Secondary board re-listing another board's job: do nothing
                # (see secondary_boards in the docstring). Deliberately before
                # the reopen branch — a secondary board must never resurrect a
                # job its owning board's closure already closed.
                if existing.get("status") == "closed":
                    counts.secondary_closed_noop += 1
                    board_counts.secondary_closed_noop += 1
                else:
                    counts.secondary_overlap_noop += 1
                    board_counts.secondary_overlap_noop += 1
                if via_alias:
                    counts.secondary_noop_via_alias += 1
                    board_counts.secondary_noop_via_alias += 1
                else:
                    counts.secondary_noop_via_url += 1
                    board_counts.secondary_noop_via_url += 1
                continue
            incoming_primary = (
                posting.source_board not in secondary_boards
                and posting.source_board not in _RESTRICTED_SOURCE_BOARDS
            )
            if (incoming_primary and existing["source_board"] in secondary_boards
                    and id_by_url.get(canonical) is not None):
                _transfer_ownership(
                    posting, board_counts, id_by_url[canonical], existing,
                    old_canonical=canonical, new_canonical=canonical, this_hash=this_hash,
                    match_type="alias" if via_alias else "url",
                )
                continue
            if via_alias and existing.get("status") != "closed":
                owner_restricted = existing["source_board"] in _RESTRICTED_SOURCE_BOARDS
                incoming_restricted = posting.source_board in _RESTRICTED_SOURCE_BOARDS
                if not (owner_restricted and not incoming_restricted):
                    # Alias sighting of an open job: same outcome the org/title
                    # alias branch has always had (aliased + owner's last_seen
                    # bumped post-loop, which defers to any direct touch of
                    # that row this run), minus re-writing the alias row.
                    alias_matched_job_ids.add(id_by_url[canonical])
                    counts.aliased += 1
                    board_counts.aliased += 1
                    continue
                # else: a permitted board's alias hit on a restricted-board row
                # falls through to the normal restricted upgrade below (keyed on
                # the owning row's canonical_url, which is left unchanged).
            if existing.get("status") == "closed":
                # Seen again — reopen (see src/closure.py and this module's
                # docstring). Checked before cross-board/hash comparisons:
                # "it's back" matters more than which board revived it or
                # whether the text happens to match what it was closed with.
                #
                # source_board on reopen: PRESERVE the original owner, same
                # "permitted beats restricted, otherwise leave it alone"
                # precedence as the cross-board touch branch below — not
                # posting.source_board unconditionally. Confirmed for real:
                # AAC rediscovering a closed probably_good job relabeled it
                # 'aac' outright, even though probably_good isn't restricted
                # and had every right to keep owning it. Only when the
                # ORIGINAL board is restricted and the incoming one isn't
                # does the incoming board actually win — e.g. AAC reviving a
                # closed IAP-owned job, which SHOULD end up attributed to
                # AAC, the same as a live cross-board touch would.
                original_board = existing["source_board"]
                original_restricted = original_board in _RESTRICTED_SOURCE_BOARDS
                incoming_restricted = posting.source_board in _RESTRICTED_SOURCE_BOARDS
                reopened_source_board = (
                    posting.source_board if (original_restricted and not incoming_restricted) else original_board
                )
                has_enrichment = existing.get("enrichment") is not None
                content_changed = existing["content_hash"] != this_hash
                reopen_payload = {
                    "canonical_url": canonical,
                    "source_board": reopened_source_board,
                    "raw_description": posting.description,
                    "location_field": posting.location_field,
                    "content_hash": this_hash,
                    "last_seen": now,
                }
                if has_enrichment:
                    reopen_payload["status"] = "enriched"
                    if content_changed and existing.get("reenrich_requested_at") is None:
                        reopen_payload["reenrich_requested_at"] = now
                else:
                    reopen_payload["status"] = "pending_enrich"
                reopened_updates[canonical] = reopen_payload
                counts.reopened += 1
                board_counts.reopened += 1
                by_url[canonical] = {
                    "content_hash": this_hash, "source_board": reopened_source_board,
                    "raw_description": posting.description,
                    "enrichment": existing.get("enrichment"),
                    "reenrich_requested_at": reopen_payload.get("reenrich_requested_at", existing.get("reenrich_requested_at")),
                    "status": reopen_payload["status"],
                }
                continue
            if existing["source_board"] != posting.source_board:
                existing_restricted = existing["source_board"] in _RESTRICTED_SOURCE_BOARDS
                incoming_restricted = posting.source_board in _RESTRICTED_SOURCE_BOARDS
                if existing_restricted and not incoming_restricted:
                    # A permitted board's sighting of a URL currently
                    # attributed to a restricted board — permitted always
                    # wins (see module docstring and src/ingest.py's
                    # _RESTRICTED_SOURCE_BOARDS). Same URL, so this is really
                    # just "whose description do we trust", not a URL
                    # change — treated exactly like a same-board real
                    # content change below, using the incoming posting's
                    # data, just across a board boundary.
                    has_enrichment = existing.get("enrichment") is not None
                    board_upgrade_payload = {
                        "canonical_url": canonical,
                        "source_board": posting.source_board,
                        "raw_description": posting.description,
                        "location_field": posting.location_field,
                        "content_hash": this_hash,
                        "last_seen": now,
                    }
                    if has_enrichment:
                        board_upgrade_payload["status"] = "enriched"
                        board_upgrade_payload["reenrich_requested_at"] = existing.get("reenrich_requested_at") or now
                    else:
                        board_upgrade_payload["status"] = "pending_enrich"
                    changed_updates[canonical] = board_upgrade_payload
                    unchanged_updates.pop(canonical, None)
                    minor_updates.pop(canonical, None)
                    counts.board_upgraded += 1
                    board_counts.board_upgraded += 1
                    by_url[canonical] = {
                        "content_hash": this_hash, "source_board": posting.source_board,
                        "raw_description": posting.description,
                        "enrichment": existing.get("enrichment"),
                        "reenrich_requested_at": board_upgrade_payload.get("reenrich_requested_at"),
                        "status": board_upgrade_payload["status"],
                    }
                    continue
                # Cross-board rediscovery of an already-known job (see module
                # docstring) — NOT a content update: neither board is
                # restricted, or both are (vacuously, with today's single
                # restricted board, this is just "neither"). Leave
                # raw_description/content_hash/source_board as whichever
                # board's version is already stored; only touch last_seen.
                # Deliberately does NOT update the in-memory by_url cache
                # below (this row's stored state didn't change), so a later
                # occurrence of this same URL from yet another board in this
                # same batch still compares against the original stored
                # owner, not this posting.
                unchanged_updates[canonical] = {
                    "canonical_url": canonical,
                    "source_board": existing["source_board"],
                    "content_hash": existing["content_hash"],
                    "last_seen": now,
                }
                changed_updates.pop(canonical, None)
                minor_updates.pop(canonical, None)
                counts.cross_board += 1
                board_counts.cross_board += 1
                continue
            # Default for the in-memory by_url carry-forward below: unchanged/
            # minor branches don't touch reenrich_requested_at at all (their
            # upsert payloads omit the key, so the stored value is untouched),
            # so the cache should likewise just carry forward whatever's
            # already there. Only the real-change branch below overrides this.
            next_reenrich_requested_at = existing.get("reenrich_requested_at")
            if existing["content_hash"] == this_hash:
                # canonical_url/source_board/content_hash are NOT NULL with no
                # default — Postgres validates NOT NULL on an upsert's INSERT
                # branch even when the row already exists and only the ON
                # CONFLICT DO UPDATE branch will actually fire, so every payload
                # must include them regardless of which branch is "really" meant
                # to run (confirmed the hard way against production: omitting
                # them here raised a not-null violation on source_board).
                unchanged_updates[canonical] = {
                    "canonical_url": canonical,
                    "source_board": posting.source_board,
                    "content_hash": this_hash,
                    "last_seen": now,
                }
                changed_updates.pop(canonical, None)  # a later "unchanged" occurrence supersedes an earlier "changed"/"minor" one
                minor_updates.pop(canonical, None)
                counts.unchanged += 1
                board_counts.unchanged += 1
            elif text_similarity(existing.get("raw_description") or "", posting.description) >= RE_ENRICH_SIMILARITY_THRESHOLD:
                # Same board, hash differs, but the text is still near-identical
                # (e.g. a single word/punctuation tweak) — refresh the stored
                # text/hash so future comparisons are against the latest fetch,
                # but don't spend a re-enrich on a cosmetic change.
                minor_updates[canonical] = {
                    "canonical_url": canonical,
                    "source_board": posting.source_board,
                    "raw_description": posting.description,
                    "location_field": posting.location_field,
                    "content_hash": this_hash,
                    "last_seen": now,
                }
                changed_updates.pop(canonical, None)
                unchanged_updates.pop(canonical, None)
                counts.minor_update += 1
                board_counts.minor_update += 1
            else:
                # A job that's already been successfully enriched once keeps
                # status='enriched' through a real content change instead of
                # flipping to pending_enrich — reenrich_requested_at records
                # that a re-enrich is owed, WITHOUT pulling the job out of
                # _fetch_enriched_jobs_pool's matching pool for the up-to-
                # _RE_ENRICH_COOLDOWN_DAYS it takes enrich_jobs.py to actually
                # get back to it (see that module's selection query). A job
                # with no enrichment yet (still mid-ingest, never successfully
                # enriched) has nothing to preserve — pending_enrich as before.
                # Only set reenrich_requested_at when it's currently null: a
                # second real change before the first request is even
                # serviced must not push the cooldown clock out further by
                # overwriting an earlier request time.
                has_enrichment = existing.get("enrichment") is not None
                payload = {
                    "canonical_url": canonical,
                    "source_board": posting.source_board,
                    "raw_description": posting.description,
                    "location_field": posting.location_field,
                    "content_hash": this_hash,
                    "last_seen": now,
                }
                if has_enrichment:
                    payload["status"] = "enriched"
                    next_reenrich_requested_at = existing.get("reenrich_requested_at") or now
                    payload["reenrich_requested_at"] = next_reenrich_requested_at
                else:
                    payload["status"] = "pending_enrich"
                    next_reenrich_requested_at = None
                changed_updates[canonical] = payload
                unchanged_updates.pop(canonical, None)  # a later "changed" occurrence supersedes an earlier "unchanged"/"minor" one
                minor_updates.pop(canonical, None)
                counts.updated += 1
                board_counts.updated += 1
            # Keep in-memory state current so a THIRD+ occurrence of this same
            # canonical_url later in the batch compares against what this run just
            # decided, not the original pre-batch Supabase state. enrichment
            # itself never changes here (ingest never writes it — only
            # enrich_jobs.py does) so it's always safe to carry forward
            # unchanged; reenrich_requested_at carries forward whatever this
            # occurrence's payload just decided, so a third occurrence doesn't
            # wrongly re-derive has_enrichment=False from a cache entry that
            # dropped the field.
            by_url[canonical] = {
                "content_hash": this_hash, "source_board": posting.source_board,
                "raw_description": posting.description,
                "enrichment": existing.get("enrichment"),
                "reenrich_requested_at": next_reenrich_requested_at,
                # Never 'closed' by this point — the reopen branch above
                # handles that case with its own `continue` before reaching
                # here, and none of unchanged/minor/changed ever sets it.
                "status": existing.get("status"),
            }
            continue

        key = org_title_key(posting.org, posting.title)
        matched_job_id = by_org_title.get(key)
        if matched_job_id is not None and posting.source_board in secondary_boards:
            owner_row = by_id.get(matched_job_id)
            owner_board = owner_row["source_board"] if owner_row is not None else new_job_boards.get(matched_job_id)
            if owner_board != posting.source_board:
                # Same no-op as the URL branch: no alias row, so the owner's
                # last_seen is never bumped by a secondary sighting.
                if owner_row is not None and owner_row.get("status") == "closed":
                    counts.secondary_closed_noop += 1
                    board_counts.secondary_closed_noop += 1
                else:
                    counts.secondary_overlap_noop += 1
                    board_counts.secondary_overlap_noop += 1
                counts.secondary_noop_via_org_title += 1
                board_counts.secondary_noop_via_org_title += 1
                continue
        if (matched_job_id is not None and posting.source_board not in secondary_boards
                and posting.source_board not in _RESTRICTED_SOURCE_BOARDS):
            owner_row = by_id.get(matched_job_id)
            if owner_row is not None and owner_row.get("source_board") in secondary_boards:
                _transfer_ownership(
                    posting, board_counts, matched_job_id, owner_row,
                    old_canonical=owner_row["canonical_url"], new_canonical=canonical,
                    this_hash=this_hash, match_type="org_title",
                )
                continue
        if matched_job_id is not None:
            matched_row = by_id.get(matched_job_id)
            matched_restricted = matched_row is not None and matched_row.get("source_board") in _RESTRICTED_SOURCE_BOARDS
            incoming_restricted = posting.source_board in _RESTRICTED_SOURCE_BOARDS
            if matched_restricted and not incoming_restricted:
                # Permitted board's org/title match against a job whose
                # CANONICAL row is currently attributed to a restricted
                # board — same "permitted always wins" precedence as the
                # direct-URL case above, but the URL itself ALSO changes
                # here: re-point canonical_url to the incoming (permitted)
                # URL and demote the OLD (restricted-board) URL to a
                # job_aliases row instead of the reverse. The job keeps its
                # id, so matches_v2/batch_results references stay valid.
                has_enrichment = matched_row.get("enrichment") is not None
                old_canonical_url = matched_row["canonical_url"]
                board_upgrade_payload = {
                    "id": matched_job_id,
                    "canonical_url": canonical,
                    "source_board": posting.source_board,
                    "raw_description": posting.description,
                    "location_field": posting.location_field,
                    "content_hash": this_hash,
                    "last_seen": now,
                }
                if has_enrichment:
                    board_upgrade_payload["status"] = "enriched"
                    board_upgrade_payload["reenrich_requested_at"] = matched_row.get("reenrich_requested_at") or now
                else:
                    board_upgrade_payload["status"] = "pending_enrich"
                board_upgrade_by_id[matched_job_id] = board_upgrade_payload
                new_aliases[old_canonical_url] = {
                    "alias_url": old_canonical_url, "job_id": matched_job_id,
                    "source_board": matched_row["source_board"],
                }
                alias_job_ids[old_canonical_url] = matched_job_id
                canonical_by_id[matched_job_id] = canonical
                log.info(
                    "Board-upgrading job %s: %r @ %r now sourced from %s (was %s)",
                    matched_job_id, posting.title, posting.org, posting.source_board, matched_row["source_board"],
                )
                counts.board_upgraded += 1
                board_counts.board_upgraded += 1
                # Keep by_id/by_url consistent for a possible THIRD+
                # occurrence of this org/title key later in this same run —
                # the job is no longer on a restricted board.
                by_id[matched_job_id] = {
                    **matched_row, "canonical_url": canonical, "source_board": posting.source_board,
                    "content_hash": this_hash,
                }
                by_url[canonical] = {
                    "content_hash": this_hash, "source_board": posting.source_board,
                    "raw_description": posting.description, "enrichment": matched_row.get("enrichment"),
                    "reenrich_requested_at": board_upgrade_payload.get("reenrich_requested_at"),
                    "status": board_upgrade_payload["status"],
                }
                continue
            new_aliases[canonical] = {
                "alias_url": canonical, "job_id": matched_job_id, "source_board": posting.source_board,
            }
            alias_job_ids[canonical] = matched_job_id
            log.info(
                "Aliasing %r @ %r (%s) to existing job %s via org/title match",
                posting.title, posting.org, canonical, matched_job_id,
            )
            counts.aliased += 1
            board_counts.aliased += 1
            alias_matched_job_ids.add(matched_job_id)
            # Deliberately NOT added to by_url: an alias isn't a `jobs` row, so a
            # repeat of this canonical_url later in the batch should fall through
            # this same org/title-match branch again, not be compared against a
            # nonexistent jobs row. new_aliases is keyed by canonical_url, so a
            # repeat just overwrites its own dict entry — no duplicate-key risk.
            continue

        # Genuinely new job. Client-generated id so this run's own later postings
        # can alias against it (see module docstring) without a read-back round trip.
        new_id = str(uuid.uuid4())
        new_jobs.append({
            "id": new_id,
            "canonical_url": canonical,
            "source_board": posting.source_board,
            "org": posting.org,
            "title": posting.title,
            "content_hash": this_hash,
            "raw_description": posting.description,
            "location_field": posting.location_field,
            "first_seen": now,
            "last_seen": now,
            "status": "pending_enrich",
        })
        by_org_title[key] = new_id  # visible to later postings in this same run
        new_job_boards[new_id] = posting.source_board
        id_by_url[canonical] = new_id
        canonical_by_id[new_id] = canonical
        # Also visible by URL: a source board can list the exact same canonical_url
        # twice in one fetch (observed for real against 80,000 Hours — not a
        # re-post under a different URL, the literal same URL twice). Without this,
        # the second occurrence would ALSO be decided "new", producing two inserts
        # with the same canonical_url and crashing on the unique constraint. The
        # write order below (new_jobs inserted before changed/unchanged updates)
        # guarantees this row exists by the time any such follow-up update runs.
        by_url[canonical] = {
            "content_hash": this_hash, "source_board": posting.source_board,
            "raw_description": posting.description, "enrichment": None,
            "reenrich_requested_at": None, "status": "pending_enrich",
        }
        counts.new += 1
        board_counts.new += 1

    # Alias-matched jobs get their OWN row's last_seen bumped too — a job only
    # ever re-discovered via org/title alias (e.g. re-posted under a new URL
    # every time) would otherwise never have its last_seen touched at all,
    # since new_aliases only ever writes to job_aliases, never to `jobs`
    # itself. Deferred to here (after the main loop, not inline in the alias
    # branch above) so it only ever applies when that job's canonical_url
    # wasn't ALSO directly touched this run by the URL-match branch above —
    # that branch's own payload (whichever of changed/minor/unchanged it
    # landed in) already carries a fresher last_seen and, for the "changed"
    # case, a content_hash/status transition an alias-bump's stale snapshot
    # must not clobber. A job_id with no by_id entry is one this run itself
    # just inserted (new_jobs already stamped it with last_seen=now) — no
    # action needed.
    for job_id in alias_matched_job_ids:
        row = by_id.get(job_id)
        if row is None:
            continue
        own_canonical = row["canonical_url"]
        if own_canonical in changed_updates or own_canonical in minor_updates or own_canonical in unchanged_updates:
            continue
        unchanged_updates[own_canonical] = {
            "canonical_url": own_canonical,
            "source_board": row["source_board"],
            "content_hash": row["content_hash"],
            "last_seen": now,
        }

    # source_hints: written in their OWN upsert, never added to any payload
    # above, so every existing write's payload shape is byte-for-byte what it
    # was before source_hints existed (a board without hints is entirely
    # untouched). Only for postings whose canonical_url ends this run as a
    # jobs row owned by the posting's own board — by_url already reflects
    # this run's final in-batch state (new insert, own-row update, reopen);
    # a secondary no-op or a cross-board touch never qualifies. Payload is
    # the proven NOT-NULL-safe touch shape (canonical_url/source_board/
    # content_hash/last_seen, see _write_unchanged_last_seen's docstring)
    # plus source_hints. Last write wins per canonical_url.
    hint_updates: dict[str, dict] = {}
    for posting in postings:
        if posting.source_hints is None:
            continue
        canonical = normalize_job_url(posting.url)
        row = by_url.get(canonical)
        if row is None or row.get("source_board") != posting.source_board:
            continue
        hint_updates[canonical] = {
            "canonical_url": canonical,
            "source_board": posting.source_board,
            "content_hash": row["content_hash"],
            "last_seen": now,
            "source_hints": posting.source_hints,
        }
    counts.hints_written = len(hint_updates)

    if dry_run:
        log.info(
            "DRY RUN — ingest would write: %d new job(s), %d updated (content changed), %d minor "
            "(cosmetic, no re-enrich), %d cross-board (no re-enrich), %d unchanged (last_seen touch), "
            "%d aliased, %d reopened, %d board-upgraded; secondary no-ops: %d overlap, %d closed; "
            "%d source_hints; %d secondary ownership transfer(s)",
            counts.new, counts.updated, counts.minor_update, counts.cross_board, counts.unchanged,
            counts.aliased, counts.reopened, counts.board_upgraded,
            counts.secondary_overlap_noop, counts.secondary_closed_noop, counts.hints_written,
            counts.secondary_ownership_transfers,
        )
        return counts

    # chunked_insert/chunked_upsert, not one call for the whole list: an
    # oversized single statement can hit Postgres's statement timeout (confirmed
    # for real in src/enrich_jobs.py's equivalent write) and lose the entire
    # batch, not just rows past some cutoff.
    if new_jobs:
        chunked_insert(client.table("jobs"), new_jobs)
    if changed_updates:
        chunked_upsert(client.table("jobs"), list(changed_updates.values()), on_conflict="canonical_url")
    if board_upgrade_by_id:
        # on_conflict="id", not "canonical_url" — this bucket changes a
        # job's canonical_url itself, so the conflict target has to be the
        # column that ISN'T changing (see board_upgrade_by_id's own comment
        # at declaration).
        chunked_upsert(client.table("jobs"), list(board_upgrade_by_id.values()), on_conflict="id")
    if transfer_updates:
        # on_conflict="id": an org/title transfer changes canonical_url itself
        # (same reason as board_upgrade_by_id). Written before every last_seen
        # touch / alias write, so a later same-run touch of the NEW canonical_url
        # (e.g. a second primary board's cross-board sighting) finds the row.
        # Uniform payload shape across every transfer (see the module
        # docstring's heterogeneous-upsert warning); first_seen/source_hints/
        # enrichment are never in it, so they're preserved.
        chunked_upsert(client.table("jobs"), list(transfer_updates.values()), on_conflict="id")
    if minor_updates:
        chunked_upsert(client.table("jobs"), list(minor_updates.values()), on_conflict="canonical_url")
    if reopened_updates:
        chunked_upsert(client.table("jobs"), list(reopened_updates.values()), on_conflict="canonical_url")
    if unchanged_updates:
        _write_unchanged_last_seen(client, list(unchanged_updates.keys()), now)
    if new_aliases:
        chunked_upsert(client.table("job_aliases"), list(new_aliases.values()), on_conflict="alias_url")
    if hint_updates:
        # Last, and failure-isolated: every real jobs/job_aliases write above
        # has already committed, and nothing reads source_hints yet (not wired
        # into enrichment), so a failure here — most plausibly the
        # jobs.source_hints migration not yet applied (PGRST204) — is logged
        # loudly rather than aborting enrich/matching for the whole run.
        try:
            chunked_upsert(client.table("jobs"), list(hint_updates.values()), on_conflict="canonical_url")
        except Exception:
            log.exception(
                "source_hints write failed for %d job(s) — is the jobs.source_hints migration applied? "
                "All other ingest writes already committed.", len(hint_updates),
            )

    per_board_payload = {board: c.as_dict() for board, c in per_board_counts.items()}
    insert_run_metrics(client, {
        "run_at": now,
        "run_id": run_id,
        "stage": "ingest",
        "trigger": trigger,
        "jobs_ingested": counts.ingested,
        "per_board": per_board_payload,
    })

    log.info(
        "Ingest complete: %d posting(s) -> %d new, %d updated, %d minor, %d cross-board, %d unchanged, "
        "%d aliased, %d reopened, %d board-upgraded; secondary no-ops: %d overlap, %d closed; %d source_hints; "
        "%d secondary ownership transfer(s)",
        counts.ingested, counts.new, counts.updated, counts.minor_update, counts.cross_board,
        counts.unchanged, counts.aliased, counts.reopened, counts.board_upgraded,
        counts.secondary_overlap_noop, counts.secondary_closed_noop, counts.hints_written,
        counts.secondary_ownership_transfers,
    )
    return counts


# ---------------------------------------------------------------------------
# CLI entry point — all registered adapters, fetched and combined into ONE
# postings list before calling ingest() once, so cross-board org/title aliasing
# resolves within the same batch (the same job cross-posted on 80k AND
# ProbablyGood, say, must alias to one jobs row, not two independent "new"
# decisions from two separate ingest() calls). Graceful per-source failure:
# one adapter erroring is logged and skipped, not fatal to the others — same
# principle as v1's per-source scrape failure handling in pipeline.py.
# ---------------------------------------------------------------------------

_ADAPTERS = {
    "80000_hours": "src.adapters.eighty_thousand_hours.EightyThousandHoursAdapter",
    "probably_good": "src.adapters.probably_good.ProbablyGoodAdapter",
    "iap": "src.adapters.iap.IAPAdapter",
}


def _load_adapter(dotted_path: str):
    module_path, class_name = dotted_path.rsplit(".", 1)
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)()


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="True North v2 ingest")
    parser.add_argument("--dry-run", action="store_true", help="Print counts without writing")
    parser.add_argument(
        "--sources", nargs="+", choices=list(_ADAPTERS), default=list(_ADAPTERS),
        help="Subset of source boards to fetch (default: all)",
    )
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    from src.supabase_client import get_client

    postings: list[JobPosting] = []
    for name in args.sources:
        try:
            adapter = _load_adapter(_ADAPTERS[name])
            fetched = adapter.fetch()
        except Exception:
            log.exception("Adapter %r failed to fetch — skipping this source", name)
            continue
        print(f"Fetched {len(fetched)} posting(s) from {name}")
        postings.extend(fetched)

    print(f"Total: {len(postings)} posting(s) across {len(args.sources)} source(s)")

    result = ingest(postings, client=get_client(), dry_run=args.dry_run, run_id=str(uuid.uuid4()), trigger="manual")
    print(result.as_dict())
