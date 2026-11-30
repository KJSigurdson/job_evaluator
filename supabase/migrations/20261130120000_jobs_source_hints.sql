-- Board-supplied structured metadata per job (nullable; only boards whose
-- adapter sets JobPosting.source_hints populate it — today ea_board:
-- {opportunity_types, cause_areas, application_deadline, salary,
-- salary_original, airtable_id}). Written by src/ingest.py in its own
-- upsert after every other jobs write; not yet read by enrichment.
ALTER TABLE jobs ADD COLUMN source_hints jsonb;
