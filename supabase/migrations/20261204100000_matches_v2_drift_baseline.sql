-- Baseline for matches_v2 columns that exist live but had no migration in
-- this repo (added from the frontend side). Reproduces the live state as
-- read 2026-12-04 from the PostgREST OpenAPI spec (types, NOT NULL, defaults)
-- — NOT reconstructed or improved. Idempotent: a no-op against production.
--
-- Not reproduced here because they can't be read through PostgREST and may
-- or may not exist live: any CHECK on status, any updated_at trigger, and
-- RLS policies on matches_v2. (Every live row has updated_at <> created_at,
-- so something does write updated_at.)
--
-- match_events is NOT included: it is already baselined in
-- 20261104100000_match_events_user_consents_baseline.sql +
-- 20261104110000_match_events_attribution.sql, which match the live columns.
alter table public.matches_v2 add column if not exists status     text        not null default 'proposed';
alter table public.matches_v2 add column if not exists discarded  boolean     not null default false;
alter table public.matches_v2 add column if not exists user_notes text        null;
alter table public.matches_v2 add column if not exists updated_at timestamptz not null default now();
