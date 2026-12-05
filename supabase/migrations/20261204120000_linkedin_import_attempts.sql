-- LinkedIn URL import (onboarding CV step): one append-only row per attempt
-- made through the import-linkedin Edge Function. Used for the per-user daily
-- rate limit (5/UTC day, counted by the function) and for admin review of
-- hit/miss rates. Holds the requested slug, outcome and matched URL only —
-- never profile text.
--
-- Writes: only the function, via the service role (bypasses RLS). anon and
-- authenticated get no INSERT/UPDATE/DELETE grant and no insert policy, so a
-- user can't pad or clear their own attempt count. Reads: admins only, via
-- the existing SECURITY DEFINER helper is_admin_user(uid).
--
-- PASTE into the Supabase dashboard SQL editor. Idempotent.

create table if not exists public.linkedin_import_attempts (
  id                uuid primary key default gen_random_uuid(),
  user_id           uuid not null references public.profiles(user_id) on delete cascade,
  requested_slug    text not null,
  outcome           text not null
                    check (outcome in ('hit', 'not_found', 'no_exact_match', 'rate_limited', 'error')),
  matched_url       text,
  source_crawled_at timestamptz,
  created_at        timestamptz not null default now()
);

-- The rate-limit count: user_id = $1 and created_at >= <UTC midnight>.
create index if not exists linkedin_import_attempts_user_created_idx
  on public.linkedin_import_attempts (user_id, created_at desc);

alter table public.linkedin_import_attempts enable row level security;
revoke all on public.linkedin_import_attempts from anon, authenticated;
grant select on public.linkedin_import_attempts to authenticated;
grant all on public.linkedin_import_attempts to service_role;

drop policy if exists "admin linkedin import select" on public.linkedin_import_attempts;
create policy "admin linkedin import select" on public.linkedin_import_attempts
  for select to authenticated
  using (public.is_admin_user(auth.uid()));
