-- Match feedback capture (beta): 👍/👎 per match, optional 👎 reasons.
-- Capture only — nothing in the pipeline reads this table.
--
-- Append-only event log: re-rating inserts a new row; match_feedback_latest
-- picks the newest per (user_id, match_id). No UPDATE/DELETE policies, and
-- authenticated gets no UPDATE/DELETE grant. FKs cascade so deleting a
-- user/match (account deletion, job cleanup) is never blocked by feedback.
--
-- Writers:
--   * app   — authenticated user, RLS-checked (own match only, source='app')
--   * email — supabase/functions/match-feedback (service role, source='email')
-- score_snapshot is ALWAYS filled server-side by the BEFORE INSERT trigger
-- below, overwriting any client-supplied value — matches_v2.tier1_score/
-- created_at can be rewritten by tier2_enrich's upsert on replay, and the arm
-- and pipeline version aren't on the match row at all.

-- 1. Ownership helper (SECURITY DEFINER: reads matches_v2 regardless of the
--    caller's RLS on it).
create or replace function public.user_owns_match(p_match_id uuid)
returns boolean
language sql stable security definer set search_path = public
as $$
  select exists (
    select 1 from public.matches_v2 where id = p_match_id and user_id = auth.uid()
  );
$$;
revoke all on function public.user_owns_match(uuid) from public, anon;
grant execute on function public.user_owns_match(uuid) to authenticated;

-- 2. Table
create table if not exists public.match_feedback (
  id             uuid primary key default gen_random_uuid(),
  user_id        uuid not null references public.profiles(user_id) on delete cascade,
  match_id       uuid not null references public.matches_v2(id) on delete cascade,
  rating         text not null,
  reasons        text[] null,
  reason_other   text null,
  source         text not null,
  score_snapshot jsonb null,
  created_at     timestamptz not null default now(),
  constraint match_feedback_rating_check check (rating in ('up', 'down')),
  constraint match_feedback_reasons_check check (
    reasons <@ array['location', 'too_senior', 'too_junior', 'cause_area', 'type_of_work',
                     'pay_or_terms', 'organisation', 'role_closed', 'other']::text[]
  ),
  constraint match_feedback_reason_other_check check (char_length(reason_other) <= 500),
  constraint match_feedback_source_check check (source in ('app', 'email'))
);

create index if not exists match_feedback_user_match_created_idx
  on public.match_feedback (user_id, match_id, created_at desc);

-- 3. Snapshot trigger. Also: refuses a row whose user_id isn't the match's
--    owner (defense in depth for the service-role email path, which RLS
--    doesn't cover), and pins created_at to now() so a client can't backdate
--    a rating to win "latest".
create or replace function public.match_feedback_fill_snapshot()
returns trigger
language plpgsql security definer set search_path = public
as $$
declare
  m     record;
  v_arm text;
begin
  select user_id, tier1_score, created_at, status, discarded
    into m
    from public.matches_v2
   where id = new.match_id;

  if not found or m.user_id is distinct from new.user_id then
    raise exception 'match_feedback: match % does not belong to user', new.match_id
      using errcode = '42501';
  end if;

  select arm into v_arm
    from public.experiment_assignments
   where user_id = new.user_id and experiment = 'application_support_v1';

  new.created_at := now();
  new.score_snapshot := jsonb_build_object(
    'tier1_score',      m.tier1_score,
    'pipeline_version', 'v2',
    'arm',              coalesce(v_arm, 'none'),
    'match_created_at', m.created_at,
    'match_status',     m.status,
    'match_discarded',  m.discarded
  );
  return new;
end;
$$;

drop trigger if exists trg_match_feedback_fill_snapshot on public.match_feedback;
create trigger trg_match_feedback_fill_snapshot
before insert on public.match_feedback
for each row execute function public.match_feedback_fill_snapshot();

-- 4. RLS
alter table public.match_feedback enable row level security;
revoke all on public.match_feedback from anon, authenticated;
grant select, insert on public.match_feedback to authenticated;
grant all on public.match_feedback to service_role;

drop policy if exists "own feedback insert" on public.match_feedback;
create policy "own feedback insert" on public.match_feedback
  for insert to authenticated
  with check (user_id = auth.uid() and source = 'app' and public.user_owns_match(match_id));

drop policy if exists "own feedback select" on public.match_feedback;
create policy "own feedback select" on public.match_feedback
  for select to authenticated
  using (user_id = auth.uid());

drop policy if exists "admin feedback select" on public.match_feedback;
create policy "admin feedback select" on public.match_feedback
  for select to authenticated
  using (public.is_admin_user(auth.uid()));

-- Admins need every user's arm for admin_match_feedback_daily's fallback
-- join (security_invoker). Additive: "read own assignments" is unchanged.
drop policy if exists "admin read all assignments" on public.experiment_assignments;
create policy "admin read all assignments" on public.experiment_assignments
  for select to authenticated
  using (public.is_admin_user(auth.uid()));

-- 5. Latest rating per (user, match). NOTE for the frontend: because of the
--    admin SELECT policy, an admin querying this view sees EVERY user's rows —
--    user-facing reads must filter .eq('user_id', <auth uid>) explicitly.
create or replace view public.match_feedback_latest
with (security_invoker = true) as
select distinct on (user_id, match_id)
       id, user_id, match_id, rating, reasons, reason_other, source, score_snapshot, created_at
  from public.match_feedback
 order by user_id, match_id, created_at desc, id desc;

revoke all on public.match_feedback_latest from anon;
grant select on public.match_feedback_latest to authenticated;

-- 6. Admin daily summary, from latest ratings. day = UTC date of the latest
--    rating; arm = arm at rating time (score_snapshot), falling back to the
--    current assignment, else 'none' (admins / pre-experiment users).
--    reason_counts counts 👎 reasons only: {"location": 3, ...}.
create or replace view public.admin_match_feedback_daily
with (security_invoker = true) as
with latest as (
  select (l.created_at at time zone 'utc')::date                     as day,
         coalesce(l.score_snapshot ->> 'arm', ea.arm, 'none')         as arm,
         l.user_id, l.rating, l.reasons
    from public.match_feedback_latest l
    left join public.experiment_assignments ea
      on ea.user_id = l.user_id and ea.experiment = 'application_support_v1'
   where public.is_admin_user(auth.uid())
),
totals as (
  select day, arm,
         count(*) filter (where rating = 'up')   as ratings_up,
         count(*) filter (where rating = 'down') as ratings_down,
         count(distinct user_id)                 as users_rating
    from latest
   group by day, arm
),
reason_totals as (
  select day, arm, jsonb_object_agg(reason, n order by reason) as reason_counts
    from (
      select day, arm, r as reason, count(*) as n
        from latest cross join lateral unnest(reasons) as r
       where rating = 'down'
       group by day, arm, r
    ) x
   group by day, arm
)
select t.day, t.arm,
       t.ratings_up::int, t.ratings_down::int, t.users_rating::int,
       coalesce(rt.reason_counts, '{}'::jsonb) as reason_counts
  from totals t
  left join reason_totals rt using (day, arm)
 order by t.day desc, t.arm;

revoke all on public.admin_match_feedback_daily from anon;
grant select on public.admin_match_feedback_daily to authenticated;
