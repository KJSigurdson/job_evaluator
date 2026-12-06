-- Cause preferences: a ranked, weighted list of nine cause areas (+ a custom
-- "Other"), set manually, from the Cause Compass quiz, or migrated from the old
-- onboarding multi-select. Also: Cause Compass quiz runs and funnel events.
-- 6 Dec 2026.
--
-- SOURCE OF TRUTH from now on: public.cause_preferences_current (latest
-- cause_preferences row per user). profiles.cause_areas / cause_areas_other
-- become legacy: the pipeline reads them only as a fallback for users with no
-- cause_preferences row, and the frontend stops writing them.
--
-- Semantics (decided 6 Dec 2026):
--   ranking   jsonb array of {cause, rank, weight} for INCLUDED causes.
--             rank 1 = most preferred; ties share a rank. weight = share,
--             summing to 1. Default (non-custom) weights give each distinct
--             rank level points: with L levels the top level gets L points
--             and the bottom level 1; weight = points / total points.
--             3 untied -> 50/33/17. 2 tied, nothing else -> 50/50.
--   excluded  "never" causes.
--               manual   = every catalogue cause the user did not rank
--               quiz     = causes marked Never in the quiz
--               migrated = none: causes the user never saw share the
--                          lowest rank instead
--             A never cause does NOT rule out a job that is also tagged with
--             an included cause (enforced in the pipeline's prompt, not here).
--   other_label  free text for the custom "other" cause, required when
--                "other" is ranked.
--
-- Append-only, like match_feedback: changing priorities inserts a new row.
-- No UPDATE/DELETE grants or policies for authenticated. created_at is pinned
-- server-side so a client can't backdate a row to win "current".

-- 0. Shared helper: pin created_at on insert.
create or replace function public.pin_created_at()
returns trigger
language plpgsql
as $$
begin
  new.created_at := now();
  return new;
end;
$$;

-- 1. Cause catalogue (single source of ids/labels for frontend and pipeline).
--    The first four ids are the existing profiles.cause_areas slugs, unchanged.
create table if not exists public.cause_catalog (
  id               text primary key,
  label            text not null,
  sort_order       int  not null,
  in_donor_compass boolean not null default false
);

insert into public.cause_catalog (id, label, sort_order, in_donor_compass) values
  ('ai_safety',        'AI safety & governance',        1,  true),
  ('biosecurity',      'Biosecurity & pandemics',       2,  true),
  ('nuclear_security', 'Nuclear security',              3,  true),
  ('climate_change',   'Climate change',                4,  false),
  ('broad_society',    'Broad improvements to society', 5,  false),
  ('ea_community',     'EA community building',         6,  false),
  ('global_health',    'Global health & development',   7,  true),
  ('mental_health',    'Mental health & wellbeing',     8,  false),
  ('animal_welfare',   'Animal welfare',                9,  true),
  ('other',            'Other',                         10, false)
on conflict (id) do update
  set label = excluded.label,
      sort_order = excluded.sort_order,
      in_donor_compass = excluded.in_donor_compass;

alter table public.cause_catalog enable row level security;
revoke all on public.cause_catalog from anon, authenticated;
grant select on public.cause_catalog to authenticated;
grant all on public.cause_catalog to service_role;

drop policy if exists "read cause catalog" on public.cause_catalog;
create policy "read cause catalog" on public.cause_catalog
  for select to authenticated
  using (true);

-- 2. Cause Compass quiz runs (raw answers + computed result, every completion).
create table if not exists public.cause_compass_runs (
  id                uuid primary key default gen_random_uuid(),
  user_id           uuid not null references public.profiles(user_id) on delete cascade,
  quiz_version      text not null,
  answers           jsonb not null,
  motivation        jsonb not null,
  own_answers_share numeric not null,
  result            jsonb not null,   -- [{cause, rank, score, excluded}], as computed by causeCompass.ts
  created_at        timestamptz not null default now(),
  constraint cause_compass_runs_share_check check (own_answers_share between 0 and 1),
  constraint cause_compass_runs_result_check check (jsonb_typeof(result) = 'array')
);

create index if not exists cause_compass_runs_user_created_idx
  on public.cause_compass_runs (user_id, created_at desc);

drop trigger if exists trg_cause_compass_runs_pin_created on public.cause_compass_runs;
create trigger trg_cause_compass_runs_pin_created
before insert on public.cause_compass_runs
for each row execute function public.pin_created_at();

-- 3. Cause preferences (the current priorities, versioned).
create table if not exists public.cause_preferences (
  id             uuid primary key default gen_random_uuid(),
  user_id        uuid not null references public.profiles(user_id) on delete cascade,
  source         text not null,
  ranking        jsonb not null,
  excluded       text[] not null default '{}',
  other_label    text null,
  weights_custom boolean not null default false,
  quiz_run_id    uuid null references public.cause_compass_runs(id) on delete set null,
  created_at     timestamptz not null default now(),
  constraint cause_preferences_source_check check (source in ('manual', 'quiz', 'migrated')),
  constraint cause_preferences_other_label_check check (char_length(other_label) <= 120)
);

create index if not exists cause_preferences_user_created_idx
  on public.cause_preferences (user_id, created_at desc);

-- Validation + created_at pin. Refuses malformed rankings from any writer
-- (app, SQL editor, future service-role code).
create or replace function public.cause_preferences_validate()
returns trigger
language plpgsql security definer set search_path = public
as $$
declare
  v_n        int;
  v_distinct int;
  v_sum      numeric;
  v_bad      text;
begin
  new.created_at := now();
  new.excluded := coalesce(new.excluded, '{}');

  if jsonb_typeof(new.ranking) is distinct from 'array' or jsonb_array_length(new.ranking) = 0 then
    raise exception 'cause_preferences: ranking must be a non-empty array' using errcode = '22023';
  end if;

  select count(*), count(distinct e ->> 'cause'), coalesce(sum((e ->> 'weight')::numeric), 0)
    into v_n, v_distinct, v_sum
    from jsonb_array_elements(new.ranking) e;

  if v_n <> v_distinct then
    raise exception 'cause_preferences: a cause appears twice in ranking' using errcode = '22023';
  end if;
  if abs(v_sum - 1) > 0.01 then
    raise exception 'cause_preferences: weights sum to %, expected 1', v_sum using errcode = '22023';
  end if;
  if exists (select 1 from jsonb_array_elements(new.ranking) e
              where (e ->> 'rank') is null or (e ->> 'rank')::int < 1
                 or (e ->> 'weight') is null or (e ->> 'weight')::numeric < 0) then
    raise exception 'cause_preferences: every ranking item needs rank >= 1 and weight >= 0' using errcode = '22023';
  end if;

  select x into v_bad
    from (select e ->> 'cause' as x from jsonb_array_elements(new.ranking) e
          union all select unnest(new.excluded)) all_ids
   where not exists (select 1 from public.cause_catalog c where c.id = all_ids.x)
   limit 1;
  if v_bad is not null then
    raise exception 'cause_preferences: unknown cause %', v_bad using errcode = '22023';
  end if;

  if exists (select 1 from jsonb_array_elements(new.ranking) e where (e ->> 'cause') = any (new.excluded)) then
    raise exception 'cause_preferences: a cause is both ranked and excluded' using errcode = '22023';
  end if;
  if exists (select 1 from jsonb_array_elements(new.ranking) e where e ->> 'cause' = 'other')
     and nullif(btrim(new.other_label), '') is null then
    raise exception 'cause_preferences: "other" is ranked but other_label is empty' using errcode = '22023';
  end if;

  if new.source = 'quiz' then
    if new.quiz_run_id is null or not exists (
         select 1 from public.cause_compass_runs r
          where r.id = new.quiz_run_id and r.user_id = new.user_id) then
      raise exception 'cause_preferences: quiz rows need a quiz_run_id owned by the same user' using errcode = '42501';
    end if;
  elsif new.quiz_run_id is not null then
    raise exception 'cause_preferences: quiz_run_id is only allowed on quiz rows' using errcode = '22023';
  end if;

  return new;
end;
$$;

drop trigger if exists trg_cause_preferences_validate on public.cause_preferences;
create trigger trg_cause_preferences_validate
before insert on public.cause_preferences
for each row execute function public.cause_preferences_validate();

-- 4. Cause Compass funnel events (started / completed / which result kept).
create table if not exists public.cause_compass_events (
  id          uuid primary key default gen_random_uuid(),
  user_id     uuid not null references public.profiles(user_id) on delete cascade,
  event       text not null,
  run_id      uuid null references public.cause_compass_runs(id) on delete set null,
  created_at  timestamptz not null default now(),
  constraint cause_compass_events_event_check
    check (event in ('started', 'completed', 'kept_quiz', 'kept_manual'))
);

create index if not exists cause_compass_events_user_created_idx
  on public.cause_compass_events (user_id, created_at desc);

drop trigger if exists trg_cause_compass_events_pin_created on public.cause_compass_events;
create trigger trg_cause_compass_events_pin_created
before insert on public.cause_compass_events
for each row execute function public.pin_created_at();

-- 5. RLS: own insert + own select, admin select. Append-only.
alter table public.cause_compass_runs   enable row level security;
alter table public.cause_preferences    enable row level security;
alter table public.cause_compass_events enable row level security;

revoke all on public.cause_compass_runs, public.cause_preferences, public.cause_compass_events from anon, authenticated;
grant select, insert on public.cause_compass_runs, public.cause_preferences, public.cause_compass_events to authenticated;
grant all on public.cause_compass_runs, public.cause_preferences, public.cause_compass_events to service_role;

drop policy if exists "own compass runs insert" on public.cause_compass_runs;
create policy "own compass runs insert" on public.cause_compass_runs
  for insert to authenticated with check (user_id = auth.uid());
drop policy if exists "own compass runs select" on public.cause_compass_runs;
create policy "own compass runs select" on public.cause_compass_runs
  for select to authenticated using (user_id = auth.uid());
drop policy if exists "admin compass runs select" on public.cause_compass_runs;
create policy "admin compass runs select" on public.cause_compass_runs
  for select to authenticated using (public.is_admin_user(auth.uid()));

drop policy if exists "own cause prefs insert" on public.cause_preferences;
create policy "own cause prefs insert" on public.cause_preferences
  for insert to authenticated with check (user_id = auth.uid() and source in ('manual', 'quiz'));
drop policy if exists "own cause prefs select" on public.cause_preferences;
create policy "own cause prefs select" on public.cause_preferences
  for select to authenticated using (user_id = auth.uid());
drop policy if exists "admin cause prefs select" on public.cause_preferences;
create policy "admin cause prefs select" on public.cause_preferences
  for select to authenticated using (public.is_admin_user(auth.uid()));

drop policy if exists "own compass events insert" on public.cause_compass_events;
create policy "own compass events insert" on public.cause_compass_events
  for insert to authenticated with check (user_id = auth.uid());
drop policy if exists "own compass events select" on public.cause_compass_events;
create policy "own compass events select" on public.cause_compass_events
  for select to authenticated using (user_id = auth.uid());
drop policy if exists "admin compass events select" on public.cause_compass_events;
create policy "admin compass events select" on public.cause_compass_events
  for select to authenticated using (public.is_admin_user(auth.uid()));

-- 6. Current priorities per user. NOTE for the frontend: because of the admin
--    SELECT policy, an admin querying this view sees EVERY user's row —
--    user-facing reads must filter .eq('user_id', <auth uid>) explicitly.
create or replace view public.cause_preferences_current
with (security_invoker = true) as
select distinct on (user_id)
       id, user_id, source, ranking, excluded, other_label, weights_custom, quiz_run_id, created_at
  from public.cause_preferences
 order by user_id, created_at desc, id desc;

revoke all on public.cause_preferences_current from anon;
grant select on public.cause_preferences_current to authenticated;

-- 7. Backfill: one 'migrated' row per profile that has old cause selections and
--    no cause_preferences row yet (re-running this file is a no-op for them).
--    Selected causes (+ "other" when cause_areas_other has text) tie at rank 1;
--    every catalogue cause they never saw ties at rank 2. Default weights:
--    rank 1 = 2 points, rank 2 = 1 point. Slugs not in the catalogue are dropped.
with prof as (
  select p.user_id,
         array(select distinct s
                 from unnest(coalesce(p.cause_areas, '{}'::text[])) s
                where s in (select id from public.cause_catalog where id <> 'other')) as sel,
         nullif(btrim(p.cause_areas_other), '') as other_label
    from public.profiles p
   where not exists (select 1 from public.cause_preferences cp where cp.user_id = p.user_id)
),
tops as (
  select user_id, other_label,
         sel || case when other_label is not null then array['other'] else '{}'::text[] end as top
    from prof
),
items as (
  select t.user_id, t.other_label, c.id as cause, c.sort_order,
         case when c.id = any (t.top) then 1 else 2 end as rnk
    from tops t
   cross join public.cause_catalog c
   where cardinality(t.top) > 0
     and (c.id <> 'other' or c.id = any (t.top))
),
levels as (
  select user_id, max(rnk) as n_levels from items group by user_id
),
points as (
  select i.*, (l.n_levels - i.rnk + 1) as pts
    from items i join levels l using (user_id)
),
totals as (
  select user_id, sum(pts) as total from points group by user_id
)
insert into public.cause_preferences (user_id, source, ranking, excluded, other_label, weights_custom)
select p.user_id,
       'migrated',
       jsonb_agg(jsonb_build_object('cause', p.cause, 'rank', p.rnk,
                                    'weight', round(p.pts::numeric / t.total, 4))
                 order by p.rnk, p.sort_order),
       '{}'::text[],
       max(p.other_label),
       false
  from points p
  join totals t using (user_id)
 group by p.user_id;
