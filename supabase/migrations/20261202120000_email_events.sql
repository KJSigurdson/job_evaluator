-- Resend webhook events for match digests. Append-only; service role writes.
create table public.email_events (
  id          bigint generated always as identity primary key,
  svix_id     text not null unique,          -- idempotency: Resend retries
  email_id    text not null,
  event_type  text not null check (event_type in (
                'email.sent','email.delivered','email.delivery_delayed',
                'email.opened','email.clicked','email.bounced',
                'email.complained','email.failed','email.suppressed')),
  category    text not null,
  audience    text,                          -- 'admin' | 'user'
  arm         text,
  occurred_at timestamptz not null,
  link_path   text,                          -- clicks only: host+path, no query
  user_agent  text,                          -- opens/clicks only
  received_at timestamptz not null default now()
);
create index email_events_email_id_idx    on public.email_events (email_id);
create index email_events_occurred_at_idx on public.email_events (occurred_at);

alter table public.email_events enable row level security;
revoke all on public.email_events from anon, authenticated;

create or replace function public.admin_email_metrics(
  p_days int default 30, p_include_admin boolean default false)
returns table (day date, sent int, delivered int, opened int, clicked int,
               bounced int, complained int,
               open_rate numeric, click_rate numeric)
language sql stable security definer set search_path = public
as $$
  with per_email as (
    select email_id,
           min(occurred_at) filter (where event_type = 'email.sent') as sent_at,
           bool_or(event_type = 'email.delivered')  as delivered,
           bool_or(event_type = 'email.opened')     as opened,
           bool_or(event_type = 'email.clicked')    as clicked,
           bool_or(event_type = 'email.bounced')    as bounced,
           bool_or(event_type = 'email.complained') as complained,
           bool_or(audience = 'admin')              as is_admin
    from email_events
    where category = 'match_digest'
    group by email_id
  ),
  agg as (
    select (sent_at at time zone 'utc')::date as day,
           count(*)                           as sent,
           count(*) filter (where delivered)  as delivered,
           count(*) filter (where opened)     as opened,
           count(*) filter (where clicked)    as clicked,
           count(*) filter (where bounced)    as bounced,
           count(*) filter (where complained) as complained
    from per_email
    where sent_at is not null
      and (p_include_admin or not coalesce(is_admin, false))
    group by 1
  ),
  days as (
    select generate_series(
             (now() at time zone 'utc')::date - (greatest(p_days, 1) - 1),
             (now() at time zone 'utc')::date,
             interval '1 day')::date as day
  )
  select d.day,
         coalesce(a.sent, 0)::int, coalesce(a.delivered, 0)::int,
         coalesce(a.opened, 0)::int, coalesce(a.clicked, 0)::int,
         coalesce(a.bounced, 0)::int, coalesce(a.complained, 0)::int,
         round(a.opened::numeric  / nullif(a.delivered, 0), 3),
         round(a.clicked::numeric / nullif(a.delivered, 0), 3)
  from days d left join agg a using (day)
  where public.is_admin_user(auth.uid())
  order by d.day;
$$;

revoke all on function public.admin_email_metrics(int, boolean) from public, anon;
grant execute on function public.admin_email_metrics(int, boolean) to authenticated;
