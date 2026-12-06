-- Fix for the 20261206120000 backfill, which was applied with picks at 2 points
-- and every other cause at 1 point (diluting picks to ~46% for a 3-pick user).
--
-- Corrected semantics for 'migrated' rows (decided 6 Dec 2026):
--   * picks (rank 1)            -> rank 1, weight split equally
--   * causes the user SAW in the old multi-select but didn't pick
--     (ai_safety, biosecurity, global_health, animal_welfare)
--                               -> left out of ranking: no boost, not a never
--                                  (same as before the change)
--   * causes added since sign-up (never seen)
--                               -> rank 2, weight 0 = neutral. The pipeline renders
--                                  these on a "Not asked about yet (neutral)" line.
--
-- Append-only: inserts a corrected row for every user whose CURRENT row is still
-- 'migrated'; the new row becomes current. Rerunning inserts identical rows.
insert into public.cause_preferences (user_id, source, ranking, excluded, other_label, weights_custom)
select c.user_id,
       'migrated',
       (select jsonb_agg(x.item order by x.rnk, x.sort_order)
          from (
            select jsonb_build_object('cause', cc.id, 'rank', 1, 'weight', round(1.0 / k.n, 4)) as item,
                   1 as rnk, cc.sort_order
              from public.cause_catalog cc
             where cc.id = any (k.picks)
            union all
            select jsonb_build_object('cause', cc.id, 'rank', 2, 'weight', 0),
                   2, cc.sort_order
              from public.cause_catalog cc
             where cc.id not in ('ai_safety', 'biosecurity', 'global_health', 'animal_welfare', 'other')
               and not (cc.id = any (k.picks))
          ) x),
       '{}'::text[],
       c.other_label,
       false
  from public.cause_preferences_current c
 cross join lateral (
   select count(*) as n, array_agg(e ->> 'cause') as picks
     from jsonb_array_elements(c.ranking) e
    where (e ->> 'rank')::int = 1
 ) k
 where c.source = 'migrated'
   and k.n > 0;
