# Tier 1 batch noise — findings (2026-12-06)

Tier 1 (`src/tier1_rerank.py`) scores each user's candidates with Haiku 4.5 at
temperature 0, 40 job cards per request. The prompt says to score each job
independently, but a job's score depends on which other jobs share its request
and where it sits in the list. This note records how big that effect is, what
was tried, and what shipped. Experiment code: `scripts/tier1_noise_experiment.py`.

Users are labelled U1–U5 here; thresholds are each user's own
`scoring_weights.insert_threshold` × 100.

## Production data (no LLM calls)

- **Chunk sizes.** Over 14 days most Tier 1 chunks were full chunks of 40
  (profile/cause edits trigger full rescores): ~643 jobs/day, 278 of 345 chunks
  had 21–40 jobs.
- **Chunk-size bias is small.** Raw means differ by chunk size, but within the
  same user and vector-similarity quartile, 1–5-job chunks score 6.2 points lower
  and 6–20-job chunks 1.7 lower than 21–40-job chunks; share above threshold
  differs by only +0.3 / +1.2 points.
- **Missing scores.** 22 of 11,331 jobs got no score, all in chunks of 40, as
  contiguous runs mid-chunk (positions 11–16, 25–30), never the last job. They
  stay unverdicted and are re-offered next run.
- **Position effect.** Later positions score higher: partial r = +0.17
  controlling for similarity (n = 4,621).
- **Cost.** Tier 1 ≈ $0.23/day at Batches prices (bursty); ~317 input and
  ~88 output tokens per scored job.

## Experiment

5 users × 80 candidates (all rated jobs, then gate + vector survivors), real
profiles and cause rules, 3 orders (vector order + 2 seeded shuffles).

- **A** current prompt, chunks of 40 (production)
- **B** anchored rubric, chunks of 40
- **C** current prompt, chunks of 10
- **D** anchored rubric, chunks of 10
- **E** anchored rubric, one job per request (one order; order-independent by construction)

| Arm | Swing mean | Swing p90 | Flip rate | Position r | Mean | ≥ thr | Matches/user (of 80) | \|Δ\| vs E | Good − poor | $/100 jobs | $/day |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 14.0 | 27 | 15.0% | +0.14 | 55.5 | 12.8% | 10.2 | 8.6 | +0.9 | 0.038 | 0.25 |
| B | 12.1 | 23 | 24.2% | +0.17 | 60.5 | 19.6% | 15.7 | 9.9 | +0.6 | 0.038 | 0.25 |
| C | 13.0 | 23 | 17.0% | +0.07 | 52.6 | 15.6% | 12.5 | 7.0 | +7.9 | 0.050 | 0.32 |
| D | 11.1 | 20 | 20.5% | +0.07 | 57.3 | 20.3% | 16.3 | 7.1 | +4.6 | 0.050 | 0.33 |
| E | — | — | — | — | 54.0 | 13.0% | 10.4 | — | +8.8 | 0.173 | 1.11 |

Swing = a job's max − min score across the 3 orders. Flip = its above/below-
threshold decision differs between orders. Position r = correlation between
position in chunk and deviation from the job's own mean. Good − poor = mean score
of thumbs-up minus thumbs-down jobs (only 7 up / 10 down, nearly all one user —
a hint, not evidence). Costs at Batches prices; $/day at the last 14 days' volume.

Takeaways:

- **The anchored rubric doesn't remove noise.** Swing drops only 14 → 12; it
  lifts scores ~5 points toward the 75 bar, so flips *rise* and matches go up
  ~55–60%. Shipping it would require recalibrating thresholds.
- **Chunks of 10 halve the position effect** (+0.14 → +0.07) but barely reduce
  swing, for ~30% more cost.
- **Single-job scoring (E)** matches today's overall calibration (13.0% vs 12.8%
  above threshold) but moves individual users a lot (one user 7.7 → 24 matches,
  another 6.3 → 1) and costs ~4.5×. Prompt caching never engages: shared prefixes
  are 2,250–3,470 tokens, below Haiku 4.5's 4,096-token minimum. **Not shipped —
  pinned on cost.**
- Only arm B reproduced the mid-chunk skip (positions 14–16 of 40).
- Experiment spend: $5.62 (synchronous).

Example swings in arm A (vector / shuffle 1 / shuffle 2): an AGI-safety short
course 20/65/30; a head-of-special-projects role 72/52/28; a governance
grantmaker role 68/70/30.

## Shipped: hashed chunk order ("hashed-v1")

Free partial fix. Which jobs reach Tier 1 is unchanged (top `TIER1_MAX_PER_USER`
by similarity); before chunking, each user's cards are sorted by
`sha256(f"{user_id}:{job_id}")` instead of similarity. Deterministic, independent
of input order, and spreads the strongest candidates across chunks. Manifest
entries and new verdicts' `rationale` carry `"order": "hashed-v1"`; batches
submitted before the change stay untagged. Existing verdicts were **not**
rescored — hashed order applies only to jobs scored from now on. Prompt, model,
chunk size and thresholds unchanged.

### Check: arm A, vector order vs hashed order (2 users, same 80 jobs, same prompts)

| | U1 (threshold 75) | U5 (threshold 65) |
|---|---:|---:|
| Mean score, vector → hashed | 63.2 → 48.9 (−14.3) | 49.5 → 51.1 (+1.6) |
| Δ, 20 most similar jobs | −5.5 | +1.8 |
| Δ, other 60 | −17.3 | +1.5 |
| Same Δs for the random shuffles (top 20 / others) | −0.5 / −10.6 | −0.6 / −0.4 |
| Threshold crossings, up / down | 0 / 11 | 8 / 1 |
| One shuffle's crossings, up / down | 2 / 9 | 8 / 3 |
| Matches of 80, vector → hashed | 15 → 4 | 15 → 22 |

Top-similarity jobs were **not** being scored low. The bias ran the other way:
in similarity order, a user's least similar jobs were chunked together and rated
against each other, which inflated them into false matches (about +17 for U1's
40 least similar jobs). Mixed with stronger jobs they drop back. U5 shows no
systematic effect. Hashed order behaves like a random shuffle, as expected; its
threshold crossings are about the size of a shuffle's. Check cost: $0.125.

## Open

- Order noise of ~11–14 points remains in every chunked arm.
- Single-job scoring would be affordable if the shared prefix reached 4,096
  tokens (cacheable: ~$0.07/100 jobs, ~1.7× today), untested; Batches don't
  guarantee cache hits.
- Revisit per-user thresholds only after a couple of weeks of hashed-v1 scores
  and ratings.
