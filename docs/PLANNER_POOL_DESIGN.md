# Planner pool: route batches, per-route quality ranking and a persistent archive (proposal, 2026-11-30)

Status: proposal, agreed in direction with the user on 2026-11-30; not coded yet. To be built behind a switch and A/B tested locally
(planner-only fine-tune) before it goes into the Nebius fresh run.

## Why

The ACP planner learns its contact targets from the tracker's successful walks (stage-3 hindsight buffer, `TileReplay`,
`models/acp/code/acp/planner.py` 176-268). Today:

- Capacity 1,500,000 samples (`--replay 1500000`, `acp/train.py` 144), partitioned by tile (one goal route, 5,683 in v5u, or one
  reference clip). Each tile's share is capacity / tiles present, about 200-250 samples (4-5 s of walking) per tile, while a route
  episode is 10-15 s. So a route keeps about one walk at a time and the pool churns constantly: a route's one good walk can be
  evicted by an unrelated route before the planner has learned from it (user: "that's not good").
- Ranking is one number: positive mechanical work per metre of initial goal distance (lower is better). It ignores obstacle and wall
  contacts and stability, so a scuffing walk with less effort beats a clean careful one.
- Sampling is uniform over types, then tiles, then samples: no preference for better walks.
- ACP_CLEAN_HINDSIGHT (no side hits) exists but is off, and checks only feet pushed sideways and knees.

## 1. Per-route quality score (user: "whatever metric - it has to be per-route only")

Compared only between walks on the same route (same tile, route id, spawn, level); lower is better:

    Q = contacts + 0.2 x instability, work per metre only as a tie-break

- contacts, toe-only (user rule): face hits, taps on obstacle tops, stair-nosing touches, strikes, stumbles; plus 2 x wall / side
  contacts by any body other than the feet (arms, shins, hips brushing walls, rails, posts).
- instability: torso roll, pitch and rate (95th percentile), lateral sway, share of footholds with poor support or near an edge.
- speed is not in Q (it would favour slow walks; speed has its own reward band).
- No absolute admission threshold and no per-family / per-level floors (user: every route has its own obstacle challenges).

Checked on our walks (CPU, docs/EXPERIMENTS_4X4_LIFT.md "Planner hindsight quality score (proposal)"):
- User's GOOD reference (release, goal 0.9, beam 7) scores 0.36, best of 11 deploy-sim runs; BAD reference (s3_v6z4 beam 3) 7.13,
  worst of its run.
- Harvest, 18,427 walks on 6,844 routes (6,082 with 2+ walks): walks on the same route differ in contact count on 71 % of routes;
  no goal length is reliably the clean one; the fewest-contact walk is also the most stable on only 56 % (stability is a real second
  criterion); a corridor route has 0 wall brushes at goal 1.0 and 16 at 0.85, and the ranking keeps the 1.0 walk.

## 2. Route batches (user: "swap out specific tiles at periodic batches ... more envs per route")

- Train a batch of routes at a time with many environments per route (about 10-20 per route) instead of 1-2 environments on each of
  ~6,000 routes. On 8 GPUs (~96,000 environments) a batch can be ~5,000 routes at ~20 each.
- Rotate every 250 iterations (user: "roughly every 15 or 30 minutes worth of training"): ~15 min on the local RTX 5090 (~4 s/it),
  ~30 min on the 8-GPU node (~6-7 s/it). Iteration-based, so the schedule does not change with machine speed or restarts; it also
  lines up with the 250-iteration checkpoint / scoring cadence.
- Which routes form the next batch: the existing equal family shares, difficulty curriculum and route-adaptive sampling
  (ACP_ROUTE_ADAPT=0.3) decide; the quality score only decides which walks of a route the planner learns from.
- Forgetting guard: each batch keeps ~30 % of environments on random routes from all families, so the tracker keeps practising
  everything.

## 3. Persistent archive (user: "save them before the next batch sampling")

- At the end of each batch, each route's best 3 walks (by Q, within the route) go to a persistent archive (CPU memory / disk), not
  evictable by other routes. A route's slots change only when that route comes back and produces a better walk (it enters only if it
  beats the route's current worst kept walk).
- The planner learns from the archive (all routes), not only the current batch, so rotated-out routes keep teaching it. Within a
  route, walks are weighted by rank (2^-rank); targets whose contact had an event (strike, face contact) within +-0.2 s weigh 0.25.
- Size: ~6,000 routes x 3 walks x ~500 steps ~ 9 million samples: fine in CPU memory, streamed to the GPU in chunks.

## Plan

1. Code (behind switches, default off; unit tests): per-route Q in the Recorder and TileReplay key / weights (~120 lines), route-batch
   assignment in the environment, the archive with save-before-rotation and chunked sampling.
2. A/B locally once the desktop GPU is free: planner-only fine-tune (tracker frozen) with Q + batches + archive vs the current
   work-per-metre pool. Judge on per-route Q of the kept walks, the planner targets' edge margin, and deploy-sim face contacts.
3. Into the Nebius fresh run only if the A/B shows gains.

Related: docs/EXPERIMENTS_4X4_LIFT.md (investigation log; "Planner hindsight quality score (proposal)" and the Nebius plan),
agentic/docs/USER_RULES.md (2026-11-30 late entries).
