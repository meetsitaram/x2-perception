# Approach terms: one sheet per term (2026-11-30)

**Update (s4x4 restart, LEDGER row 28):** multipliers bounded [0.5, 2.0] (was [0.5, 1.0]); pace threshold 0.5 m/s (full at 0.7); route speed cap ACP_VMAX_CAP=0.5; toe-to-face with the heel fallback (trail foot); new terms stall / in_place -50 / s. Anti-freeze table with these numbers in LEDGER row 28. The numbers below are the original derivation.

Code: `models/acp/code/acp/approach_terms.py` (functions, weights, multipliers), computed in training by `acp/zones.py:372-405`
(ACP_APPROACH=1, default off), added to the goal reward in `acp/env.py:821-824`, logged in `acp/train.py:529-541`
(`approach/rate_*`, `approach/lambda_*`, `approach/share_*`, `weighted/goal/app_*`). The same functions score deploy-sim
recordings in `models/acp/approach_score.py`. Unit tests: `acp/approach_terms_test.py`, 18 / 18 PASS.

## Numbers behind the weights
- Reward a crossing earns now (s3_v6f 34,500 logs, goal envs): move2goal 0.767 + standatgoal 0.139 + small terms = 0.91 per control step
  = 45.5 per s; a crossing window (1 m before the face to 0.6 m beyond, 0.6 m/s) takes ~2.7 s, so a crossing earns ~120.
- Value lost by a fall: the critic's mean value / return, ~53 (ppo/value_mean 53.0). Existing zone / strike terms: zone -0.0003 per
  step at stage 1; strike up to S = 4-8 per strike event (s3_v6z4 / variants).
- Raw (unit weight) values per beam, both feet, from `approach_score.py` on the deploy-sim recordings:

| | stance s | face s | liftoff (events) | clearance (events) | pace s |
|---|---|---|---|---|---|
| target: release, goal 0.9, beams 2-7 | 0.21 | 0.00 | 1.20 | 1.85 | 1.32 |
| walk-into-face: mean of the 9 bad runs (run2/3/4, 7 overnight pairs; all beams) | 0.54 | 0.18 | 0.29 | 0.68 | 1.48 |

- Rule: bad crossing costs 30-50 % of the ~120 a crossing earns, a target crossing ~0, one step's largest penalty (both feet at the face
  with full contact) <= 10 % of the fall loss (5.3). Ratios fixed: face = 2 x stance, clearance 2 / event, pace 1 / s (pace barely
  separates good from bad: 1.32 vs 1.48 s). Solving gives stance 44 / s, face 88 / s, liftoff 6 / event (W_BASE, approach_terms.py:93):
  bad crossing -38 (32 % of 120), target crossing ~0, largest step 2 x (44 + 88) x 0.02 = 5.3 (10 % of 53). Planned landings 25 / s
  (run4, the only bad run with a black box: 0.24 s per beam -> ~6 = 5 %).
- Multipliers (approach_terms.py:98-125): stance_gap = share of crossings whose stance gap (toe to face at lift-off) < 15 cm, target
  0.2, scales stance_near_face; face_before_lift = share of crossings whose foot touched a face in stance before lifting, target 0.1,
  scales face_contact_any_phase. Each lambda += 0.05 x (rate - target) per iteration, clamped to [0.5, 1.0]
  (0.5: bad crossing ~16 % of a crossing; 1.0: the 10 %-of-a-fall cap). Start 0.5; resumed from <run>/approach_state.json.
- Anti-freeze (the 2026-11-27 failure): standing still before a beam earns no progress and pays 0 (>= 15 cm back) to -88 / s (both toes
  at the face); a walk-into-face crossing nets ~120 - 38 = +82 (+101 at lambda 0.5); a target crossing ~+120 plus up to +11 from
  liftoff / clearance. Order: stand still (<= 0) < cross badly (+82) < cross well (+120): no reason to freeze. (Old side-hit term:
  -10 per step per foot, up to -40 / s, as large as move2goal itself.)

## 1 stance_near_face (penalty, per step, per foot) - approach_terms.py:56; zones.py:374-375
Rule: a foot on the floor (any phase) whose toe front is within 15 cm of a face ahead; growing to the face; 0 at 15 cm; 0 when the foot
stands on the beam top (no face ahead). Formula: (1 - clip(d, 0, 0.15) / 0.15)^2 x 1[d < 0.15] x on_floor. Weight -44 / s x lambda.
Tests: toe at the face 1.00; pressed 2 cm past 1.00; 7.5 cm back 0.25; 30 cm back 0; on the top 0; in the air 0 (PASS).
Smoke (zones.py, constructed course): 1 s standing with the toe at the face -> raw 0.93 s; 30 cm back -> 0; on the top -> 0.

## 2 face_contact_any_phase (penalty, per step, per foot) - approach_terms.py:60; zones.py:376-380
Rule: any contact of the foot's front with a face (toe point within 3 cm of it, below its top) with a horizontal force over 20 N, in
stance, low step or swing; scaled by the force, capped. Formula: clip(F_xy / 200 N, 0, 1). Weight -88 / s x lambda. Scorer: the
recordings hold no forces, so the penetration depth stands in (2 mm = cap). Tests: 150 N 0.75; 400 N 1.0 (PASS).
Smoke: 1 s standing pressed on the face at 150 N -> raw 0.75 s (plus stance 0.93 s): reward -54.

## 3 planned_near_face (penalty, per policy step, per foot) - approach_terms.py:64; zones.py:381-388
Rule: the planner's planned landing on the floor within 15 cm in front of a face. Formula: (1 - clip(d, 0, 0.15) / 0.15)^2 x valid.
Weight -25 / s. Tests: 3 cm before the face 0.64 (PASS). Smoke: planned landing 3 cm before the face for 1 s -> raw 0.69 s.
Scored only where a black box exists (run4): 0.24 s per beam.

## 4 liftoff_distance (reward, per crossing) - approach_terms.py:68; zones.py:389-391
Rule: the crossing swing leaves the floor 15-30 cm before the face; 0 below 5 cm. Formula: 0 for d <= 5 cm, linear to 1 at 15 cm, 1 to
30 cm, linear to 0 at 45 cm. Weight +6 / event. Tests: 25 cm 1.0; 10 cm 0.5; 3 cm 0 (PASS). Smoke: crossing lifting from 25 cm -> 1.0.

## 5 clearance (reward, per crossing) - approach_terms.py:74; zones.py:389-392
Rule: the sole's lowest point over the beam top while above it, up to 5 cm. Formula: clip(c / 0.05, 0, 1) (training: half at the toe's
and half at the heel's face-line crossing). Weight +2 / event. Tests: 5 cm 1.0; 1 cm 0.2 (PASS). Smoke: toe 5+ cm over -> 0.5 (toe half).

## 6 pace_near_obstacle (penalty, per step) - approach_terms.py:78; zones.py:393-396
Rule: pelvis speed above 0.45 m/s within 1 m before a face; nothing below 0.45 (never pushes below 0.35). Formula:
clip((v - 0.45) / 0.20, 0, 1) x 1[0 <= d <= 1 m]. Weight -1 / s. Tests: 0.40 m/s 0; 0.65 m/s 1; 2 m away 0 (PASS).
Smoke: 1 s at 0.65 m/s 0.5 m before the face -> raw 1.0 s, reward -1.

## Score of the deploy-sim recordings with these weights (multiplier 1; `approach_score.py`, per beam, both feet)
See the report table: release goal 0.9 beams 2-7 mean +0.3 (min -6.2, max +8.1); walk-into-face crossings -34 to -53 per beam in every
other run (run2 / run3 / run4 / 7 overnight pairs / 6 deg ramp).
