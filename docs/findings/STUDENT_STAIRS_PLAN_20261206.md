# Depth student retrain for the NIST stairs: plan (2026-12-06, plan only)

Status: PLAN. Nothing started, nothing committed, the running runs (acp8 slab19D_8gpu, acp2 slab19Dpl_1gpu) untouched.
Written 2026-12-06 ~18:30 PT. Evidence: `docs/FINDINGS.md` X19, X16; `eval/out/nist_v4_app_20261206/` (table.md, stairs_*.txt,
tools/scan_err.py); student code `models/acp_depth/` (fine_student.py, train_fine.py, collect.py, kit_C/); history
`agentic/state/acp2.md` (student sections, rounds C_d..C_f).

## Decision (user, 2026-12-06, relayed by the coordinator)

"hold off on the student. we will train against the latest successful checkpoint we get from today's training".
- Teacher pair = the best checkpoint of slab19D_8gpu or slab19Dpl_1gpu, picked once it passes its own scores. Not 32,500.
- Nothing starts now, not even CPU collection against 32,500. Only the CPU prep of section 5b is made ready (code + tests, run
  against no pair) so the chain can start the moment the pair is chosen.

## What is wrong (the starting point)

| ours_v4, 150 trials | to the end | NIST stairs up (of climbs reaching the foot) |
|---|---|---|
| teacher 32,500 on true maps | 134 (89 %) | 134/137 (98 %) |
| robot bundle 32,500 + C_c_a | 87 (58 %) | 88/104 (85 %) |
| student map to the planner only (50) | 43 (86 %) | 43/44 (98 %) |
| student scan to the tracker only (50) | 31 (62 %) | 32/38 (84 %) |

- The stair losses come from the 63-point tracker scan. Points within 4 cm of a tread front are off 5-6 cm (p50), p90 17-21 cm.
  The student reads the nose too LOW: plan-map edge-band bias on treads 3-5 is -3 to -10 cm, top within 3 cm only 35-45 %.
  So the toe is below the nose in 10-35 % of crossings (teacher 0-6 %), then knee / shin hits and falls (all 16 stair failures).
- Whole course: the bundle also loses 18 on curbs / 4x4s and 27 on the wedges. The planner-only student loses 4 on the wedges
  (teacher 1), so the planner map also matters there, not only the tracker scan.
- Why the existing fixes did not help. The fine-map loss already weights step cells 5x (`--edge-w 4`). Round C_f (2026-12-05) weighted
  the whole tracker loss 4x (TRACK_W=4): val track error 0.89 -> 0.82 cm, closed loop no better (41/50). A uniform weight is
  averaged over mostly-flat points; the mean val error is the wrong yardstick. The target has to be the edge band, in centimetres
  at p90, and the sign of the error (under-reading a nose is what trips the robot).
- Two structural causes to check, not guess (5b, tests T2 / T3):
  1. The tracker points are bilinear samples of the 2.5 cm fine map (`FineStudent.sample`). Across a riser bilinear blends the
     two treads within one cell; a soft (ramped) map edge widens that to several cells.
  2. Memory is 13 frames (lags 4 / 8 / 12, 0.5 s). The waist camera (pitch -2.0) does not see the feet. On a flight (5.5 s for
     5 treads) the area under the tracker points was last seen more than 0.5 s earlier, so it is guessed (30-53 % of the planner
     map is guessed; under the feet it is likely worse).

## Toe under the next tread (user rule, 2026-12-06)

"toe tucks under the next tread. --- never do that. that is a tripping hazard when it tries to raise."
NIST open risers: run 23.5 cm, tread 26.7 cm, so the back 3.2 cm of each tread is under the next nose.

(a) Metric and gate.
- Metric: per stair landing (a foot touchdown on tread k that carries weight), toe tip x vs the next nose x (tread k+1 front).
  Report the share of landings with toe past the next nose, and the share within 2 cm of it. Per tread, per run, with n.
  The current script counts frames ("stance 8-16" events per 50 trials), not landings; it becomes a per-landing count in
  `eval/out/nist_v4_app_20261206/tools/stairs_v4.py` (5b, T5).
- Today's numbers (frame events, toe under a board while in stance): teacher 32,500 fixed 8 / vary 0 / pad 0; bundle fixed 11,
  vary 10, pad 9; planner-only 11; tracker-only 16. So the teacher pair itself does it (on the fixed variant).
- Gate. Student bundle: no more landings past the nose than its teacher pair on true maps (the student must add none).
  0 % on the shipped bundle is the target; it is realistic only after the policy is trained for it (b). If the chosen pair is
  above 0 % on true maps, the bundle ships on the relative gate and the 0 % gate moves to the next tracker / planner run.

(b) Training side, for the next tracker / planner run (not this student round; ours, not the paper; reward-hacking table first).
- Penalty on a landed toe under an overhang: at touchdown, toe tip cell inside an "overhang mask" (cells under a solid whose
  underside is above the foot, precomputed per tile from the boxes: open-riser and nosed stairs, the NIST stair tile). Fires once per
  landing, not per step of stance.
- Foothold clean-up margin: planner footholds on stairs are moved / rejected unless the toe tip is >= 2 cm behind the next height
  step up in the planner map (= behind the next nose, see c).
- Reward-hacking check (track rule of 2026-11-14), on CPU before the run: per-term reward per second for (A) standing / stepping in
  place at the stair foot under a walk command vs (B) climbing with landings at the true foot positions of the teacher's climbs.
  The penalty only fires on landings that climbing produces, so (B) loses reward and (A) does not: the weight must stay below the
  per-landing progress reward, and (B) must still pay more than (A). Table in the ledger row.

(c) Does the student have to represent the overhang? No, and a 2.5D map cannot. The labels are the top surface (maximum height),
so in the map the next tread starts at its NOSE: the 3.2 cm under the overhang read as the upper tread. "Toe behind the next nose"
is the same as "toe behind the next step up in the map". What the policy needs is the step at the right place: the student's
edge position must be within the 2 cm margin, so the gate on edge position (below) is <= 1.5 cm p50, <= 3 cm p90. No new
channel needed. Check in T1 that the label raster is the top surface on the NIST stair tile.

## 1. Teacher pair

- Decided (user): the best checkpoint of slab19D_8gpu / slab19Dpl_1gpu, picked once it passes its scores. At the current rates
  (acp8 ~4.5 it/min, acp2 ~5 it/min, both at ~35,050 at 18:20 PT) both reach 37,500 around 02:00-03:30 PT 12-07, later than the
  "~7 h" estimate. An earlier pair can be picked if it passes.
- Transfer between pairs:
  - Labels are true terrain scans: pair-independent. The pair only sets which states DAgger visits (gait, foot placement,
    pace on the flight). The new pairs come from the slab / stair work, so their stair states differ: DAgger with the chosen pair.
  - The observation normaliser lives in the pair (actor.npz: mean / std per input, folded into the tracker ONNX). The student
    outputs raw metres (height minus root height), so its output does not change with the pair, but the SAME error in metres becomes
    error / std in the policy's input. A pair with a smaller std on the near-feet scan points is more sensitive to the student.
    Check on CPU when the pair is picked (T6): ratio of per-point std of the 63 scan inputs, new pair vs 32,500; points with
    ratio < 0.8 get a tighter edge target.
  - Planner: same reasoning for the 187 points (slab19Dpl trains the planner; its normaliser may move more than slab19D's).

## 2. Data

Courses (extended_v5 training tiles, kit_C exclusions kept; eval seeds 2000-2049 never used):
| share | what | why |
|---|---|---|
| 35 % | stairs: the NIST training tile app_nist (md5 5baa9186, r3) stair routes; nosed_stairs, real_stairs; captured garage / home stairs (tp_train tiles) | stair losses |
| 15 % | 19 cm slab and two-step block stairs (blocks tile) | slab work of slab19D |
| 15 % | 4x4s / curbs (single_beams, beam_fields, NIST K-rail curbs on app_nist) | 18 losses |
| 20 % | wedges, wedge_field, slopes (incl. app_nist wedge routes) | 27 losses, planner map too |
| 15 % | homes, street_front, tight_spots | walls (X16) |

- Held-out note: the user approved the apparatus TRAINING tiles (ext_app_nist / ext_app_ours) for policy training (2026-12-03 / 12-04).
  The student uses the same tile, never the eval route or eval seeds. ours_v4 is then no longer fully held out for the student:
  the held-out stair check is the garage stairs route plus the excluded nosed / real stair tiles (G3). Coordinator to confirm.
- Frame weighting in training: frames with the pelvis within 1.5 m before a step up >= 5 cm, or on a flight, sampled 3x.
- Walls in labels (X16): T1 checks whether the recorded fine labels carry wall heights (homes, street_front, app_nist partition).
  If not, stamp tile_walls + prop boxes into the label raster in collect (max of physics raster, walls, props, as route_seen_maps does).
- Camera and robot: waist mount, pitch -2.0 / roll 0.0, known spread 2,1; hidden mount error 1 cm / 1.5 deg / 1 deg FOV; delay
  60-120 ms in the loop; D435 noise; proprioception noise 0.01. Unchanged from flags_C.env (the robot's measured mount).
- Volume: round 1 record + DAgger ~600 courses x 2 seeds each (~1,200 episodes, ~1.8 GB, ~1 M frames); trained together with the
  lineage's old sets (r1, d1, d2, e1..e3). Collection ~40-50 min on 20 workers (data_e1: 1,010 episodes in ~40 min on acp2; desktop
  15 min per 814 episodes, stair episodes are longer).

## 3. Loss (code in 5b, T4)

- Tracker-point loss, per point weight w = 1 + 8 x [point within 5 cm of a true height step > 3 cm], and in that band an
  asymmetric factor 2 on UNDER-reading (prediction below truth = nose read too low = toe trips). Smooth-L1 as now.
- Map-gradient loss in the edge band: L1 on the finite differences of the fine map vs the label (weight 0.5), so a riser stays a
  step instead of a ramp.
- Sampling: keep bilinear for the planner; tracker points sampled nearest-cell on the fine map (or bilinear on a map sharpened by the
  gradient term). T2 decides with a measured number: bilinear vs nearest error on true maps at the NIST edges.
- Per-point targets (validation and offline gate, points within 4 cm of an edge): |err| p50 <= 2 cm, p90 <= 5 cm, bias >= -1 cm;
  edge position p50 <= 1.5 cm, p90 <= 3 cm; plan map top within 3 cm >= 80 % on treads 1-5 (now 35-72 %).
- Model selection by the edge-band p90 on the stair val set, not by mean val error.
- Memory / seen mask:
  - Longer memory NOW only if T3 shows it: if >= 20 % of tracker points on flights are unseen in the last 0.5 s but seen within 1 s,
    add lags 16 / 20 / 25 (1.0 s) with zero-initialised input channels, so training starts from the current student exactly.
    Risk: input change, one extra round of evidence; cost: 12 more input channels, small. Otherwise later.
  - Seen mask as an OUTPUT to the policy: later. The policy does not read it; it needs a policy retrain.

## 4. Gates before it ships (ours_v4, student in robot mode: noise, delay 60-120 ms, waist -2.0; chosen pair)

| gate | bar |
|---|---|
| G0 offline | edge-band targets of section 3 on the stair val set and on a recorded S32 stairs clip |
| G1 NIST stairs up | >= 95 % of climbs that reach the foot, fixed + vary + pad (150 trials) |
| G2 whole course | to the end >= teacher pair on true maps - 5 points |
| G3 no regression | per section (curbs / 4x4s, wedges) failures <= teacher + 2; slab / block-step test and garage stairs route not below the current bundle; extended_v5 routes (161 + 144) within 3 routes of the current bundle |
| G4 ablation | student to the tracker only: stairs up >= 94 %, whole course (fixed) within 5 points of the teacher |
| G5 toe rule | landings with toe past the next nose: no more than the teacher pair on true maps (target 0 %) |

## 5. Machine and timeline (from when the pair is chosen, ~02:00-03:30 PT 12-07 at the current rates)

| option | start | collect | train (100 ep) | package + gate eval | round 1 result | round 2 |
|---|---|---|---|---|---|---|
| desktop 5090 (renders / nist-pad-sim paused, scorers kept on CPU) | when the pair is chosen | 45 min | 25-30 min | 15 + 90 min | start + 3 h | start + 6 h |
| acp2 (stop slab19Dpl) | now | - | - | - | excluded: the user tied the student to today's runs, so stopping one gains nothing | - |
| first free node (acp2 when slab19Dpl ends ~02:00 PT) | ~02:00-03:30 PT | 40 min | 25 min | gate eval on the desktop CPU, 90 min | ~05:30-07:00 PT 12-07 | ~08:30-10:00 PT |

Recommendation: acp2 the moment slab19Dpl finishes (the kit_C chain is proven there; the GPU is otherwise idle), gate evals on the
desktop CPU. If acp2 is chosen for a follow-on policy run, the desktop 5090 instead (same hours). Two rounds (record + DAgger,
then one more DAgger with the round-1 student) fit by ~10:00 PT 12-07. Against the competition window (~12-04..09) that leaves
about two days of robot testing; if round 1 passes all gates it ships without round 2.

## 5b. CPU-only prep now (no GPU, no pair, no collection)

| id | what | pass |
|---|---|---|
| T1 | label check: load recorded episodes (homes, street_front, app_nist) and confirm the fine labels carry walls and the stair top surface (nose at the nose); if not, the stamp in collect + a unit test | walls at their true height, nose within 1 cm |
| T2 | sampling test: true NIST raster -> bilinear vs nearest tracker points at the edges | number for the choice |
| T3 | coverage test: from recorded stair episodes (depth + cam_T), share of tracker points unseen in 0.5 s vs 1.0 s | decides the memory change |
| T4 | loss code in train_fine.py behind flags (`--track-edge-w 8 --track-under 2 --grad-w 0.5 --track-sample nearest --stair-oversample 3 --lags`), val prints edge-band p50 / p90 / bias / edge position; unit test on a recorded stairs clip (synthetic map with a smeared edge must score worse than a sharp one; zero-init lags give identical outputs) | tests pass on CPU |
| T5 | toe metric per landing in stairs_v4.py (share past the next nose, share within 2 cm), run on the existing T32 / S32 outputs | numbers for today's runs |
| T6 | normaliser comparison script (actor.npz std of the 63 + 187 scan inputs, pair vs 32,500), ready to run on the chosen pair | script ready |
| T7 | collect flags: course mix of section 2, kit_C/teacher.txt left empty until the pair is chosen; a chain script that waits for the pair file and the free GPU | dry run without GPU |

## 6. Risks and fallback

- The edge loss sharpens the map but the closed loop does not move (as with TRACK_W=4): the gate is the closed loop, G0 alone does not ship.
- Memory change adds risk; only with T3's evidence, zero-initialised.
- New pair more sensitive to scan error (normaliser, T6): tighter targets or more DAgger on that pair.
- Training on the NIST training tile weakens ours_v4 as a held-out measure: garage stairs and excluded stair tiles are the check.
- Time: the pair arrives late at night; a failed round 1 leaves one more round before the window.
- Fallback if the retrain misses its gates: (1) keep the best student that passes G2-G4 with the new pair (C_c_a / C_d re-scored
  against it); (2) a deploy-side filter on the tracker scan, no training: forward-only max over 4 cm toward the robot on step-ups
  (nose read high, never low; on step-downs unchanged), scored on CPU in the same gate set; (3) report the stair rate honestly and
  keep the 0 % toe gate for the next policy run.
