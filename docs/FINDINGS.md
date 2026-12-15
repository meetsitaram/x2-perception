# Findings log

Kept by the coordinator (user, 2026-11-12: "the coordinator should take note of all these kind of interesting findings and log
them somewhere for future reference. the agents report to the coordinator what things are going wrong and how they are
addressing them"). One entry per finding: what was found, the evidence, what was done, what is still open, and where the
detail is. Newest findings are added at the end of their section. The running timeline is `agentic/state/STATUS.md`; lessons shared
between tracks are in `agentic/state/SHARED_LESSONS.md`; this file is the short list a reader starts from.

Status words: **settled** (acted on and confirmed), **acted** (changed, result pending), **open** (no fix yet),
**needs the user** (a decision is waiting).

## A. The robot model

### A1. False contact at the hips (2026-11-12) — settled, confirmed on the real robot
- **Found:** in the shared X2 MuJoCo model the convex collision shapes of the pelvis and each hip-roll link overlap by up to
  10.9 mm; the real meshes keep 3.6-5 mm of clearance over the whole hip-roll range. The real stop is the joint limit
  (0.235 rad); the false contact stops the joint at about 0.057 rad.
- **Evidence:** independent audit (`agentic/state/ssr_port_audit.md`, sections 5 and 7); the eval measured 750-800 N per side on that
  pair while ACP and SSR policies walked (the robot weighs about 425 N); with the pair excluded the same policies fell (ACP
  3,500 pair 0/50 on flat tests against 50/50 with it; SSR 2,000 7/50).
- **Effect:** every ACP and SSR checkpoint before about 06:50 UTC stood on a contact the robot does not have. ACP's reference
  clips ask for the blocked hip-roll range on 41% of frames, so its tracker could never follow them there.
- **Done:** corrected model `data/robots/x2/mjcf/x2_ultra_hipexclude.xml` (two `<exclude>` lines; old file kept); all tracks
  and the eval moved to it; every result names the model the policy trained on. Hiking's run 4 had already filtered the pair.
- **Which model file, and is there a newer one (checked 2026-11-12 at the user's request):** the collision shapes are not custom.
  The collision geoms in `x2_ultra.xml` are `type="mesh"` on the vendor's own STL files (`pelvis.STL`,
  `left_hip_roll_link.STL` scaled 0.9 in y, as in the vendor's URDF); MuJoCo collides the convex hull of each mesh, which
  fills the recess the hip-roll link sits in. The file is based on AgiBot's MJCF (model name `x2t2.5`), added 2026-04-16.
  The same file (sha256 4f6a4f5b...) is in `gwbc-v6`, `gwbc-supermimic`, `gwbc-echo` and `ssr-x2`, and the SuperMimic
  trainer (`gear_sonic/supermimic/assets.py`, MuJoCo Warp) loads it "as-is" for collisions, so the SuperMimic runs had the
  same false contact (not tested whether their policies leaned on it). `GR00T-WholeBodyControl` (branch `vla-training`)
  holds an older variant (b24e575a..., no exclusions at all). `gwbc-x2` has no X2 model file in its checkout. The only
  other variants are `data_local/media_shoot/para6/plant_20260813/x2_ultra_20260813*.xml` (a media-shoot plant, one
  exclusion). No newer or corrected X2 model exists in these repos. The SONIC (Isaac Lab) runs load the URDF with
  `enabled_self_collisions=True`, so Isaac builds its own hulls from the same meshes.
- **Pictures, simulator render and real-robot photos together:** `docs/findings/hip_false_contact.md`.
- **Render:** `docs/findings/hip_false_contact.jpg` (MuJoCo, static poses): hull distance +2.7 mm at the standing pose,
  -0.6 mm at 0.06 rad inward, -3.9 mm at 0.12 rad, -10.9 mm at the 0.235 rad limit.
- **Photos of the real robot (user, 2026-11-12):** `docs/findings/hip_real_1..4_*.jpg`, pelvis and hips from the front and
  into the recess, legs hanging apart. They show a visible gap between the pelvis shell and the hip parts at that pose, and
  the hip housing sitting inside a recess of the pelvis (the recess a convex hull fills). They do not show the hip rolled
  inward, so they support the finding but do not prove the clearance at the 0.235 rad limit. **Open:** a photo or feeler
  gauge with the leg pushed inward to its stop, robot unpowered on the hoist.
- **Second set of photos (user, 2026-11-12), leg pushed inward:** `docs/findings/hip_real_5..7_inward_*.jpg`. The white
  shell that closes on the pelvis is part of `left/right_hip_roll_link` (model check: the next link, hip yaw, stays 61 mm
  from the pelvis at the limit), so the photos show the pair in question. The gap is small, a few millimetres at most, and
  from the photos it cannot be told apart from light contact; one arc-shaped rub mark on the pelvis side may be a witness
  mark. The roll angle in the photos is not known. Consequence if they do touch at the stop: the corrected model still stops
  the joint at 0.235 rad through its limit, so it stays the better model as long as the real parts do not touch well before
  the stop (the old model stopped it at 0.057 rad). **Settled by the user's test (2026-11-12):** with the leg held at its inward stop "a
  playing card nicely slides all around without being blocked" (a card is about 0.3 mm thick). The real pelvis and
  hip-roll shell do not touch anywhere in the range; the joint is the stop. The exclusion in the corrected model is right.
- **Open:** leg-on-leg contacts when the legs cross are real but the hulls are 10-57 mm too deep (exaggerated force); feet
  collide only through sole spheres. ACP's wrists resting on the thighs were real (its arm pose), fixed in its data.

### A2. Neither default pose holds a stand with zero action (2026-11-12) — open
- **Found:** with the plant's PD gains and zero action the X2 is on the ground within about 2 s from the plant default pose and
  from the reference-mean pose (SSR CPU test; the audit measured 1.41 s). A from-scratch policy must balance from step 0.
- **Open:** gravity-compensated default targets as a 300-iteration test (queued in SSR); the paper says nothing about it.

### A3. Action scale differs from the SSR paper (2026-11-12) — parked by the user
- Ours is 0.485 rad per action unit on ankle roll, shoulder yaw and elbow (from the plant rule) against the paper's 0.25 legs
  and 0.2 arms; the other joints match. A test with the paper's scales is prepared behind a flag.
- **User, 2026-11-12:** "for now, let it go as is". On the review-later list (`agentic/docs/REVIEW_LATER.md`); revisit if SSR's
  sideways balance or arm motion looks jittery on the apparatus or the real robot.

## B. The eval

### B1. The stand check counted robots that were still moving (2026-11-12) — settled (user confirmed 2026-11-12)
- **Found:** a station counted when the pelvis was in the disc at standing height. One "success" was scored while the robot
  was stepping off the landing with zero load on both feet.
- **Done:** strict stand: for the whole 1 s the pelvis is in the disc, the feet carry at least half the weight, the pelvis moves
  under 0.15 m/s, and the robot is upright afterwards; the old count is reported beside it. The final stand may be retried
  like any station (a re-balancing step restarts the 1 s). `docs/EVAL.md`, "Strict stand".
- **Effect:** all earlier apparatus counts were upper bounds. Under the strict check the baseline scores 0/50.

### B2. Earlier baseline numbers cannot be reproduced (2026-11-12) — settled
- **Found:** 15/200, 4/200 and 6/50 for the 2 November baseline pair came from an eval adapter version that was never saved.
- **Done:** retired. With today's checked eval the baseline is 2/50 (old check) and 0/50 (strict). A ten-trial regression
  check now runs at the start of every eval run.

### B3. End-of-route command fault (2026-11-12) — settled
- After the last waypoint the harness sent the ACP adapter its own position with no heading. It affected only the old check's
  final stand. Fixed.

### B4. The last station sits next to a drop (2026-11-12) — route settled by the user; open for SSR and Hiking
- **Found:** button 5 is 0.30 m from the open landing edge (1.12 m drop). ACP's pair held a stand at four stations and never
  at this one: 0/50 on the route, 30/50 with the drop hidden from its terrain view or the station moved (tests, not results).
- **Done:** ACP added 78 training stands next to a 1.1 m drop; its next pair held 114 of 117. The route is unchanged.
- **User's decision (2026-11-12):** the station stays; "that's how the apparatus setup is and we will have to make it work".
  The user says a rail there prevents a fall. In the eval's model the landing (x 9.74-10.96, y to 2.42, deck 1.118 m) has one
  rail per side at 0.22-0.30 m above the deck, 0.11-0.12 m outside the edge; button 5 is 0.31 m from the north edge. A rail
  at shin height does not stop a robot stepping off. **Open:** the real rail's height (asked of the user).
- **Open:** SSR and Hiking have never trained a stand next to a drop.

### B5. Hiking's eval command did not match its training command (2026-11-12) — settled
- The eval kept turning the robot inside the arrival disc; Hiking's training commands zero within 0.4 m and a stand inside.
  The eval now follows Hiking's card exactly. Stop-and-stand went from 6/50 to 45/50 on the same checkpoint family.

### B6. The leaning board at the door is modelled as a solid wedge (2026-11-12) — needs the user
- **Found:** our apparatus has a leaning board / brace at (2.61, 2.10), next to the door side. The course's floor height map is
  made by rays straight down, so the space under the board is filled: the physics and every policy's depth see a solid wedge
  rising to 0.48 m where the real board has open space under it. Route legs 7-11 pass 0.19-0.21 m from it.
- **Effect:** unknown; it is in front-left of SSR at its door-side stalls (199 of 1,296 depth rays hit it). Same for all tracks.
- **Done:** a labelled TEST with the board as a tilted box is queued (SSR's stall seeds, ACP and Hiking for side effects).
- **Open:** whether the held-out course's model should be corrected (the user's decision).

### B7. The edge of a ladder course looks like a drop to a depth policy (2026-11-12) — settled
- **Found:** the ladder courses (steps 1 and 2) end in nothing: beyond the height field there is no ground, so a depth camera
  sees a void. SSR stops 1.1 m before the edge of the corridor course (119 of 1,296 depth pixels read 'far'; none with a test
  ground plane). Stop-stand, which ends 2.0 m from the edge, passes 50/50.
- **Effect:** SSR's corridor 0-1/50 and street 0/50, and Hiking's street stalls, may be this and not the policies. The two
  apparatus are walled rooms and are not affected. ACP's height scan is being checked.
- **Done:** a test with ground beyond the edge is queued; if it confirms, every ladder course is padded with flat floor and the
  affected rows are re-run. Every failed trial now records the nearest obstacle, the distance to the course edge and the command.
- **Confirmed and fixed (16:4x UTC):** with ground beyond the edge SSR's corridor goes from 0/50 to 20/20 and Hiking's street
  from 37/50 to 10/10. Every ladder course now has 3 m of flat floor around it; affected rows are being re-run, old rows marked.
  SSR's street still stalls mid-route (8 of 10), which is a different cause.
- **Lesson:** SSR's and the coordinator's explanations for this stop (slow command, falling command, corridor walls) were each
  wrong; the trace settled it.

### B8. Feet jam inside the floor's height-field cells (2026-11-12) — confirmed by the eval, effect being measured
- **Trigger:** the user asked for a render of a Hiking fall to rule out impractical physics; the coordinator found a 3,289 N
  foot contact in that trial's log. That figure itself is an inflated sum from one impact frame (the eval's force and impulse
  numbers add magnitudes over up to 38 contact points and are not to be quoted).
- **The real artefact (eval's replays):** the walk surface is a height field of 2 cm cells and the feet collide through 2 cm
  sole spheres with a soft contact. A sphere pressed more than about 1 cm into the floor escapes sideways into a cell and is
  squeezed by its neighbours: 100-137 contacts, spheres 19-24 mm deep with horizontal normals, 4-20 kN held for 0.2 s or
  more, on FLAT floor. Found in 7 of 18 kept ACP 7,000 trajectories, 5 of 22 and 5 of 20 for Hiking, 0 of 7 for SSR; almost
  all in the area beside the front 4x4.
- **Effect:** unknown yet. Trials with such an event followed by a fall within 3 s: ACP 5,750 30, 6,000 16, 6,250 22, 7,000 8;
  Hiking 3,000 10, 4,125 13; SSR 0 (indicative).
- **Test result (17:33 UTC, eleven trials):** a stiffer floor contact removes the jams (0 of 11 trials with a sustained load,
  against 7 of 18 and 5 of 20 before); the 4x4s as boxes do not (2 of 11). ACP's 8 failed 4x4 trials: 7 succeed with the
  stiffer floor, 5 with boxes; but at a 62.5% success rate about 5 of 8 would succeed by chance after any physics change, so
  this does not yet show an effect on scores. Hiking's three traced falls fail either way (the policy's own).
- **Decision:** the floor is corrected either way, because the jam is unphysical. A like-for-like 50-trial run with the stiffer
  floor for ACP, Hiking and SSR measures the effect; the correction is chosen when that and the independent audit are in.
- **Running:** a labelled test with a stiffer floor contact and with the 4x4s as boxes; an independent audit of all recorded
  apparatus trials (`docs/findings/sim_artifact_audit.md`). If outcomes change, every apparatus number is re-run.
- **ACP's training, measured (17:58 UTC):** clean on flat ground and on box props (depth under 14 mm, forces under 2 body
  weights). On its ramp height field about 3% of sole-sphere contacts jam sideways, and the foot's terrain box sinks up to
  25 cm with 9-19 kN. Only the ramp set is exposed (5-10% of training). It blocks ACP's import of the extended map, which is
  all height field, and may explain that import's unexplained falls. Three fixes are being tested on CPU.
- **SSR's training:** same class (2 cm spheres on 2.5 cm cells); its CPU check is planned, not yet reported.
- **Isaac (user's question, 2026-11-12) — evaluated by Hiking from its code, measurements pending:** nothing had been measured
  before. Possible: ghost contacts at seams, because each tile is one mesh of closed boxes without a union (stair flights,
  posts under rails, slabs under door frames); tunnelling through plates thinner than about 2 cm. Not an issue: leaning props
  are rotated boxes (not filled underneath); 8.9 cm posts and beams; the depth camera sees the same mesh as the physics.
  From the next restart (iteration 5,000) the training log reports force spikes over 3 and 10 body weights, feet sunk more
  than 1 cm and spawns in contact, per terrain type. Not built yet: a tunnelling check and whether spikes precede falls.
  Also noted: Hiking trains with the foot's convex hull and is scored in the eval on sole spheres.

### B-app1. Our apparatus: the eval's physics geometry does not match terrain-park's CAD export (2026-11-16) - needs the user
- **Found:** the eval scores "ours" on a raster + wall boxes from loco-manip-apparatus `scene_x2_env_mobility.xml`
  (`apparatus/ours/eval/cad_walls.json`); terrain-park's CAD export (`apparatus/ours/sim/apparatus.xml`) differs: 377 of 437 tall
  CAD parts have no wall box within 8 cm; both 4x4s sit ~7.5 cm (3 in) further from the door in the eval (front 4x4 centre
  x 3.04 m) than in the CAD (2.965 m), at a slightly different angle; the CAD's z = 0 is the venue floor, 0.108 m below the
  eval's deck top.
- **Evidence:** ray casts of both models over the deck (deck offset median +0.108 m over 369 points), box matching, beam
  geometry from route.json vs the CAD boxes (models/acp_depth/align_apparatus.py, the sim park in deploy/hiking/sim).
- **Done:** renders lower the CAD dressing onto the physics deck (align_apparatus.py); the sim park uses the CAD as the
  apparatus physics (deploy/hiking/sim/make_scene.py). The eval itself is unchanged.
- **Open (user):** which one is the apparatus as built? If the CAD, every track's apparatus score is measured on stale walls
  and beams: regenerate the raster, walls and route from the CAD, re-score.
- **Resolved 2026-11-17 (user asked how one apparatus gave two models):** the eval is the current CAD; terrain-park's
  `apparatus/ours/sim/apparatus.xml` is a stale export. Both come from the same parametric CAD (`cad/params.py` + `model.py`,
  identical in meetsitaram/loco-manip-apparatus and terrain-park). The eval's front 4x4, (2.985, 0.257)-(3.098, 1.041) m, is
  exactly the current params, (117.5, 10)-(122, 41) in (commit 4d0a92d, 2026-10-07 07:11). terrain-park's export has the 4x4s at
  centre (116.75, 26.0) in, 32.65 in long, yaw 78.5 deg: exactly the params of 7fba58a, (113.5, 10)-(120, 42) in, replaced 71
  minutes later. Neither generated file is in loco-manip-apparatus's git (both were built locally on the Windows PC); the
  stale export was copied into terrain-park on 2026-11-15. model.py changed until 2026-10-28, which likely explains the other
  wall mismatches. The 0.108 m is no discrepancy: the export's z = 0 is the venue floor, the eval's the deck top (deck 4.25 in).
  Consequences: the apparatus scores stand; the sim park (deploy/hiking/sim, A2 routes) and the render dressing used the
  stale model. To do: regenerate terrain-park's export from the current CAD (needs trimesh; terrain-park is public, push on
  the user's go), rebuild the park scene, rerun A2. Final check on the built apparatus: front 4x4 centre 119.75 in from the
  deck's start end (stale export: 116.75 in).
- **Acted 2026-11-17 (user: "It's ok to have either map, just don't have both overlapped together"):** the sim park had both
  stacked (eval raster with its 4x4s under the stale CAD, whose deck sat 0.108 m higher and whose ramp / stair skins are
  visual-only); the renders drew the CAD dressing beside the eval's own 4x4s. Now one map: make_scene.py APPARATUS_MODEL=eval
  (default; CAD only with APPARATUS_MODEL=cad, replacing the eval walls), park rebuilt (old one kept as
  scenes/park_cad_stale); render_showcase.sh / render_vis.py draw the eval's physics unless APPARATUS_DRESS names the eval's
  own source scene (loco-manip-apparatus sim/scene_x2_env_mobility.xml, on the Windows PC). A2 routes rerun on the one-map park.

### B-acp1. ACP eval adapter: on a hold at a waypoint without a station heading the robot spins in place (2026-11-16) - fixed in both adapters (shared one 2026-11-27, user approved)
- **Found:** `eval/adapters/acp.py` faces the bearing of the waypoint while holding; once the robot stands on it the bearing
  swings with every centimetre of sway and ACP turns after it: 200-490 deg in the last 4 s of the ladder clips.
- **Done:** `eval/adapters/acp_depth.py` keeps the arrival heading within 0.15 m (ACPD_HOLD_HEADING=1, default): 0-1 deg.
  Success is decided before the spin, so scores barely change.
- **Open:** the same 6-line fix in the shared adapter (every ACP run) waits for the user.

## C. Training, all tracks

### C1. Slow commands: standing pays (2026-11-11/12) — acted (SSR), partly open
- The speed reward exp(-error^2 / 0.25) pays a stander 70% at a 0.3 m/s command. SSR stood at commands under 0.5 m/s; Hiking
  never trains under 0.45 m/s. Detail and options: `agentic/state/SHARED_LESSONS.md`, "Slow commands".
- SSR: command mix with slow and turn commands helped (0.2 m/s: 0.13-0.19 m/s); two tries of a relative-error kernel failed
  their checks (fast walking or slow turning collapsed).

- **Relative-error kernel dropped (SSR, 14:22 UTC):** both tries made the policy lose commands it already handled (stood at
  1.0 m/s) although the kernel there was unchanged: forgetting under a reward change, not a reward balance. Slow commands go
  on through command share and the motion prior.

### C2. A training "speed share" can be a fall (2026-11-12) — settled
- SSR's and Hiking's training speed numbers count lunges and falls as speed. A fall-back rule acted on such a number twice
  (SSR e3's pose choice; SSR's relative-kernel run thrown away at 0.595 against 0.60). Rule: walking is judged only by a
  deterministic probe.

### C3. Hiking: every restart cost half the terrain levels (2026-11-12) — settled
- Restoring levels moved each robot's tile while all robots restarted at once; the curriculum demoted them. A level pin for
  the first 1,500 steps fixes it (verified: 5.53 before, 5.56 after). The pin's first version crashed the logger when it
  released (a log name disappeared); fixed; a guard now falls back after two error exits from the same checkpoint.

### C5. A fall-back mark the base line itself fails (2026-11-12) — acted
- SSR's fall-back tested speed at a 1.0 m/s command from a stand. The unchanged line gives 0.00 at 2,450 and 2,600 and 0.67
  at 2,850 (16 robots), so two relative-kernel runs and one edge-stop run were judged on it wrongly. With the training
  speed share (C2) that is three runs lost to bad marks. Rule asked of SSR: marks relative to the base probed in the same
  job, only marks the base passes, enough robots: adopted 15:12 UTC. A fourth run (edge stops, second try) was mis-judged
  the same way before the rule took effect; edge stops are kept. Starts from a stand, 64 robots: 100% at 0.35-0.6 m/s;
  0.8 m/s 98% at 2,450 and 19% at 2,600; 1.0 m/s 0%. **Open:** starts at 0.8-1.0 m/s. The relative kernel is not ruled
  out after all (C1).

### C4. Fall-back tests must include every skill that matters (2026-11-12) — settled
- SSR lost turning in place during a change whose fall-back did not test turning. Turning, speed at 1.0 m/s, clearance and
  survival are now in every SSR fall-back test; Hiking's trials check the turn rate.

## D. ACP

### D1. Stage 1 was cut short and its data was mostly styled clips (2026-11-12) — settled
- Stage 1 ended at 2,250 iterations with the tracker at 91% (paper: about a day on 3 GPUs, 98.5%). The "flat" set had only
  about 95 plain walk or turn clips of 351 (87 bump, 79 injured, 22 crouch, 20 jump); jump clips failed 14 of 14.
- **Done:** styled and defective clips removed, 4x4 weight raised, arm fix against the real meshes, stands added. Paper eval
  with reference contacts: 93.0% at 4,000 (old body) -> 97.7% at 4,500 -> 99.5% at 6,500 (corrected body, cleaned sets).

### D2. The planner is the weak half (2026-11-12) — acted
- With reference contacts 99%; with planner contacts about 82% (flat 44-56%, blocks 45%). A smoother decode did not help; a
  planner fine-tuned on corrected-body rollouts did (83% against 74.5%).
- No training robot ever ran on the planner alone, so no training number showed what the scored pair does. 2% probe robots
  now do, and the hand-over is gated on them.

### D3. Apparatus results (corrected model, strict check) — open
- Pair 5,750: 114/200 = 57.0%. Pair 6,000: 79/200 = 39.5% (stalls short of the front 4x4). Pair 6,250: 72/200 = 36.0%
  (stairs better: 24 falls against 45; turn-around worse: 52 stalls).
- **The paper eval and the apparatus point opposite ways (2026-11-12):** 93% -> 99.5% on reference clips while the apparatus
  fell 57 -> 39.5 -> 36%. The paper eval cannot be the gate for the next stage on its own.
- The drop does not reproduce on ACP's clips or goal tiles, so it is specific to the apparatus; the eval is logging the
  planner's proposals at the stalls. Stairs: 45 of 86 failures at 5,750, 34 at the foot or first step (arrives still turning).

### D4. Where the pair fails on the apparatus, traced (2026-11-12) — acted
- **Turn-around after station 1 (planner):** the next waypoint is straight behind the robot at 0.36 m (heading change near
  180 degrees). The 6,000 planner proposes no step for 45 s; the 5,750 planner turns and walks on. Cause of most of the
  57% -> 39.5% drop (31 stalls there).
- **Step down on the ramps (tracker):** the 6,000 tracker stands before an 11 cm step down although the planner proposes
  valid steps; the 5,750 tracker takes them.
- **Stairs (approach, not climb):** in a test with a station at the stair foot, 13 of 15 trials that stood square climbed the
  whole flight; 29 of 45 fell on the diagonal approach and turn next to the first riser.
- **In the training data (ACP's count on set 2f):** turn-around goals 0.5% of frames; step-downs from a stand 45 segments;
  a turn onto a flight within 0.5 m of the first riser: none. The planner's share rising from 1.7% to 10% overwrote the
  rare turn-around skill within 250 iterations; per-set probe averages cannot see such a loss.
- **Done:** a 1 s stand before every double-support clip (data 2g, training since 14:39 UTC) for the step-down; an eval
  command variant `turnwalk` for the turn-around (labelled; the present rule stays the headline until the user decides);
  5,750 frozen as the reference pair, the three failing seed sets rerun on every new pair.
- **`turnwalk` on 50 trials:** 5,750 pair 18 (22 without it), 6,500 pair 22 (19 without it): no general gain; kept as a
  labelled variant, not run routinely.
- **First check of `turnwalk` (three trials):** the 6,000 pair turns around in 3 of 3 (stalled in 3 of 3 before); the 5,750
  pair gets worse (falls in 2 of 3, one during the turn). The rule is not a free gain; 50 trials each are queued.
- **Done (15:07 UTC):** the planner is frozen at its 5,750 state and only the tracker trains on, so the planner's online
  updates can no longer overwrite rare skills. Check: the turn-around seeds on the first frozen pair (7,000).
- **Swap test (50 trials each, a test):** 5,750 planner + 6,250 tracker 27/50 and the reverse 27/50, against 21/50 and 18/50
  for the original pairs. The turn-around stalls follow the tracker (0 with the 5,750 tracker under either planner, 4-8
  with the 6,250 tracker), so freezing the planner alone may not remove them; the stairs improve with either newer half.
- **ACP's trace (16s):** the two trackers' stances at the stand do not differ clearly; the newer tracker's pose and history
  tip the planner's occupancy for one foot under its 0.5 line, so no step is proposed: the two halves co-adapted on an edge.
  **Done:** the eval runs the turn-around and ramp-trough seeds on every ACP export as a gate; if the first frozen pair
  (7,000) stalls, the tracker restarts from 5,750 with the frozen planner.
- **First frozen-planner pair (7,000) passes the gate:** all three turn-around trials complete the whole route.
- **Station legs for 7,000 (first use of the user's measure):** 49 / 39 / 46 / 50 / 43 of 50; the weak legs are button 1 to 2
  (the turn-around at the front 4x4) and button 4 to 5 (stairs and landing). Their product, 60.5%, matches the full route.
- **7,250 failed the gate** (2 of 3 turn-around trials fell) with the same frozen planner: the tracker alone can regress
  between checkpoints 250 iterations apart. Newest is not best; selection by legs is being considered.
- **Probe gate works against a frozen planner (2026-11-12 18:15):** the gate lowered the share of planner contacts in
  training from 0.35 to 0.15 after 7,000, partly on noise in its baseline; the planner-only probe dipped at 7,250 (4x4 set
  0.939 to 0.909), matching the gate failure. Fix written (`--gate-backoff 1`, `--gate-rebase`), applied at the next
  restart. Selection is now by leg product among gate-passing pairs (champion 7,000). Detail: `agentic/state/acp.md` 17a.
- **Leg 5 falls (7,000):** all four on the first stair steps while the yaw command is at its limit; the robot turns onto
  the flight beside the first riser. Traces asked of the eval. Open.
- **7,000 on 200 trials: 125/200 = 62.5%** (5,750: 57.0%; ranges overlap): stairs 9 falls against 45, 11 turn-around stalls,
  51 of 75 failures in the 4x4 section. Provisional because of B8.
- **Where 7,000 fails in the 4x4 section (16 traced, provisional):** 8 drift east into the ramp cells around the turn-around
  at button 1; 3 fall crossing the front 4x4 on the way back although the step is planned (one 143 deg off square); 4 at the
  door side after the crossing; 1 on a wall before button 1. Mostly the tracker's motion around the turn-around.
- **7,000 on 50 trials: 26/50** against 22 (5,750) and 18 (6,250) on the same seeds; 1 turn-around stall (8 at 6,250), 3 stair
  falls (19 at 5,750). Freezing the planner worked. The largest loss is now falls at the 4x4s (13 of 24 failures).
- **Open:** the turn-around and the stair approach need the terrain stage (stage 3). Detail: `agentic/state/acp.md` 16q.

### D5. Extended map for stage 3: import built, one unexplained defect; contacts dropped on the ramp raster (2026-11-12) — open
- The user's tiles are imported as one height raster with 197 routes for ACP's goal environments. In the first CPU closed loop
  every extended type falls at levels 0 and 9 within a second and none at level 4; it does not reproduce with 4 robots, so it
  depends on how many robots run or their order. Being diagnosed; CPU checks due 2026-11-13 12:00 UTC.
- The running stage-2 log has 5,228 'height field collision overflow' lines on the existing ramp raster: contacts beyond 50 per
  pair are dropped in training today. Effect on the ramp clips unknown.

### D-metrics. 2026-12-03 misleading overlift metrics (and the 2.24 m stride) - acted (evals now), queued (training)
- **What misled.** Training `overlift/excess_mean` (fix31ol / gait2, acp/overlift.py ol_stats col 2 / col 1) is averaged only over
  the swings above 10 cm, so it rises when the penalty brings mild overlifts under the limit. Seen the other way in the route eval too:
  fix31 32,000 -> 32,500 the over-limit-only excess fell 11.9 -> 10.3 cm while the crossing overlift share rose 0.51 -> 0.57.
  Training `overlift/share` counts every goal-env swing (4.4 % at 31,000); the route eval counts graded swings (crossings + level /
  stair swings: 138 / 1158 = 11.9 % at 31,000, the "12 %"), and crossings alone are 22.0 % (296 swings). Three different sets.
  `overlift/cost_per_swing` is the raw cost, without W = 3.
- **Done (evals, 2026-12-03 ~04:45 UTC; no restart).** eval/strict_clean.py: per checkpoint over crossings: n, overlift share
  (crossings), peak clearance p50 / p90 / p99, share > 10 / 15 / 20 cm, excess per swing (all crossings, 0 under 10 cm), "excess |
  over-limit only", then the graded share labelled "graded: crossings + level"; per-swing list saved as overlift_swings.json; a run
  where every route fails no longer overwrites a good strict_summary.json. Takes effect at the next A / B checkpoint (the watchers call
  strict_clean.py fresh). Recomputed for 31,000 and fix31 31,500-33,000: eval/out/metrics_v2_recompute.txt (31,000 crossings p50 / p90 /
  p99 5.6 / 12.8 / 20.6 cm, excess / swing 0.91 cm). ab_fixedlevel (5090): code_abfix rebuilt with the metrics_v2 patch (rollout
  identical) and per-env crossing / histogram columns; analyze.py adds crossings share (strict_clean definition), peak quantiles, share
  over 10 / 15 / 20 cm, excess per swing and over-limit-only, stride p50 and share > 1 m, from the next checkpoint (31,000 baseline
  has no per-swing data: re-run needed for its columns).
- **Queued (training).** `$T/dev/metrics_v2/patch_metrics_v2.py`: overlift/share_all, share_cross, share_evalgraded,
  excess_per_swing_all_m, excess_over_only_m, peak p50/p90/p99, share over 10/15/20 cm, cost_per_swing_raw / _weighted; gait stride
  histogram. Rollout hash identical with / without (CPU, 60 steps, gait2 flags + overlift W 3); unit test ALL PASS (mild overlifts
  come down: share_cross 0.60 -> 0.20, excess / swing 1.63 -> 1.36 cm, excess_over_only 5.97 -> 14.96 cm). Not on any live run.
- **Stride 2.24 m.** **The training bookkeeping is affected, not just the eval.** The per-touchdown strides are right, but rare jumps of the robot get
  counted as strides. In B's code on CPU from 31,000 (64 envs x 1500 steps) the 160 level strides have mean 0.277 m, p50 0.27, p99
  0.72, max 0.76. Over all 4,144 completed strides, one is 156.6 m: the pelvis moved 156.8 m in the 21 steps of that swing with no
  episode reset (no Gait.reset) in between. B's training log (279 iterations) has a median of 2.0 m per level touchdown (max 9.6)
  while about half the strides are under SHORT_M, so about 1 % of level touchdowns are ~150 m outliers that set the mean. The
  ab_fixedlevel 2.24 m is the same effect. Reward: each outlier puts stride_score at 1 for that env for its next 2 strides (about
  0.1 % of goal envs at a time). The logged mean and the 0.28 m stride gate are unusable. Fix queued:
  `$T/dev/metrics_v2/patch_stride_smax.py` (ACP_GAIT_SMAX, suggested 1.0 m; strides above it are dropped; default off = hash
  identical; stride_smax_test ALL PASS). Open: what moves the robot ~150 m mid-swing without a reset or a fault. A 512-env CPU probe
  that logs the one-step pelvis jump and ep_step is in `$HOME/acp_local_fs/stride_probe/` (unit stride-probe4, probe.log, DONE).

### D-depth1. ACP on a depth camera: a fine-map student under the unchanged ACP matches perfect height scans on our apparatus with D435-like noise in the loop (2026-11-17) - acted, real-camera check next
- **Found:** a student that predicts ACP's own 10 cm scans (planner 17 x 11, tracker 9 x 7) from chest depth + proprioception
  reached the perfect-map score on clean depth (d1, one DAgger round: 85/100 vs 85/100 paired on fresh seeds) but flattened the
  4x4s to 4-6 cm of 8.9 (an 8.9 cm beam on 10 cm sample points flickers in the labels; the net hedged) and fell to 35/50 with
  stereo-like noise. Isolation tests: the tracker's scan, not the planner's, is where map errors cost success (student to the
  planner only 45/50, to the tracker only 21/50); the map behind the robot is not needed (44/50 with it blanked); a +-3 cm offset
  does not hurt the tracker (30/30), shape errors at edges do.
- **Fix:** the fine-map student (`models/acp_depth/fine_student.py`): depth projected through the camera pose (IMU attitude + leg
  kinematics) into a 2.5 cm bird's-eye grid, 0.5 s of grid memory, a small U-Net -> fine map, ACP's points read off it; trained on
  D435-like noisy depth, two DAgger rounds with noise in the loop.
- **Evidence (our apparatus, seeds 2000-2049, perfect scans 46/50):** fine_v3 46/50 with noise in the loop (clean 41/50); 4x4
  estimated 9.2 cm (tracker) / 7.7 cm (planner); showcase clips all succeed (models/acp_depth/render_showcase.sh).
- **Open:** the real D435 (captures from PC2), Orin CPU timing, clean-depth frames in training, the robot-side node.
  Detail: docs/TODO_depth_to_heightmap.md, models/acp_depth/README.md.

## E. SSR

### E1. Standing from scratch under the paper's rewards (2026-11-11/12) — acted
- From-scratch runs with the paper's plain reward table stand, with or without the hip fix (tests e1, e2). The reward does
  favour walking; learning from a stand settles there. A staged start (speed tracking and posture first) escapes it.
- Run r7 (staged start, corrected model): walks at commanded speed from 0.35 m/s, turns in place, 100% survive;
  `r7_002250` is the first policy of any track to pass the flat gate under the strict check (50/50 on all four tests).

### E2. Short shuffling steps (2026-11-12) — acted
- Feet lifted 2-4 cm. A reward for foot height times forward foot speed raised clearance to 6-9 cm in 500 iterations.

### E2b. Slow commands cost a route (2026-11-12) — open
- `r7_002250` passes log, wedge, stairs up and stairs down 50/50 and scores 0/50 on the corridor: every trial stops 0.27 m
  short of the last station, where the command falls under the speed it walks at (C1 in a result).
- Routes at 2,250 (standard command): home 44/50, street 0/50 (45 stalls short of a waypoint): the same cause.
- **Done:** the eval adds a labelled command variant `floor40` (0.40 m/s floor until the disc, zero inside, yaw at least
  0.6 rad/s); `standard` stays the headline and both are reported (coordinator's decision, needs the user's view). The
  training fix continues through command share and the motion prior.

### E2c. Slow walking was cut from the motion examples (2026-11-12) — acted
- The motion prior's 0.2 m/s filter removed all slow walking and slow turning. Since 15:07 UTC the prior includes windows
  from 0.05 m/s and turning windows (flat prior 656 s -> 853 s). Checks at +100 and +250 against the base checkpoint.

### E2d. First apparatus score: 0/50, stopped by slow turns (2026-11-12) — acted
- `r7_002250`, standard command, strict: 0/50 (49 stalls). It crosses the front 4x4 and holds button 1 in 42 trials, then
  stalls on the next leg (a 90-degree left turn to a waypoint 0.91 m away, near the door wall and the 4x4).
- **Cause (eval traces of five stalls, 15:45 UTC):** not a failed turn. The robot has turned, is commanded forward at
  0.25-0.37 m/s and stands still 0.4 m from the door-frame posts; with a 0.40 m/s floor it still stands there. It does not
  walk toward a wall or post close beside its path. One stall was the slow command 1 cm outside a station. The eval's
  first guess (no turn under 0.4 rad/s) was wrong; SSR's probe showed it turns at 0.97 rad/s when asked for 1.0.
- **Reproduced and explained (SSR, CPU):** on flat ground with obstacles the robot can only see, a wall 0.25 m beside the
  path stops 50% of robots, 0.35 m stops 25%, nothing closer than 0.35 m stops none. Training ended an episode when any
  limb came within 6 cm of an obstacle (17-21% of episode ends), walls only ever lined a straight lane, and slow or
  turning commands were given only on open ground: near a wall the policy expects to fail, and standing is cheap.
- **Done:** the 6 cm band becomes a penalty instead of an episode end (starts after the current check). Then the user's
  extended terrain map with walls as real boxes and routes, which SSR does not use yet.
- **It had grown:** at 3,250 a wall 0.25 m beside the path stops 100% of robots (50% at 2,250).
- **Extended map wired in (16:12 UTC):** 100 tiles and 267 routes (tight spots, log corridors, homes, street front, stairs) for
  21% of robots, commanded as the eval commands; starts on the GPU after the margin check. Walls stay see-only for now.
- **First check of the margin change (3,350):** a wall at 0.25 m stops 75% (100% before); a post or stub close ahead stops
  none (25% and 12% before); foot clearance 10.5 cm, past the 10 cm gate.
- **For the other tracks:** an early-termination margin around obstacles teaches refusal; check Hiking's and ACP's.

### E2e. A speed floor does not end the stops inside the station (2026-11-12) — open
- With a 0.40 m/s floor the corridor is still 1/50: the robot slows from 0.6 to 0.40 and then stands 1.5 cm outside the
  disc, although from a stand it walks at 0.35 m/s. SSR's probe rules out the falling command: on open floor steps from 0.6
  down to 0.30 m/s never stop it. Not the walls either: the eval found the course's edge 1.1 m ahead reads as a void in the
  depth view (B7).

### E2f. First extended-map run trained on misplaced routes (2026-11-12) — settled
- A bug shifted every route 2 m off its tile, so route robots were spawned into walls and kerbs for 460 iterations. Found by
  replaying route ends on CPU; fixed, a start filter added (170 of 267 routes kept), the run discarded and restarted from 3,550.
  The per-terrain successes reported from that run meant nothing. **Lesson:** check a few route start and end points against
  the tile in a picture or a replay before the first GPU run (Hiking's route build did this on CPU).
- **Wall refusal measured properly (64 robots):** at 3,550 a wall at 0.20 / 0.25 / 0.30 / 0.35 / 0.45 m stops 78 / 66 / 55 / 55 /
  39% of robots; 0% with no wall. This table is the measure for the restarted run.

### E3. Still open
- Slow starts (0.2 m/s) and slow turns (0.4 rad/s); clearance gate 10 cm; no apparatus score yet.
- Stands next to a drop: edge stops training since 2,850 (14:17 UTC), but tile drops are at most 0.40 m against 1.1 m.

## F. Hiking

### F1. Port defects (2026-11-12) — settled
- Seven defects found by an independent audit (`agentic/state/hiking_port_audit.md`); run 4 has all the fixes.

### F2. Stopping, turning, overspeed (2026-11-12) — acted
- No turn in place (the paper trains it on 5% of robots): 15% turn commands added; it now turns at the commanded rate.
- Nothing in the reward penalised motion under a stand command; exact stand commands (10%) shortened the stop.
- It walks faster than commanded as the terrain gets harder; an overspeed penalty is training since 3,250.

- **The overspeed penalty made it worse (eval about 14:15 UTC):** `model_3500` walks 0.33 / 0.49 / 0.59 m/s at 0.2 / 0.35 / 0.5 commands
  (3,000: 0.20 / 0.34 / 0.48) and turn in place fell from 18/50 to 2/50 (drifts 0.4-0.7 m). `model_3000` stays the reference.
- **Diagnosis (Hiking, 14:20 UTC):** the penalty is off under a 0.1 m/s forward command, so it did not cause the turning drift;
  nothing in the reward charged sliding while turning in place; 0.2-0.35 m/s is below the 0.45 m/s training floor; the
  overspeed began at 3,125, before the penalty. **Done:** a penalty on ground speed whenever the forward command is zero
  starts at 3,875; slow commands (floor 0.15 m/s) and slot / drop stations follow, one change each.
- **Open:** Hiking has no per-command probe in Isaac, so Isaac against MuJoCo at slow commands is unmeasured.

- **The sliding penalty worked (`model_4125`):** stop 0.28-0.29 m, stop-and-stand 50/50, speed within 7% from 0.35 to 0.6 m/s
  (the overspeed is gone), turn in place 32/50 with its own command (18 at 3,000; gate 50). Still open: drift of 0.4-0.5 m
  in slow turns; the eval's plain 'floor' command fails the turn test (1/50) by its shape and is dropped for Hiking.

### F2b. How the walk looks (user's review of `model_4125`, 2026-11-12) — watch
- The user: the walk is good overall, but the torso leans backward while walking. The coordinator also saw feet placed almost
  on one line with the legs near crossing, knees bent throughout and little arm swing. The reference motion leans forward
  (waist about +0.23 rad). **Open:** measured torso pitch and stance width per checkpoint (asked of Hiking and the eval); what
  in the reward allows the backward lean. Watch item, no restart.
- **Measured (eval, `eval/gait_stats.py`, 50 flat-walk trials each; forward lean positive):** Hiking 3,000 torso -16.6 deg,
  pelvis +3.5, stance width 0.230 m; Hiking 4,125 torso -15.5, pelvis +4.4, width 0.211 m; SSR 2,250 torso +3.6, width
  0.221 m; ACP 5,750 torso +11.0, width 0.189 m. Hiking bends back about 20 deg at the waist, unchanged from 3,000 to 4,125.
  No track crosses its feet (0 of 4,803 touchdowns): the coordinator's 'near crossing' reading of the frames was wrong.
- **User's hypothesis:** the policy leans back to tilt the chest camera up and see more terrain ahead. **Supported by the
  camera geometry (eval):** upright, the depth view reaches 1.66 m ahead of the toes (the user's requirement is at least 2 m,
  from about 10 cm behind the toes); at the walking lean it reaches the 3.0 m clip, and the toes leave the image.
- **User's prediction, not confirmed at 3,000:** it does not lean forward near stairs (-18.7 deg in the last 0.4 m before the
  first riser, -15.5 on the flight, -15.4 at the top edge going down). SSR leans slightly forward on obstacles.
- **Confirmed by Hiking (16:25 UTC):** the waist sits on its backward joint limit (-18 deg) in every checkpoint since 1,000,
  also when standing; the reference leans 11.6 deg forward, where the camera would reach only about 1.0 m. Nothing in the reward
  resists the lean (the style reward sees only the 12 leg joints, which is also why the arms barely swing). The trained mount
  matches the eval's numbers. 2 m upright needs about 67 deg of vertical field against the camera's 58; pitching the camera up
  about 5 deg gives toe tips to 2.0 m. **Needs the user** (the real mount): `agentic/docs/USER_TODO.md` 5.

### F2c. The extended map enters training (2026-11-12 16:25 UTC) — acted
- v4h continues from `model_4500` on the paper's 20 columns plus 12 extended-map columns (all ten levels) and 2 velocity
  columns; the construction check passed. Hiking ends episodes only on real failures, not near walls. **Open:** the trial at
  +31; the map's checked routes are not yet used as start / target pairs; no stations next to drops or in slots yet.

### F3. Apparatus (2026-11-12) — open
- `model_3000` passes every level-1 obstacle (49-50/50) and the home route (48/50), and scores 0/50 on our apparatus: it
  never gets past the third station, in the slot behind the front 4x4 (narrow slot, 90-degree turn and the log together).

- `model_4125` (before the extended map): every single obstacle 49-50/50 and the street route 50/50, home 31/50, apparatus
  0/50 again; 21 of 35 falls at the turn out of the doorway toward the front 4x4 (3 at 3,000). Better flat walking did
  not help where the course is tight; the extended map's doorways, homes and tight spots are the training answer.
- **Traced (three falls):** it overshoots the waypoint after the door by about 0.35 m into the corner between the south wall
  and the front 4x4, turns on the spot with its feet against the beam (6-8 foot hits, an arm on the wall), then backs over
  the beam and falls. Its stop distance on flat is 0.28-0.29 m. Hiking's first reading (turning drift in the doorway) was wrong.

### F4. The paper's hardware results use specialists (2026-11-12) — open
- Stairs, platforms and running were fine-tuned for 40,000 more iterations each. A general policy may fall short on stairs.

## G. How the team works

- **A silent export failure blocked a time-critical check (2026-11-12):** ACP's hand-over script looked up a data set by a
  name that the 2g data renamed; every export since failed with a line in a log nobody read, while the eval waited 25
  minutes for the 7,000 pair. Export logs are now read at every refresh, and the watcher must report failures.

- **The eval's steps 1 and 2 use the user's extended map; no running training does (2026-11-12).** SSR trains on a
  paper-style generator with see-only walls along straight lanes, Hiking on the paper's open terrains, ACP's stage 2 on clips.
  A policy first meets walls, doorways and slots in the eval. **User, 2026-11-12: the map belongs in the training runs.**
  Hiking's own start condition for it was met at `model_3000` and went uncalled (a coordinator miss). Both tracks now have it
  as their next change.

- **One place stops all three tracks (2026-11-12):** the turn-around right after button 1, in the slot behind the front 4x4.
  ACP's planner proposes no step there, SSR stands still next to the door frame just after it, Hiking stalls or falls in the slot. Turning on the
  spot next to an obstacle belongs in every track's training.

- **Launch incident, SSR 14:14-14:17 UTC (2026-11-12):** a watcher script with a syntax error was started anyway because the
  syntax check and the launch were chained with `;`; killing its tmux session then killed the supervisor and left a trainer
  running alone for a minute. Nothing lost. Rules now in `agentic/state/ssr.md`: `bash -n && tmux new-session`; never kill a tmux
  session that holds a supervisor; stop runs only through STOP. Applies to every track.
- Track agents decide in their own track and report what went wrong and how they fixed it (`agentic/docs/USER_RULES.md`).
- Agents' hand-back reports arrive once per turn; later ones are lost, so decisions are also written to `agentic/state/<track>.md`.
- A rare skill can vanish between two checkpoints while every average holds: keep a frozen reference checkpoint and rerun
  its known failing and passing seeds on each new one (ACP, 2026-11-12).
- Heartbeats do not show crashes; the refresh reads each supervisor log.
- Agents' own clocks drift 10-20 minutes ahead; the node clock (`date -u`) is the reference.

### B9. Independent audit of the eval's physics (2026-11-12) — fixes in progress
Report: `docs/findings/sim_artifact_audit.md`. It corrects B8 in three ways.
- **Mechanism:** the trap depends on touchdown speed (7.15 mm of sink per m/s; caged above about 3 m/s), not on the 4x4s as
  such. ACP's stairs are worst. A foot was held 0.3-0.7 s in recorded trials and 43.5 s in one control run.
- **Readings:** the harness's force figures sum opposing contacts and are wrong by up to 30 times. Quote no force until fixed.
- **Effect on scores:** small and not separable at 50 trials: an identical-physics control flips 21 of 50 outcomes (26 to 31 of
  50), the no-trap floor gives 34. About 3-6 of ACP 7,000's 24 failures are likely affected; Hiking's and SSR's are not.
- **Other defects found:** the landing is modelled twice (weight on feet reads 0.60, which can fail the strict stand); a head
  clamped between two wall boxes scored as a stall; soft joint limits; a brace rasterised as a wedge at (3.4, 1.1).
- **Done about it:** physics floor of planes and boxes (raster kept for scans and depth), net-force readings, automatic flags,
  the landing's duplicate box removed, every test variant run with a control. Then a new regression reference and re-scores.
- **Lesson:** with 50 trials, differences under about 20 points mean nothing; compare by rates with a control.
- **Open:** the same trap is possible in SSR's and ACP's training simulators (height fields with small sole spheres); a drop
  test in each is asked for.

### C6. The extended map's stair routes are almost all straight-on standing starts (2026-11-12) — being fixed
The user asked whether side approaches to stairs exist on the map. Measured on the 121 routes of the 80 stairs tiles (raster and
route files; script in the session scratchpad, `stair_routes.py`):
- Straight, L and U flights (80 routes): every route starts about 0.44 m in front of the first step, already facing it. No side
  approach, no turn before the first step, no descent.
- Amphitheatre (41 routes): 28 straight-on, 2 at 10-30 degrees, 11 at 30-60 degrees; 9 descend. Four turn 45 degrees or more
  within 1 m of the first step, none within 0.5 m.
- On the apparatus the robot reaches the stair foot 75-81 degrees off the flight and must turn and climb at once (ACP's leg-5
  falls, F-section). Nothing on the map trains that.
- **Done about it:** an additive route set (`extended_v1_1_stair_routes`: side left and right, oblique, far straight, descend) is
  being built and checked with `check_routes.py`; tracks load it when it is verified. The apparatus route is unchanged (user).

### C7. Only 8 of the user's 53 Pico stair takes are in the training sets (2026-11-12) — being fixed
The user recorded approach shapes on the props with the Pico (straight, side up and down, cross, C, L, S). Checked on the
shared filesystem and in `C:\Users\PC\projects\pico-captures` (README, 2026-10-30 session):
- **4x4 step-overs (`tp_t4x4u_y20.pkl`, 56 takes):** the variety is there: 17 straight, 19 L turns, 9 sideways, 4 C or U turns,
  3 S, 4 oblique. Ramps (15 base takes): 10 straight, 3 oblique, 2 L. 2x2 logs (10): 6 straight, 2 C, 1 L, 1 oblique.
- **Stairs (`tp_stairs_x10.pkl`):** only 8 base takes of the 53 recorded and retargeted (11:36-11:47): six straight single
  steps of about 0.5 m and two descents with an 83-89 degree turn. No take that arrives from the side and climbs.
- 45 retargeted stair takes are unused; the reason is not yet known (only 7 passed into `x2_physics_v1/stairs`).
- **Done about it:** an agent is finding the reason, classifying all 53 by shape and building `tp_stairs_all_v1.pkl` for the
  tracks. With C6 (map routes) this is the training answer to the stair-approach falls; the apparatus route is unchanged.

### E2g. SSR wall refusal: the map's tight routes taught it (2026-11-12) — fix running
- The probe at 0.25 m asked the impossible (limbs reach 0.34 m from the centre line). At passable distances refusal grew on the
  extended map: stalled share at 0.40 m 0.38 -> 0.56 -> 0.84 over 3,550 / 3,800 / 4,100.
- Cause: on tight_spots and homes 80% of routes pass within 0.34 m of a wall and all within 0.40 m; touching a wall ends the
  episode, so those routes always ended in a termination. The route filter had only checked the route start.
- Fix: run 3 from 3,550 with routes of at least 0.39 m clearance along their whole length (118 routes: log corridors, street
  front, stairs). Homes and tight spots return when walls are physical boxes and contact is a penalty, not an ending.
- SSR's own simulator does not trap feet (drop test at 1-4.5 m/s: at most 0.07 s deeper than 1 cm).
- Open: the same clearance question for Hiking's route training; walls as boxes for SSR.
- **C6 update (19:50 UTC):** two additive sets exist. `extended_v1_1_stair_routes`: 526 routes on the original tiles (side legs 0.1 m
  from the tile border). `extended_v1_2_stairs_inset`: the 60 straight / L / U tiles with the stair foot 2.5-3.0 m inside the
  tile and 700 routes in all shapes at 0.40 m clearance or more; 17 straight tiles lose 1-6 steps per flight to fit. Contact
  sheets: `docs/findings/stair_routes_extra_contact_sheet.png`, `stairs_inset_contact_sheet.png`.
- **Checker defect:** `route_blocked` (`review/new_terrains/check_routes.py`) reads the start surface with a ray from z = 1.0 m, so
  a route starting on a landing above 1 m is read as starting inside the solid and fails with "obstacle at body height" (45 of
  80 descents; all pass on a mesh lowered by the start height). Worked around and flagged per route; the checker fix (cast from
  above the mesh) is open.
- **C7 update (20:00 UTC):** cause found: the stair prop was fitted only at the second of the two recording places, so place 1's 45
  takes never entered a set. `tp_stairs_all_v1.pkl` now holds 44 takes: straight up 10 and down 9, single steps 12, down then
  turn 4, side approach then up 2, C up 2, S up 2, C down 2, S down 1; six clips turn 63-102 degrees on the floor and climb.
  Seven takes fail the 2 cm contact check, two of which are in the current `tp_stairs_x10`. Open: tracker replay on ACP's GPU,
  variants, loading in each track.
- **B9 update (19:00 UTC): fixed.** The planes-and-boxes floor (`PHYS_FLOOR=solid`, `eval/phys_floor.py`) matches the raster to 2.4 mm
  (p99) and removes the trap: trapped-foot time on ACP 7,000's 50 trials fell from 8.3 s over 25 trials to 0.11 s in one. The
  score did not move (27/50 against 26/50 control), so the failures at the 4x4s and stairs are the policy's, not the floor's.
  It is the default floor from now; headline numbers are being re-run on it. Open: joint-limit flag threshold.

### F5. Hiking's route training: contact rule and Isaac artefacts (2026-11-12) — restart v4j being built
- No refusal near walls (levels on tight spots and homes rise), unlike SSR, because only a torso touch ends an episode.
- But contact is not graded: a hand brush costs the same as a hip, and a torso touch on a wall ends the episode. The user's rule
  (graded by body part, sidestepping allowed) goes in with restart v4j.
- Defects: 23.5% of robots on homes tiles spawn touching a prop; 8.6% on tight spots carry a contact over 10 times body weight
  (cause not yet split between wall pressing and mesh seams); a 148 kN force seen on the paper's columns.
- Sunk feet are under 1% except on wedges (16%, probably a measuring effect) and street (3.7%). Tunnelling not yet checked.
- **C6 update (19:25 UTC), other props:** the original routes on beams, beam fields and blocks were one pattern with the turn at the
  tile centre; 21 of 89 crossed no prop. `extended_v1_1_prop_routes` adds 1,116 checked routes (straight, oblique, side, L, C, S,
  along, cross) on 170 tiles. Not possible without new tiles: side entries on the 28 corridor tiles walled on both sides, C and
  S at the long ramp (its foot is 0.4 m from the tile edge). Sheet: `docs/findings/prop_routes_contact_sheet.png`.

### C8. Pico motion catalogue: two data findings (2026-11-12) — open
Catalogue at `terrain-park/catalog/` (135 takes, 6 props, 36 categories, 47 MuJoCo GIFs; uncommitted). It found:
- **Ramp prop mismatch:** `props/ramp.json` (shifted +30 m) does not match the training height map `tp_ramp_hmap_x30.npz`: the
  height map's ramp is about 0.8 m wide against 2.2 m in ramp.json, and its slope direction is turned 11.5 degrees. Whichever
  track trains on the ramp clips with ramp.json geometry is using the wrong prop. To check with ACP and SSR (both use the ramp set).
- **Ramp takes:** 7 of the 15 base takes walk over the ramp side to side (start and end on the floor); only 8 go up or down it.
- **Heading offset:** in forward 4x4 step-overs the travel direction sits a steady 10-20 degrees (median 14) left of the pelvis
  heading on both capture days, while sidestep takes are square: probably a retarget yaw offset. Matters for any track that
  conditions on heading against a prop. Open.

### F6. Hiking v4j did not start: a letter missing from an option whitelist (2026-11-12) — fixed
- The 19:22 restart's construction check failed with `AssertionError: unknown HIKING_X2_OPTS: ['g']` in `staged.py`; the CPU build
  test had passed because it never imports that file (it needs Isaac). The fall-back resumed v4i, but without a crash guard.
- Fixed: `g` allowed; a CPU pre-flight now checks the launcher's options against `staged.py` and the data paths before stopping the
  running job; the fall-back starts a guard. Lesson: a CPU test must exercise the same entry checks the GPU launch will.

### C9. Retarget carry-over bug in the Pico pipeline (2026-11-12) — fixed in v1_1
- The user spotted a stooped robot in a stair GIF (take 113941) while the raw recording shows them upright. Cause: the retarget tool
  ran takes in sequence and started each take's joint solver from the previous take's last pose, so a take could begin (or stay)
  with joints stuck at their limits.
- Affected: stairs 113941 (3.4 s), 2x2 take 211326 (whole take; dropped), all 6 driveway takes (whole take; root jumps of 3-4 m/s).
  All other takes match their recordings within 1-5 degrees of lean.
- Fixed with a fresh solver per take (`terrain-park/tools/fix_v1_1/`); corrected `_v1_1` sets on the shared filesystem. ACP and SSR
  still train on the 2x2 set that contains 211326; they switch at their next data change.

### E2h. SSR's apparatus legs: three refusals and a weak turn on a side slope (2026-11-12) — v13 running
- Leg 1: stops 0.375-0.385 m from the wall at button 1, just short of the 0.385 m the reach radius needs (no training route ends
  near a wall). Leg 2: refuses to step back over the 4x4 after the turn-around. Leg 5: at button 4 on the 16-degree side-sloped
  wedge the turn in place stalls 25-45 degrees short (0.13-0.19 rad/s against 1.0 commanded), the arm hits the wall, the robot backs
  off the course.
- v13 adds wall-station routes, the stairs-inset and prop-route tiles and the user's corrected and mirrored Pico takes. Open: no
  side-slope tiles in training for turning on a slope.
- **B9 update (21:40 UTC):** on the solid floor ACP 7,000 scores 115/200 = 57.5% (old floor 62.5%, overlapping). A new defect of
  the solid floor: ramp-slab sides stand 1.5-2 cm in front of the edge in the scanned height field (slabs reach half a cell past
  their cells), where 10 of 15 shin hits happen. Being trimmed and re-checked; stair risers to be probed.
- **C1 update (22:10 UTC), and a coordinator miss:** the slow-command fault found on 2026-11-11/12 was tried three ways (more slow
  and turn commands: 0.2 m/s went 0.13 -> 0.00; a relative-error reward twice: dropped after the policy forgot fast walking; slow
  windows in the motion prior at 15:07) and then left "open" while the work moved to walls and the map. Nobody tracked the slow-
  command probe afterwards: SSR made 0.18 m/s at a 0.2 command at 2,250 and 0.00 at 4,300, which is why stop-and-stand fell
  50 -> 2 of 50 and why stations are missed by a hair. The eval's `floor40` variant hid it from the headline work. Now: SSR v14
  carries a creep reward for 0.10-0.35 m/s commands; the slow-command probe (0.15 / 0.2 / 0.35 m/s) is a key signal the
  coordinator reads at every refresh for every track, and a drop is an intervention.

### B10. MuJoCo Warp mis-collides on a large height field (2026-11-12) — fixed in ACP, being checked in SSR
- ACP traced its unexplained falls on the extended map to MuJoCo Warp: on one 2,260 x 1,819-vertex height field a flat platform
  produced a 9 m deep contact and threw a foot 240 m. MuJoCo C and any crop of the raster are correct. Fix: split the raster into
  fields of at most 400 x 400 vertices. SSR also trains in MuJoCo Warp on a large map raster and has 6-10% "diverged" episode ends.
- ACP's own training physics also failed the drop test (foot box sank 209 mm, held 0.11 s); fixed by taking the foot box off the
  height field and stiffer terrain contact (`ACP_HF_FIX=1`), in from the 06:00 restart.
- **B10 update (23:10 UTC):** confirmed in SSR: one 7,601 x 3,361-vertex field; 10.8% of SSR's episode ends since v12 were simulator
  blow-ups counted as terminations. Split into <= 400 x 400 fields: 29 of 150 -> 1 of 144 in a CPU replay. SSR resumes with the
  split; ACP has it already.

### F7. Hiking v4k did not start: motion file saved with the wrong joint names (2026-11-12) — fixed
- A reused variable in the motion builder saved the clip names as `joint_names`; the GPU construction check died on the first
  joint lookup but reported exit 0. Second failed start of the day (F6 was a missing option letter). The CPU pre-flight now runs
  the motion reader's own checks on every motion file. Lesson: a check that can exit 0 after a traceback is not a check; the
  launcher must read the error line, as it now does.

### B11. First simulator pre-flight: no build passes yet (2026-11-13) — owners assigned
- MuJoCo Warp still gives contacts 10-96 cm deep at slopes, edges and field borders with 400 x 400 fields (MuJoCo C: about 1 cm);
  chunks of 100 fix foot drops on ACP's extended map. Feet trap at stair edges in SSR's terrain also in MuJoCo C (the B8 trap).
  Hands and wrists sink 55-182 mm into terrain in rollouts. Fixes: terrain solref 0.005-0.01 with priority 1, smaller chunks,
  boxes for ramps and edges where needed; each track at its next planned restart. Reports: `tools/simcheck/reports/`.

### E3. SSR's motion prior ignored the paper's Table 11 (2026-11-13) — coordinator miss, fix planned
- The paper (no code or data released) gives the prior per terrain group: slope 261.3 s, stairs 295.8 s, discrete 136.0 s, gap
  174.5 s, platform 181.6 s; each group = flat forward + turn (+ backward for slope) + its traversal; 71 clips, 521 s unique.
  Our port recorded this, then justified replacing it wholesale with "the paper's data is not released": that explains the
  source, not the sizes or the composition. Result: about 4,700 s, BONES-SEED heavy, a separate flat group. SSR's style reward
  sits at 0.35 since iteration 1,600 (the user's G1 Hiking run climbed 0.39 -> 0.62).
- Fix: amp_v5 to Table 11 (Pico + the paper's Hiking reference retargeted to X2; no BONES-SEED). And a pass over every deviation
  in `agentic/state/ssr_port_audit.md`, separating "paper does not specify" from "paper specifies and we did not follow".
- Lesson: "data not released" is never a reason to drop a specification the paper does give.
- **E3 evidence (02:05 UTC):** nearest-reference analysis of eval trajectories: SSR and Hiking policies sit 2.3-2.6x farther from
  any reference window than reference clips sit from each other; walking windows almost never come close (0-1%), turns and
  side-steps not at all. The gap is posture: SSR holds its arms out and barely moves shoulders and hips (0.15-0.26x the reference
  spread); Hiking's waist pitch sits 4.7 reference standard deviations back and nearly frozen (the backward lean the user noted).

### C10. The G1-to-X2 retargeter returns frozen frames on CPU (2026-11-13) — worked around
- `soma-retargeter/batched_g1x2_driver.py` on CPU: per-frame `.numpy()` results share one buffer and the feet stabiliser's `joint_q`
  is not a view of the model, so every output frame was identical. Fixed at run time (`hiking_release_x2/tools/cpu_fix.py`); the
  retargeter repo is unchanged. Anyone running it on CPU must use the fix.
- **F6/F7 follow-up (2026-11-13):** a third Hiking start failed only on the GPU (v5: style-weight wrappers declared `**kw`, which Isaac Lab's
  signature check rejects). Each failure so far was a check the CPU pre-flight did not reproduce (option whitelist, motion joint
  names, observation-function signatures); each is now in the pre-flight. Lesson: a CPU pre-flight must mirror every validation
  Isaac does at construction, not only test the new code on stubs.

### E3a. First paper-aligned SSR run slowed to a shuffle (2026-11-13) — v14 resumed
- v15 (Table 11 prior from Pico + the paper's reference, separate advantage normalisation, paper kernel and commands) ran 150
  iterations from v14's 7,000: speed made good fell 0.80 -> 0.45 of the command, double support 0.21 -> 0.50; its gate fell
  back to v14. Not yet separated: the new prior (5x smaller, no flat group, slow Pico takes dominate several groups) vs fresh
  discriminators. CPU checks before any v16.

### C11. The paper's G1 reference was read in the wrong form (2026-11-13) — re-retarget in progress
- The user doubted a 21-degree backward waist bend on stairs. Check: the Hiking paper's reference is stored in InstinctLab's
  "torsoBase" form (base pose = torso, waist joints negated); our tools read it as a standard pelvis-rooted G1, applying the
  waist bend twice. Effects: pelvis 4.4 cm too high (wrongly "fixed" as a float in v2), and the torso shown leaning back on
  stairs and blocks when the true G1 leans forward (stairs up +10.6 deg, block step-up +24 deg).
- Affected: X2 retargets v1-v3; Hiking trained on v2 since 02:58; SSR's amp_v5 tests. Fix: one shared reader for the source
  form, re-retarget (v4), review renders, then Hiking and SSR switch to v4.
- Lesson: read a dataset's conventions from the code that wrote it before using it; a "float" that needs a root offset is a
  symptom to explain, not to patch.

### G1. Training-curve findings from the new plots (2026-11-13 13:41 UTC; `eval/metrics/out/training_plots.html`, `python eval/metrics/plots.py`)
- ACP (WITHDRAWN 2026-11-13 14:30: plotting artefact - the plot averaged sets with 0 episodes as 0; episode-weighted, Pico v1_1 0.98 / mirror 0.98 vs 0.995 before; diverged 0.028 = simcheck faults now counted, under the 0.05 limit; plots.py fixed to weight by episodes) at 10,356 (s2_v4, data 2h) Pico-capture finish 0.97 -> 0.65 and planner-probe Pico finish -> 0.45, not recovered by 12,660; diverged-end share 0 -> 0.028 at the same point; GPU use 70-90% since about 7,000. Owner: ACP agent (s2_v5), in its report.
- SSR: flat since about 5,500 (speed made good 0.78-0.80, return about 32, level 12-13); stairs level falling 13 -> 8; extended-map levels reset to about 0 at every restart (7,010 / 7,960 / 8,610). Owner: SSR agent (v4 resume), in its report.
- Hiking: terrain levels stuck at about 6 since about 3,000 (gaps still climbing); speed made good about 0.45-0.5 of command since 7,500; about 97% of episodes end by time-out. Owner: Hiking agent (v4 resume), in its report.
- G1 Hiking, answered by the Hiking agent (2026-11-13 14:00): the curriculum is FULL, not stuck: promotion at velocity-tracking score > 0.6; past level 9 Isaac sends a robot to a random level 0-9, so a policy that passes everything averages 6.0 (per type 5.88-6.85, gaps 5.21 still climbing). Half speed (0.247 at 0.498): route robots make 0.74-0.90 of command; the rest turn toward targets with forward commands on, and nothing pays for closing the gap (tracking reward and promotion give 76% at half speed; overspeed penalty only above command). Flat MuJoCo at 4,125 tracked 0.5 m/s within 2%. v7 changes neither. Fix options (harder rows, promotion on speed, tighter tracking kernel) need a restart: open for the user.
- G2 Hiking on its own extended map (2026-11-13, eval agent; `eval/out/renders_20261113/hiking_extmap_11125/`): 11,125, 56 route types x 10 trials (levels 0-9): strict 380/560 (68%), 13 falls, only 86 clean (no stumble). Stumbles are toe strikes on riser, beam and wedge faces in swing (stairs avg 17.9 hits per trial, about 40% shift the pelvis). Stairs straight 4/10, side 4/10, oblique 3, far straight 1, C 5, S 4, L 7, cross 10; homes 0/10 (stuck on counters/walls with arm contact). 109 failures are an eval artefact: Hiking's adapter stops within 0.4 m (as in training), the eval needs 0.20 m (489/560 without it). Open: end-ring rule (user decision; coordinator recommends the adapter creep to 0.20 m so the eval stays strict); side-hit classes not defined for blocks, homes, street front.

### E4. SSR v16/v17 exports failed the hand-over check: two record/adapter defects (2026-11-13 15:45 UTC) - fixed
- Symptom: `r9_v16_p300` (06:31) and `r7_v17_011500` / `012000` (14:09, 15:31) failed the fetch check on depth only (max 0.206 /
  0.02; frame, action, target at 3e-6). SSR's train/leg scores were blind since v15.
- Cause 1 (the record): the export puts the robot on the flat level-0 tile. In the v14 tile layout (T.PAPER off) the next tile
  (flat level 1, y 4-8 m) has 1.3 m side-obstacle walls in the vision raster, inside the 3 m chest_rs range; the check replays
  on an open plane. v15's record (paper layout, open FREE column) had none.
- Cause 2 (the adapter): training's ray march (38 steps, 0.10 m cap, tmin 0.08) cannot reach a hit beyond 3.88 m and reports
  "no hit" (t = 7.5); the adapter's exact cast found the floor at 3.9-4.4 m (corner pixels, error up to 0.12). v15 only passed
  because its gait never showed floor that far. Affects every SSR score so far (a few far corner pixels read 0.93-0.97 instead of 1.0).
- Residual: rays whose hit lies in the march's last 0.1 m (3.79-3.89 m) end as hit or miss by float32 rounding: a float32
  replay of the record reproduces it 64,767/64,767, but a 2e-6 shift of the ray origin flips 84 of 450 such rays (less than
  the check's own 3e-6 pose error), so no adapter can match them pixel by pixel.
- Fix: (1) `code/scripts/export_eval.py` (node) records over a flattened vision raster (`env.hmap.vz` zeroed, physics unchanged)
  and (2) writes `ray_march_iters / ray_march_step_cap / ray_tmin / ray_hit_range` (3.88) in the card;
  `eval/adapters/ssr.py` treats hits beyond `ray_hit_range` as no hit (older cards unchanged). (3) CHECK CHANGE, for the
  coordinator to accept or revert: `eval/tools/ssr_check.py` lists band pixels as `depth_band` and excludes them from the depth
  max; all other pixels keep 0.02; FAIL if the band exceeds 2% of the image (seen: 1.3% max).
- Result: re-exported 11,500 and 12,000 (old folders in `tracks/ssr/_trash/`): PASS, depth max 3.2e-4 outside the band (band
  max 0.107 / 0.124, share 0.6% median). v15 p100 still PASS; the old v17 11,500 record still FAILs (the band rule does not hide
  the wall). queue35 uses the patched script from 12,500 on. Scorer re-queued 11,500 / 12,000 at 15:40 UTC.
- Open: Hiking `x2_parkour_v4_11250` - every train/flat job "failed" within 1 s at 14:19 (not investigated; eval monitor).
- B12 (2026-11-13 15:50, coordinator's own fault): the first run of `eval/autoscore/cleanup.py` (13:35) removed the planner and obs files of `eval/data/handover/acp_s1v2_4250`, the eval regression reference, so every training-terrain job failed in 1 s from 14:19 (Hiking 11,250 has no training-terrain rows). Restored from the node's `pair_s1_v2_004250`; cleanup now never touches regression and baseline folders; regression check 10/10 bit-identical; Hiking 11,250 re-queued. Note: one regression run before the single-thread rerun showed 3 of 4 baseline trials changed (BLAS threading under load is the suspect, not confirmed).
- E4 accepted by the coordinator (decision without the user): SSR's hand-over check leaves out the depth pixels in the ray march's last 0.1 m (float32 hit/miss flips), limited to 2% of the image; all other pixels keep 0.02; the old v17 record still fails, so the wall defect is not hidden.
- G2a (user, 2026-11-13): "hiking videos look good, except one where it just keeps making steps in place.. that setup is also pretty difficult for the x2 to move.. so may be it will figure out later". Homes 0/10: steps in place against a counter/wall, arm contact (19 in the render), commanded 0.48 m/s toward waypoint 2 of 4. Watch on later v7 exports; no action now (user). Also seen: the render credit line still says "Bones Studio" for Hiking (its reference is the paper's data); open item, owner eval monitor.
- G2b (2026-11-13 17:20): correction to 'homes 0 -> 7/10': all 7 successes are on homes routes 0 (6.4 m) and 2 (7.3 m). Route 1 (2.3 m, big block at the entrance then several small blocks; the user's step-in-place video) still stalls at all three levels tried (1, 5, 8) after the stop fix: 0/3. Coordinator first reported 7/10 without the per-route split.
- G2c (user, 2026-11-13): "i think that route is very difficult to navigate.. keep monitoring progress". Homes route 1: no action; watch it in the extended-map results of later exports.
- E5 (2026-11-13 18:30): SSR v17 12,000 on its training terrain (20 trials each): 20/20 flat, beams 5/10/15/19, ramps 10/15/19, stairs 5, platform 5, ext corridor/single log/stairs down/wedges; stairs 10 19/20; platform 10 15/20; 0/20 stairs 15 and 19, platform 15 and 19; ext stairs up 6/20; **ramp L5 2/20 (5 headline) while ramps 10-19 are 20/20 - suspect course or floor, not the policy; owner: eval monitor at the next agent start.** Renders: eval/out/renders_20261113/ssr_v17_12000/.
- E6 (user, 2026-11-13 18:40, on SSR v17 12,000 renders): "able to navigate the obstacles ... but the arms are oddly straight, and i still see some waist tilt.. may be it hasn't learned the human walk style much yet." Context: 12,000 is 650 iterations after the v4 switch (11,350); discriminators warm from v14; arms weighted 0.3 in the style input (user rule); style about 4% of the policy gradient (SSR agent). Plan: re-render the same three courses at 15,000 and 20,000 and compare arm swing and waist pitch/roll numerically; no restart (user rule).
- E7 (2026-11-13 18:50): **SSR style reward collapsed at the v4 switch and has not recovered:** r_s 0.33 / D(policy) -0.63 before 11,350; 0.10-0.11 / -0.88 flat from 12,350 to 13,790. Hiking holds 0.62 (discriminator carried over). Fresh SSR agent diagnosing on CPU (no restart).
- **E7 diagnosis (SSR agent, 2026-11-13 19:10 UTC, CPU only, run untouched): cause = arm action noise, unmasked at the switch.**
  - Log: the discriminators' input-gradient share on arms went 0.00 (11,000-11,340, `--disc_mask_arms`) -> 0.13 at 11,360 -> 0.37-0.60 from 12,000, in all five groups; style advantage spread 0.0073 -> 0.0037 (4.3% -> 2.1% of the locomotion spread, joint normalisation).
  - The arms' action std had drifted high while the discriminator was blind to them (entropy 0.005, no cost): 13,500 std (x action scale) shoulder pitch 0.68 (0.17 rad), roll 0.97 (0.25 rad), yaw 0.48 (0.23 rad), elbow 0.75 (0.36 rad; it rose from 0.52 after the switch); ankle roll 1.87. Sampled each 20 ms step, this is white noise: arm joint-velocity spread 2.48 vs 0.36 in the reference.
  - CPU probe (`tracks/ssr` node `runs/style_diag/`, 64 robots, flat, 0.6 m/s, v17 13,500 policy and discriminator): sampled actions (as in training) D -0.95, style reward 0.06, 47% of windows below D -1 (reward 0, no gradient) = the training numbers. Mean actions: D +0.05, reward 0.75. Noise on legs only: -0.44 / 0.48; arm std set to 0.3: -0.71 / 0.26 (the pre-switch level). Swapping in reference arms on the sampled windows: -0.95 -> +0.33.
  - Posture (the user's "arms oddly straight"): the mean-action gait holds elbows about 0.59 rad straighter than the default (near 0 rad absolute; reference -0.69 rad) and barely swings (shoulder yaw / elbow spread 0.1-0.2x the reference). Reference arms into the mean-action windows lift D 0.05 -> 0.56. The waist has 1 joint (yaw) in the style input; waist pitch / roll are not among the 21 policy joints (held by PD), so a visible tilt comes from the pelvis: gravity x in the pelvis frame 0.005 vs 0.052 in the reference (about 3 deg pitch difference). This is what the style reward should correct once it has a gradient.
  - amp_v5 has no defect found: q-velocity equals the 50 Hz central difference of q (slope 1.000 in all 352 clips, no clip off by 10%), mirror round-trip exact, feature order and default pose identical to the policy's (q - plant default). One oddity: the reference shoulder roll is almost constant (sd 0.013 rad, about 0.06 rad inward of vertical); a sharp feature but not the cause.
  - Not the input normaliser: its arm spread is 2x the reference's (history of the whole run), no blow-up.
  - Paper: all 63 features always visible to the discriminators, so arm noise is penalised from the start; Table 9 min std 0.2, entropy 0.005, init std silent. Our 11,000 iterations with arms masked are what let the arm std drift. Hiking's single discriminator saw arms from its v5b start.
  - Fix (smallest): at the next planned restart, reset the 8 arm log-stds to log(0.3) and cap them at 0.4 (new flag in train.py; ankle roll optionally capped at 0.6: -0.67 / 0.30 in the probe). No restart now: locomotion is not affected (share of command 0.79, slow commands 0.97), user rule no stops; the style signal stays near zero until 20,000.
- **E7b (SSR agent, 2026-11-13 23:55 UTC, CPU only, run untouched): v18 style plateau (r_s 0.15-0.16, not 0.26) = elbows pinned at the joint stop, plus std at the cap and a re-sharpened D.**
  - Stds: all 8 arm stds at the 0.4 cap from ~15,000 (the 0.3 reset lasted ~150 iterations; the entropy bonus pushes up). Ankle roll 1.90.
  - Groups (log, 16,600): arms still 0.25-0.48 of the discriminators' input gradient (stairs lowest), legs 0.26-0.47, pelvis 0.14-0.27. d_data 0.88 -> 0.75 at the reset, back to 0.83 by 16,000.
  - Probe (16,500 policy + D, flat, `runs/style_diag/out4.json`): sampled r 0.07 (the 13,500 D on the same windows: 0.22, so D re-sharpened); arm noise off 0.37; arm std 0.2 0.22; ankle roll 0.6 0.09 (no gain); leg noise off 0.35; mean actions 0.72. Gradient share on sampled windows: arm q 0.82, arm qd 0.04, legs 0.10.
  - Cause: elbow mean action 6.8 (PD target 3.3 rad past the 0.0 rad stop; 1.31 at 11,350), elbow pinned at the stop in every sample (q - default 0.58, reference -0.09); shoulder roll 0.5 rad the other way from the reference. The policy removed elbow noise by pressing into the stop; no sample leaves it, so PPO gets no reward difference and the D's arm-pose gradient cannot act. This is the user's "arms oddly straight".
  - Next (decided, next planned run after 20,000 ~06:30 UTC 14 Nov, no restart): action-bound loss on arm action means (PD targets kept within joint limits) and arm std reset/cap 0.2 (paper min std 0.2). Code behind default-off flags + CPU pre-flight before the run end. Owner: SSR agent.
- **E8 (SSR agent, 2026-11-14 16:30 UTC, CPU only, run untouched until GO): stair refusal at the apparatus leg 5 = refusal, not attempt-and-fall; cause = our curriculum keeps stairs at level ~6 (11 cm), so 15-20 cm risers are never practised, plus a lane-wall termination (ours) that kills attempts.**
  - Probe (`runs/stairs_diag/stairs_diag3.py`, r7 25,000, own training stairs tiles, 24 robots per level, 20 s, sampled actions; json `runs/stairs_diag/{d25000,p25000,v20probe,plat25000}.json`). 0.6 m/s: level 19 (20 cm, up-first) 24/24 stall 0.17 m before the first riser, 0 falls; level 16 (17.6 cm) stall 50%, passed a riser 12%, the rest ended by side-obstacle touch (42%); level 17 (18.4 cm) stall 17%, side-obstacle 75%; level 12 (14.5 cm) side-obstacle 42%, passed 54%. With side-obstacle ending off: level 12 passed 96-100%, 16/17/19 stall 79-96% (the refusal remains). Platform (33/40 cm): attempt-and-fall at 33 cm (tilt 42%), stall + side-obstacle at 40 cm.
  - Reward per alive step, robots at the stair foot vs on the flight (levels 12-19): ours r_l 1.33 vs 1.27, foothold 0.99 vs 0.91; the paper's Table 6 terms with sigma_v 0.25: 1.52 vs 1.43. Standing at the foot pays as much as climbing under both; posture terms (orientation, yaw/roll rate, base height) dominate and climbing loses them; sigma_v 0.1 vs 0.25 changes both sides alike (0.09 vs 0.10 ours, 0.29 vs 0.32 paper). No added reward term pays the stander (swing_h 0.02 at the foot vs 0.05 climbing; creep and drift 0 at 0.6 m/s).
  - Curriculum (DEV-P, the decisive deviation): ours promotes only at the tile end (8 m in 20 s), demotes when travel < 0.5 v t. Training-command probe: level 8 up 29% / down 54% (ours) vs up 92% / down 4% (Rudin [30], the paper's A.1 rule); level 12 13% / 38% vs 58% / 38%; level 14 4% / 50% vs 100% / 0%. Hence the logged stairs level 6.25 at 25,120 (ramp 14.7, beam 13.2). Refusals at timeout are demoted by both rules (0-8% kept), so the curriculum does not reward refusing; it just never brings the robot to the hard risers.
  - Fix v20 (one resume of r7, user-approved): `--cur_rudin` (paper: up when walked > 4 m, down when walked < 0.5 x mean |cmd| x 20 s), `--climb_types stairs,platform --climb_side_noterm` (lane-wall touch is not terminal on stairs/platform tiles, graze cost -2 stays; the paper has no side obstacles; route robots with physical walls unchanged), `--climb_creep` (ours: progress pay 0.5 x share at any speed on climb tiles; the probe shows it is weak, 0.05 per step on both sides; kept as the only pay for actual progress). Not changed: sigma_v (no stairs effect), swing_h (pays climbing more). Open: if v20 still stalls at 17-20 cm after 1,000 iterations, the next lever is a stall cost on climb tiles. Owner: SSR agent; after-probes at +100/+250/+500 (`runs/stairs_diag/v20_p*.json`).
- G3 (2026-11-14 01:40): Hiking 14,750 on its own extended-map wedge tiles: strict 623/900 (69%), headline 746/900 (83%), 55 falls; 6.7 wedge-face foot/shin hits per trial; arm contacts 0.1, edge landings 13.8 per trial. Apparatus legs 3/4 (10,375 / 11,750): arm contacts 59-173 per trial, ALL on the ramp corridor's side walls at about 0.6 m; edge landings 135-141. Differences: the apparatus ramps sit in a walled corridor (wedge tiles have no walls), slopes 15 deg vs 8-12 deg, cells 1.22 m vs 1.2-2.0 m. Stall fault seen on tiles: side-target turn at the last station (heading frozen while commanded 1 rad/s). Render credit fixed per track in eval/render.py (decision without the user).
- G3a (2026-11-14 01:50, coordinator check of extended_v1/wedges.json after the user asked): the 40 wedge tiles have NO solid walls; 21 have rail fences (posts and rails) beside them, some brace stands and blocks. Slopes rise with level from 8-12 deg (level 0) to 15-25 deg (level 9), so the eval agent's '8-12 deg against the apparatus 15' was wrong (it is level 0 only); 15 deg is inside the training range from level 2 up. Remaining difference: solid side walls of the apparatus ramp corridor (all apparatus arm contacts are on them, about 0.6 m high).

### H7. Hiking v7: "falling reward / missing termination shares" = three NaN crashes plus restart warm-up, not a logging gap (2026-11-14 02:35 UTC) - guard installed 02:39, trigger open
- Symptom (coordinator, 300-iteration tensorboard means): reward 100.6 -> 72.6 and episode 968 -> 748 from 13,500 to 15,000;
  termination shares summed to only 0.81-0.83 at 14,700 / 15,000.
- Cause 1 (crashes): the trainer died three times with `RuntimeError: normal expects all elements of std >= 0.0`
  (ppo.compute_losses -> actor_critic.act), supervisor log "run ended: exit 1" at 11-13 22:44 (ckpt 14,125, last iteration 14,246),
  11-14 01:08 (ckpt 14,875, last 14,921), 01:45 (ckpt 15,000, last 15,050). Each time the CRITIC diverges first: value_loss
  0.3-0.56 -> 9.3e9 -> 2.4e21 -> 6.6e32 -> NaN in four iterations (14,243-14,246; 14,919-14,921; 15,047-15,050), surrogate,
  KL-driven actor and discriminator normal until the NaN reaches the shared update. No such crash anywhere before v7 (11,125-14,242 clean,
  and none in v5b). Intervals shrink: 3,121 / 796 / 176 iterations. Settings: no empirical normalisation, clipped value loss,
  max_grad_norm 1.0, adaptive lr; the trigger (an outlier critic input or reward) is not identified on CPU.
- Cause 2 (bookkeeping): each supervisor resume re-runs the iterations after the checkpoint (metrics.jsonl and tensorboard hold
  220 duplicated iterations 14,125-15,050) and restarts all 8,192 robots at t = 0. For about 40 iterations no robot reaches
  time-out, so the logged termination shares sum to 0.0-0.1 and reward / length are those of early falls (iteration 14,125:
  reward 0.7, length 18); mixing takes a few hundred iterations. Those rows are the "17-19% unaccounted ends". Outside the
  warm-ups every row sums to 1.000 (no unlogged termination term, no simfault / level_keeper / command resets).
- Real policy trend with warm-ups and discarded iterations removed (200-iteration means): reward 100.7-102.0 / length 963-975 at
  12,800-13,999; 92-98 / 909-944 at 14,200-14,799 (each a post-restart mix); last 9 iterations 96.6 / 954. Terrain level flat
  6.11-6.19, speed ratio 0.50-0.52, time-out 0.95-0.96, action std 0.90 -> 0.93, bad_orientation 0.012 -> 0.015-0.019. So a mild
  real drift at most (about -3%), dominated by the restart transients.
- Scorer: 11,750 legs 46/45/6/5 (non-strict), flat turn 28/50; 14,625 (partial, 02:00) legs 42/34/1/0, flat turn 25/50, small_boxes L5
  14 -> 5/20, stairs_down L8 3 -> 20/20. Not better than 11,750.
- Hazard: guard7 (crashguard_v4.sh, FB_START=fallback_v5b.sh) falls back to v5b (pre-v4 motion) on two error exits from ONE
  checkpoint; with crashes 176 iterations apart and checkpoints every 125, a NaN crash loop would silently revert the v7 recipe.
- Proposed (not acted on, crash-level, awaiting coordinator): (1) guard7 must not treat a NaN-divergence exit as a code-error
  loop (or stop instead of falling back); (2) a finite guard in instinct_rl ppo.update (skip the minibatch / restore the last good
  critic when value_loss is non-finite or > 1e3, clamp returns), picked up at the next crash resume with no planned stop;
  (3) dump the rollout's max |reward term| and max |critic obs| when value_loss > 1e3 to find the trigger. Detail: agentic/state/hiking.md.
- Done 02:39 UTC (coordinator decision): (a) finite guard in instinct_rl `algorithms/ppo.py` (one code folder; original in
  `_trash/2026-11-14/`): a minibatch with non-finite loss or value_loss > 1e3 is skipped and logged as `[GUARD] ...` in train.log
  with max |returns| / |values| / |critic obs| / |obs| and the top five critic-obs columns; returns clamped to +-1e4 (logged when
  hit); `Train/guard_skipped_minibatches_max` per iteration; three updates in a row with every minibatch skipped raise (-> normal
  resume). Pre-flight on CPU (`code/x2_port/v7/preflight_finite_guard.py`, log `_supervisor/preflight_finite_guard.log`): PASS -
  normal minibatches bit-identical parameters and losses over 3 updates; forced NaN and forced 1e7 critic-obs minibatches skipped
  (= original without them; original went NaN on the NaN case); in-range returns unchanged. Loaded at the next resume, trainer
  not stopped. (b) guard7 now runs `code/x2_port/crashguard_v7.sh`: never falls back; ALERT line per crash exit in gates.txt and
  ALERTS.txt; restarts v7 with `start_x2_parkour_v7.sh` (same flags as the running supervisor, checked) if the supervisor goes
  without STOP; writes STOP only after 5 crash exits within 2 h. Old crashguard_v4 instance (v5b fallback) killed.

- B13 (2026-11-14 04:35): scorer training-course job timeout 570 s per attempt was shorter than one SSR 20-trial course (depth camera, about 26 min), so SSR r7_v18_016000 train_1 looped 35 times for 8 h; raised to 2,700 s. Coordinator miss: the job sat in the 'running' list at several refreshes without its age being checked.
- G3b (2026-11-14 09:00, correction to G3/G3a): the apparatus ramp corridor is NOT solid walls - it is post-and-rail fences 2.44 m apart, rails at 0.565 and 0.87 m, 1.22 m ramp cells at 14 deg (Hiking agent, from the apparatus files). The extended-map wedge tiles also carry rail fences, so 'solid walls missing from training' was wrong; the arm contacts are on the rails. Parked (user priority: paper gap first).
- H8 (2026-11-14 09:00): Hiking plateau diagnosis: refusals at stairs-up / platform-up / gap rows 5 and 8 are stalls with no fall; our extra commands (stand 0.10, turn 0.15, slow forward for 25%) make the paper's promotion rule promote a refusing robot (simulated: 42% promoted vs 7% with the paper's commands); our touchdown reward (weight 140, not in the paper) pays about 26 per episode for marking time. v8 armed (GO_v8 not created): HIKING_X2_FAIR=1 (episodes with stand/turn/slow commands neither promote nor demote) + touchdown pay times forward progress. Pre-flight PASS.

### A4. ACP stage 3: falling finish_frac is composition plus spawn faults on three extended-map families, not tracker degradation (2026-11-14 15:30 UTC) - open, fix queued for the next restart
- Evidence (runs/s3_v2 metrics, 100-row windows; CPU diag in runs/s3_v2_diag/: diag_1430.txt, fault_diag_lv1.json). Heartbeat finish_frac = all episodes; since 19,218 half the envs are goal envs, so it mixes two measures.
  Reference-clip envs (episode-weighted): s2_v5 last 300 rows 0.957 -> s3 0.925 (first 100 rows, a step at the switch: paper phase-0 starts = whole clips) -> 0.938 now, rising. Largest step: flat 0.965 -> 0.922, blocks 0.964 -> 0.917, stairs turn 0.945 -> 0.910, stairs x10 0.934 -> 0.918, ramp sh2 0.966 -> 0.929; all flat or rising since.
  Goal envs: goal/success 0.26 -> 0.47 -> 0.25 while the curriculum climbs (level mean 0 -> 8.1 of 9); falls 0.04. But 63% of goal episodes end in a simulator fault (end/term_diverged 0.15 -> 0.32 of all episodes; heartbeat sim_fault_share 31.8%). Success among clean goal episodes ~0.43 at level 0 -> ~0.67 at level 8: learning.
- Cause of the faults (CPU replay of latest.pt, 64 goal + 64 reference envs, 480 steps, random levels): 281 goal faults vs 18 reference; 219 of 281 (78%) within 10 steps of reset; 228 in ext_homes 79 / ext_log_corridors 82 / ext_tight_spots 67 (ACP's own six families: 6); causes depth > 5 cm 240 (77 deeper than 1 m, max 2.24 m), qvel 102, speed jump 70; no NaN. = goal spawns inside geometry on those tiles. Reference faults: 18 shallow depth (5-10 cm), as in stage 2.
- Impact: small in steps (a spawn fault costs a few env steps, ~0.2% of the batch); no stop risk (watch_s3 watches crash/stale only; curriculum EMA excludes faulted episodes). Real cost: those tiles never train and finish_frac / sim_fault_share read as alarms.
- Not crash-level, nothing changed in the run (user rule: no stops). Detail: agentic/state/acp.md 17l.
- Fix prepared and ARMED (2026-11-14 16:10 UTC, agentic/state/acp.md 17m): spawn check of all 1,604 tiles: 80 fault (ext_homes 17, beam fields 15, tight spots 9, stairs 8, single beams 7, blocks 6, wedges 6, street 6, log corridors 5, stairs_down 1); goal_tiles_v2c: 62 spawns moved on the same tile, 20 tiles take a clean sibling, none dropped (cfg/stage3v2i_sets.json). Frozen-policy A/B, all tiles x 4 resets x 30 steps: 203 fault events (114 deep) -> 49 (8). Switch armed on runs/s3_v2/GO_spawnfix (resume from latest.pt, only DATA changes); GO is the user's call. Open: log corridors unchanged (7 events); outcome in training after a GO.
- E8a (2026-11-14 17:00, coordinator miss): the SSR audit of 2026-11-13 (docs/findings/ssr_paper_vs_code.md line 157, priority item 9) DID list the curriculum as DEV-P with the paper's rule and the fix (promote at TILE_X/2), but described the impact only as 'slow commands never promote' and nobody applied it, although the user ruled on 2026-11-13 that SSR goes back to the paper on every paper-specified item. No owner or date was set; the coordinator did not track the DEV-P list into v17-v19. Action: check every remaining DEV-P row against the running v20 flags and give each an owner and date.
- **E8b (SSR agent, 2026-11-14 17:00 UTC): all 26 DEV-P rows checked against the live v20 command line (`/proc` of the trainer) and code: 8 applied before (v17 prior Table 11, v20 curriculum, phases over, waist-scale code fix), 5 user overrides, 7 fixed now in ONE resume (v21), 6 deferred (D1).** Table: `docs/findings/ssr_paper_vs_code_status_20261114.md` (also every ADDED row kept / dropped with its reason).
  - v21 = v20 + separate advantage normalisation and sigma_v 0.25 (blended over 300 its from the resume), no vy clamp, base-frame foothold targets, omni commands only after the top level, Table 5 omni draw (`--omni_slow 0`; turn-in-place share kept: user rule), beam (the gap stand-in) heading +-15 deg (new `--beam_hmax`). Flags `runs/r7_flags_v21.txt`; queue39 (tmux `ssr39`) waits for v20's +250 stairs probe, then stops v20 at its next save; quality gate +150/+350/+500 (vx_ratio >= 0.75 x v20, ep_len >= 0.7 x) -> v21b (only norm / sigma / beam heading) -> v20; crash loop -> v20 flags.
  - D1 (owner SSR agent, ready by 2026-11-15 06:00 UTC, for the from-scratch run after 30,000): paper terrain set (`--paper_terrain`: discrete in the flat slot, no flat D, discrete prior set). Not warm because v15, v16 and T1 (all paper layout) slid to a shuffle within 30-150 iterations while every v14-layout run held; CPU cannot reproduce that slide (11-13 check c).
  - Evidence so far for v20 (curriculum): stairs level 6.25 -> 8.98 in 270 its; stairs probe (fixed 0.6 m/s, 24 robots) level 19 passed-riser 0 (25,000) -> 0.21 (+100) -> 0.375 (+250), stall 1.0 -> 0.75 -> 0.625; level 16 0.125 -> 0.58 -> 0.54.
  - v21 pre-flight PASS 17:19 (paper end state at once on CPU: KL 0.02-0.04, walking vx 0.58 alive 1.0, stairs 24 robots no regression); v21 started 17:20:56 from 26,000; gate +150 PASS (vx_ratio 0.752, ep_len 14.07). What went wrong: the pre-flight's 8-robot 8 s stairs probe falsely showed level 12 all stalling (horizon too short for the down-first tile); re-run at 20 s showed 100 % passed.

### H7b. Hiking v9 collapse at 22,113-22,118: one runaway robot poisons the whole update below the finite guard's threshold (2026-11-15 00:55 UTC) - rolled back to 22,000, rollout guard and collapse watchdog armed
- Symptom (coordinator, tensorboard): reward 77.8 -> -1.4, episode 970 -> 40-46, terrain level 5.88 -> 0.0 by 22,135, value loss
  0.2 -> 85-150, no crash, no alert; guard_skipped_minibatches_max 0 in the 25-iteration samples.
- Evidence (metrics.jsonl per iteration, train.log [GUARD] lines): 22,113 [GUARD] returns clamped (max |reward| 5.4e11, max |value|
  4.2e5), update applied (value loss 0.53); 22,114 every minibatch skipped (value loss 2.6e4-3.9e6; critic obs 1.1e8 in the
  action-history columns 713 / 742 / 771 / 800, 29 apart = one robot's last actions growing ~1.6x per step); episode sum of
  action_rate_l2 -9.1e9; 22,115 update applied (value loss 85, surrogate 0.141 vs ~0.005, action std 0.92 -> 0.93); from 22,116
  time-out share 0.94 -> 0.60 -> 0.09, root_height / bad_orientation ends 0.03 -> 0.75 / 0.25, level falling ~0.45 per iteration.
  The same runaway raised the guard at 20,560 (critic obs 1.7e18, three full skips -> resume) and is the likely v7 NaN trigger (H7).
- Cause: actions are unclipped and fed back as observations; one robot's actions run away. The storage normalises advantages over
  the whole batch (rollout_storage.py: (A - mean) / std), so that robot sets the std and every other robot's advantage is ~0: the
  updates at 22,113 and 22,115 trained only on the runaway while their value loss stayed below the 1e3 minibatch threshold.
  Checkpoint 22,125 was saved after the damage (episode 40). Not the level bookkeeping, FAIR, the lr or a terrain reset.
- Done (hiking agent, 00:33-00:45 UTC): STOP; model_22125 / 22250 and the collapsed levels file to
  runs/_collapse_backups/x2_parkour_v4_v9_22114/ (nothing deleted); levels from terrain_levels_prestop_v9.pt (mean 5.84 vs 5.83 in
  the log at 22,000); v9 resumed from model_22000 at 00:36:30 with the same flags (iteration 22,001 at 00:43, level 5.84).
- Guard (safety only, CPU pre-flight PASS, `code/x2_port/v9/guard2/preflight_guard2.log`): instinct_rl ppo.py / wasabi.py skip the
  whole update (PPO and discriminator) when any rollout obs or critic obs > 1e4, action > 1e3, reward > 1e4 or non-finite, log the
  robot, step and columns, and raise after 3 in a row (-> supervisor resume); rollout maxima logged every iteration as
  Train/guard_rollout_*_absmax_max. Normal updates bit-identical (params, losses, stats, discriminator calls). crashguard_v9b adds a
  levels copy per checkpoint and a collapse watchdog (episode < 0.4x and reward < 0.5x the median of the rows -300..-50, >= 350 rows
  after a restart) with automatic rollback to the newest checkpoint <= onset - 25 (once per 3 h, then STOP + ALERT); replayed over all
  23,271 metrics rows it fires only here (first at 22,123, onset 22,116). Loaded by one planned restart at model_22125
  (`v9/guard2/install_guard2.sh`, tmux inst_g2).
- Open: the root cause (unbounded actions) is not fixed; an action clip in the env (e.g. +-100) would change dynamics only on
  outliers - proposal pending the logged normal maxima. Check the guard_rollout maxima after an hour to confirm the bounds never
  touch normal rollouts. Detail: agentic/state/hiking.md 2026-11-15 00:55.

### H7c. Hiking v9: the policy holds waist_pitch at |action| ~18-28 (joint range +-0.31 rad, std 2.92); a +-20 action clip (user, 2026-11-15) would bind on 12-56% of normal steps on that joint (2026-11-15 13:10 UTC, hiking agent) - clip built and pre-flighted, restart held for the coordinator
- Evidence: tensorboard Train/guard_rollout_action_absmax_max, 3,990 iterations since 22,125: median 50, p99 331, 12 iterations > 1e3 (25,169: 6.8e5; 25,691-25,692; 25,858-25,860 full runaway -> guard raise -> resume from 25,750); the guard's top column is always 5 (waist_pitch), then 24 (right_wrist_yaw). Checkpoint 26,000 action std per joint: waist_pitch 2.92, wrist yaw 2.06, wrist pitch 2.56, shoulder roll 1.32, all others 0.06-0.76.
- MuJoCo probe (eval harness, model_26000 export, 3 x 60 s each, `code/x2_port/v9/aclip/probe/`): waist_pitch signed mean -17 to -19, median -17.5 to -20.5, max |a| 20.9-38.4; share > 20: flat 11.9% (mean action) / 28.6% (sampled), apparatus 56.0% / 30.7%. All other 28 joints: max 3.6-18.1, p99.9 <= 10.3, 0% > 20.
- Physics: waist_pitch saturates its 24 N m at |a| > 5.8 for any q in range and |qd| at the limit (kp 40, kd 5, scale 0.439), so a clip at 20 does not change the applied torque; it changes only that joint's last-action observation (from ~-27 to -20 on ~30% of steps) - an input shift at restart. The policy pinning a +-0.31 rad joint at a target 8-12 rad away is itself a defect (no gradient against a saturated action; std grew to 2.92) and is where the runaway starts.
- Built: `code/x2_port/v9/aclip/new/vecenv_wrapper.py` (clamp in InstinctRlVecEnvWrapper.step before env.step: applied target and fed-back obs both clipped, PPO keeps the sampled action; off unless HIKING_X2_ACTION_CLIP; optional per-joint HIKING_X2_ACTION_CLIP_JOINT; [ACLIP] log of clipped share per joint every 25 iterations). CPU pre-flight PASS (`aclip/preflight_aclip.log`). Installer `aclip/install_aclip.sh <clip> [joint bounds]` (one planned restart at the next checkpoint, also makes crashguard_v9b rollbacks keep the clip). Not installed.
- Open (coordinator / user): (a) uniform +-20 anyway (physically inert, waist_pitch obs shift ~30% of steps), or (b) +-20 on 28 joints and +-50 on waist_pitch (never binds in the probe; still bounds the runaway ~20x below the guard's 1e3). Hiking agent recommends (b). Eval adapter: the MuJoCo eval feeds the unclipped action back; if the clip binds (a), the eval adapter should clip the same way (eval monitor).

### H9. Hiking: the touchdown term t (ours) pays marking time at the foot of a row-8 obstacle more than climbing; stumble and graded contact do not decide the refusal (2026-11-14 17:25 UTC) - v9 armed, GO after the 19:00 data
- Evidence: CPU replay of every v8 reward term in MuJoCo (exports 20,000 and 19,250; 4-8 trials per course; table in agentic/state/hiking.md 17:25). Per second: stairs L8 foot-stepping 8.2 (touchdown +4.4), platform L8 7.3 (+3.7), against climbing stairs L5 5.2 and platform L5 6.1-6.6 (touchdown +0.9-1.8). Without t: refusal 3.5-3.8 /s, climb 4.3-4.9 /s. v8's progress weighting does not stop it (vx oscillates, positive at touchdown). Gap L8 edge stepping also pays 2.4 /s.
- feet_stumble and wall_contact_graded (user rules) cost 0.01-0.03 and 0.00-0.10 /s in real row-5 climbs (1-2% of the climb reward); the graded contact charges the row-8 foot-stepping (0.21 /s, knees on the platform face) more than any climb. No evidence that their weights make attempting cost more than refusing; proposal to the user: keep 1.0 (optional flag for 0.5 on the paper columns built, default off). Caveat: hard row-8 strikes are never seen because the policy never attempts.
- Gap rows 0-1: the paper's score is the episode SUM of exp(-err^2/0.25) / max length, so early terminations and edge-stepping (about 0.37) both fail the 0.6 bar once FAIR counts only walking episodes; v9 logs per-type score / up / down / early-termination to separate them.
- Done: v9 = v8 + release command mix (stand 0.05, no turn-in-place off the stand column, no slow forward / slow yaw, stand column vx 0 / vy 0 / wz +-1) + t removed (user decisions "Hiking v9 decisions"); CPU pre-flight PASS 17:20; tmux cont9 armed; the desktop script check1900.sh scores the 12 paper rows on exports 20,500 / 20,625 and then writes GO_v9. Fallback v9 -> v8.
- Open (owner Hiking agent): v9 trial verdict (launch.txt), by_type gap numbers +1 h, 12 rows at +500 / +1,000; 16,384 robots (approved; needs its own restart because the level keeper cannot restore a different robot count; next planned restart); stall penalty (user TODO).

### E8c. SSR v21 refuses the stairs because separate advantage normalisation (paper) blows up the style and foothold groups, both of which pay standing at the stair foot; sigma_v 0.25 adds a little (2026-11-14 23:45 UTC, SSR agent, CPU only, run untouched)
- User: "Why would it refuse? Check what rewards are overpowering the penalties ... changes from previous version." Probe `runs/refuse_diag/refuse_attempt.py` (node; jsons `ra_v20.json`, `ra_v21.json`, log `ra_*.log`): own training stairs tiles levels 15-19 (16.8-20 cm; 17-19 = apparatus-like 18.4-20 cm), 16 robots per level, 0.6 m/s heading 0, sampled actions, every term per alive second over 10 s from arrival at the foot, foothold reward WITH the imagined-swing part (foot net), style r_s from each checkpoint's discriminators, GAE per group with each checkpoint's critics. Behaviours: natural (v20 final 26,000: 16 refuse / 56 climb / 8 fall; v21 27,500: 80/80 refuse) and pushed attempts (base pushed to 0.45 m/s from the foot: v21 57 climb / 23 fall).
- Raw reward per alive second, refuse vs climb (v20 natural): r_l 69.0 vs 97.5 (sigma 0.1) / 78.8 vs 104.8 (sigma 0.25); r_f 44.3 vs 29.8; r_s 16.4 vs 7.9 (D -0.63 vs -0.83). Inside r_l climbing gains lin_vel +24, creep +13.6 (ours), swing_h +11.3 (ours), single_support +6 and loses dof_dev -9.4, impact -2.8, side_graze -2.6, orientation -2.8. So r_l pays climbing; foothold and style pay standing.
- How PPO weighs the groups (log adv_sd = std x w, 25,800-26,000: 0.163 / 0.0157 / 0.0064): joint (v20) per unit raw reward l : f : s = 1 : 0.25 : 0.20; separate (v21, std_g 0.175 / 0.072 / 0.032) = 1 : 0.61 : 1.08. Style pull x5.4, foothold x2.4.
- 10-s value from the foot, r_l units, natural v20 behaviour (12.5 % of attempts fall): v20 config refuse 16.7, climb 20.0, fall 9.3 -> attempting +2.0, break-even fall rate 31 %. v21 config refuse 24.7, climb 24.7, fall 11.7 -> attempting -1.6, break-even 0.3 %. Change -3.6 = style group under separate norm -1.64, foothold group -1.31, sigma_v 0.1 -> 0.25 -0.65 (standing gets exp(-0.36/0.25) = 0.24 of lin_vel instead of 0.03). Base-frame foothold targets: 0.00 (r_f identical both frames). Omni-top / Table 5 omni / vy clamp / beam heading do not enter the stair-foot reward. Same with v21's pushed attempts (29 % falls): break-even fall rate 18 % (v20 config) -> 4.6 % (v21). Own-critic GAE advantage (v20 checkpoint) refuse vs attempt mix: joint 0.18 vs 0.44, separate 0.27 vs 0.29.
- Style check: yes, the style group favours standing at the foot: r_s 0.33 per step standing vs 0.16 climbing (v20 D), v21 D 0.31 at the foot vs 0.21 in forced climbs; r_s rising 0.25 -> 0.32 over v21 is the policy moving to the style-paid stance.
- The 5,050 -> 7,110 refusal jump (coordinator note) is not the extended map: at 5,050 (r7_v14_p250) 36/50 leg-5 trials stalled at "ramps, front side" and never reached the stairs (0 stair refusals for that reason); 7,110 is r8_v15_p100 = the first back-to-paper run (separate normalisation, sigma 0.25, fresh discriminators), 28/50 stair refusals - the same mechanism. Extended-map mechanics were not tested by this probe (own stairs tiles only); the remaining ext suspect is the fatal wall touch for route robots on ext stairs (v20's no-term applies only to stairs/platform tiles); check proposed, map kept (user 2026-11-14).
- What went wrong earlier: E8's per-term check called env.step without the foot net, so r_f lacked the imagined-swing part (0.99 vs 0.91; with it 0.89 vs 0.60) and the foothold pull toward standing was missed; the `v21_d40_*` probes used `sig_v_to` = 0 from v21's args.json, so their lin_vel is 0 (their stall/pass counts are valid, their reward columns are not).
- Proposed (not applied; user decides): smallest fix = `--adv_norm joint` on the v21 flags (keeps sigma_v 0.25 and the other paper items): attempting +1.4 (break-even fall 25 % natural, 14 % pushed). queue40's armed `extend_v20` (v20 flags) gives +2.0 and is consistent with this. Fallback only: stall penalty (patch `runs/refuse_diag/patch_stallpen.py`, default off, tested on a code copy) - see agentic/state/ssr.md 2026-11-14 23:45.
- A5 (2026-11-15 12:00, ACP agent): stage-3 route by checkpoint 21,000 80.5%, 21,500 79.5%, 22,500 87%, 23,000 99%, 23,500 95%, 24,500 84.5%, 25,000 81.5% (pooled 86.7%). Spread beyond chance (chi2 about 59, 6 dof) but no trend and no change in training metrics (goal success 0.55 -> 0.63, std, KL, planner losses smooth; goal levels full at 8.99/9 since 21,000): checkpoint-to-checkpoint jitter; 23,000 is the top of the swing, its true rate probably lower. Failures are falls whose section moves (4x4s at 21,000/21,500/24,500, stairs at 25,000); no hard seeds. Training courses do not predict the route. Actions: re-score 23,000 on 200 fresh seeds (1200-1399, coordinator started 12:00 UTC); fixed final-checkpoint rule proposed (replace the best only if the new lower 95% bound exceeds the best's point estimate; confirm on fresh seeds); weight averaging of neighbouring checkpoints offline is an option for the user.
- X1 (2026-11-15, cross-track hardware note; user: "Even in previous sonic training, the waist pitch joint caused problems because of its limited range and torque capacity"): the X2 waist pitch has a small range (about +-18 deg / +-0.31 rad) and a 24 N*m torque limit. Seen here: the v4 paper reference sits at its +18 deg limit on all stairs/blocks frames; Hiking v9 holds its action at -18 to -28 (torque saturated above |action| 5.8) and every runaway starts there; SSR does not drive the waist at all. Rule for new recipes: treat waist pitch as a constrained joint (clip, saturation penalty or excluded from the action space as SSR does), and check its saturation share in every pre-flight.
- X2 (2026-11-15, coordinator re-read of the SSR paper, arXiv 2605.30770): the policy controls 21 joints - 6 per leg, 4 per arm, and ONE waist joint (waist yaw; App. D Table 14 lists only "Waist yaw", Kp 100, Kd 3, action scale 0.2); waist pitch and roll are not policy-controlled and the paper gives no reason or gains for them. The depth camera is "a forward-facing Intel RealSense D435i ... mounted at the waist" (Sec. 4.1, App. D), not the chest; the paper gives no reason for the mount. Our SSR (and Hiking) eval/training put the camera on torso_link (chest, above the waist pitch/roll joints), so with SSR's PD-held waist (kp 40, 24 N*m on the measured plant) the camera sways with the torso - a deviation not in the audit (missed). User's hypothesis (keep the camera fixed relative to the pelvis so its view of the ground ahead does not change when the torso leans on ramps or stairs) is consistent with the paper's design but is not stated in it. Open: decide the real-robot RealSense mount (pelvis/waist vs chest) before the depth-to-height-map work.
- H7d SUMMARY (2026-11-15, action runaway - cause and fixes in one place): Hiking's actions were unclipped and fed back as observations; a rare robot's actions grew about 1.6x per step to 1e8 (action_rate reward -9e9), and batch-wide advantage normalisation let that one robot dominate updates. Effects: v7 NaN crashes (14,246 / 14,921 / 15,050), guard stop at 20,560, the v9 collapse at 22,114 (episode 970 -> 46, level 5.9 -> 0), a guarded stop at 25,860. Fixes, all live: (1) rollout guard - skip any update with obs > 1e4, action > 1e3, reward > 1e4 or non-finite, 3 skips -> resume from the newest checkpoint (H7b); (2) collapse watchdog crashguard_v9b - episode < 0.4x and reward < 0.5x median -> automatic rollback; (3) action clip +-20 on 28 joints, waist_pitch +-50 (user decision; SuperMimic and ACP clip +-20, SSR +-8), applied in InstinctLab's vec-env wrapper so both the applied target and the fed-back action are bounded, live since 13:19 UTC (H7c). Rule added to TRACK_RULES: every policy clips its actions.
- X3 (2026-11-15, chest camera mount work, `cad/chest_camera_mount/`): Hiking and SSR trained with different chest camera poses on torso_link - Hiking depth origin (131, 0, 259) mm, 61.6 deg down; SSR (126, 0, 160) mm, 59.5 deg down, 99 mm lower. SSR's offset is marked "PROVISIONAL until Hiking fixes the X2 offset" in `models/ssr/code/ssr/x2.py` and was never updated. Consequence: one bracket cannot serve both (SSR randomised height only +-50 mm; Hiking -105/+50 mm), so there are two printed variants (H, S). At SSR's exact pose the camera would touch the shell by 3.1 mm; the S bracket sits 5 mm further forward (inside SSR's +-20 mm forward randomisation). Open: if SSR training resumes, align its camera pose with Hiking's (owner: SSR track, at restart).
- X3b (2026-11-15, user: the chest below the seam is detachable): the chest front is two mesh pieces; the detachable lower panel (with the sensor window) ends at an arch, z 247 mm on the centreline down to 177 mm at |y| 80. The first brackets bonded 23 of 39 cm2 (Hiking) and all 35 cm2 (SSR) to that panel. Revised: one 50.5 cm2 pad for both, y -60..+45, from 4 mm above the seam to z 292, on the fixed upper shell; SSR hangs its camera about 80 mm below on two rails. Camera poses unchanged. Open: verify the seam on the real robot before taping; SSR rail stiffness and tape strength in falls untested (Hiking is the real-robot candidate).
- X4 (2026-11-19, ACP on the real X2, robot hanging on the gantry, MC zero torque, a 4x4 lying about 0.5 m ahead): the deployed stack (`deploy/acp/robot/perception_view.py`: live chest depth + torso IMU + joints through ACPCore.step and models/student.onnx; subscribe-only, 4 s, 57 frames) with the mount calibration (+8.25 / -3.5 deg) turns the flat floor into a ramp rising forward (about +0.37 m over 1.2 m), and the 4x4 is only a faint edge. Cause: camera pitch. The stack's camera axis is 73 deg below horizontal (IMU torso pitch about +3 deg: pelvis -16.7, waist pitch +20). A floor-plane fit on the same depth gives 85 deg, 0.88 m above the floor. Replaying the captured frames offline with +20.25 deg instead of +8.25 flattens the floor and shows the 4x4 as a bar about 0.35 m ahead. Open: (1) where the 12 deg comes from (mount moved since calibration, torso IMU vs torso_link offset, or the gantry pose; a standing check with MC holding the robot settles it); (2) the launch script's X2P_CAM_PITCH / ROLL default to 0, so set them explicitly; (3) the hanging robot is out of distribution (legs fill the lower half of the frame). Earlier the same day the coordinator wrongly reported "no blocks" from its own plane fit over a hand-picked window. Rule: results come from the stack itself, and the colour image is used only to check them (USER_RULES 2026-11-19).
- X4b (2026-11-19, same day, robot standing under MC, 4x4 ahead): the deployed stack live at +8.25 / -3.5 gives a flat floor and the 4x4 as a bar about 0.4 m ahead, 6.8 cm high (real 8.9 cm; the student smooths small edges). Replaying the standing frames: floor slope forward -0.7 deg at +8.25 (+1.8 at +6, -2.6 at +10), so the pitch calibration holds; sideways slope +2.4 deg (roll 0: +3.6, roll -7: +1.2), small, roll left at -3.5. So X4's 12 deg was the gantry pose (hanging, limp), not the mount. Still open from X4: the launch script's camera offsets default to 0.
- X5 (2026-11-19, first live ACP runs on the real X2, gantry): the leaky assist worked (joint names, signs, default pose, gains OK). Run 1: the policy "went out of control", plug pulled, logs lost in the page cache. Black box added (SONIC's deploy_logger layout, rows from a writer thread, fsync every second). Run 2 (e-stopped after 4.6 s, `log/blackbox/run_20261120_025933` on PC2): the policy ran at 19 Hz instead of 50 (step compute p50 33 ms, p90 90 ms, max 153 ms; gaps up to 161 ms) while the assist ran at 3 ms. The student's run time doubled in the same window (11 -> 24 ms): planner and student both on CUDA from two threads waited on each other. Ankle roll reached 8.2 / 6.7 rad/s while meant to stand still. IMU inputs plausible (gravity in pelvis (0.18, -0.02, -0.98), gyro ~0 at start), scans 27 ms old typical. head_pitch action at the -20 clip on 93% of steps (also in every sim run; the user does not care about the head). Fix (sim-tested, on PC2): planner on the CPU (sim 0.43 ms, max 0.99), student alone on the GPU, planner/tracker ms in the black box, and a guard: 5 policy steps in a row over 25 ms compute or 40 ms apart -> SAFE. Open: the Orin's real planner/tracker times and policy rate at the next live run.
- **[OUTDATED: the 60-112 ms lag below was measured with the old Python command writer, before the C++ relay; not re-measured since. Do not cite it as the robot's lag (X11, X22).]** X6 (2026-11-19, ACP live on the X2 with the timing fixes: ONNX tracker on 1 thread, planner on CPU, student on GPU; gantry; black boxes `run_20261120_031757` and `run_20261120_042635` on PC2): the policy runs at 49.8 Hz (step compute p50 12-13 ms, p99 25-29 ms) and stands, walks a few steps and turns in place, but balance is poor: feet bump, it leans and tips repeatedly (user). Pushes: recovers even from 44.5 deg tilt, but by frantic stepping, the planner's foot occupancy flipping every 0.1-0.2 s; in 57-59 s leg targets jumped up to 1.49 rad in one 20 ms step, joints reached 16.5 rad/s, PD torque demand 150-330% of the motor limit on 9 of 12 leg joints; calm standing already uses 75% of the ankle-pitch limit. Command-to-motion lag measured from target vs measured joint (cross-correlation of their rates): 60-112 ms per leg joint, median 80 ms; the ACP recipe models no actuator, observation or odometry delay (RECIPE.md: "odometry delay 50-100 ms not modelled", paper specifies it). Walking run: 134 s of policy, 19 s commanded motion, tilt p50 4.2 / p90 6.6 / max 19.8 deg on the gantry, leg target jump p99 0.25 / max 2.70 rad, joint speed max 15.5 rad/s. Hypothesis: the policy, trained without delay, overcorrects against legs that answer ~80 ms late. Next: (1) reproduce in the deploy sim with the measured delay injected; (2) if reproduced, fine-tune ACP with randomised actuator delay (about 40-120 ms) and the real torque limits (ACP track, Nebius); (3) robot again only when the delayed sim stands and recovers calmly. Open: split the 80 ms into transport vs motor response (same measurement in sim).
- X7 (2026-11-19, reproducing X6 in the deploy sim; user: "the gantry didn't take any of the robot's weight, I had to hold it all the time"; user's hypothesis: weak real leg joints / kp-kd): the real run's pad commands replayed in the deploy sim (`deploy/hiking/logs/repro/`, `--gain-scale` and `--cmd-delay-ms` sim-only node options). Results vs real (feet apart mean/min, tilt p90/max, joint speed p99, target jump p99): real 0.19/0.08 m, 6.6/19.8 deg, 3.4 rad/s, 0.25 rad. Sim nominal gains: stable, 4.1/5.0 deg, 0.4 rad/s, 0.03 rad. 80 ms command delay: stable (3.8/7.6 deg) - delay alone is NOT the cause (my earlier lead was wrong). Gains x0.85, x0.85 + 40 ms, x0.7: stable. x0.6: 8.7/20.4 deg, 2.2 rad/s, 0.24 rad - matches the real run. x0.55: falls after 103 s; x0.5: falls after 7 s; x0.3: after 4 s. Conclusion: the real legs behave as if they deliver ~0.55-0.6 of the trained stiffness/damping (training: kp x U(0.9, 1.1), MuJoCo implicitfast PD). SONIC hit the same effect: its deploy has per-group kp scales "to recover the loop gain IsaacLab's implicit PD lent training" (gear_sonic_deploy safety.hpp) and clamps leg targets to 0.70 rad from the current angle (max_target_dev_leg); our deploy has neither. Open: measure the real stiffness directly (black box now logs joint effort; not yet on PC2); then either raise the sent kp/kd toward the trained loop gain (within motor limits) and add a leg target clamp, or retrain with kp/kd randomised down to ~0.5x.
- **[WITHDRAWN, do not cite: the fit was misaligned and the Python writer is gone; with the C++ relay the delivered stiffness is 0.98 median (X11, X12). The 0.52-0.65 factors below are wrong.]** X8 (2026-11-19, real stiffness measured; black box `run_20261120_062203`, 33.5 s of STAND, joint effort logged): measured joint torque fitted against the commanded PD terms (tau = a*kp*(target - q) - b*kd*qd + c, best lag 20 ms, 40 ms ankle roll right). Effective kp factor a / kd factor b (R2): hip pitch 0.79 / 0.91-0.97 (0.90); hip roll 0.94 / 0.64-0.72 (0.95); hip yaw 0.52-0.54 / 0.74-0.78 (0.63-0.69); knee 0.52-0.55 / 0.72-0.86 (0.60-0.63); ankle pitch 0.76-0.77 / 0.19-0.37 (0.83-0.88); ankle roll 0.52-0.55 / 0.18-0.26 (0.61-0.68). Median kp factor 0.65 - matches the sim reproduction (X7: x0.6 reproduces the real run, x0.7 is stable). Not torque saturation: measured ankle torque >= 90 % of the limit on 0-5 % of steps (the commanded PD exceeds the limit on 1-5 %, up to 110 N*m on ankle pitch, 211 on the knee). Caveat: "effort" is the motor's reported torque (likely current-based); R2 0.6-0.95. Ankle damping is the weakest (0.2-0.4 of trained). Next: per-joint real-factor model in the sim to confirm, then test compensation (sent kp/kd divided by the factors, within limits) plus a leg target clamp in that sim before the robot; else retrain with kp x U(0.5, 1.1), kd lower.
- X9 (2026-11-19, command timing on the real X2; user asked to log it as an issue): our deploy node is Python (rclpy; the 50 Hz policy step, the student thread, ROS callbacks and the "500 Hz" command writer share one interpreter lock). Measured on PC2 with the node idling in SAFE (step 4.5 ms): leg commands reach the bus at 208 Hz, not 500; gap p50 4.2 ms, p99 13 ms, max 20.7 ms, 40 gaps over 10 ms in 5 s. Leg state from the robot: 925 Hz (gap max 10 ms). MC publishes ~490 Hz steadily (sequence numbers); SONIC's X2 deploy is C++ with a dedicated 500 Hz writer and an ~8 Hz low-pass on leg targets. During the policy (13 ms steps) the rate is likely lower. Open: whether this is what makes the joints look weak (X8) - only if the motor side does not simply hold the last command (our targets change only at 50 Hz); proposed fix: a C++ 500 Hz writer as SONIC's, then re-measure the stiffness on the robot.
- X10 (2026-11-19, MC scan vs our node, same fit): the May MC scan (`GR00T-WholeBodyControl/mc_motor_scan_1778884089.jsonl`, 33 s, the scan the training plant mc_20261024 came from). MC sends the same command content as our node (kp/kd hip 100/3-4, knee 150/5, ankle pitch 40/3, ankle roll 30/2; velocity 0, feed-forward 0). MC leg commands: 487 Hz, gap p50 2.00 ms, p99 2.31 ms (11 pauses up to 222 ms, also in the state stream = recorder stalls). Same torque fit as X8: MC at 1 kHz median kp factor 0.98 (R2 0.91-1.00, torque follows the command after 1-4 ms); MC sampled at 50 Hz as our black box: median 0.96 (R2 0.76-0.99, best lag 0 ms). Our node (X8): median 0.65 (R2 0.60-0.95, best lag 20 ms). Same robot, gains, command fields and method: the difference is how our commands reach the motors (X9: Python writer at 208 Hz, gaps to 21 ms, plus the delay between the control step and the actual publish). Part of the 0.65 may be the fit misaligning a delayed command at 50 Hz, but either way the torque the legs produce at the right moment is lower than trained. Fix first: a C++ 500 Hz writer (as SONIC), then re-measure the stiffness on the robot before any compensation or retraining.
- X11 (2026-11-19, CORRECTION to X8 and X10, and the C++ relay on the robot): my X8 fit paired the target sent one step earlier with the position from that same earlier step; the torque at sample k comes from the target sent at k-1 against the position at k. Corrected fit (`tau_k = a*kp*(target_{k-1} - q_k) - b*kd*qd_k + c`): old Python writer (run_20261120_062203) median kp factor 0.77 (hip roll 0.95-0.96, hip pitch 0.87, ankle pitch 0.78-0.81, knee 0.74-0.77, hip yaw 0.73, ankle roll 0.65-0.69; R2 0.73-0.96), not 0.65. With the C++ relay (`deploy/acp/robot/cmd_relay`, 500 Hz out, gaps up to 6-14 ms on the Orin; run_20261120_065615): median 0.98 (0.94-0.99 on all leg joints except right ankle pitch 0.86 and right ankle roll 0.89; R2 0.89-0.99) = MC's 0.96-0.98. So the relay restored the delivered stiffness; X8's "0.65" and its per-joint compensation factors are withdrawn (no gain compensation). The user still finds the balance "a little stiffer but not good enough": the remaining cause is something else.
- X12 (2026-11-19, SONIC baseline on the same robot, 2 x 60 s bus recordings with `deploy/acp/robot/bus_record.py`, quiet then pushes): SONIC's leg command stream is 233-234 Hz with gap p99 32-34 ms and pauses up to 338-349 ms - worse than our old Python writer - and it stands; so command timing (X9/X10) was never the cause. Delivered stiffness under SONIC (corrected fit) median 0.97 = ours with the relay (0.98). SONIC sends the armature-rule gains (hip/knee kp 114.8 kd 7.31, ankle pitch 34.9/2.22, ankle roll 12.4/0.79; damping ratio 2), not the MC set ACP trained with (hip 100/3-4, knee 150/5, ankle 40/3, 30/2). Behaviour: SONIC quiet leg speed p99 1.4 rad/s, tilt p90 2.3 / max 9.6 deg, leg target change per 20 ms p99 0.10 / max 0.70 rad; under pushes 1.9 rad/s, 4.7 / 12.7 deg, 0.16 / 0.89 rad. Our ACP with the relay (held by the user): 3.7 rad/s, 7.3 / 20.5 deg, 0.28 / 2.7 rad. Conclusion: the deploy pipeline now matches or beats SONIC's (stiffness, timing); the remaining gap is the ACP policy itself (twice as jumpy at rest, trained with no delay or actuator randomisation and narrow kp/kd range; less damped gain set). Next: (1) deploy-only test of SONIC's leg target low-pass (~8 Hz) and clamp (0.7 rad); (2) if not enough, an ACP fine-tune with wide delay / actuator randomisation, an action-rate penalty and possibly the armature gains.
- X13 (2026-11-19, ROOT CAUSE of the real-robot instability: IMU placement; write-up docs/findings/real_robot_instability_imu_frame.md): `/aima/hal/imu/torso/state` behaves as if it sits below the waist (pelvis side), but our deploy converted it through the waist FK as a torso_link IMU (Hiking's assumption, marked unverified in deploy/hiking/STATUS.md; our sim bridge was switched to `--imu-from torso` to match it, so the sim could not catch it; SONIC uses the raw IMU as its pelvis-frame base). Evidence: on the relay run, the pelvis pitch from the IMU + waist conversion differed from the feet-flat leg kinematics by -10.5 / -6.6 / -6.2 / -3.1 deg at waist pitch +9.9 / +8.0 / +7.5 / +3.8 deg (slope -0.93, corr -0.73; roll differed by +1.5 to +5.8 deg); in sim the same check agrees to 0.0 deg. The policy saw false tilts of 3-10 deg (ACP trains with only +-0.7 deg gravity noise; SONIC with +-3-6 deg) and straightened and splayed the legs (real: left knee ~0 deg, right ~7 deg vs 15-20 deg for SONIC and the sim). Reproduced in sim (bridge `--imu-from pelvis` with the old conversion, the real run's pad commands): the robot straightens one knee (targets 88 / 5 deg), sees a false roll of +13-15 deg and falls after 4 s. Fix: `--imu-on-pelvis` (hiking_deploy/core.IMU_ON_PELVIS: the IMU is used as the pelvis; torso and camera from the pelvis + waist joints): the same sim stands and walks for 219 s with tilt p90 1.7 / max 3.9 deg (the calmest run so far). Training follow-up in docs/TODO_next_training.md (balance-input noise at SONIC's level). Open: verify on the robot; re-check the camera mount calibration (+8.25 deg), which was measured through the old assumption (also explains the 12 deg camera error on the gantry with the waist at +20 deg).
- X14 (2026-11-19, the IMU fix VERIFIED on the real X2; black box `run_20261120_075719`, 156 s of policy, C++ relay, `--imu-on-pelvis`): the user: "super stable now". Quiet standing (53 s): torso tilt p90 2.9 / max 3.2 deg, leg joint speed p99 0.03 rad/s, leg target change per step p99 0.002 rad (SONIC quiet: 2.3 / 9.6 deg, 1.4 rad/s, 0.10 rad; before the fix: 6.4-7.3 / 20.5 deg, 2.5-3.7 rad/s, 0.18-0.28 rad); knees 6.2 / 9.5 deg, hip roll +3.2 / -4.6 deg (both outward; before: about 0 / 7 deg knees, hip roll inward). Under 13 nudges (gyro up to 3.0 rad/s): peak tilt 4.5-9.7 deg, back under 4 deg within 0.2-2.9 s (3 not within 3 s), leg speed up to 11.8 rad/s, target jump up to 0.76 rad; whole run tilt p90 4.3 / max 9.7 deg, leg speed p99 0.82 rad/s, target jump p99 0.050 rad (SONIC under pushes: 4.7 / 12.7 deg, 1.9 rad/s, 0.16 rad). Conclusion: the instability of X5-X12 was our own deploy bug (X13), not the policy, the motors or command timing. Open: knees straighter than SONIC / sim (6-10 vs 15-20 deg).
- X15 (2026-11-19, shoulders feel weak; user: "probably good for our setup, but log it and find out why"): not a deploy fault - the shoulders deliver the commanded stiffness (fit 0.92-1.00, R2 0.54-0.98). It is the trained gain set: ACP trained with the MC plant (mc_20261024 = the vendor MC's STAND_DEFAULT gains): shoulder pitch / roll / yaw kp 30 / 20 / 20, kd 1.0, elbow 50 / 1.0. SONIC sends the armature-rule gains: shoulder pitch and roll kp 34.9 kd 2.22, shoulder yaw / elbow 12.4 / 0.79. So ACP's shoulder roll is 0.57x SONIC's stiffness and its shoulder pitch / roll damping 0.45x; under gravity the shoulder rolls sag 3.2 / 5.7 deg from their targets while standing. Changing them at deploy time would change what the policy was trained with; candidate for the next training run if the arms matter (docs/TODO_next_training.md).
- X16 (2026-11-26, chest camera tilted further down than trained; user, looking at the robot: "My cam is much more looking downward"): the +8.25 / -3.5 deg mount offsets the stack runs with were measured through the old IMU conversion (X13), and `deploy/hiking/tools/calib_legs.py` still used it (fixed 2026-11-26: IMU on the pelvis). Evidence: the 11-16 capture `deploy/hiking/logs/d435/cal_1116_0737` floor-plane fit (IMU-free) puts the real camera at 76.3 deg below horizontal vs 63.7 for the trained camera in that pose (waist pitch 1.9 deg there, so the IMU convention moves it by about 2 deg): about 11-14 deg further down; side photos of the current block suggest up to about 25 deg. Photos also show the camera centred on the robot's centreline instead of 17.5 mm to its right (the left imager is 17.5 mm off). Next: a fresh standing measurement with the fixed mount_calib.py (robot under MC), then a corrected block from simple_mount.py (pitch up by the measured offset, roll corrected) and the camera shifted 17.5 mm right; the deploy offsets set from the new measurement. Owner: coordinator; needs the robot on. Measured 2026-11-26 on the robot (floor-plane fit, IMU-free camera tilt; torso from the pelvis IMU + waist): as mounted 75.6 deg below horizontal, mount 73.6 deg below torso forward = +12.0 deg (leg fit +12.25, but its IoU 0.02-0.04 is too low to trust at this angle); camera held up by hand +4.6 deg, roll about -2.4. Cause (user): the block sags on its tape ("just sag due to double attach mount"), about 7 deg. Held up it is inside the depth student's trained range (pitch 0 to +8, roll -3.5 to +0.5): fix the attachment, re-measure, set X2P_CAM_PITCH / ROLL; no reprint needed for the angle. Re-measured with the user holding the block in place (capture mount_held_075102): mount 62.9 deg = +1.3 deg pitch, roll about -2.5 deg: the printed geometry is right; the sag on the two tape joints is about 10.7 deg.
- X17 (2026-11-26, Xbox controller no longer pairs with PC2 after the user updated its firmware to 5.17; it worked over Bluetooth before): the update wiped the controller's bond. Re-bonding fails every way tried: PC2's bluetoothd logs connect -> HID reads fail ("Unlikely Error", the HoG attributes need an encrypted link) -> bonding status 0x0e -> disconnect; the logo keeps flashing. Tried: removing the stale key; a pairing session that keeps its agent alive (the autopair service's agent is cleared after every bluetoothctl call: "No agent available"); autopair paused; LE-only scan; Privacy = device off (no change, restored). USB is no fallback: the Jetson kernel 5.15.148-tegra has no xpad (Bluetooth always used hid_xpadneo). Robot restored as it was (Privacy on, autopair running). Open: a btmon trace of the failing bond; DualSense (already paired, ritual daemon supports it) as the stand-in after checking our stick/trigger mapping in sim; or update the controller again from a console / Xbox Accessories, or an Xbox Wireless Adapter (xone driver). FIXED 2026-11-26 (btmon traces): three separate causes. (1) `bluetoothctl remove` did not clear the kernel's old LTK (no MGMT Unpair in the trace), so every connect retried the dead key (controller: 'PIN or Key Missing') and no SMP pairing ever started: clear it with `sudo btmgmt unpair -t 1 <MAC>`. (2) BlueZ asks 'Accept pairing (yes/no)' through the agent; a scripted bluetoothctl must answer `yes` (unanswered = 'Numeric comparison failed'); the autopair service's one-shot calls have no agent. (3) Firmware 5.17 sends its Identity key ~0.4 ms before the host sees Encryption Change, and kernel 5.15 drops it (dmesg: 'unexpected SMP command 0x08'), stalling pairing 30 s: a race, won on attempt 3 of a fast pair / cancel loop. Then: the pad had fallen back to the Xbox console radio (slow flash; double-press the pair button = back to Bluetooth), and bluetoothd held stale HoG state (never read the Report Map, no uhid) until `systemctl restart bluetooth`. Result: 'Xbox Wireless Controller' on /dev/input/js0, encrypted reconnects work (no key exchange on reconnect, so no race). Re-pairing in future needs the same steps; a script for it is worth adding to deploy/acp/robot/. Write-up with the redo steps: docs/findings/xbox_controller_pairing_after_firmware_update.md.
- X18 (2026-11-26, pelvis-front camera position, proposed by the user: closer to the ground, not blocked by carried objects): sim comparison on ACP's scan points ahead of the pelvis (cad/pelvis_camera_mount/eval_coverage.py). Pelvis at 60 deg down sees 76% / 67% of the planner / tracker points standing (chest 67% / 57%), 60% / 55% stepping up 20 cm (chest 52% / 37%), and is unaffected by a carried box (chest 0%); stereo height error 1.6 mm vs 4.3 mm, 30 vs 13 student pixels per 10 cm cell. Costs: the lifted thigh hides up to a quarter of the image; fewer stair treads seen from below (not measured); the depth student must be retrained for the pose. The position is rigid with the pelvis IMU (no waist joints in the camera pose). Mount designed (pelvis_mount_print.stl; camera body centred, since offset to the right a raised thigh hit it), not printed. Next: user prints and dry-fits; student data regenerated with the pelvis pose and the student retrained (needs the GPU node); closed-loop apparatus score against the chest student's 46/50 before the robot. Owner: coordinator. Also checked: the stepping foot is fully in the pelvis image on a 20 cm stair (feet_on_stairs.png; from the chest it is mostly under the knee); the stance foot is in neither; at the stair the pelvis camera sees 1.5 treads, the chest 3 (user: "lot of surrounding details will be lost": the head Orbbec, no longer blocked once the D435 leaves the chest, is the candidate surroundings camera; unchecked). Student training started 2026-11-26 10:25 on the local RTX 5090 (the first student was trained there too; no cloud node needed): models/acp_depth/run_pelvis.sh (ACPD_CAM_MOUNT=pelvis in eval/adapters/acp_depth.py; teacher data -> fine_p1 from fine_v3 -> DAgger with noise -> fine_p2 -> 50 seeds clean + noisy); log models/acp_depth/runs/run_pelvis.log.

## 2026-11-27: odd arm poses on the real robot come from the ACP policy, not from tracking (open, not fixed)
- **Evidence.** Recorded run `deploy/hiking/logs/course_20261120/blackbox` (338 s stand, 256 s walk; arm columns saved in `docs/findings/_arms_real_20261120.npz`): the joints follow the targets within a few degrees; the targets are odd: elbows about -14 / -24 deg against a default of -34, shoulder yaw about -33 (left) / +37 deg (right, up to 108), shoulder roll targets down to -105 deg while the joint stays near -8 (an unreachable target: the arm is pushed against a stop or the body).
- **Cause (from the training code, `models/acp/code/acp/env.py`).** In goal mode, which is what runs on the robot, nothing rewards an arm pose while walking: the terms are move2goal 40, standatgoal 20 (its joint-pose part counts only inside a station), track_planned_contact 1.5, and the regularisers. The arms keep whatever the reference stages left, and those references were shifted by the arm clearance fix (`tools/arm_clear.py`: shoulder roll outward up to 0.6 rad, elbow extension, outward shoulder yaw). Targets beyond the joint range are only softly penalised (`dof_pos_limits`) and the deploy node does not clip them.
- **Open.** Proposal given to the user 2026-11-27 (arm-target input with a tracking reward, modes: swing, tucked, carry two hands / one hand; clip targets to the joint range). Owner: coordinator; to go into the extended_v5 fine-tune. Not implemented.

## 2026-11-27: ACP itself fails 23 % of the extended_v5 routes with perfect maps
- **Evidence.** `models/acp_depth/probe_routes_perfect.py` (collect.py with the perfect-map ACP adapter), 36 routes per section, levels 0-9, seed 5: 470 / 612. Weakest: stepping stones 7 / 36, nosed stairs 19 / 36, gauntlet 19 / 36, 4x4 fields and pile 26 / 36, real-place stairs 26 / 36. By route kind: straight legs 208 / 256, curved 220 / 266, turn-in-place copies 42 / 90.
- **Meaning.** These are limits of the ACP policy, not of perception; the depth students cannot beat them. They are what the ACP fine-tune on extended_v5 has to fix (`docs/TODO_next_training.md`). Owner: coordinator; waits for the cloud launch.

## 2026-11-27: stage-3 curriculum levels were restored by environment index, not by family
- **Evidence.** First s3_v5 start: `goal/level/ext_*` of the eight new families at 8.7-8.9 from iteration 0 (they never trained), because `train.py` copied the checkpoint's per-environment `g_level` while the goal-family list grew from 15 to 23, so environments changed family.
- **Done.** `train.py` restores levels by family name (old layout rebuilt from the goal-env mask), new families start at level 0; checkpoints now save `goal_families`. s3_v5 restarted 09:56 UTC.

## 2026-11-27: side-hit penalty in ACP training is an untested idea of ours (replaced the same day, see below)
- **What.** `ACP_SIDEHIT=1` (models/acp/code/acp/env.py): -10 per step on feet pushed sideways by the terrain and on knee/shin terrain contact, goal environments only; on from the third s3_v5 start (10:10 UTC). Not in the ACP paper (its Table 3 has only stumbling and slippage). The user asked for caution.
- **Risk.** It can teach hesitation, detours or high stepping that slow the robot or make it stall before obstacles, and can fight the planner's chosen footholds next to faces.
- **Watch / rule.** Per export: pass rate, stalls and route time per section against s3_v2 and the previous export, clean rate, side_hit and stumbling terms. Off (resume without it) if obstacle-section success or speed is below s3_v2 for two exports while clean does not rise. Owner: coordinator; first verdict at the second export (about iteration 27,592).

## 2026-11-27: side hits are a planner problem, so the planner learns from clean runs (open, watched)
- **User:** "This penalizes the tracker but it's the contact planner that should learn to give better contact points." In ACP the planner is trained only from the tracker's successful episodes (hindsight buffer); a tracker reward teaches the tracker to deviate from the planned contacts instead.
- **Done.** Tracker penalty off (its 57 iterations discarded: run restarted from s3_v2's checkpoint at about 11:00 UTC). `ACP_CLEAN_HINDSIGHT=1`: an episode enters the planner's buffer only if it succeeded with no side-hit step (foot pushed sideways beyond 0.5 x vertical + 20 N, or knee / shin terrain contact over 5 N). Logged: `hindsight/clean_share`, `hindsight/clean_episodes`.
- **Watch.** Also an idea of ours, not the paper's (which admits every successful episode). Risk: on sections where clean runs are rare (4x4s, nosed stairs, wedge field: 0 % clean at the start) the planner gets no new data until the tracker manages a clean run. Per export: clean share, per-section success, clean % and stalls; relax to "at most N hit steps" if a section's success drops below s3_v2.

## 2026-11-27: arm-command inputs broke the export check (fixed)
- **Evidence.** s3_v5 exports 27,000 / 27,500: `tools/pair_eval.py` RuntimeError 588 vs 616: it rebuilt the actor input with `ao[:, -3:]` as the goal, which is the arm mask once the 28 arm inputs are appended after the goal.
- **Done.** pair_eval, riser_check and paper_eval read the goal at position H + 90 (after history, scan and targets). Same pattern to check in any tool that slices the actor input.
- **Also open.** Simulator-fault endings in s3_v5 are 0.20-0.24 of episode ends against s3_v2's 0.11 (new terrain rows, loose-debris bumps or the pushes); watch.

## 2026-11-27: s3_v5 export 27,500 spins in place at stations (cause: eval adapter bug B-acp1, fixed)
- **Evidence.** Routes 102 / 306 against 257 / 306 at 27,000, apparatus unchanged (47 / 50). Re-walked six single-4x4 routes with both exports (scratchpad st_027000 / st_027500): 27,000 passes 6 / 6; 27,500 passes 1 / 6, the other five stall, time out or fall. In each failure the robot reaches a station or turn-in-place spot (harness command zero, hold and face a heading) and keeps rotating at about 150 deg/s for 40+ s (6,500-6,800 deg of yaw while held) instead of stopping on the heading; 27,000 turns and settles on the same spots.
- **Checked.** The turn-in-place headings in the training import are in radians (face_deg converted); the eval's tolerance is 20 deg, training's PSI_TOL 0.5 rad (29 deg).
- **Open.** Whether it is a drift between 27,000 and 27,500 that recovers (next export 28,000) or keeps growing; candidate causes to look at with the user: the turn stations of up to 180 deg at high levels, the DR2 gyro noise / IMU bias at standstill, the arm command at stations. No change made (user: no new implementation now).

- **Resolved (2026-11-27).** All five failing routes ended on a heading-less last stand (no turns_in_place on them): the shared ACP adapter's bearing-chasing hold (B-acp1, fixed in acp_depth.py on 2026-11-16, never in acp.py). 27,500 follows the swinging heading command harder than 27,000. The same fix in `eval/adapters/acp.py` (ACP_HOLD_HEADING=1 default): both exports pass 6 / 6 on those routes. Every perfect-map route number before this fix is understated (the depth students' route checks already had it, which is why they beat perfect maps: 262 vs 235 / 306); the baseline and the exports are being re-scored.

## 2026-11-27: why s3_v5 is not improving (diagnosis, nothing changed)
Evidence: runs/s3_v5/metrics.jsonl (last 200 iterations) against s3_v2's last 100; exports 27,000-28,000.
1. **New skills have no reference motions.** ACP learns skills in stages 1-2 from reference clips (stairs, 4x4s, ramps, blocks: 19 sets) and stage 3 only adds goal reaching. The eight new families entered as goal tiles only. Where the skill is new (stepping stones over a pit, overhanging nosings, the obstacle course) the planner, which learns only from successful episodes, gets almost none: stepping stones level 0.7 flat, gauntlet 2.0, replay share 1.7 % / 2.3 %. Families whose skill exists climbed (nosed stairs 8.1, wedge field 7.2, real stairs 6.9).
2. **Four changes at once on a resumed run**: 8 families, arm-command inputs with a fresh Adam state, DR2 (4x balance noise, IMU bias, pushes, held targets), wider gains. The base got worse: reference-set finish rates fell 5-10 points (tp_stairs_x10 0.92 -> 0.85, flat 0.93 -> 0.91, stairs turn 0.93 -> 0.84), action std 0.21 -> 0.28, action rate +75 %, torque-limit term x2, contact placement error 0.36 -> 1.03 m, V_fs loss 2.8 -> 10.6; apparatus 47 -> 42 / 50 (8 falls) at 28,000. The cause cannot be told apart between them.
3. **Simulator faults end 24 % of episodes** (4,920 of 20,391 per iteration; s3_v2 11 %). The import writes every wall, rail, post, bench, loose piece and bush into the height raster as its top height (as import_extended.py did for v2): real_stairs rows have 6 % of cells above 1.2 m (walls to 4.7 m, one-cell rails). Thin tall raster spikes give deep contacts (the fault rule) and the scan reads walls as ground.
4. **s3_v2 itself was half a stage 3**: paused at stage-3 iteration 7,375 of the recipe's 15,000; s3_v5 ends at 13,375.
5. **Open check**: slopes fell to level 1.5 in training while the eval passes 17-18 / 18: the training success rule needs the pelvis within 0.1 m of the goal's height; on a 15 deg slope 0.4 m of horizontal error is already 0.1 m. Not verified.
6. Goal envs are split evenly over 23 families (783 each); the 15 old ones sit at level 8.4-9.0 and still take 65 %.
Owner: coordinator; decisions with the user (options given 2026-11-27).

## 2026-11-27: stepping-stone "successes" in the eval are walks on the pit floor (open: eval rule)
- **Evidence.** Renders of five routes the released ACP "passed" with perfect maps (~/acp_s3v5/stones, sheet.jpg and chase videos): in every one the robot steps or drops off the start deck (0.40-0.58 m at levels 0-2) and walks along the pit floor beside the stones, reaching each waypoint's 0.2 m disc from below. The route rule checks horizontal distance only.
- **Meaning.** The 7 / 36 (and every student's 2 / 18) on stepping stones are not crossings; the true rate is about zero. Training does check height (success needs the pelvis within 0.1 m of the goal height), which is why that family sits at level 0.7.
- **Open.** A height rule for the eval's route waypoints (reach the waypoint on its own surface, e.g. pelvis within 0.15 m of standing height above the waypoint's top surface) - to the user before changing; the same rule matters wherever a route can be passed from underneath or beside (decks, stair landings, the gauntlet's platforms).

## 2026-11-27: training height map audited against the source tiles (no marker blocks; tall things are the real walls and rails)
- **Check.** Every new tile's patch of hmap_ext_v5_40mm.npz against that tile's own top surface (height_top, 2 cm -> 4 cm by max): cells above it by more than 5 cm: stepping stones 0.00 %, wedge field 0.00 %, gauntlet 0.00 %, nosed stairs 0.21 %, beam pile 0.29 %, real stairs 0.40 %, loose debris 0.64 %, slopes 1.20 %; below it: 0.00-0.02 %. Cells above 1.2 m: raster 7.40 % vs source 7.24 % on real stairs (walls), under 1 % elsewhere. The stair_zone marker boxes are not in it.
- **Differences found.** Bushes go in as their full box up to the box top (the source top surface has an ellipse): solid 1 m blocks 1.2 % of the slopes cells; loose pieces as their box footprints; sloping rails by the importer's slanted-box rule.
- **Simulator faults by family** (tools/fault_by_family.py, checkpoint 28,250, CPU, 6 robots per family, njmax 300 / 450 / 900 give the same counts, so it is not the constraint limit): of the episodes that ended before the time limit almost all ended by a fault with reason "depth" (a contact deeper than 5 cm); zero on the six original families, street front, real stairs and slopes; most on beam pile, log corridors, nosed stairs, homes, gauntlet, tight spots, wedges, stepping stones. Loose pieces do not move in training (they are fixed raster bumps).
- **Replays (2026-11-27, ~/acp_s3v5/audit/walks, 34 walks, models/acp/replay_fault_walks.py).** The "depth" faults happen where the robot meets a height-field feature from the side: a foot or leg against a wall cell column (homes, tight spots, stairs beside a wall; in one tight-spots walk the robot ends up standing in / on the wall's top), a foot sinking into the two-cell-wide ridge of a 4x4 (beam pile, single beams, log corridors), a foot wedged between stepping stones after a miss, a foot on a small debris lump. The fault rule (a contact deeper than 5 cm) then truncates the episode: no fall, no penalty, no learning from the bump. So the faults are a consequence of tall and thin things being height-field cells in the training physics, on the older extended rows too (s3_v2: 11 %).

## 2026-11-27: review of the failed training walks: four bugs fixed in the import, one open (depth faults on low features)
- **Dead-end routes (fixed).** The 2026-11-14 spawn fix (goal tiles v2c) moved spawns that stood close to a wall to the far side of it (tight spots: the corridor's closed end). Import now tests every route on the finished raster (a point 0.6 m above both leg ends behind an abrupt face of 0.45 m): 17 routes restored to their v2 spawn (tight spots 9, homes 7, stairs 1), 64 dropped (old stepping stones 33, gauntlet 15, real stairs 12, tight spots 4); 5,287 of 5,351 kept.
- **Rail stubs on stair landings (fixed).** Sloped boxes were stamped with their along-slope length as ground length: handrails reached 24 cm past each end.
- **Tall things as height-field columns (fixed in code, not yet in a run).** Walls, rails, posts, bushes, furniture are now per-world solid boxes (41 slots; 3,016 boxes on 247 tiles, 110 of the older tiles rebuilt from their sources and verified against the old raster) with a separate physics raster; the scan raster still holds everything. CPU measurement (checkpoint 28,250, 6 robots per family): faults among early episode ends tight spots 8 -> 2, homes 13 -> 7 (the qvel / speed-jump faults gone), log corridors 10 -> 4.
- **Open: "depth" faults on low features.** Beam pile 10 of 11 early ends, loose debris 8 of 9, gauntlet 12 of 14, beam fields 7 of 10, wedge field 5 of 8, nosed stairs 5 of 8: no tall thing involved. Each foot meets the height field through 12 sole spheres only; a 4x4 ridge is two 4 cm cells. Which geom pair and what depth is not recorded yet: next, log it per fault. Until known, the 5 cm fault rule truncates these episodes without a fall or a penalty (so side hits cost nothing in training - consistent with 0 % clean runs in the eval).
- **A fall right after spawn** (stepping stones level 0, on the start deck: 39 deg of tilt within 0.24 s of the reset): not explained; candidates the reset joint noise (+-0.2 rad) and the DR2 balance-input noise.

## 2026-11-27 Stepping-stone reference motions cannot come from ordinary walks
Evidence: gen_stonefit.py fits a stone under every stance of clean clips. Flat walking clips: 24 of 82 pass all checks (feet fully on stones, no scuffs, arm range, decks under start and end) but edge gaps are 7-27 cm, median ~13 cm, because the stones follow normal 0.45 m steps. 89 clean stair climbs by ACP s3_v6 27,000: 0 pass (consecutive stances one tread apart at different heights: stones touch, or flat stretches merge into long stones). Fixed along the way: source clips' standing poses hover 2-3 cm (lower foot now grounded per frame), clips start/end mid-stride (trimmed to double support), deck sized to the first detected stance left the start pose over the pit. Open: real gaps need deliberately long steps: ACP's own clean successes on the stepping-stone routes (running) or the user's Pico takes (Pico battery dead today). Detail: models/acp/code/data_build/gen_stonefit.py, ~/acp_stonefit, ~/acp_stairgen.

## 2026-11-27 Waist mount print check
print_check.py (wall thickness by inward rays, plastic around each screw hole, overhangs): camera screw holes had 0.13 mm of plastic beside them (45 mm hole spacing vs +-24.4 mm flanks), the loose jaw's clamp hole 0.03 mm, jaw walls under 1.2 mm on 5-11 % of its surface. Fixed: seat block +-30 mm in front of the ring (camera holes ~5.8 mm). Open: jaw redesign, waiting on the user's choice of two-piece / snap-on / strap (options_diagram.png).

## 2026-11-27 Stepping-stone pit rule false falls (eval defect, fixed)
Evidence: ACP 27,000 on 240 stepping-stone walks: every end was "fall: a foot on the pit floor", with the pelvis 1.24 m up (standing on the stones). eval/harness.py tested `ground(ankle xy) < 0.15` only: an ankle over a gap while the foot stands on a stone's edge. Fix: also the ankle z < 0.25 m. After the fix: 16 / 240 succeed (L0 11 / 34, L1 5 / 22, none above), 70 real pit falls, ~60 topples (pelvis tilt ~62 deg, into a gap), 41 stalls; no clean success. So stepping stones are genuinely weak (training level 0.0 since the start of s3_v6), not just mis-scored. Open: the user's choice of an on-ramp / reference motions.

## 2026-11-27 Stepping stones never left level 0: platform gaps in the generator; depth faults on all extended_v5 tiles
Evidence: training level ext_stepping_stones 0.005 for 2 h after the easy level 0 went in. Raster along a level-0 route: start platform, a 0.36 m pit, then 4 cm slits. terrain-park make_stepping_stones_v2.py placed the platforms at fixed x (XS / XE) whatever the stones reached: every tile began or ended with a 0.2-0.65 m jump (level 0 too). Replays of the training simulator (fault_by_family on 27,500, replay_fault_walks.py; ~/acp_s3_v6/diag/render_ss) show the robots stepping off the start platform into that gap. Fixed: each platform now starts / ends one nominal gap from the first / last stone (measured on the training raster along every goal route: level 0-1 within 1-3 cm of nominal); extended_v5 regenerated, import re-run, s3_v6 restarted from 28,000 (old files: tracks/acp/_trash/pre_ss_endgap_20261127).
Also: fault_by_family on 27,500 (8 robots per family, levels 0-9): the original families end 0 % of episodes in a simulator fault; the extended_v5 families 25-88 % (nosed stairs 88 %, gauntlet 72 %, wedge field 70 %, stepping stones 59 %), almost all "depth" (a contact > 5 cm deep). The original families' props are solid boxes; the extended_v5 tiles are in the 4 cm physics height field, where a vertical edge becomes a one-cell slope. Open: measure again on the fixed data; proposal to the user: stepping stones (and other box-built tiles) as per-world solid boxes in the existing wall slots.

## 2026-11-27 Waist camera on the real robot matches the sim mount
Capture ~/x2_waist_captures/cal_1127_162413 (robot standing, joint states + torso IMU read by the mount_calib reader, one 640x360 depth + 640x480 colour frame by v4l2-ctl; nothing started or stopped on the robot). deploy/hiking/tools/compare_mount.py with a waist card (waist_yaw_link, origin from waist_mount_summary.json, 65 deg): optical axis 68.1 deg below horizontal real vs 69.9 sim in the same pose (-1.9 deg), height 0.729 vs 0.737 m, roll +0.3 deg; 64x36 row medians within 2 cm; feet silhouettes line up. calib_legs' leg-only fit is unreliable for this camera (IoU 0.16 also for the designed mount: clutter, few leg pixels). The D435 enumerates at USB 2 (480 Mb/s) on PC2.
Box test (~/x2_waist_captures/box_1127_162858, cad/waist_camera_mount/box_check.py): a 18.4 x 18.4 x 6.35 cm box standing on its edge in front of the right foot. Real depth, floor fit (98 % inliers, camera 0.728 m up, 68.0 deg down): top 18.4 cm above the floor (true 18.4); top face 15.0 x 5.6 cm (true 18.4 x 6.35: 5-95 % of the top-face points, near edges lost); 0.03-0.19 m ahead of the lens, centre 0.15 m right. Same pose vs sim mount: -2.1 deg pitch, -1 cm height.
Block test (~/x2_waist_captures/block2_1127_163651, measure_block.py, median of 10 depth frames, box removed): concrete block measured 7.7 cm high (true 7.5-8), top face 26.9 x 8.3 cm (true 30 x 9-10: edges lose ~1.5 cm a side at 2-98 % extents), toe tips to near edge 19.7 / 20.0 cm (true 19-20 / 9-10 per user); floor noise 2.8 mm std.
Real vs sim with the objects (cad/waist_camera_mount/sim_vs_real_objects.py; ~/x2_waist_captures/sim_vs_real_objects*.png): robot in the captured pose, box / paver at the measured places, waist camera at 480 x 270 and 80 x 45. Designed mount: real - sim median +4 mm, 90 % within 32 mm (far floor 2-6 cm deeper in reality: the camera 2 deg less steep). With the measured -2 deg: median -10 mm (camera 1 cm lower), 90 % within 23 mm; object outlines line up. Shins / feet closer than the D435's range read as holes in reality (bottom 80 rows 45 % valid, nearest return 0.17 m); the training noise drops depth below 0.3 m, so the student saw the same.

## 2026-11-28 Long routes time out the 15 s episodes (slopes, corridor, loose debris, street front, stepping stones)
Evidence: fault_by_family on 27,500: timeouts slopes 75 %, corridor 38 %, loose debris 27 %, street front 18 %; stepping-stone routes 7.1 m (none finishable in 15 s at a careful pace). On 28,000 the robot walks slopes efficiently (about 10 % beyond the route, standing 21 % vs 23 % on flat) but at 0.40 m/s while moving (flat 0.49), 431 deg of turning per route (flat 276); median 21 s per slopes route. Fixed: tools/import_extended_v5.py splits routes over 5 m of those families (+ gauntlet) into consecutive pieces (1,314 routes -> 2,705 pieces, 6,663 goal tiles); s3_v6 restarted from 28,500 on it. The restart first crash-looped (5 min, GPU idle) on a stale contact-label cache (the goal-tile count changed): cache moved to _trash; the import tool now moves it aside itself. Open: whether slopes stays slow once it trains past level 2 (then measure speed against incline).

## 2026-11-28 Stepping stones as solid boxes: faults gone, but split routes spawned robots on stones
fault_by_family on 28,500 with the stones as per-world boxes: stepping-stone simulator faults 59 % -> 1 %, but 377 of 382 episodes ended in a fall after ~0.4 s. Cause: the route split (all routes > 5 m) also cut stepping-stone routes, so every piece after the first spawned the robot standing on one stone (0.22-0.7 m), and the spawn yaw (+-0.4 rad) tipped it off. The training run since 01:44 had the same spawns on the old height-field stones. Fixed: stepping stones left out of the split (episodes start on a platform again; 6,383 goal tiles); measurement repeated before the restart. Other families in that run: slopes 7 / 8 successes and no timeouts after the split; beam pile 84 %, real stairs 81 %, gauntlet 75 %, stairs 71 %, nosed stairs 70 % faults (height-field edges; candidates for boxes next).

## 2026-11-28 Per-world wall boxes never collided (MuJoCo Warp static geom pose) - walls see-through since 2026-11-27
Evidence: with the stepping stones as per-world wall boxes, every stepping-stone episode ended in a fall within 0.4 s; the pelvis dropped at free-fall speed through a box that was in place (geom_pos / size / quat / rbound / aabb set per world at reset). Standalone MuJoCo Warp 3.17 test: a ball rests on a box placed in the model (2 contacts) but falls through the same box moved into place per world (0 contacts), with or without aabb / rbound; it rests on it once data.geom_xpos / geom_xmat of the box are written too. MuJoCo Warp computes the world pose of world-body geoms once, so the per-world wall slots of s3_v6 (walls, rails, posts, tall blocks of homes, tight spots, real stairs...) have collided at their parking place (50 m down) since they were added on 2026-11-27: the scans showed them, the physics let the robot through. Fixed in acp/env.py reset (writes geom_xpos / geom_xmat of the slots); a robot spawned on stone-box platforms now stands (L0 / L4 / L9). Open: measurement with solid walls and stones (fault_by_family 28,500), then the restart at 29,000; expect lower success on wall tiles at first (the walls are real now).

### 2026-11-28 ACP: solid stepping stones and colliding wall slots (check 3)
Evidence: fault_by_family on ckpt 28,500 (node runs/s3v6_diag/fam_28500_boxes.{log,json}). Stepping stones as solid boxes: 0 % sim faults (59 % as height-field stones), real falls 11 of 14 with no success, also at level 0: the policy was trained on height-field stones whose edge contacts it exploited. Wall-slot geoms now collide (MJWarp static world-geom pose written at reset in env.py); wall tiles' faults fell (log corridors 64 -> 25 %, stairs 58 -> 22 %). Done: s3_v6 restarted at 29,000 with both. Open: stepping-stone level after the restart (coordinator, every refresh); beam pile / nosed stairs / gauntlet / loose debris still 62-92 % height-field "depth" faults - candidates for solid boxes next (to propose to the user).

### 2026-11-28 Every box solid: the height-field edge fix extended to all extended_v5 families
Evidence: check 3 (fault_by_family 28,500) still had 62-92 % "depth" faults on beam pile, nosed stairs, gauntlet, loose debris and 20-44 % on beams, wedges, blocks, homes, stairs: all at 4 cm height-field edges (one-cell slopes; "height field collision overflow" in the log). Done: tools/import_extended_v5.py SOLID_BOXES=1 (default): every box of a tile, fixed or loose, in the raster or not, is a per-world solid box; in-raster boxes are taken out of the physics raster (cells down to the tile's ground); spawn / waypoint heights from a stand raster (floor + low boxes). terrain-park make_gauntlet.py (4x4s, steps, pillars, deck) and make_real_stairs.py (rectangular steps, landings, slabs) now list those as boxes, raster bit-identical, routes kept (eval-neutral labels crossed_4x4 / step / tread). Import on the node: 9,549 boxes on 457 tiles, max 80 per tile (wall_slots 41 -> 80), 6,383 goal tiles as before. Physics raster left above ground (local count, share of tile): gauntlet 4 % (ramp, wedge planes, logs, domes), real stairs 11 % (curved / sloping kinds), wedge field 13 % and wedges 15 % (meshes), slopes (ground). Old files: tracks/acp/_trash/pre_solid_boxes_20261128. Open: check 4 (fault_by_family 28,750 on this data), then the restart; fps with 80 slots; 10 v2 tiles (single beams 7, beam fields 3) left as height field because their source no longer matches the placed raster. Troubleshooting for all simulator bugs so far: docs/TROUBLESHOOTING_SIM.md.
Check 5 (2026-11-28, fault_by_family 28,750 with the geom pair of each depth fault): all 27 remaining depth faults are a sole sphere (ankle_roll_link) in a height-field chunk; none involves a per-world box, so the solid boxes themselves cause none. Real stairs faults sit on the raster-only kinds (spiral, roof seams, grand flare's bowed steps), wedges / wedge field on their meshes; beam pile and loose debris show 9-18 cm in chunks that are flat there (to look at: a foot pinned between a box and the ground?). s3_v6 resumed from 29,000 on the solid-box data at 03:37 (6,383 goal tiles, fps 68-70k as before: 80 slots cost nothing measurable). "nefc overflow ... njmax 450" warnings are pre-existing (93 in the 500 iterations before the restart, 4 in the first 30 after); open: raise NJMAX at the next restart. Next to convert: spiral / winder treads and roof planes as boxes in make_real_stairs.py, wedges as boxes.

### 2026-11-28 ACP apparatus falling while routes hold (s3_v6 28,000 -> 29,500)
Evidence: apparatus 47 -> 38 -> 34 / 50 (falls on ramps 0 -> 9 -> 7, 4x4s 2 -> 2 -> 6, stairs 0 -> 0 -> 3); routes 269 / 269 / 270 of 306. Render of seed 2038 at 29,500 (docs/findings/acp_29500_ramp_fall_seed2038.jpg): after the button-3 station the robot turns in place (vx 0, yaw 1.0 rad/s) on the top of the ramps near the edge, unloads one foot and topples. 28,500-29,500 were trained on the route-split data with see-through walls and height-field stones until 03:37 / 05:24. Open: 30,000 / 30,500 (first exports on solid boxes); options with the user; 28,000 stays the best pair for the apparatus.

### 2026-11-28 Turning in place: torso lead, inner step, alternation (ACP_TURN_LOOK) and turn stations next to 4x4s
Evidence: apparatus 47 -> 38 -> 34 / 50 over exports 28,000 / 29,000 / 29,500, the new falls on the ramps / 4x4s / stairs while turning at a station (render seed 2038: the robot pivots on one planted foot at the top of the ramps and topples). The only turn reference set, turn_place_v1, was 4 clips cut from flat walking (weight 0.03, 0.5 % of frames); the planner learns only from the tracker's own successes, so a pivot that happens to work gets copied. SSR and Hiking: drift penalties under turn commands (+ SSR's slope turn stations), no torso lead or step order. Done (user's design): acp/env.py ACP_TURN_LOOK=1 (turn_lead: waist yaw leads the pelvis up to 0.5 rad toward the new heading - the waist camera sits on the waist-yaw link; turn_inner: first lift by the inner foot +1 / outer -1; turn_alt: each lift by the other foot; turn_drift: planar speed), ops/run_s3v6.sh sets it; import adds a turn station 0.2-0.5 m from a raised edge to every route of the 4x4 families (882 routes). Running from 29,750 (06:19). Open: whether turning improves by the morning (renders + apparatus turn falls); the original "logs" family got no stations (its logs are props, not in the raster).

### 2026-11-28 Pico in-place turns and stepping-stone crossings as ACP reference sets
Evidence: the user's 2026-11-28 Pico session (terrain-park data/2026-11-28, PRs #3, #4): 59 kept takes. Existing captures (Aug-Sep teleop) hold 108 turn windows in 51 clips, mostly chores with reaching arms. Pipeline: raw tape -> X2 retarget (x2-pico-capture pico_mocap.py --tape --headless) -> clip pkl (data_build/pico_takes_to_clips.py) -> cut at double support into turns (>= 90 deg, >= 2 alternating steps, <= 0.35 m drift, <= 1.2 m path) and crossings (straight runs >= 1 m, >= 3 steps) -> stance-foot slide removed (stance-foot horizontal motion subtracted from the root: turns 0.10 -> 0.04 m/s, crossings 0.15 -> 0.02 m/s) -> props: gen_stonefit.py on the crossings and the turnaround-to-turnaround legs (new env thresholds STONEFIT_MIN_S / MIN_STANCES / MIN_STONES / DECK_TOL; yield went 1 / 25 -> 18 / 46 once a foot pivoting on a deck while turning was no longer called a scuff), quantised to one pit depth (0.6 m) and three stone / three deck sizes (the env's prop slots are keyed by exact size: 112 slots after, 85 before); a wide-stone variant of each (stones grown where no swing foot passes under their top: easy) beside the fitted one (just larger than the sole: hard); 4x4s (or 2x2s where a 4x4 does not fit) that the high-step turns' swing feet pass over and never touch; flat turns with 0-2 4x4s 0.7-1.2 m away; every clip also mirrored left / right (x2_mirror_map.json). Sets (data_build/build_pico1128_sets.py, on the node in data/clips): pico1128_stones 36, _stones_wide 36, _turns_4x4 24, _turns_2x2 48, _turns_flat 40 clips, weight 0.16 in total (14 % of reference sampling, ~7 % of all environments). In training from 30,000 (07:13). Issues met: the retarget keeps the X2's 0.27 m hip width, so feet never come together (X2_FOOT_SPACING=human option added, wide stays default; close-feet versions of every take being made as extra data); the robot steps 0.45-0.5 m because the user stepped 0.6-0.7 m (height scale 0.69); a first "slow walk" attempt time-stretched clips - wrong, removed (the user meant takes walked slowly; none of the takes is slower than 0.47 m/s for the X2). Open: finish rate of each new set and its share of the planner's buffer (finish/pico1128_*, planner/replay_share/pico1128_*).

### 2026-11-28 Stepping stones "level 0 falls": the footprints tile's routes are broken, the real 5 cm-gap tiles pass 72 / 72
Evidence (pair s3_v6 31,000, perfect maps, every level-0 and level-1 stepping-stone route x 3 seeds; ~/acp_s3_v6/renders/stones_L0_031000/): level 0 pillar grid 24 / 24, planks 24 / 24, scattered 12 / 12, winding climb 12 / 12; footprints 0 / 12. Level 1: 68 / 84 (footprints 0 / 12; a pillar-grid turn station 6 cm from a stone corner 0 / 3). The footprints tile (terrain-park make_stepping_stones_v2.py, kind footprints) is two staggered rows of pads at y = +-0.27 m with a 0.12 m slot between them, 0.23 m gaps along a row and a 0.38 m hole before the first right pad - not a 5 cm-gap course - and its route waypoints are at y = 0, IN the slot, at pit height (route z 0.0): the harness can never count them, the robot spins beside the waypoint (yaw command saturated) and steps into the slot. Planner targets at the first step off a stone were on tops or 1-3 cm from an edge, never in a gap, but jump 0.1-0.2 m between frames; feet land 0.06-0.33 m from the target. The planner's 17 x 11 grid at 0.1 m sees a 5 cm gap as one line of samples in 64-69 % of frames. Consequences: (1) the eval's stepping-stone section has footprints routes that cannot pass (part of the 6-8 / 18), so its ceiling is below 18; (2) the same generator bug is in the training set (footprints from rung 12 of the ladder; the import takes waypoint heights from the stand raster at y = 0 = pit). Open, for the user (a held-out course changes): fix footprints waypoints to the pad centres (alternating left / right) in the generator, regenerate eval + training tiles; move turn stations at least 0.15 m from a stone edge. Owner: coordinator, with the user's OK.
Done 2026-11-28 (user's OK): eval tile fixed (footprints waypoints on the pad centres: 20 routes; 140 turn-in-place routes removed; 120 crossings unchanged; geometry bit-identical), training data the same (no stepping-stone turn routes at any level, goal tiles 7,833). Stepping-stone eval scores are comparable only from the next scored export on. Open: Pico turn clips on stone-free ground stay; the turn stations on other families (stairs, 4x4s) stay.

### 2026-11-28 Eval: the quick-check route sample depended on every tile type's route count
Evidence: after the eval stepping-stone json changed, the 31,500 table showed 181 / 191: probe_routes_perfect.py draws 18 routes per type with ONE random stream in type order, so a different stepping-stone route count shifted the draw of loose debris, gauntlet, slopes, tight spots, homes, street front; route_table.py intersected routes over all runs. Fixed: the sample is a file (models/acp_depth/routes_plan_20261128.json: unchanged for 16 sections, 18 new stepping-stone crossings), `--plan` in the probe, the table computes each run over its own routes. Rule: an eval sample is a committed list, never a re-draw.

### 2026-11-28 Stepping stones stuck near level 0: the 15 s episode timed out good crossings
Evidence: tools/fault_by_family.py with FBF_LEVEL=0 FBF_ROUTES=ext_stepping_stones on fork ckpt 32,250 (48 episodes on the 20 level-0 routes): 0 falls, 0 faults, 14 successes, 34 timeouts, every timeout at the last or second-last waypoint at 15.0 s; the four-waypoint zigzag routes (8.7 m) never finish. Stepping-stone routes are 7.0-8.7 m at every level and are not split (a piece would start on a stone); at 0.4-0.5 m/s they need 15-22 s. Consequences since stepping stones went in (2026-11-27): success about 30 % at level 0 whatever the skill, so no promotion (success EMA must pass 0.5) - the level sat at 0.0-0.5 of 19; only successful episodes reach the planner's buffer, so most good crossings were thrown away; the eval (longer time limit) passed levels 0-2 all along. Fixed: per-route episode time (acp/data.py goal_T, env ACP_GOAL_T_FAMS=ext_stepping_stones: length / 0.3 m/s + 2 s + 1 s per station, never under 15 s; the critic's time input uses the route's own limit), in both launchers. Open: the recorder keeps only the first 10 s of an episode (MAXT 500), so the planner gets the first part of long crossings; watch stones level and planner/recorded_successes after the restart. Lesson (docs/TROUBLESHOOTING_SIM.md 13): a family whose success rate does not match its eval is a setup suspect - check route length against the episode time for every new family.
Extended 2026-11-28 17:30 UTC (user: "Fix the timeout issue"): the 15 s limit is short for most families, not only stepping stones. Share of training routes needing more than 15 s at 0.4 m/s (+1 s per station): stepping stones 100 %, wedge field 69 %, ext stairs 63 %, log corridors 63 %, nosed stairs 59 %, beam pile 56 %, real stairs 50 %, wedges 45 %, beam fields 40 %, single beams 36 %, ext blocks 35 %, homes 33 %; the split families and the original six 0-4 %. That fits the long plateau of goal success near 0.5 and levels stuck at 6-8 on stairs / nosed / real stairs / beam pile / wedge field. Fix: ACP_GOAL_T_FAMS=all (every goal route: length / 0.3 m/s + 2 s + 1 s per station, at least 15 s) in both launchers; fork restart armed for 32,750. Open: per-family success / progress before and after (new metrics), and whether the recorder's 10 s limit (MAXT 500) should grow.
Also fixed 2026-11-28 (user: "You can[not] ignore a perfectly successful walk just because we included longer paths"): the planner's recorder kept only the first 500 steps (10 s) of an episode, so the later part of every long successful walk never reached the planner. ACP_REC_MAXT=2000 (40 s: covers 99 % of the routes' episode times; median 18 s, p90 27 s, p99 37 s, longest 67 s) in both launchers; +3.7 GB of GPU memory for the 3,000 recorder envs. Active from the fork's 32,750 restart.
Final form 2026-11-28 17:45 UTC (user: "Or just increase timeout accordingly. Also add this findings to our docs so others don't repeat it again"): no route is left out; the episode time follows each route (ACP_GOAL_T_FAMS=all) and the recorder follows the longest episode (ACP_REC_MAXT=auto: 3,371 steps = 67 s on today's data, about +7 GB of GPU memory for 3,000 recorder envs); ROUTE_MAX_TIME_S is off by default. The rule and the checks are docs/TROUBLESHOOTING_SIM.md section 13 and its restart checklist. Live from the fork's 32,750 restart; the main run's launcher has the same settings.

## 2026-11-28: where training time goes (planner vs tracker)
User: "breakdown of what part of our training pipeline is taking the most time ... mainly differentiate planner vs tracker".
**Measured** with `ACP_PROFILE=25` (`models/acp/code/acp/prof.py`, GPU synchronised around each section) on the desktop RTX 5090,
stage 3, 8,000 robots, 5.1 s per iteration (24 steps x 8,000), average of 3 profiled iterations (32,701-32,751):

| Part | Share of an iteration |
|---|---|
| **Planner, total** | **32 %** = forward pass for every robot every step 17.4 % + its update (buffer flush + 10 x 4,096) 13.4 % + recorder 1.3 % |
| **Tracker, total** | **7 %** = PPO update (incl. value networks) 5.8 % + policy forward 0.9 % |
| Simulation (physics) | 27 % |
| Height scans (3 per step: actor, planner, critic) | 20 % |
| Environment: rewards / bookkeeping 5.9 %, resets 4.9 %, other observation work 2.8 % | 14 % |
| Statistics, logging | 1 % |

So the planner costs about 5 times the tracker; the tracker is not worth optimising. **Caveats:** desktop, 8,000 robots. On the
node (36,000 robots) the planner update is a fixed-size job, so its share should fall to about 5 % while the per-robot parts
(planner forward, scans, physics) keep their ratio; the node gets the same timers at its next restart (not synced into the
running job). **Options, not done (open, owner coordinator):** (1) the critic's height scan repeats the planner's scan on the same
grid: reuse it (exact, about a third of the scan time, ~6 %); (2) planner forward in half precision / compiled (expected up to
half of 17 %, needs an equality check of the chosen landings); (3) find which half of the planner update is the buffer flush
(timer `planner/buffer_flush` added, read at the next start); (4) physics: 131 solid-box slots per world cost about 10 % of fps
(measured earlier), NJMAX / NCONMAX sizing; (5) replanning every second step would halve the planner forward but is not the
paper: user's decision.

## 2026-11-28: desktop run needs 8,000 robots, not 12,000
The first local start of `s3_v6a` failed for missing robot meshes (the repo has no `gear_sonic/data`; the launcher now runs from
`~/acp_local/code`, which keeps the node's copy). 12,000 robots ran out of the 5090's 32 GB in the physics step; 8,000 fit
(31.9 GB shown as used, 38,000 steps / s).


## 2026-11-28: gauntlet route waypoint sits over a gap between pillars (eval and training)
User, on the 33,000 gauntlet video: "it was asked to stop in a very odd place ... still asking to command something and doesn't
let the robot rest". **Evidence:** gauntlet_L3_v0 route 0: the mid-lane waypoint (0.45, 0.00) is over the 10 cm gap between two
pillar rows (pillars end at x 0.36 and start at 0.46; raster height there 0.0, pillar tops 0.70 / 0.75). The robot stood within
2 cm of it from 9.6 s to 32 s, but the harness counts a waypoint only when the pelvis is also within 0.30 m of standing height
above the waypoint's ground (eval/harness.py `_progress`, Z_TOL): ground there is the floor 0.75 m below, so it never counted. The
goal stayed under the robot's feet, the bearing to it flipped, the command alternated turn left / right for 20 s, then a fall.
6 of 6 trials at 33,000 (levels 3 and 6) stop at this waypoint. A scan of all extended_v5 routes for a waypoint more than 0.3 m
below something within 0.2 m: gauntlet 126 of 270 routes (29 of 30 tiles); also flagged, not yet checked by eye (may be points
beside a riser or a wall): real stairs 102 / 1,523, loose debris 83 / 680, nosed stairs 43 / 310, stairs 20 / 1,135, wedges
13 / 684. Same class as the stepping-stone footprints waypoints (2026-11-28). Training uses the same routes (gauntlet success
0.41, flat). **Open (owner coordinator):** move the pillar waypoint onto a pillar top in terrain-park make_gauntlet.py, regenerate
eval + training tiles, re-import; changing the eval tile needs the user's yes (asked 2026-11-28). Check the other flagged families.

## 2026-11-28: render hid the nosed stairs' overhanging boards
User: nosed stairs "seem just like normal stairs". The tile is right (nosed_stairs_L7_v0: boards 3.9 cm thick, 3.9 cm nosing, as
boxes outside the raster; the eval's physics includes them, eval/ladder.py role > 0 boxes). The review render script
(render_default.py, a scratch copy) hid every non-wall box to avoid z-fighting with the floor plates, which hid the boards.
Fixed in the scratch script: boxes not in the raster are drawn. Re-rendered and sent.

## 2026-11-28: how goal episodes end per family at fork 33,4xx (CPU measurement, 8 robots per family, levels 0-9, 1,500 steps)
`tools/fault_by_family.py` on the node CPU (runs/s3v6f_faults). Share of episode ends that are simulator faults (foot more than
5 cm inside the height field): wedge field 73 % (11 of 15), wedges 67 % (8 of 12), real stairs 46 % (6 of 13), stairs 27 %,
gauntlet 27 %, beam pile 23 %, single beams 20 %, beam fields 20 %; zero on the families made of solid boxes (blocks, logs,
corridor, tight spots, stepping stones). So the flat training success on wedge field (0.23) and wedges (0.53) is mostly the
simulator cutting episodes on raster-only wedge shapes, not the policy; a fault never reaches the planner's buffer either.
Beam fields / single beams: only 2 faults in 10 ends here and 7-8 successes, against 0.26 / 0.42 in training at level 9: the
sample spreads over levels 0-9, so their level-9 problem is not explained yet (open). Stepping stones here: 8 falls of 11 (levels
up to 9 of 19 forced by the spread). **Open, owner coordinator, next:** wedges as solid shapes in training (they are meshes in the
tile data; per-world convex geoms like the boxes), then real-stairs raster parts; beam fields at level 9 by FBF_LEVEL=9.

## 2026-11-28: turn stations: training accepts 29 deg of heading error, the eval 20 deg
User, on failure 1 of 38 (beam_pile_L0_v0 route 14, "stalled"): "why is this considered stalled? it is right on top of the
waypoint". **Evidence:** the robot stands 0.17 m from the station (inside the 0.20 m disc) but faces -129 deg where the station
asks -150: 21 deg off. The eval counts a turn station only within 20 deg (eval/ladder.py tol=20); the robot stood still for 44 s
with the turn command still on, then "stalled" (45 s without a new waypoint). Five of the 38 failures at 33,000 end exactly so, at
21-24 deg: beam pile L0 / L1 / L4 route 14, loose debris L6 r16 and L9 r11. **Cause:** training (acp/env.py) pays the
stand-at-goal reward for any heading within PSI_TOL = 0.5 rad (28.6 deg), the turn-style terms switch off under TURN_ON = 0.3 rad
(17 deg), and a station is passed after 1 s inside the disc whatever the heading (`inside = dist < GOAL_R3`). So the policy has
no reason to close the last 20-29 deg. Three more failures (real stairs L2 r11, L5 r10, L5 r8) stop at a station 42-119 deg off
(a turn on the stairs that does not happen at all), and two stalls are not at stations (gauntlet L8 r7, nosed stairs L3 r6:
possibly the waypoint-in-a-hole class). **Open (owner coordinator, with the next node restart; recommended to the user
2026-11-28):** PSI_TOL 0.5 -> 0.25 rad (14 deg, inside the eval's 20) and require that heading for a station to count in training.
- 2026-11-28 23:10 UTC, gauntlet waypoints fixed (user: "waypoint in the middle of stepping stones -- robot will never get accurately there"): terrain-park `fix_gauntlet_waypoints.py` moved 86 waypoints in 79 routes onto the nearest pillar / deck top (local branch gauntlet-waypoints-on-pillars, not committed); make_gauntlet.py picks a pillar centre from now on. Check with the 33,000 pair, 3 trials each: L3_v0 r0 0 / 3 -> 3 / 3, L6_v0 r0 0 / 3 -> 2 / 3, L7_v1 r0 fail -> 2 / 3, L5_v2 r1 fail -> 3 / 3, L8_v0 r1 still 0 / 3 (falls at waypoint 1 of 7: a real failure). Gauntlet scores before this are not comparable; the desktop eval reads this checkout, so exports from 33,500 on are scored with the moved waypoints. Training still has the old waypoints until the next import + restart. Open: 61 turn-in-place spots on pillars (same class as turns on stepping stones, which the user removed) - recommended: remove, asked.

## 2026-11-28: the 38 failed routes at fork 33,000 by cause (user: "categorize how much of the remaining failures are heading errors and take note of that for now"; the eval's 20 deg stays)
From the re-walked trials (same seeds; `~/acp_s3_v6f/renders/033000_failures`):
| Cause | Routes | Which |
|---|---|---|
| Fell while walking, no station involved | 23 | stepping stones 12 (levels 2, 3, 4, 4, 5 x4, 7, 8, 8, 9), gauntlet 4, wedge field 2, nosed stairs 2, loose debris 2, homes 1 |
| **Heading: stood on a turn station 20-23 deg short** (training accepts 28.6 deg) | 5 | beam pile L0 / L1 / L4 route 14, loose debris L6 r16, L9 r11 |
| **Heading: the turn at a station not made** (42, 73, 119 deg off) | 3 | real stairs L2 r11, L5 r10, L5 r8 |
| **Heading-related: fell while turning at a station** | 2 | gauntlet L8 r7, wedge field L8 r14 |
| Waypoint over a pillar gap (fixed 2026-11-28) | 2 confirmed | gauntlet L7 r0, L8 r7-variant; some of the 4 gauntlet falls above may be the same, not verified |
| Left the course | 2 | gauntlet L9 r1, slopes L8 r15 |
| Stalled, not at a station | 1 | nosed stairs L3 r6 (not diagnosed) |
Heading at turn stations: 8 of 38 directly (21 %), 10 of 38 with the two falls while turning (26 %). Nothing changed for it yet
(user: note it for now); the recommended training change (PSI_TOL 0.25 rad, heading required for a station) waits for the user.

## 2026-11-28: gauntlet ramps are far steeper than their own parameter (generator defect)
User, on a failure clip: "that is a massively steep slope". **Evidence:** make_gauntlet.py draws the ramp angle from 10-14 deg
(level 0) to 18-28 deg (level 9), then clamps the ramp's LENGTH to the room left in the lane and recomputes the slope, so the
built ramps are 13-24 deg at levels 0-3, 24-43 at 4-5, 33-48 at 6-7 and 34-56 deg at levels 8-9 (`realised.ramp_deg` in
gauntlet.json). With the 33,000 pair (3 trials, after the waypoint fix): down 22 deg 3 / 3, up 28 deg 3 / 3, down 45 deg 2 / 3,
down 42 deg 2 / 3, up 49 deg 0 / 3 (falls on the ramp); in the 33,000 score the two other ramp climbs (49, 56 deg) and the
descents at 48-51 deg failed. **Open (asked the user 2026-11-28):** keep the angle within the parameter (lower deck or shorter
other parts when the lane is short) and regenerate the gauntlet tiles for training and eval; this changes the eval terrain.

## 2026-11-28: arms hit walls in 15 of the 38 failed routes; gauntlet regenerated; nosed-stairs side approach
- Arms (user: hands must be tucked): real_stairs_L5_v8 route 8 has 27 arm-on-wall contacts (23 left arm) while it fails to turn at the landing station; arm-on-terrain contacts occur in 15 of the 38 failed trials. The exported pairs have no arm command (arms follow what the reference clips taught). `acp/arms.py` (ACP_ARM_CMD=1, mode tucked, `widen` for the wider input) exists since 2026-11-27 and was never run. Open, owner coordinator: local smoke test from the fork checkpoint, then the node restart with tucked arms.
- Gauntlet regenerated (ramp 10-25 deg, was up to 56; decks 0.35-0.79 m, were up to 1.2): terrain-park make_gauntlet.py, then add_turns_in_place.py, add_curved_routes.py, fix_gauntlet_waypoints.py. WARNING for whoever reruns them: the two add-on scripts are NOT idempotent - they rewrote seven other types' json files (stepping stones got its removed turn routes back); those seven were restored with git checkout within about 2 minutes. Run them on a copy and move only the wanted type. Route indices of the gauntlet changed: models/acp_depth/routes_plan_20261128.json's 18 gauntlet entries now point at other routes.
- Nosed stairs: L2_v2 route 9 (open-side stair, no rail): the robot leaves the lane at the foot of the flight (y 0 -> -0.56 m, the open side), then tries to climb to the station on the tread from the floor beside it; L8_v2 route 10: the route starts 0.6 m to the side and reaches the stair foot at y -0.45 m, outside the 0.40 m half-width, so the robot meets the stair's corner; its last leg also leaves the top over a 0.57 m side face. 10 of 30 nosed-stair tiles are open-sided. Open: rails / side walls on open-sided flights (user's suggestion) and routes that enter a flight inside its width - a tile change, to do with the user's yes.
- 2026-11-28 (late), open-sided nosed stairs fixed in the tiles (user: "make sure the routes for the open end stairs are not requested at the edges"): 20 straight / turn routes moved to 0.25 m inside the flight's width, 38 curved routes removed (terrain-park fix_stair_edge_routes.py, local, uncommitted); the fixed 306-route sample remapped (4 indices shifted, 2 entries replaced). Check with the 33,000 pair on the repaired diagonal routes (3 trials each): L2_v2 2 / 3, L5_v2 2 / 3, L8_v2 2 / 3 (one fall each: still real failures on narrow open stairs). Not changed: 85 routes at a side edge on the two other nosed-stair kinds; rails on open sides (asked).

## 2026-11-29: ACP fork 33,500 on the parking-garage stair tiles (first walk, tiles never trained on)
Full U-shaped walks, 5 trials each, perfect maps (`~/acp_s3_v6f/renders/garage_033500`): real size (riser 18 cm, tread 31 cm) up
5 / 5 and down 5 / 5, with wall and rails-only alike, 23-24 s, 3-8 side hits per walk, 0-3 arm contacts in all. Robot scale
(12.3 / 21.2 cm, 0.70 m between handrails against 0.68 m across the X2's hands): up 4 / 5 (wall; one fall) and 5 / 5 (rails only),
down 5 / 5 both, but 59-110 arm contacts per 5 walks and 9-26 side hits per walk. So the stair itself is within the model's
ability; the narrow robot-scale rails are an arm-clearance problem (user's rule of 2026-11-28: arms tucked).
- 2026-11-29: eval renderer now draws the map's textures (eval/dress.py: materials.json `texture`, cylinders for `box_shape` 1, tile ids that do not end in _L<l>_v<v>; eval/render.py RENDER_WALL_ALPHA). A first textured re-render came out in the plain physics colours (orange see-through rails, white floor) because dress.py did not recognise the new tile ids and silently fell back to the undressed scene: fixed; a render with a white floor and orange walls means "tile not recognised", not a look.
- 2026-11-29 (user): on flat ground and when turning the arms are held out wide ("weird arm behaviour"), on stairs the walk looks human. The exported pairs have no arm command; goal routes give the arms no reference. Not diagnosed further; the tucked-arm command is the planned fix (bundled restart).

## 2026-11-29: why the arms are held out on flat ground and in turns (user: "why are the arms behaving like that?")
Measured on the fork 33,500 garage-stair walks (shoulder roll, mean of both arms, outward positive): 0.19 rad at the start pose,
0.12-0.20 rad walking on the flat and the landing, peaks of 0.33-0.47 rad (19-27 deg) in the landing U-turn, 0.03-0.11 rad on the
flights. Not from the data: every reference set has the arms at the sides (mean -0.06 to 0.00 rad; the arm-clearance fix adds
0.03-0.14 rad). Cause as far as established: (1) goal routes give the arms no reference and no reward term, and actions are
offsets around the robot's default pose, whose shoulder roll is 0.19 rad out (see the export's default_q): with nothing asking
otherwise the arms sit near that pose; (2) in turns they go further out; why is not established (balance use is a guess).
On the flights the arms come in to about the reference clips' pose; not explained either. Fix planned: the tucked-arm command
(acp/arms.py), which gives goal routes an arm target and reward.

## 2026-11-29: gamepad sim (released ACP 23,000 + waist student fine_w3): the robot does not stop part-way up the nosed stairs
User: "it didn't want to stop on nose stairs even though i didn't command it and was hoping it would stop mid way". **Evidence**
(deploy/hiking/logs/20261128_162203, node WALK -> STAND at each stick release against the sim pose log): on the stairs most
releases are followed by one more step up (0.11-0.18 m forward, +0.13-0.15 m height within the stop), and one by 0.78 m and
+0.54 m (about three risers) in 5 s; on the flat it stops within 0.01-0.05 m. **Why, as far as established:** the pair on the
robot and in this sim is the release of s3_v2 at 23,000 (release/ckpt/acp): trained before the extended_v5 terrain (no nosed
stairs) and before any stop on a flight existed in training (mid-flight stations were added on 2026-11-28 in s3_v6). The current
training set has stops at mid height on 48 of 230 nosed-stair routes, 120 of 240 stairs_up and 120 of 240 stairs_down routes,
179 of 984 real-stairs routes; all of them are turn-in-place stations (stop, turn, stand 1 s); no route simply ends on a flight
(0 of 230 nosed, 23 of 984 real stairs). Not tested: whether the fork (33,500 / 34,500) stops on a flight under the gamepad.
**Open (owner coordinator):** the same sim test with the fork's pair once its student (fine_x1) is trained; if it still walks
on, add plain "stop here" stations and routes that end on a tread (no turn) to the stair families - a training change for the
next node session.
- 2026-11-29, nosed stairs in the gamepad sim ("it trips on the very first nose step"): it is the released model, not the student. Released pair 23,000 on nosed stairs, straight route, 3 trials each: on PERFECT maps L2_v0 0 / 3 (left the course), L4_v0 0 / 3, L4_v1 0 / 3 (falls), L6_v0 3 / 3; on the waist student's maps (fine_w3, depth noise) L2_v0 2 / 3, L4_v0 0 / 3, L4_v1 0 / 3, L6_v0 2 / 3. That pair never trained on nosed stairs. The fork at 33,000 passes the same kind of route (L5, L7: 3 / 3 on perfect maps).
- 2026-11-29, sim reset sometimes left the model off: the automatic start fired in the same step as the reset, met a robot still tilted and gave up ("ASSIST -> DAMP (tilt during the assist)" right after "INIT -> DAMP" in the log), and nothing retried. Fixed for sim only (hiking_deploy/node.py: wait 1.5 s in DAMP, retry after a tilted assist).
- 2026-11-29, sim park showed the apparatus as wood boxes with stretched texture and a jagged raster ("4x4s look like a pile of triangles"): the launcher reused a scene cached on 2026-11-27 (deploy/hiking/sim/scenes/park_all, built with the eval's wall boxes over the height-field raster; it also still had the old gauntlet). The CAD-model apparatus the user had seen before came from other scene builds (APPARATUS_MODEL=cad). Fixed: run_sim.sh now defaults to the CAD model (models/acp_depth/runs/park_app) and the stale cache was set aside so the scene was rebuilt (apparatus_models 1). Open: the launcher should rebuild a cached scene when the tiles or these settings change (it only checks that scene.xml exists). Scores are not affected: the eval builds its own apparatus (solid floor plates and wall boxes from the current CAD), and training does not contain the apparatus.
- 2026-11-29, robot check (read-only, user asked): PC2's start ritual (x2-pad-autopair.service -> deploy/acp/robot/ritual_start_x2perception.sh) uses models/student.onnx (md5 = fine_w3's), X2P_CAM_MOUNT default waist, camera offsets -2.0 / 0.0 deg, the released ACP in models/acp; nothing of ours was running.

## 2026-11-29: real X2, waist student: the robot dropped limp and snapped back to the pose, twice (battery pulled)
User: "after initial soft set to standing pose, it damped to the floor while i am holding and then suddenly jumped to default
model pose again"; "happened again ... i had to pull the battery quickly". **Evidence** (black box run_20261129_090253, copies in
~/x2_robot_logs): the control node's 50 Hz loop stalled for 2.37 s at 10.9 s and 1.35 s at 74.0 s (step compute normal before and
after: the stall is between steps). The C++ relay goes limp after 0.2 s without commands (by design); when the node woke it went
on in STAND at full gains with no ramp: ankle 11.8 rad/s, tilt 16 deg, knee 92 Nm. The slow-step guard needs 5 slow steps in a
row, so one long stall never trips it. **Not new:** every run of 2026-11-20 has stalls about every 63-64 s (0.2-0.3 s then,
1.2-1.5 s in the first run of that day); the relay log of that day has five "limp" lines. **Reproduced without the robot moving:**
dry run (--no-publish, MC holding the robot, run_20261129_091227): stalls of 0.5-2.0 s at 29, 89, 158, 214, 278, 346 s, with the
node only in DAMP (step 2 ms, policy not running). **Ruled out so far:** the policy compute; the black-box writer (own thread);
the new face-screen height colouring (1.4 ms per frame, 1.6 updates / s); memory (12 GB free idle); the vendor's atop recorder
(restarts every 58.8 s, the stalls drift against it by 16-40 s). **Inconclusive:** with the face display and camera recorder
stopped there was no stall for 78 s, but the last one before was already 110 s earlier. Timing baseline unchanged from the good
run (step p50 12 ms, p99 27 ms). **Open (owner coordinator, robot time needs the user's OK):** bisect in dry run (face display,
recorder, student, depth publisher off one at a time, 3 min each); then (a) the node must come back through the soft assist after
any stall, never straight to full gains, (b) decide the relay's behaviour when commands stop (limp at 0.2 s today), (c) remove
the cause of the stall. **Rule:** no live launch on the robot until (a) is in and tested in sim.
- 2026-11-29, ROOT CAUSE of the robot's control-loop stalls: the system clock on PC2 is stepped backward by 0.5-2.4 s about every 64 s. Two vendor time services fight: `chronyd` (NTP over the internet; journal: "Selected source ... (ntp.ubuntu.com)", "System clock wrong by -1.164268 seconds", "System clock was stepped by -1.164268 seconds"; 64 s = its poll interval) and `phc2sys -s /dev/ptp2 -c CLOCK_REALTIME` (the robot's internal PTP time via ptp4l on develop0), which pulls the clock forward again ("clockcheck: clock jumped backward"). The robot's internal time runs 1-2 s ahead of internet time. Our 50 Hz node timer follows the system clock (rclpy default), so each backward step delays the next tick by the step; the C++ relay (own timing) goes limp after 0.2 s. On 2026-11-20 the steps were 0.2-0.3 s (unnoticed). The system monitor (vmstat) lost the same seconds. Fixes: node timer on a steady clock (ours); stay limp after any limp (user rule); the clock fight itself is the vendor's configuration - with the robot off the internet chronyd has no source (not verified).
- 2026-11-29, FIX VERIFIED on PC2 in dry run (run_20261129_093534, 112 s, node observe-only, MC holding the robot): with the node's timers on the steady clock the system clock was stepped twice (-1.303 s at 09:35:44, -1.292 s at 09:36:49, chronyd) and the control loop's largest tick gap was 59 ms (8 gaps over 40 ms, none over 100 ms); before the fix the same steps gave gaps of 0.5-2.4 s. The stay-limp latch was tested in sim only (node frozen 1.07 s -> limp, stays limp). Installed on PC2: deploy/hiking/hiking_deploy/node.py (backup ~/x2p_backup_20261129_093522). Not yet run live.

## 2026-11-29: live X2 walk (waist student fine_w3 + released ACP 23,000): the robot does not step over 4x4s
User: "it definitely didn't try to step on any of the 4x4s unless it got bumped into them. figure out why". Run
run_20261129_094107 (269 s, 86 s of walking at 0.3-0.5 m/s; logs and videos in ~/x2_robot_logs/pc2_20261129_live_094107; synced
view ~/x2_robot_logs/review/live_094107_synced.mp4, tool synced_view.py there). **Evidence so far:** (1) perception sees the beam:
at 172.2 s the waist camera shows a timber lying diagonally and the planner's scan has a diagonal ridge of 10-15 cm at the same
place (one frame inspected by eye; a ridge detector finds a raised strip 0.1-0.6 m ahead in 13 s of the run). (2) The planner's
contact targets sit just before and ON the ridge in that frame, not beyond it. (3) The legs do not lift more: knee bend at the
top of the swing is 0.74 rad (9 swings) with a strip 0.1-0.3 m ahead against 0.99 rad (49 swings) on clear floor. So the policy
does not react to the beam; the map is not the missing piece in the inspected case. **Not established:** why. Candidates: the
released pair is the old 23,000 model; the beam was met diagonally; the map shows 10-15 cm for an 8.9 cm timber; real-vs-sim gap
in the scan's floor level. **Open (owner coordinator, no robot needed):** replay the recorded scans and proprioception through
the released planner and the fork's planner offline and compare the chosen contacts and commanded knee lift; the same approach
in the gamepad sim with a diagonal 4x4.
- 2026-11-29, CORRECTION of the entry above ("the policy does not react to the beam"): that came from a diluted measure (all frames with any raised strip ahead). Per actual crossing (strip ahead, then behind within 3.5 s; ~/x2_robot_logs/review/beam_metrics.py and the crossing script in the session): the real robot made 7 crossings; commanded knee bend reached 1.5-2.0 rad on at least one leg in 5 of them (L / R: 1.77 / 1.58, 1.83 / 1.07, 1.21 / 1.28, 0.97 / 1.62, 1.50 / 1.98, 1.65 / 1.17) and stayed low in one (0.75 / 0.46 at 157.7 s). Sim, same model and student, 4x4 square-on at 0.5 m/s (one crossing): 1.65 / 1.64, 91 % of forward contact targets beyond the beam, crossed without a stumble. The inputs match sim: floor level in the scans -0.666 m (real) vs -0.672 m (sim), beam 11 cm vs 9 cm in the map, scan age 39 vs 31 ms. So: not an old chest-camera model and not a blind map; on the robot the second leg often lifts less than in sim and one crossing had no lift. Not established: whether the lifts come before or after the foot touches the beam (no foot contact signal in the black box), and the diagonal approach in sim (that sim run did not leave the stand-up). Measured knee follows the command (median error 0.06 rad).
- 2026-11-29, timing of the lifts (user: "only after bumping into them. not a single lift before hitting them"): the logs agree. Sim: the knee lift (command over 1.0 rad) starts when the beam is 0.3-0.4 m ahead. Real robot, 7 crossings: one like that (137.9 s); one with no lift (157.7 s); in the other five the lift starts 1.6-2.5 s after the beam was first 0.2-0.3 m ahead (at 0.5 m/s the robot reaches it in about 0.5 s), with the beam then at 0.1 m or no longer in the scan as a strip. So on the robot the model mostly walks up to the beam, stays against it, then lifts. Inputs at a glance match sim (floor level, beam height, scan age), so the difference at 0.3-0.4 m is not yet explained. Open (owner coordinator): frame-by-frame scans in the 2 s before each real lift against the sim's; offline replay of the recorded inputs through the planner.

## 2026-11-29 Real X2: slab test, robot audit, recorder (coordinator)
- Static check (robot in STAND, concrete block of the 2026-11-27 check, 1 ft in front of the toe tip): planner scan shows it at the 0.5 m row (expected near edge 0.44 m), 9-10 cm high (true 7.5-8), three centre columns; flat again after removal. Distance and height of the map are right standing still.
- Walk at the block (black box run_20261129_094107, t0 = 4918.8 s; copy in ~/x2_robot_logs/slab_walk): the map tracks it in to 0.1 m but only two cells wide and on the right (y -0.2..0.0); the tracker scan shows the same. Planner: right foot landings stay short of it, left foot is sent past along y = +0.1 where the map shows floor. No raised swing. Replaying the recorded inputs on the desktop reproduces the robot's planner outputs exactly (max diff 0.000 m); the s3_v6 31,000 and fork 34,500 planners plan nearly the same on these inputs. Correction: "landings at floor height" is not evidence of anything (a step-over lands on the floor; the tracker makes the swing) - user.
- Open (owner coordinator, next walk): was the block really on the right, or does the map lose its left part while walking? Needs the waist colour + depth recording of a walk (recorder below).
- Audit of PC2 (read-only): control code, relay source and binary (built 2026-11-20 07:53 from the current source), start script and student (fine_w3, waist) match the desktop. The planner + tracker on the robot are still s3_v2 23,000 of 2026-11-20 (= release/ckpt/acp, also the sim's default); nothing newer was ever installed. Missed in the first audit: the recorder's colour stream was still called "chest" (I searched for "chest_depth" only); renamed waist_colour.
- Installed 2026-11-29 ~10:35 robot time (files only, nothing restarted; backup ~/x2p_backup_20261128_183452): face display without the student map, cam_record.py with depth frames and walk-triggered segments (start on WALK with 3 s pre-roll, closed 30 s after the last WALK, one finished folder per walk; tested on the desktop with synthetic frames only), pad.py, flat_depth.py. Not installed: acp_deploy/node.py without the fine-map file writer (needs sim + dry run first, RULES 4).

## 2026-11-29 Real X2 trips on 4x4s: the tracker does not use its height map (coordinator; user's diagnosis: "blind perception but using proprioception")
Evidence (walk recorded with colour + depth, ~/x2_robot_logs/run_20261129_105540, black box run_20261129_105540, pair on the robot = s3_v2 23,000 = release/ckpt/acp):
- Perception is right: the planner and tracker maps draw the 4x4 as a crisp one-cell line, 9-10 cm, at the place and angle seen in the waist colour and depth frames, from 0.8 m in (sheet_A.jpg, sheet_B.jpg).
- The planner is right: landings on the floor beyond the beam for both feet.
- The tracker's recorded actions are reproduced exactly on the desktop (max diff 0.0000). Erasing the beam from the tracker's map, or from both maps with the planner re-run, changes the commanded knee / hip targets through the whole approach by about 0.01 rad: the 1.6 rad knee lift is commanded identically with no beam in the inputs. So the lift is a reaction to the bump felt through the joints, not to the map.
- Sensitivity of the tracker on flat walking frames (mean / largest change of a leg target): 9 cm beam added to its map at 0.3 m 0.005 / 0.012 rad; 15 cm step-up 0.025 / 0.081; planned landings 10 cm higher 0.004 / 0.015; landings 0.2 m further 0.012 / 0.056; one knee angle reading 0.2 rad more 0.025 / 0.069. The map and the landing height barely move the legs.
- Corrections of my own earlier statements the same day: "the map smears the beam" (wrong: black box read without pictures), "the planner lands on the beam" (wrong), "right foot late" (the trailing foot lifting with the beam under the pelvis is the normal order).
Open (owner coordinator): the same counterfactual on sim rollouts of this pair and on the fork 34,500 tracker (its tracker.onnx is not exported on the desktop; actor.npz is) - if the sim lift is also unchanged by erasing the beam, training lets the policy get away with kicking low obstacles (soft contact, no toe-stub cost) and the fix is in training: penalise foot / shin contact with obstacle sides, terminate on stubs, and check the scan actually reaches the actor. Next node session; nothing in the deploy stack fixes this.

## 2026-11-29 (later) CORRECTION: the pair does use its maps; map latency is the leading suspect for the real 4x4 trips
- Withdrawn: "the tracker does not use its height map" (entry above). The single-frame erase test kept the recorded joint / action history and was not a valid test. User, watching the sim close-up: "feet didn't touch the beam and rised before".
- Sim, eval ladder acp_log_L2 (4x4 at 20 deg), pair of the robot (release/ckpt/acp), 6 walks each, clean walks / contact penalty (~/x2_robot_logs/sim_beam_compare_20261129): true maps 3 / 0.20; chest student fine_v3 4 / 0.47; waist student fine_w3 3 / 0.25; waist + D435 noise 2 / 0.44; tracker map flat 0 / 0.92; planner map flat 0 / 2.10; both flat 0 / 2.18 (new modes ACPD_MODE=flat / flat_plan / flat_track in eval/adapters/acp_depth.py). So both maps matter and the students are equal within the sample.
- Kinematics of seed 1000 (waist student): the leading foot starts its lift with the toe 0.20 m before the beam (beam 0.30 m ahead of the pelvis), is above 9 cm with the toe still 0.10 m short, passes at 15-17 cm; the trailing foot grazes the top edge by ~1 cm (the logged 180 N strike). Margins are about 0.1 m / 0.2 s at 0.5 m/s.
- True maps delivered late (new ACPD_DELAY_STEPS, 20 ms each): 0 ms 3 clean / 0.20; 60 ms 1 / 0.69; 100 ms 0 / 0.77; 160 ms 0 / 1.08; 240 ms 0 / 1.44. All walks still finish: the sim robot kicks the beam and recovers, as the real one does.
- Real walk: lead-foot lift is commanded with the beam 0.2-0.3 m ahead of the pelvis in the map, i.e. at most ~0.1 s later than sim, and the measured hip lags its target (-0.70 vs -1.54 rad at the peak).
Open (owner coordinator, 2026-11-29/30): measure the real map latency end to end (camera exposure -> /x2_acp/depth -> student -> scans used; the black box's scan_age_ms of 30-40 ms covers only the last part) from the recorded depth frames against the joint log (the robot's own feet are in view); then (a) cut it in the deploy path, (b) compensate in the deploy code by shifting the maps forward by speed x latency (test in sim with ACPD_DELAY_STEPS first), (c) train with map latency randomised. Six walks per condition is a small sample: repeat the delay sweep with 30.

## 2026-11-29 Students compared on identical walks; real camera delay measured (coordinator)
- Students as map makers (user: "run some tests on both students giving them depth feed of terrain in front and compare the height map results"): new ACPD_MODE=shadow (true maps drive the walk, the student runs beside it on its own camera; eval/adapters/acp_depth.py). 9 walks each (4x4 log, stairs up, stairs down; ~/x2_robot_logs/student_compare_20261129). Planner-map error, flat cells / obstacle cells ahead / near the feet (cm): chest fine_v3 0.63 / 1.29 / 1.47; waist fine_w3 0.50 / 1.41 / 1.56; waist fine_x1 0.47 / 1.53 / 1.58; with D435 noise 0.62 / 1.17 / 1.52, 0.45 / 1.23 / 1.34, 0.43 / 1.23 / 1.26. All three see the 4x4 as soon as it enters the map (0.8 m), height 8.3-8.9 cm (true 8.9), 92-97 % of its cells. In sim the students are equivalent.
- On the robot the waist student's map flickers 3-4 x more than in sim (3.0 mm mean step-to-step change, 99th percentile 31 mm, vs 0.8-0.9 mm and 6-10 mm): our noise model is milder than the real camera (or the real body bobs more; not separated).
- Planned landings jump more on the robot (4.2 class flips / s between before / beyond the beam vs 1.2-1.9 in sim); of 11 jumps >= 0.15 m, 8 are reproduced by the body-state change alone, 2 by the map change, 1 unclear.
- Camera delay (user moved the left arm and leg by hand in zero torque; joints logged at 1 kHz by bus_record.py --groups, frames by cam_record.py --idle-s 0; ~/x2_robot_logs/handtest_20261129): image motion against joint speed correlates best with the depth frames 60 ms (arm) and 82 ms (leg) late, colour 48 / 56 ms; the correlation peaks are broad (0.60 at 60 ms vs 0.56 at 0), so +-30 ms. An onset-based estimate gave 140-170 ms with quartiles 94-292 ms and is not trusted (the limb starts outside the view). With the 30-40 ms from frame arrival to use in the policy (black box scan_age_ms): about 90-120 ms from the world to the policy's maps, the range where sim crossings of the 4x4 turned into strikes (60 ms 1 / 6 clean, 100 ms 0 / 6).
Open (owner coordinator): a sharper delay measurement (a marker with a hard edge crossing the view, or the D435's own frame timestamps); a sim test of forward-shifting the maps by speed x delay in the deploy path; map delay in training.

## 2026-11-29 A nose on the 4x4 does not make the sim robot trip (user's idea, tested in the eval sim)
New diagnosis course acp_lognose_L1/2/3 (eval/ladder_synth.py lognose, outside the standard ladder): the log_L2 course with a 2 cm plate flush with the beam top overhanging both sides by 1.5 / 2.5 / 4.0 cm. Robot's pair, true maps, 12 walks each (~/x2_robot_logs/sim_nose_20261129): walks with a strike on the 4x4 at 0 ms map delay: plain 5, nose 1.5 cm 5, 2.5 cm 6, 4.0 cm 7; at 100 ms delay 11, 12, 12, 12. Every walk finished in every condition (96 of 96); the largest pelvis jolt rose from 0.17-0.20 m/s (plain) to 0.27-0.29 m/s (nosed). So the nose adds a few strikes and slightly harder ones but no falls: the sim robot still recovers from every strike, as on the plain beam. Map delay changes the strike count far more than the nose does. Not checked: whether a toe can geometrically get under a 2 cm lip with the eval's foot shapes; a thicker or lower lip, higher face friction, or the training simulator (different contact model). Open: what makes a strike cost the sim robot what it costs the real one.

## 2026-11-30 Making a sim strike cost what a real one costs: only an explicit strike perturbation does it (strike-realism agent)
- Real target, 15 crossings of a 4x4 in three sessions of 2026-11-29 (knee-lift clusters; struck and clean cannot be separated without a foot contact signal): peak body tilt median 8.5 deg (IQR 6.8-11.9), max 18.4; tilt rate median 114, max 215 deg/s; 6 of 15 reach 10 deg, 2 reach 15 deg; 4 of 15 take 1.6-3.8 s with 3-9 lifts; no falls. The two big trips pitch forward 15-18 deg. The real robot is also noisier on flat ground (tilt p95 5.1 deg vs 1.1-1.4 in sim).
- Sim today, plain 4x4, maps 100 ms late (23 of 24 walks struck): tilt median 4.1, max 5.5 deg; rate 60, max 78 deg/s; nothing reaches 10 deg. The gap is the tail, which sim does not have.
- Passive tricks do not close it (12 walks each, 100 ms): nose with the stairs' board (3.5 cm thick, 3 cm overhang) max 5.4 deg; face friction 2-4, stiff contact, condim 6: max 5.3-5.5 deg (stiff contact doubles the peak force with no change in consequence); a box toe cap: max 4.1-4.2 deg (but more walks strike: 5 -> 11 of 12 at 0 ms). Reason: most sim strikes are grazes of the top edge by a foot that is already rising; nothing on the face stops it.
- Strike perturbation (new, eval/strike_phys.py, STRIKE_PERT=c,fmax,tmin,tmax, default off): when a swing foot moves into a rising face at > 0.15 m/s, not descending, at least 1.2 cm below the top, the foot is held by a viscous force -c v capped at fmax for a random time; never on a stance foot, a landing on top or a top-edge graze; one per swing. Fit 600 N s/m, 300 N, 0.08-0.44 s: on fired walks tilt median 8.4 (IQR 6.3-9.2), max 18.8 deg, re-lifts 3 of 13, no falls at 100 ms: matches the real tilt distribution; rate and jolt medians stay below real. Stronger caps produce falls the real robot did not show.
- Stairs: the pair scuffs risers on every stair walk (about 4 qualifying face strikes per walk), so the same perturbation on risers wrecks stair climbing (8 / 12 and 11 / 12 success, tilt to 68 deg). With STRIKE_PERT_CLS=4x4 stairs are untouched. Whether the real robot scuffs risers like this is not known.
- Also found: the eval's foot is 13 spheres; training adds a 22 x 13 cm foot box that the eval does not have.
- Recommendation: eval with the fit on 4x4s only; in training apply it from the zones.py strike event through per-world xfrc_applied on the foot, randomised (c 400-800, fmax 200-400, T 0.05-0.45 s, on 30-50 % of strikes), beams / logs / boxes first, risers mild or not at all. Not implemented in training; not tested in MuJoCo Warp. Samples are small (15 real crossings, 9-13 fired strikes per fit). Files: ~/x2_robot_logs/sim_strike_20261129.

## 2026-11-30 Delay-trained waist student fine_y1: clean 4x4 crossings under camera delay go from 1 of 12 to 8-11 of 12 (sim)
Student agent, desktop, same seeds, robot-like camera (measured mount -2 / 0 deg known +-2 / 1, hidden error +-1 cm / 1.5 deg / FOV 1 deg), D435 noise. fine_y1 = trained to output the current maps from depth 60-120 ms old, small camera randomisation; the old wide tilt spread dropped (it had been GIVEN to the student in cam_T, a known pose; old sets cut to episodes within +-3 / +-2 deg: 836 of 4,886 kept, plus 1,628 new episodes).
- 4x4 log course acp_log_L2, robot's pair (release), 12 walks, clean walks at camera delay 0 / 80 / 120 ms: fine_x2 5 / 1 / 1, fine_y1 10 / 8 / 11; walks with a 4x4 strike 7 / 11 / 11 -> 2 / 4 / 1.
- Map error on obstacle cells ahead (cm) at 0 / 80 / 120 ms: 1.5 / 3.2 / 4.2 -> 2.3 / 1.3 / 1.5; flat cells 0.7 / 1.1 / 1.3 -> 0.16 / 0.13 / 0.14. fine_y1 is slightly worse at zero delay, which the robot never has.
- Apparatus 50 with pair s3_v6f 34,500: clean depth 46 -> 50, noise 49 -> 49, noise + delay 47 -> 46; robot's pair, noise + delay 46 -> 43 (not significant: 6 vs 3 discordant seeds).
- Found on the way: the s3_v6f 34,500 pair (start of all 8 node variants) strikes the 20-deg log in 12 of 12 walks even on true maps; the older release pair does not. Asked the ACP agent to confirm and to score release s3_v2 23,000 as a baseline.
Next: fine_y2 (second DAgger round) and fine_w3 scorecard, then the recommendation. ONNX: ~/acp_robot_candidates/student_fine_y1/student.onnx (sha256 file beside it).
- 2026-11-30 01:25 (student agent, update to the fine_y1 entry): mixed. Apparatus 50, ROBOT's pair, noise + 60-120 ms delay: fine_w3 (on the robot) 48, fine_x2 46, fine_y1 43, fine_y2 42 (fine_y1 vs fine_w3: 7 seeds only w3 succeeds, 2 only y1; falls on 4x4s and stairs). With pair 34,500 the students are level (46-50). 4x4 log course, robot's pair, clean of 12 at 0 / 80 / 120 ms: fine_w3 2 / 1 / 0, fine_y1 10 / 8 / 11. So the delay-trained student crosses the 4x4 far more cleanly and maps better under delay, but falls more on the full apparatus with the robot's pair. Suspected cause (untested): all its DAgger data came from pair 34,500. fine_y2 is effectively fine_y1 (its "best" checkpoint was epoch 3, a noisy validation pick; the trainer now also keeps the last epoch). Running: 100 more apparatus seeds (w3 vs y1, robot's pair) and DAgger data with fine_y1 on the robot's pair -> fine_y3.
- 2026-11-30 04:10 (student agent): fine_y3_last = fine_y1 continued 200 epochs with DAgger data from the ROBOT's pair added. fine_w3 (on the robot) -> fine_y3_last: apparatus 50 with 34,500 clean 47 -> 49, noisy 49 -> 49, noisy + delay 49 -> 49; robot's pair noisy + delay 48 -> 47. acp_log_L2 with the robot's pair, clean of 12 at 0 / 80 / 120 ms: 2 / 1 / 0 -> 9 / 8 / 6. Obstacle-map error ahead 1.5 / 3.2 / 4.2 -> 2.3 / 1.3 / 1.6 cm. 50-seed apparatus numbers are noisy (the same run's epoch-56 checkpoint scored 40 / 50; fine_y1 vs fine_w3 on 150 seeds 128 vs 136, not significant): 100 confirmation seeds running. File ~/acp_robot_candidates/student_fine_y3_last/student.onnx (sha256 3d0d21c5...). Round-3 collection was OOM-killed twice by its own cap (2.5 GB per worker with the robot's pair); ran with 12 workers, ~1 h lost.

## 2026-11-30 Why the eval's 4x4 clean share is lower than training's (ACP track; user: "check why eval is different and showing low numbers than training")
Same checkpoint s3_v6f 34,500. Training: s3_v6z4 stage-0 window 34,501-34,650 (36,000 envs, curriculum levels mean ~8.9 of 9 on these
families). Eval: 126 extended_v5 routes on the 8-GPU node (18 per family, levels 0-9 equally), perfect maps, graded by
models/acp/zone_eval.py, which replays the walks through the training's own zone code (acp/zones.py) with foot forces from MuJoCo
inverse dynamics. Clean share of crossings:

| family | training | eval as scored | eval, strikes = the eval's own side-hit events | eval at level 9 only (events) | eval + training foot box |
|---|---|---|---|---|---|
| single beams | 0.66 | 0.40 (0.70 strikes / crossing) | 0.58 (0.38) | 0.79 (n 19) | 0.42 (0.36) |
| beam fields | 0.68 | 0.26 (0.90) | 0.48 (0.43) | 0.30 (n 13) | 0.34 (0.88) |
| beam pile | 0.52 | 0.41 (0.50) | 0.52 (0.29) | 0.52 (n 32) | - |
| log corridors | 0.47 | 0.23 (0.98) | 0.42 (0.55) | 0.41 (n 24) | - |

- **Strike detector, eval side (the biggest part, +11 to +22 points):** the forces zone_eval reconstructs from the 50 Hz walk record
  (inverse dynamics, accelerations by finite differences) give about twice the strikes of the eval's own contact events (foot_side,
  measured in the simulation step) on the same walks. On the 4x4 log course the two agreed (47 / 55 events matched, 1 extra), on the
  route families they do not: the estimate is noisy at touchdowns near faces. This is the eval's (zone_eval's) error, not the policy's.
- **Level mix (+0 to +20 points, single beams most):** training runs near the top level (curriculum), the eval weights all levels equally;
  single beams at level 9 are 0.79 clean in the eval vs 0.58 over all levels. Not a mistake on either side, but the two numbers measure
  different terrain mixes. Training per-level clean shares need a fixed-level rollout on a GPU (all 8 are training; not done).
- **Foot geometry (small, inconclusive):** the training robot has a 22 x 13 cm terrain foot box the eval robot lacks; adding it to the
  eval (kit-only switch X2_TRAIN_FOOT=1) changed single beams 0.40 -> 0.42, beam fields 0.26 -> 0.34 (inverse forces, new walks, more
  crossings counted). Not the main cause.
- **Terrain geometry (not measured, likely):** training sees the 4x4s through the 40 mm course raster as a physics heightfield (a 9 cm
  beam becomes a 2-3 cell ramp, the "face" is a 4 cm slope), the eval builds them as solid boxes with vertical faces. A crisp face stubs
  a toe that a ramp lets slide; this would make the eval lower for the same steps. Worth a direct test (eval a 4x4 tile as raster vs box).
- Same in both: crossing and grade definitions (one code), so counting is not the cause. Training is otherwise HARDER (DR noise, pushes,
  friction 0.3-1.2, relay gaps), which would push the other way.
**Do:** grade eval crossings with the eval's own contact events (zone_eval ZE_STRIKES=events, added; make it the default for cards),
report the eval by level beside the all-level number, log training clean per level, and test raster vs box 4x4s in the eval.
Detail: /mnt/filesystem-g4/tracks/acp/eval_g8/gap_34500/ (events_type.json, inverse_level.json, events_level.json, footbox_zone.json).

## 2026-11-30 Training 4x4s were mostly ramps, not solid beams (ACP agent, from the import data; probable main cause of the real kicks)
With SOLID_BOXES=1 a tile's boxes become per-world solid boxes and are lowered out of the physics heightfield, but the 2026-11-28 import log (data/import_solid_boxes_20261128.log) says "tiles left as they are (source does not match the placed raster): single_beams: 7, beam_fields: 3". Tiles with solid beams: ext_single_beams 63 of 278 (only L0-L2; all of L3-L9 missing), ext_beam_fields 159 of 243 (L7-L9 missing), ext_beam_pile 480 / 480, ext_log_corridors 102 / 102, logs 240 / 240 (prop boxes). On ext5c_single_beams_L9_v0_r13 the physics heightfield along the route reads 0.0, 0.0, 0.0, 0.15, 0.15 m in 4 cm cells: the beam is a heightfield column whose face is a one-cell ramp of triangles. The curriculum trains these families near the top level (mean ~8.9), so single beams trained almost only on ramp beams, beam fields mostly. The eval and the real course have vertical faces: a low toe slides up the training beam and stubs the real one. Also part of the eval-vs-training gap.
Done: corrected import being prepared into new files (running jobs untouched); after validation, G0, ds8, dsz2, d85 and r23 switch to it at their next checkpoint, dp1 / dw8 / ds1 stay on the old data as controls (decision without the user, logged in STATUS).

## 2026-11-29 Corrected solid-obstacle data v5s (ACP)
- Evidence: tools/audit_solid.py, data/solid_audit_v5_v5s.md. In v5 these 4x4 tiles had obstacles only in the height field (no solid box): ext_single_beams 215/278, ext_beam_fields 84/243. In v5s both are 0. Beam pile, log corridors and logs were already 0. Cause: 10 old beam tiles failed the import's match test against the current terrain sources (0.92-0.98 against a 0.985 threshold), so they stayed height-field columns.
- Fix: import_extended_v5.py re-stamps those tiles from the source. STRICT_SOLID makes the import fail and rename its outputs .REJECTED if any 4x4 family keeps a height-field obstacle. Same 7,833 tiles; the scan changed only in the 10 re-stamped tiles (0.08 % of cells).
- Open:
  - Other families are still height-field: wedges, wedge field, real stairs 548/984, gauntlet, street front, loose debris, stairs 82/657, homes, slopes. Making them solid needs terrain-park primitives (docs/CLEANUP_CANDIDATES.md).
  - The controlled solid vs height-field eval is inconclusive so far: acp_log_L2, 24 walks, clean walks height-field vs solid were release 6 vs 9 and s3_v6z4 35,500 9 vs 6, but the eval's height field is 2 cm against training's 4 cm. A re-run at 4 cm has been asked for.

## 2026-11-30 Training's 4x4s were height-field ramps on most single-beam and top beam-field tiles; fixed in data v5s (ACP, 8-GPU node)
- **What:** tools/import_extended_v5.py made tile boxes solid per-world boxes only when the placed raster patch matched today's terrain
  source to 98.5 %; 7 single_beams (L3-L9) and 3 beam_fields (L7-L9) source tiles matched only 92-98 % and were left "as they are"
  (data/import_solid_boxes_20261128.log), i.e. their 4x4s were columns of the 4 cm physics height field. Tiles affected:
  ext_single_beams 215 / 278, ext_beam_fields 84 / 243 - the levels the curriculum trains at (mean ~8.9).
- **Numbers, eval sim, true maps, 24 walks, strikes from the eval contact events, solid box vs 4 cm height field (training's
  resolution), clean / low quality / failed share of crossings and strikes per crossing:**

| course | release 23,000 solid | release 4 cm field | s3_v6z4 35,500 solid | s3_v6z4 4 cm field |
|---|---|---|---|---|
| acp_log_L1 (5 cm beam, square) | 0.21 / 0.79 / 0 (0.77) | 0.86 / 0.14 / 0 (0.14) | 0.60 / 0.40 / 0 (0.44) | 0.98 / 0.02 / 0 (0.01) |
| acp_log_L2 (8.9 cm, 20 deg) | 0.63 / 0.38 / 0 (0.33) | 0.58 / 0.42 / 0 (0.42) | 0.76 / 0.24 / 0 (0.31) | 0.73 / 0.27 / 0 (0.27) |

  On the low beam the height field hides most strikes (0.77 -> 0.14, 0.44 -> 0.01): a toe that would stub a solid 5 cm beam slides
  up the 4 cm ramp. So training on those tiles taught nothing about striking low beams. On the 8.9 cm beam the two are close.
- **Done:** data v5s (re-stamped from the source; scan raster changed only in those 10 tiles, 0.08 % of cells); audit
  tools/audit_solid.py (data/solid_audit_v5_v5s.md: both families 0 height-field-only tiles in v5s); the import now fails if any 4x4
  family keeps a height-field obstacle (tested: without the re-stamp it fails with the tile list). Runs switch to v5s at their next
  checkpoint (s3_v6z4, s3_z4_r23, ds8, dw8, d85; controls dp1, ds1 on v5).
- **Open:** other families still have height-field-only obstacles (wedges, wedge field, real stairs, gauntlet, street front, loose
  debris, stairs, homes; docs/CLEANUP_CANDIDATES.md) - needs primitives from terrain-park's tile export.

## 2026-11-29 The desktop sim's 4x4s were height-field ridges (deploy/hiking/sim)
- Evidence: make_scene.py drew every 4x4 already in the tile raster (box_in_raster) as a visual-only wooden box over a 2 cm height-field ridge; the same artifact as training's (see v5s above). The user found the sim bumping beams but too forgiving.
- Fix (default on): solidify_beams() lowers each 4x4's raster cells (footprint + 1 cell) to the floor around it and adds a solid box (beam_solid_*, group 5, seen by the depth camera). Checked on park_all: 74 solid 4x4s, terrain under every one below its bottom, no ridge left beside any (0 cells > 1 cm). Old scene kept as scenes/_hfield_beams_park_all_20261129.
- Also added to the sim: the training's strike perturbation (bridge_run.py, p 0.4, c 400-800, cap 200-400 N, 0.05-0.45 s, swing foot into a 4x4 side; logged per strike in bridge.log) and 80 ms camera delay (acp_depth_pub --latency-ms; it was 0).
- Open: the apparatus 4x4s are the CAD meshes (solid) but the strike perturbation does not act on them yet; the other height-field families (stairs, wedges, ...) are still ridges in the sim as in training.

## 2026-11-30 The overnight 8-GPU night trained on mostly non-solid 4x4s although the solid fix existed
- Evidence: the SOLID_BOXES import skipped 10 beam layouts (match 0.92-0.98 against its 0.985 threshold) with one log line, no error; they cover 215/278 single-beam and 84/243 beam-field tiles. The runs were launched without auditing the import output (coordinator's miss).
- Done: import fails loudly (STRICT_SOLID, outputs renamed .REJECTED); tools/audit_solid.py per family; v5s audited 0 for the 4x4 families.
- Rule from now on (agentic/docs/RUNBOOK.md): no training starts on new or changed terrain data until audit_solid.py has run on it and its table is in STATUS.md.

## 2026-11-30 Eval defect: acp_log_L1 maps a 5 cm beam but simulates an 8.9 cm box
- Evidence: eval/phys_floor.py always builds 4x4s at 0.089 m; the L1 course grid has 5 cm. Robot plans for 5 cm, meets 8.9 cm. Every "5 cm beam" number quoted 2026-11-29/30 (release 21 % vs s3_v6z4 60 % clean) is from this broken course; use the square-on 8.9 cm and L2 numbers.
- New 4x4 card (models/acp/card_4x4.py, perfect maps, solid 8.9 cm, 24 walks): release square-on 0.92 clean, toe over top p50 3.5 cm, swing starts 7.5 cm before the face; s3_v6z4 0.81 clean, toe over top p50 11.5 cm, swing starts 3.5 cm before. Both lift within 2-8 cm of the face: the late lift seen on the real robot is in the pairs themselves.
- Open: fix L1 (phys_floor height from the course, or L1 at 8.9 cm) - owner coordinator, next.

## 2026-11-30 Swing plots: the overnight penalties made the lead foot plant at the face and lift straight up
- Evidence: models/acp/swing_plots_20261130/ (80 walks, raw 400 Hz data kept). Square-on solid 8.9 cm 4x4, perfect maps. Lead-foot lift-off before the face p50: release 19.6 cm (0 lead strikes, long flat early swing); all seven overnight pairs 1.4-6.7 cm (6-18 lead strikes in 10 walks: the toe scrapes the face 2-7 cm up while rising, then clears the top by 3-11 cm).
- Reading: the zone charges only a RISING swing foot near the face, never a planted one, so the pairs learned to step up to the face and lift vertically. The penalty design backfired; it did not teach an early lift.
- Contradiction to resolve: in sim the release lifts 20 cm early, but on the real robot (2026-11-30 walk, angled loose 4x4) it never lifted high. Next: release swing plot at 80-120 ms map delay and on the 20-deg course, from the same tooling.

## 2026-11-30 10-beam sim drive (release, perfect maps): both feet hit the face on almost every beam; the chart test approached at half the speed
- Evidence: models/acp/sim_drive_beams10_20261130/ (beams10_summary.txt, side_renders/, 1 ms recording). First foot hit 7/10 (on 4 beams it shuffled ~45-50 cm along the floor and jammed into the face at floor level), second foot 9/10 (toe pushed the face at 2-2.6 cm, then lifted from 4-6 cm before it). User confirmed on beam 6 by eye.
- The earlier chart test (eval sim, 0 first-foot hits) walked at 0.33-0.36 m/s near the beam; the deploy sim walks 0.60-0.67 m/s with the same unit goal. The real robot approached at ~0.5 m/s on 2026-11-30. Open: why the eval walks half as fast (goal / waypoint handling); every bump number from the eval may be optimistic for the robot's pace. Owner coordinator, next.

## 2026-11-30 Both feet walk into the 4x4 and rest against it before the first real swing (release, deploy sim, 10 solid beams)
- Evidence: models/acp/sim_drive_beams10_20261130/run2 (1 ms recording), user's visual review of the same run. Beam 5: left toe hits the face head-on at 25.85 s (toe ~2 cm up, heel ~6 cm, propped on the face, 2 cm behind the face line) and stays 0.3 s; right foot hits at 26.05 s; only at 26.15 s does the left foot lift over (peak 16 cm); right lifts at 26.57 s. Both feet hit on 7 of 10 beams, one foot on 2, clean on 1.
- Meaning (user): "there is no point reviewing how good the swing is... in the real world we cannot let the feet bump into the block first, because then they are too close and will cause trips when trying to rise the swing".
- Why training allowed it: the zone charges only a rising swing foot and the strike penalty only a swinging foot; a foot that walks into the face and rests against it counts as stance and was never penalised.
- Next (before any training): eval measures, both feet: (1) any face contact before the crossing swing, (2) toe-to-face distance of the last stance before crossing; scored at the deploy sim pace (0.6 m/s, the eval walks 0.35). Training then: penalty on face contact in stance / low swing, reward for the last stance 15-25 cm back, then clearance.

## 2026-11-30 WITHDRAWN: the eval-based swing findings of today
- Withdrawn: "release lead foot lifts 19.6 cm early, 0 lead-foot strikes", "the foot that crosses first is clean", the 8-pair swing plots' lift-off numbers, and all eval clean shares quoted as robot-relevant. They come from the eval sim, which walks at 0.33-0.36 m/s; the deploy sim and the robot walk 0.5-0.67 m/s, and there both feet run into the face (release: both feet on 7 of 10 beams, closest stance toe 0.6-3.1 cm from the face on 8 of 10). Charts must show the approach (from both feet 15+ cm short of the face to both beyond): models/acp/sim_drive_beams10_20261130/plot_approach.py.

## 2026-11-30 The approach/swing charts of today are inaccurate (user review against the side renders)
- What was wrong: every chart (swing_plots_20261130, beams10_swings, beams10_approach v1) tracked ONE point per foot - the bottom of the front-most sole collision sphere - not the real toe tip or the whole foot, on axes that were not equal-scale. A foot landing slanted on the beam edge (beam 1) showed as landing clear; the beam and foot sizes did not match the render (beam 4).
- Status: redrawing with the true sole outline at equal scale, front tip + heel paths, beam-top contacts, window to both feet flat beyond the beam, checked frame-by-frame against side renders before use. The v1 numbers (lift-off and toe-to-face distances, over-top heights) are approximate until then; contact counts come from the physics and stand.
- Also open: the visual foot sinks into the beam; suspected: only small sole spheres collide (no collision on the toe cap / sides). Being measured.

## 2026-11-30 Corrected (true-scale) approach charts, and why the foot sinks into the beam
- Charts: models/acp/sim_drive_beams10_20261130/plot_approach.py (v1 kept), run2/beams10_approach.png, checked against orthographic renders (run2/check_beam1_beam4.png). v1 tracked the bottom of the front sole sphere (2 cm behind and below the real toe) and its "heel" was the upper toe sphere. Release, deploy sim: both feet hit the face on 8 of 10 beams (1, 3-9), trail only on 10, beam 2 clean; beams 4-9 both toes stand within 0.7 cm of the face before lifting; beam 1 the lead foot lands slanted on the far edge (top contact).
- Sinking: (1) the foot collides only through 2 cm spheres (12 under the sole, one at the toe front, one above); the visual shoe sticks out up to 16 mm at the toe and 18.5 mm at the sides with no collision. (2) default soft contact: sphere penetration into the beam median 1.1 mm, p90 8.9 mm, max 15.4 mm. X2_TOE_BOX (eval switch, off) is in neither the deploy sim nor ACP training. Open: a toe/side collision shape matching the shoe in training, eval and sim.

## 2026-11-30 CORRECTION: the eval goal is 1.0 like training and the pad; pace does not explain the eval vs deploy-sim gap
- The "0.80" read from the eval logs was the harness's cmd.vel (unused vmax), not the ACP goal; the eval's goal_now is 1.00 beyond ~0.2 m from the waypoint. Training: 1.0 beyond 0.2 m (+-0.2 noise); pad 1.0: in distribution. Speed on flat (eval, release): goal 1.0 -> 0.66 m/s, 0.8 -> 0.27, 0.6 -> stalls.
- The slow eval approach (0.35 m/s) came from the card course starting only 1.1 m before the beam (still accelerating). With a 3.1 m run-up the eval approaches at 0.63-0.64 m/s and is still 9/10 clean (1 trail hit), while the deploy sim at the same pace had both feet hit on 8/10 beams.
- Open, owner coordinator: which deploy-sim difference causes the bumps - true scans at ~16 Hz (up to ~60 ms stale), the ROS bridge control loop / command delay, foot collision geometry, the start. The deploy sim is the robot's own pipeline, so this is the gap to close. Eval fix: 4x4 courses need a >= 3 m run-up. Scripts: scratchpad goaltest (to be moved into the repo).

## 2026-11-30 MISMATCH: the eval sim does not reproduce the deploy sim (the robot's own pipeline) on 4x4s
- Same pair (release), same solid 8.9 cm beam, perfect maps, same goal length 1.0 and the same 0.63 m/s approach: eval 9/10 walks clean (one trail hit); deploy sim both feet hit on 8/10 (run 2) and 9/10 (run 3) beams, toes standing within 0.7 cm of the face before lifting (models/acp/sim_drive_beams10_20261130/run2, run3, true-scale charts).
- Consequence: every eval 4x4 number used to rank pairs this week is optimistic; training rewards and the eval share the eval's physics/pipeline, so training is optimised against the same optimistic setup.
- Rule (user, 2026-11-30): "make sure the evals use the same approach to match closer to reality". The eval must reproduce the deploy sim before it ranks anything again. Suspects being tested one at a time: map rate/staleness (deploy true scans ~16 Hz, up to ~60 ms old), command path delay and control loop timing (ROS bridge), PD / actuator model, foot collision geometry, start (gantry/assist), run-up (eval course only 1.1 m).

## 2026-11-30 The user's real-robot observation of 2026-11-29 reproduced in the deploy sim
- User, 2026-11-29: "if the lift doesn't happen on time, and only happens reactively on stumble - that is blind perception but using proprioception". The coordinator relied on the eval sim, which did not show it, and did not test the robot's own pipeline in sim for a day. The deploy sim (perfect maps) shows exactly that: the release pair keeps its stride, a foot meets the face, and only then lifts (runs 2 and 3). Lesson: a real-robot observation is checked first in the deploy sim (the robot's pipeline), never only in the eval.
- 2026-11-30 MISMATCH, resolved (eval side). Planner behaviour first (deploy sim run4 with the node black box, models/acp/sim_drive_beams10_20261130/swings_vs_plan.py, planner_vs_feet.py, run4/planner_vs_feet.png): on beams 4-10 the PLANNER itself puts the approach step at or into the beam (planned toe front +1 to +20 cm past the face line, at floor height; never a stance 10-30 cm back); the beam stops the foot at the face (toe -1..+1 cm), then the next plans step over (+50..+85 cm). The tracker follows the plan; the plan is the fault. The eval planner (same pair, current maps) plans that step 1-13 cm SHORT of the face, so the deploy sim is ~5-15 cm worse.
- Cause: map age. The deploy sim's planner scan best matches the true scene 80-100 ms in the past (/tmp scan-lag fit; true scans ~16 Hz + pipeline), so the beam appears ~5-8 cm further than it is. In the eval (3.1 m run-up, release, 10 walks) maps late by 0/40/60 ms: 9/9/10 clean; 100 ms 8; 120 ms 6; 140 ms 0 (= deploy sim). The extra ~40 ms beyond the measured map age is presumably the command path (not measured).
- Fix in the eval: models/acp/card_4x4.py CARD_MATCH_DEPLOY=1 (default): maps 7 steps (140 ms) late unless ACPD_DELAY_STEPS is set, and the square-on course with a 3.1 m run-up. Re-scored, 10 walks: release 0/10 clean (95 % of crossings start within 5 cm of the face, toe over top mean 4.3 cm), s3_v6z4 35,500 1/10 clean (90 % within 5 cm, toe over top mean 11.7 cm) - matching the deploy sim. CARD_MATCH_DEPLOY=0 = old card.
- Meaning for training: the pairs were never trained with late maps except the late-map runs; the robot's maps are ~90-120 ms old as well. A planner that plans its last stance at the face has no margin for any delay.

## 2026-11-30 Conclusion on the overnight 8-GPU training (user and coordinator agree)
By the measures that matter, the overnight runs produced nothing usable: every pair walks into the 4x4 face with both feet and none keeps a foot back (deploy sim, perfect maps, 10 solid 4x4s; table above: clean 0/10 for all seven overnight pairs, 1/10 for the release; median trail-foot stance gap 1.4-1.9 cm for every pair). Cause: the features were not tied to the quantity that fails (the last stance at the face): the zone charged only a rising swing foot, the strike penalty only a swinging foot, the planner had no term for its landings near a face, and most training beams were not solid.
Slower walking (6 deg uphill ramp, 0.39-0.46 m/s) changes the first foot (stops 10-40 cm back and steps onto the beam) but not the second (still at the face on 7 of 10).
Plots (true scale, both feet, approach included):
- release, flat: models/acp/sim_drive_beams10_20261130/run3/beams10_approach.png (run2 likewise)
- overnight pairs, flat: models/acp/sim_drive_beams10_20261130/pairs/<s3_v6z4|s3_z4_dw8|s3_z4_ds1|s3_z4_dp1|s3_z4_ds8|s3_z4_d85|s3_z4_dsz2>/beams10_approach.png
- release, 6 deg ramp: models/acp/sim_drive_beams10_20261130/ramp6_release/beams10_approach.png
- planner landings vs feet: models/acp/sim_drive_beams10_20261130/run4/planner_vs_feet.png
- render check of the chart: models/acp/sim_drive_beams10_20261130/run2/check_beam1_beam4.png
Numbers per run: <run>/approach_metrics.json (approach_metrics.py).

## 2026-11-30 Speed: the user saw the slow-walk behaviour on the real robot too
- User: on the real robot a few days ago, walking uphill in the front yard towards the house at ~0.3 m/s, the robot slowed as it approached the beam, took smaller steps and then stepped over. Same as the 6 deg ramp in the deploy sim (0.39-0.46 m/s): the first foot stops 10-40 cm back and steps on/over; on flat ground at 0.6-0.67 m/s both feet walk into the face. Hypothesis: approach speed decides whether the pair adjusts its steps before a 4x4. Test next: the release pair on flat ground at lower goal length (0.95 / 0.9 / 0.85; training saw ~0.8-1.2 through its noise), deploy sim, same approach metrics.

## 2026-11-30 Real robot, goal length 0.9 (release pair + fine_y3_last, waist): not a single good step (user)
- Live session 14:15-14:21 robot time, ~20 short walks at a 4x4, ended with the operator e-stop. User: "not a single good step". Consistent with the investigation: 0.9 gives no learned caution, only a shorter stride, and its sim benefit depended on where the stride fell against 1.5 m beam spacing; the robot adds student maps and real dynamics. Recording and black box on the robot (log/video/run_20261130_141518, log/blackbox) for the approach chart.

## 2026-11-30 Stairs / street-front height-field obstacles (sim artifact in training physics)
Detail and fix: docs/SIM_TO_REAL_OBSTACLE_GAP.md "Sim artifact: stairs and street-front obstacles are 4 cm height fields". Open (owner coordinator, today): solid rebuild of ext_real_stairs, ext_stairs, ext_street_front; zero height-field-only obstacles before the fresh run.

## 2026-11-30 Contact mismatches found and fixed (feet sinking into boxes; no front-of-foot collider in eval / deploy sim)
- Solid boxes used MuJoCo's default softness (solref 0.02) while the floor used 0.01: recorded walks sank 1.0-1.2 cm into boxes at heel
  strike (1,193 of 4,397 harvested clips > 1 cm); 100-walk pilot: 13 of 25 clips sinking > 1 cm -> 0 of 37 with 0.01, falls 5 -> 2.
- Training had a terrain foot box (front / back of foot collide), eval and the deploy sim had none: the toe front could pass ~2-3 cm
  into a face there.
- Fix (user: "apply same as the floor"; perimeter spheres "Add them"): floor-matched contact everywhere + a 10-sphere foot ring
  (toe / heel / side) in training, eval, harvest and deploy sim, gate-enforced. Toe into a post: 3.4 cm past the face with sole spheres
  only, 0.1 cm with the ring; the ring does not snag on stair nosings (the box did). Details: agentic/state/acp.md "Contact = floor
  everywhere", models/acp/LEDGER.md row 42, docs/SIM_TO_REAL_OBSTACLE_GAP.md.

### Harvest mix made the 8-GPU fine-tune 7x slower: harvest clips used a different object storage than the routes (2026-12-01) — settled
- Found: the stage-3 fine-tune smoke on the 8-GPU node ran at about 40 s/it (desktop 5, earlier 8-GPU run about 7). Node bench, 1 GPU,
  12,000 envs: v5u data 49,944 env-steps/s, v5u plus harvest mix 7,427.
- Cause: the v5u routes keep their solids as tile_walls (per-world wall slots, physics only) plus at most 27 tile boxes, with heights
  from the scan raster. The harvest export (2026-11-30) put the same objects into each clip's own box list, loaded through the
  per-robot prop slots added the same day. `Terrain.height` / `penetration` test every point against all K boxes, with K the most of any
  clip: 365 (ref_ext5c_street_front_L9_v0_r8_p1_g90). Desktop: 38 ms per height call at K 40, 354 ms at K 365. Not the physics: 365
  parked slots cost the MuJoCo Warp step +25 %.
- Checked: the harvest boxes are the route's solids exactly (0 cm median difference along routes). The raster alone is not enough: the
  separate stair tiles (goal_stairs_up/down) keep their steps only in the tile boxes.
- Fixed: data set key `props_as_walls` (acp/data.py; make_cfgs.py sets it on the harvest sets): each harvested clip takes its manifest
  route's goal-tile storage (tile boxes as props, most 26; tile_walls in wall slots). Node bench with the fix: 48,856 env-steps/s (4.42 s).

### The scan raster disagrees with the physics on 388 routes (2026-12-01) — acted (training fixed; eval in progress)
- Found while checking the harvest storage (user: "make sure such discrepancies don't creep up into training or evals"). Tool:
  models/acp/code/tools/audit_seen_phys.py (seen = scan raster + tile boxes; physical = physics raster + tile boxes + tile walls; a
  point is off when seen is more than 3 cm outside the physical heights within one 4 cm cell). Current v5u maps: 0.33 % of 1.24 M route
  points off, 556 of 5,683 routes, 388 with a point over 10 cm (worst 3.6 m, ext5c_stairs_L8_v0_r23). Pre-existing: the release
  model trained on it.
- A single scan raster rebuilt from the physics objects (tools/seen_raster.py: physics raster + all 30,009 wall boxes, overhead > 1.2 m
  out) halves it (0.06 %, 194 routes over 10 cm) but cannot be exact: tiles' solid sets differ where they overlap.
- Plan (user chose 2026-12-01): fine-tune starts on the current maps; exact per-route height maps (each route's own physics objects)
  are built in parallel, a launch gate refuses any route over tolerance, and the run switches at a checkpoint once all routes pass.
- 2026-12-01 result: exact per-route seen maps (models/acp/code/acp/route_seen.py, cfg key "route_seen_maps"; Terrain patch lookup).
  Stricter audit: routes off 600 -> 0, points 5,359 -> 0, worst 3.59 m -> 0; harvested reference clips off 813 -> 0 (worst 4.12 m); other
  ~2,000 reference clips were already clean. Tests: patch lookup = exact per-route physics on 1.2 M points; key off bit-identical. Cost
  736 MB GPU per process, 30 s build, height call 4.86 -> 5.19 ms. realism_gate check seen_phys refuses any launch with a mismatch
  (override ACP_ALLOW_SEEN_MISMATCH=1, printed). Switch of s3_ft1 at its next checkpoint: owner fine-tune agent.
- Eval: deploy-sim truth scans are raycasts into the same MuJoCo model (consistent). The apparatus eval is not: course "ours" 65 of 905
  points off, worst 1.12 m (a 1.12 m object seen where the physics has nothing; 0.15-0.42 m boxes not seen); ladder wedge_L3 one point
  15 cm. Fix (scans from the physics objects, audit as a hard check in the eval harness, release baseline re-scored) in progress, owner
  height-map agent.
- 2026-12-01 eval fixed (height-map agent): eval/seen_map.py builds the apparatus eval's perfect-map scan from its physics (height field +
  every solid box; door headers out, sub-cell cracks filled as in training); eval/harness.py seen_gate refuses to score on a mismatch
  (override EVAL_ALLOW_SEEN_MISMATCH=1, recorded). Audit: 0 of 29 courses off (before: ours 52 points, worst 1.12 m; stairs_up_L3 24 and
  stairs_down_L3 22, worst 2.12 m; log_L3, wedge_L3, street_out_and_back 1-2). Release s3_v2 23,000 re-scored (seeds 2000-2049): perfect
  maps 42 -> 26/50, student clean 42 -> 42, student + noise 46 -> 45. 12 of 24 perfect-map failures at waypoint 12 (button 3): a 1.5 m post
  and a 0.9-1.0 m wall 0.3 m from the button, missing from the old scan; the planner stalls (6) or falls (6) there. New baseline for the
  fine-tune checkpoints. Open (fine-tune agent): training stations close to tall walls / posts; node scoring moved to the fixed eval.

## 2026-12-01 Release perfect-map score 42 -> 26 / 50 after the eval map fix: walls now visible next to button 3
Evidence (eval/out/baseline_release_20261201_seenmap vs baseline_release_20261130, perfect maps): failures on the way to button 3 went from 0 to 12 of 50 (6 stalls within 0.25 m of the station at (5.75, 2.3), standing; 6 falls at x 5.3-5.6); the 4x4 failures stayed at 7. Old vs new perfect map on the apparatus (scratch diff): the ramp surfaces are unchanged (|d| < 3 cm at the ramp waypoints except 13 cm near "over the back hill"); what changed is the tall geometry: the walls and posts beside button 3 and around the course were floor in the old scan and are their real height now. The release planner was trained with route walls in physics only (not in its height map), so a wall in its map is new to it. The camera students (42 / 45) did not change.
Done: user (2026-12-01): "we need to get there with the perfect maps first" -> perfect maps is the primary number. Fine-tune s3_ft1 trains with walls in its maps (route_seen_maps), so it should learn this; checkpoint 24,250 scoring on the desktop (eval/out/ft1_024250_perfect).
Open: training routes with stations near tall walls (proposal: about 5 % of goal routes with stations 0.25-0.35 m from posts/walls) - recommended now, waits on the user.

## 2026-12-01 Eval strike perturbation was not tied to config/sim_realism.yaml (user: "this is like 10th time reminding to avoid such inconsistencies")
Evidence: config entries `acp_training` and `deploy_sim` include the strike section; `eval_harness` = [solid_obstacles, contact] only, and eval/strike_phys.py took its own numbers from STRIKE_PERT=c,fmax,tmin,tmax (fixed c and cap, fires on every strike, 4x4 / stair faces; node scorer used 600,300,0.08,0.44 with the old hold range). Second weakness: SR.require checks only the keys a program reports (a missing key passes), and training (zones.py) and the deploy sim (bridge_run.py) keep their own copies of the numbers, checked against the config rather than read from it.
Done: STRIKE_PERT=config in eval/strike_phys.py reads strike_perturbation.training_* (probability, c and cap ranges drawn per strike, hold, refractory, release rule); tested on 2 apparatus runs (6 strikes logged). The desktop strike evals use it.
Open (TODO in agentic/state/STATUS.md, user: "dont change training code now"): (1) require() must refuse a key the config expects but the program did not report; (2) eval_harness entry gets the strike section, checked when the strike is on; (3) zones.py / bridge_run.py read the numbers from the config instead of holding copies (next training restart; the running fine-tune uses its frozen copy).

## 2026-12-01 s3_ft1 trainer crashes: CUDA device-side assert in the goal reward (2 in 6 h, both auto-restarted)
Evidence: supervisor.log trainer exited rc=1 at 05:39 and 11:35 UTC; 11:35 is rank 3: `torch.AcceleratorError: CUDA error: device-side assert triggered` at env.py `if bool(gm.any()):` (stage-3 goal reward block; the assert is asynchronous, so the faulting kernel is earlier - typically an out-of-range index), then Warp error 710. The supervisor restarted from the last checkpoint (26,000) within 20 s; ~80 iterations lost each time; first logged rows after a restart show success 0 / falls 0.77-0.91 (reset transient), normal by 26,035.
Done: nothing changed (user: no training code changes now). Open (coordinator, morning 2026-12-02): find the out-of-range index read-only (05:39 cause from rank1/rank7 logs; CUDA_LAUNCH_BLOCKING in a desktop repro), fix at the next restart point. Costs ~10 min per crash; no data loss.

## 2026-12-01 s3_ft1 crash causes found (two different bugs) and fixed in the prepared r2 restart
Evidence. **11:35 (rank 3):** rank3.out has `IndexKernel.cu:111 ... index out of bounds` before the traceback. The run logs `[recorder] MAXT 3371 steps` (ACP_REC_MAXT=auto = longest goal episode, odd). acp/planner.py Recorder kept `MAXT // every` = 1685 history slots (every = 2), but a recorded episode reaching step MAXT - 1 = 3370 (even, so it writes a history slot) wrote slot 3370 // 2 = 1685, one past the end. Only an episode on the longest route that runs its full time can reach that step, hence one crash in hours; the first synchronising call after `rec.observe` is env.py `if bool(gm.any())`, where it was reported. Never seen before because MAXT was 500 (even) until "auto". Reproduced on CPU: the old slot count raises IndexError at exactly that step (acp/crash_fix_test.py). **05:39 (ranks 1 and 7):** not a CUDA error: `torch.load` of the label cache `cfg/labels_ft_s3_sets.json.pt` failed (rank 1 "failed finding central directory", rank 7 legacy-format error) 3 min after the 05:35 data switch: no valid cache existed, every rank labelled and `torch.save`d the same file at once, and two ranks read it half-written. A stale cache (new goal tiles) instead fails an assert and crash-loops (the 2026-11-28 route-split restart).
Done (code only, in the prepared r2 code dir; the running code_frozen is not touched): Recorder slots = ceil(MAXT / every) plus a guard in observe; label cache written atomically (temp file + os.replace) and an unreadable or stale cache is relabelled instead of crashing (acp/data.py load_label_cache / save_label_cache). Test: `python -m acp.crash_fix_test` (old slot count reproduces the IndexError; the fix and the guard do not; 8 concurrent writers and 8 readers never fail). Goes live with the r2 restart (ops_g8/fresh/ft_switch_r2.sh go).
Open: none for the cause; the running s3_ft1 can crash the same way until r2 (supervisor restarts it, ~10 min each).

## 2026-12-01 How the fine-tune fails at apparatus button 3 (renders of s3_ft1 26,500, seeds 2001 / 2007 / 2010; eval/out/ft1_026500_button3_renders/)
Evidence (eval agent, re-simulated, outcomes identical to results.json; frames checked by the coordinator): button 3 at (5.74, 2.11), heading 90 deg (facing the course's back wall). About 0.2 m east a solid diagonal board/brace (solid_39, 2 cm thick, top 0.37 m, (5.92, 2.18)-(6.11, 2.04)) with tall structure behind (x 6.1-6.3); north a ~11 cm slot under the button wall (y 2.44-2.53); button panel and post at x 6.01-6.10. The planner map shows the 2 cm board in only ~70 % of frames, the tracker scan in 25-50 % (thinner than the 10 cm / tracker cells): it flickers. The right planned foothold lands within 10 cm of the board in about a third of frames (closest 2-7 mm). 2001 (stall): wedged in the corner 24-67 s, turning in place toward 90 deg (yaw 103-122), right foot boxed between board and post, right knee hits the board, ~40 arm / foot hits on the post. 2007 (fall): right knee hits the board at its west end (1405 N), falls back to 62 deg. 2010 (fall): knee hits the board, then the left foot steps into the slot under the button wall (1367 N on the slot side), falls back.
Cause: a thin low brace beside the station that the maps do not hold steadily, plus the slot under the wall; the station turn is made in the corner between them. Open: (1) the user's question whether this matches the official CAD (comparison running); (2) thin obstacles (< 1 cell) in the maps: max-pool rather than sample in the seen map / route_seen (check training too); (3) training stations beside braces/slots (the wall-station routes in the restart).

## 2026-12-01 Our eval apparatus differs from the official CAD (eval agent; docs/findings/apparatus_official_vs_ours_20261201.png)
Official testbed CAD (peterso repo CAD-Files/LocoManipulationTestbed.dae, unchanged since 2026-10-23; same blob as ~/Projects/loco-manip-apparatus/build/nist) vs eval/data/apparatus/ours (the user's design from the rules pictures): same deck (11.0 x 2.42 m) and section order, but walking-relevant differences: 4x4s a V from both door-wall corners meeting mid-lane (157 cm, 47 deg, 10.2 cm) vs two near-transverse 79 cm beams; ramps a different cell layout, crest 18.7 vs 16.1 cm; button board 70 cm off in y; NO valve post next to button 3 (ours only; the 1.3-1.6 m structure the user did not see); small wall 61 cm long 1 cm panel vs 91 cm x 13 cm; stairs 5 risers of 20.3 cm vs 6 of 18.6 cm, 77 vs 106 cm wide; landing 1.02 vs 1.12 m; lightbulb stand 16 cm from our "door side" waypoint; the November rules use floor target regions instead of buttons. Every apparatus score so far is on an approximation. Proposal ours_v2 (not built, needs the user): raster + walls from the official scene with hmap.py 'nist', transform x = 12.192 - x_nist, y = 5.43 - y_nist, z = z_nist - 0.14, thin panels as boxes, route by the November rules, solid and seen gates at 0, old 'ours' kept as reference.
Also (coordinator, CAD check): the 2 cm diagonal board the knee hits at button 3 (solid_39) has no CAD part at x 5.92-6.06; likely an eval/solid_course.py box overshooting raster cells of our valve board's levers - being verified.

## 2026-12-01 Phantom obstacle at button 3: solid_prims.raster_risers tilts a riser box 72 deg onto the open ramp (eval agent; eval/out/ft1_026500_button3_renders/corner/)
Evidence: solid_39 (2 cm, top 0.37 m, (5.92, 2.18)-(6.11, 2.04)) was fitted by models/acp/code/tools/solid_prims.py raster_risers (used by eval/solid_course.py) to 8 step-face corners at x 6.13-6.19 (our valve board's cleat and centre valve lever, raster spike 0.34 m); the edge's end heights are 0.04 and 0.34 m over 10 cm, so the box is tilted by atan((zq - zp) / L) = 72 deg and its height axis lies nearly flat, sweeping 0.24 m past its source cells onto open ramp. No CAD part there (coordinator check of model.build()). The right knee hits its west end in all three rendered failures (2007: 1405 N, fall). On our apparatus 47 of 287 riser boxes reach > 5 cm past their source cells, 30 > 10 cm (worst solid_57 0.52 m, rail feet near the 4x4s 0.31 m, several around the back 4x4 and door 0.22-0.27 m); list in eval/out/ft1_026500_button3_renders/tools/risers_past_source.txt.
Consequence: the 2026-11-30 solid-course eval physics added phantom obstacles; part of every apparatus failure since then may be against things that do not exist. The same raster_risers is used by tools/import_extended_v5.py (SOLID_ALL) for training data - audit of the training tiles started (coordinator).
Training-data audit (2026-12-01, audit agent, CPU only, read-only): YES, s3_ft1's data has the same phantom risers, as imported with the old raster_risers. Data: goal_tiles_v5u.json tile_walls (the slotted solids of every goal tile) + hmap_ext_v5u_phys_40mm.npz, copied from acp8. Measure: reach past source cells = 0.03 cos(tilt) + 2 hz |sin(tilt)| from each box alone (checked against fitsrc.py on our apparatus with the HEAD solid_prims: max difference 2.5 mm, same 47 / 30 counts). "Free-space phantom" = part of the box beyond its source cells + 3 cm, 2 cm to 1.4 m above the physics floor, not inside another solid of the tile. Riser boxes = half width 0.08 with a horizontal local y (source boxes of that width could be counted too; they have tilt 0 and add nothing). Only three goal families have solid-imported tiles (the others are v2 tiles without raster_risers):
| family | risers | tilt > 30 deg | reach > 5 cm | > 10 cm | free-space phantom (> 5 cm) | ... within 0.5 m of a route | ... within 0.25 m |
| ext_real_stairs | 6471 | 267 | 1784 | 844 | 741 | 326 | 59 |
| ext_slopes | 1200 | 61 | 279 | 60 | 84 | 1 | 0 |
| ext_homes | 17 | 0 | 0 | 0 | 0 | 0 | 0 |
(gauntlet tiles, not used by any goal tile: 1686 risers, 39 > 30 deg.) Within 0.25 m of a route: 26 of 126 source tiles, 160 of 1306 goal routes of those tiles (real_stairs v5 trail_timber 25 boxes, v11 spiral 16, v3 rough_concrete 10, v6 roof_seams 6, v12 winder 2); lowest phantom point near the route < 0.3 m above the floor for 51 of 59 (feet/shins), < 0.8 m for 6. Worst: real_stairs_L9_v3 wall 47 (tilt 48, reach 1.59 m, on the route), L7_v3 #85 (76 deg, 1.36 m, on the route, from 2 cm above floor), L7_v3 #43 (1.33 m, 0.11 m off), L6_v11 #22 (1.26 m, 0.18 m), L9_v11 #34 (1.23 m, on), L9_v11 #29 (81 deg, 1.12 m, 0.06 m), L8_v11 #28 (80 deg, 1.09 m, on), L3_v3 #35 (1.05 m, on), L8_v11 #38 (1.04 m, 0.06 m), L8_v5 #121 (1.03 m, 0.04 m).
Map: route_seen.py builds each patch as max(physics raster, tops of the slotted walls), and wall_order keeps every solid within KEEP_M of the route, so these boxes are in the policy's height map too: phantom in physics and map alike (consistent, but not in the real world).
The coordinator's MAX_TILT = 30 deg fix would change 328 riser boxes of used tiles (367 in all tile_walls) and 24 of the 59 near-route phantoms; the other 35 near-route phantoms have tilt <= 30 deg (sloped stringer / spiral edges with tall boxes: 2 hz sin(tilt) still reaches 0.1-1 m), so the fix also needs the box clipped to its source cells along the edge. Verdict: a real defect in the training data, concentrated in ext_real_stairs (v3, v5, v11); ext_slopes negligible near routes. Scripts and full rows: eval/out/ft1_026500_button3_renders/tools/train_risers_audit.py, train_risers_v5u.txt, train_risers_v5u_rows.json (git-ignored).
Open: fix raster_risers (no tilt beyond the face's real slope; clip to source cells), re-score; decide with the user (ours_v2 from the official CAD would replace this course anyway).

## 2026-12-01 Planner pool admission: strict best-ever keeps old walks; the comparison is not what we thought, and placement quality is invisible to it (helper agent, read-only, CPU only)
Question (user): a new walk of the same quality as what the pool holds should still replace the old one, or the planner never learns the tracker's small improvements; how is quality compared, and are there enough walks to see a cleaner walk?
Data: s3_ft1 archive rank0-7.pt as saved at 13:44 UTC (global 27,000; 106,249 walks), read with torch.load(mmap) on acp8 into ~/scratch_poolq (node) - nothing in the run folder written; rank-0 metrics.jsonl rows 23,010-27,000. Scripts and tables: the agent's scratchpad (extract.py, an_pool.py, an2.py, place.py; walks.npy, place0.npy, timeline.csv).
**How the comparison really works** (planner.py Recorder.flush -> pool.walk_quality): the stored key is floor(Q / 0.25) + 0.5 wpm / (wpm + 100), not Q. Walks whose Q falls in the same 0.25 bucket are ranked by work per metre (energy), not by age; exact ties never happen (1 exact key tie in 106,249). Ties do not keep the old walk; what keeps it is best-of-many selection: the stored walk is the lowest key of every walk the route ever produced since the archive started, so a new walk of truly equal quality beats it with chance about 1/(n+1).
**1. Staleness.** Age proxy: archive uid = the live replay's episode id (monotonic per process); a restart loads old walks with uid -1, so only "since the last restart" (26,000) is exact; eid -> iteration from rank 0's replay_added curve (other ranks: same rate within 1 %). Measured: 29.5 % of archive walks recorded at 26,000-27,000 (mean age 540 it), 70.5 % before 26,000 (archive born at 23,010). Model estimate (turnover proportional to merged candidates): about 64 % before 25,000 and 54 % before 24,000 (+-10 points). Note: the restart at 13:45 (27,000) resets every uid to -1 at its next save, so this split can only be redone from the extracted copy. Per route: 60 % of (rank, route) pairs have no slot changed since 26,000; of routes walked since then (rank 0: ~6,500) about 57 % got at least one new walk. Most turnover is NOT quality replacement: rank 0 replaced 535 full-route slots on quality, but ~3,970 new walks entered, because the RAM cap (ARCH_MAX 2.5e6 samples per rank, reached at 24,500 and binding since) trims long routes: 61 % of routes hold 1 walk, 34 % 2, only 5 % the design's 3; a new walk usually enters a route with a free slot and pushes out the worst walk of the largest route elsewhere.
**2. Ties and near-ties.** Within routes (28,832 routes with >= 2 walks): best vs second in the same 0.25 Q bucket 52 %, < 1 Q apart 82 %, >= 1 Q (about one contact) apart 18 %; the gap histogram peaks again at 4 buckets (one contact). 65 % of archive walks have Q < 1, i.e. zero contacts for sure: the contact term is saturated for most routes and the ranking is decided by 0.2 x S (in 0.25 steps = 1.25 S units) and then by work per metre (same-bucket walks differ by 11 % wpm median). Live replay since 26,000 (rank 0): 30,770 successful walks offered, 17,793 added, 12,977 dropped (42 %); only 261 of the drops are the KEEP-5 rule, 12,716 are the TileReplay share rule (route at its sample share cap/present ~1,230 samples and the walk not better than its worst) - the same strict rule. How close dropped walks were: not recoverable (no per-walk log; the replay lives on the GPU). From the spread above, most dropped walks were in the same 0.25 bucket as the worst kept and lost on work per metre. Old vs new where a route holds both (15,545): best new better 19.5 %, same bucket 51 %, worse 29.5 %; the archive's Q is not improving (median Q bucket 0.75 for old and new, C = 0 share 65 % vs 64 %).
**3. Noise floor.** No repeat-walk data per route exists on disk; walks per route per rotation are few, not ~150: rank 0's first 250 iterations after the restart pushed 7,476 walks over 3,441 routes (2.2 per route; recorder walks spread over tracking clips and goal routes). The only same-tracker repeats are 404 pairs of new walks of one route from one 250-it window: |dQ| 0.39 mean (bucket resolution), for contact-free pairs |dS| 0.31; for pairs with contacts, 37 % differ by >= 1 contact. Contacts are counts: with a route mean of lambda contacts the walk-to-walk SD is about sqrt(lambda) (more if overdispersed); the all-walk mean is C = 3.04 (Q 4.04, S 4.98). A 1-contact difference between two single walks is noise unless lambda < ~0.3. Walks per arm to detect a 0.5-contact mean improvement (alpha 0.05, power 0.8; n = 15.7 lambda / 0.25): lambda 0.5 -> 31, lambda 1 -> 63, lambda 3 -> 188. One walk per side, as the pool compares now, cannot tell a real 0.5-contact improvement from luck.
**4. What the planner trains on.** ACP_POOL_ARCH_SHARE 0.5: half of every planner batch is from the archive; 70.8 % of the archive's sampling mass (2^-rank within route, routes equal) is on walks from before 26,000. So about 35 % of all planner samples are from walks >= 1,000 iterations (~2 h) old and, by the model, ~27 % from walks >= 3,000 iterations (~6 h) old, recorded by trackers 3,000-4,000 iterations behind. The live half refreshes at every restart (replay rebuilt empty), which is the only thing that refreshes it today.
**5. Placement quality (user's stair-landing and beam-clearance items).** What the stored fields allow: pos = the next touchdown point per body (9 bodies; feet 0, 1) in the body-yaw frame, occ, scan = 17 x 11 heights at 10 cm with the realism noise, hist, goal, tw, clip; no root world pose, no foot orientation, no swing trajectory. (a) Tread placement (sole support fraction, heel / toe distance to the nosing): NOT computable from stored walks - the scan is 10 cm and noisy (an edge detector at 8 cm finds 'edges' under 89 % of walks; near-edge counts vary more within a route, SD 3.4, than between routes, 2.7: noise), and heel / toe need the foot yaw. Only live in the env, where next_terms desc_land / desc_support (heel_gap, support) and zones edge_min already exist for descent. Swing clearance over a 4x4 / log / block: only live (zones AT.clearance(margin), swing_brush, edge_min). Step length: computable from stored pos (the other foot's next touchdown at the moment one foot lands): per-walk max forward step varies 0.097 m SD within a route vs 0.101 m between routes (real, not noise), and 45 % of same-Q-bucket pairs differ by > 8 cm in max step; 35 % of same-bucket pairs have one walk with a step > 0.40 m and > 1.3 x its median and the other not. (b) So step length would separate walks the current Q calls equal; tread placement and clearance would too, but must be measured live and stored as a per-walk number, as contacts are now (recorder pc / pfh / ppoor).
Options (none implemented; user 2026-12-01 "we dont need to make changes for this"):
- Near-tie replaces the oldest (a new walk within one bucket of the worst kept, or of the archive's worst, takes the oldest slot): planner follows the tracker within ~1 rotation; risk: drift to slightly worse walks, bounded to <= 0.25-0.5 Q per replacement; cheap.
- Age decay on the stored key (key + a x age_in_rotations, e.g. 0.1 Q per rotation): old best walks lose to equal new ones after a few rotations; risk: a regressing tracker's worse walks displace good old ones; needs a cap (e.g. never replace by a walk >= 1 Q worse).
- A recent slot per route (archive keeps best-2 ever + the newest successful walk): guarantees fresh data in every walked route; cost +1 walk per route against the RAM cap (already binding: raise ARCH_MAX or drop ARCH_K to 2 + 1 recent).
- Rank on a per-route mean of several walks of the current tracker (e.g. replace the route's set when the newest window's mean key over >= 5 walks beats the stored set's mean): statistically sound (section 3), but needs >= 5 walks per route per window - today 2.2 on average, so it needs more recorder envs on batch routes or longer windows.
- Remove the energy tie-break from admission (keep it for sampling only): same-bucket walks would then be ties, which near-tie-replaces-oldest resolves in favour of new walks.
- Placement quality term P added to Q, weights in contact units (one toe contact = 1): stairs up/down and step-downs off blocks / 4x4 tops: +0.5 per landing with the heel off the tread or toe / heel margin < 5 cm on ascent, +0.5 per descent landing with the heel's support < 80 % (descent rule: heel on the tread, toe may overhang); 4x4 / logs / blocks: +0.5 per crossing swing with sole clearance < 3 cm over the top or < 3 cm horizontal margin to a face (swing_brush already counts actual brushes), +0.25 per giant step (forward step > 0.40 m and > 1.3 x the walk's median moving step; 0.40 m is well above the median moving step and below the p95 of per-walk max steps, 0.60 m; to be checked against the X2 leg length before use). Half a contact so that one real contact still outweighs one marginal placement. All live in the env (except step length) and stored per walk; reward-hacking check (TRACK_RULES): a placement penalty on stored walks only ranks walks and pays the tracker nothing, so it cannot pay for refusing; but if the archive then prefers short cautious steps, check that stepping-in-place walks do not win (they are not successful walks, so they never enter the pool).
Open: the user's choice of option; if the near-tie or recent-slot rule is taken, the RAM cap (ARCH_MAX) should be revisited at the same time, because it, not quality, decides most of the archive's content today.
Correction (coordinator, 2026-12-01, from runs/s3_ft1/metrics.jsonl): rank 0 handed over 27,767 walks in iterations 26,100-27,000 (899 its) = about 7,700 per 250-iteration batch over 333 batch routes; recorder envs always walk batch routes (ACP_POOL_REC_BATCH=1), so a batch route gets about 20-25 handed-over walks per batch per rank - not 2.2 (that spreads walks over every archived route) and not ~150 (that counted every attempt, all envs, failures included). A per-route batch mean over ~20-25 walks is therefore feasible for low-contact routes.

## 2026-12-01 Official apparatus (ours_v2) built from the organisers' CAD and scored (eval agent; eval/data/apparatus/ours_v2, eval/out/ours_v2_scores/table.md)
Built with the user's hmap.py 'nist' raster turned into our frame, every CAD part as boxes within 3 cm of its mesh (174 terrain solids, 432 wall boxes), route by the November rules (floor regions A1/A2, B1/B2, C1/C2, D; centres +-0.2 m approximate), stops within 0.30 m facing the walking direction, turn toward the roomier side. Gates: solid 0, riser_reach 0 of 101, seen 0 of 809, check_routes and 50 varied draws pass. Headline (start -> C2 hold, official stairs excluded per the user), 50 seeds, perfect maps: release 45/50 fixed, 43 varied, 38 varied+pad; ft1 26,750 46 / 46 / 43; with STRIKE_PERT=config release 42 / 44 / 40, 26,750 43 / 44 / 42. Up the official stairs to D (fixed): release 42 (40 strike), 26,750 45 (43). 106 failures over 12 runs: 54 at B2 (37 falls during the in-place turn, 17 on the way in; the B2 stop is on a 15 deg ramp cell next to the button board), 21 on the official stairs, 9 at the B1 turn. Side hits 24-28 per trial (few clean). Open: render failed B2 trials (running), user decision on moving B2 onto flat deck within the region; add ours_v2 to the per-checkpoint scorer.
B2 renders (ours_v2, ft1 26,750, eval/out/ft1_026750_b2_renders/): both falls stand on 15 deg ramp cells at different heights (feet 0.10 / 0.17 m) and end with feet on the vertical cell edge at x ~4.88, 0.4 m east of the stop (4.49, 0.72). 2001: no heading change for ~5 s at turn command +0.56, then the command saturates at +1.0 (lurch 0.4 m east), flips to -1.0 at 73.8 s (cause not confirmed), feet onto the cell edge, fall at 75.7 s. 2014: holding inside the arrival circle, command -1.0 spins it ~105 deg in 0.5 s (90 deg overshoot across the +-180 wrap), then +1.0, oscillation with 13-22 deg tilt, 6,145 N left landing, feet onto the cell edge, fall at 43.3 s. Suspect (not confirmed): the eval's station-turn command (saturating +-1, sign flips) as much as the slope; check the harness turn controller vs the training/deploy turn command before moving B2.

## 2026-12-01 Phantom riser boxes fixed in the training data (data v5z) and gated (ACP agent)
Evidence: the coordinator's audit (train_risers_audit.py) on v5u: ext_real_stairs 741 free-space phantoms past 5 cm (59 within 0.25 m of a route, 26 tiles / 160 routes), ext_slopes 84; the new gate check refuses the running cfg (ft_s3_mix_rs.json): 536 of 7,688 riser boxes reach past their source cells into free space, worst 1.59 m (real_stairs_L9_v3). MAX_TILT 30 deg alone (data v5w) left the tall boxes on sloped stringer / spiral edges.
Done: models/acp/code/tools/solid_prims.py raster_risers: a riser box keeps one tilted box only when its sweep 2 hz |sin(tilt)| is <= 3 cm (end extension shortened by the sweep); otherwise an upper slab 0.30 m thick tilted to the slope and shortened by its sweep, upright end caps over the shortened span (full height, tops at the highest edge point they cover, split so tops stay within 3 cm of the edge) and upright boxes below the slab (tops under the edge). A first version (upright pieces every 3 cm of rise, data v5y) put 642 walls on one tile (60 routes over the 373 wall slots), so it was replaced. Data v5z = the v5u import (same importer code and settings, the v5u families) with the fixed function, new files only (data/goals/goal_tiles_v5z.json, data/clips/hmap_ext_v5z{,_phys}_40mm.npz), import 180 s on the node CPU. Exact check at import (every riser box against its own source staircase, fitted edge direction, as fitsrc.py): 0 boxes past 3 cm, max 3.0 cm. Gate check added: config/sim_realism.py riser_reach / require_riser_reach (free-space points more than 3 cm past a riser box's top edge, above floor + 2 cm, below floor + 1.4 m, inside no other box of the tile), wired into acp/realism_gate.py (training; override only SIM_REALISM_OVERRIDE="riser_reach=off", recorded) and eval/harness.py solid_gate (world-body box geoms). v5u FAILS it (536), v5z PASSES (13,234 riser boxes, 0). Coordinator's audit on v5z: 0 phantoms within 0.25 m on the boxes it measures correctly; it still lists 117 "free-space phantoms" because it infers a box's source span from hx assuming the 3 cm end extension, which the shortened single boxes no longer have (the exact check above is the ground truth: 0). Eval 'ours' rebuilt into a scratch cache with the fixed function: 419 riser boxes (was 287), 0 past 3 cm, gate passes; the eval's own cache is not touched (eval monitor). Test: tools/riser_fix_test.py (flat step, sloped stringer, short steep edge: new 0 past 3 cm; old git HEAD function reproduces 0.41 / 0.20 m).
Open: v5z has 12 routes (ext_real_stairs L5/L8/L9 v5/v6) with 374-449 solids within 2 m, so the data-fix cfg uses wall_slots 512 (was 373): more per-world box slots, GPU cost not measured on CPU; watch s/it after the switch. Wall boxes +6,800 overall (37,673 vs 30,886).

## 2026-12-01 LR-only restart of s3_ft1 at 27,000: the scripted flags edit failed after the stop (ACP agent)
Evidence: switch_lr.log 13:44:27 ckpt_027000 written, unit stopped, then "flags edit check failed (0 lines): restoring backup, NOT restarting"; the in-place `sed -i` as the track user left flags.env unchanged (afterwards flags.env was mode 600, readable only by the track user). The unit was down 13:44:37-13:45:36 (about 1 min of GPU idle).
Done: edit applied by hand (tee of the checked file, diff 1 line), latest.pt = ckpt_027000, started with the frozen launcher; [ft] lr_max 2.5e-05, resumed at 27,000; by 27,072 ppo/lr 2.5e-5 (cap reached from 1.25e-5 in < 60 its), ppo/kl 0.00145-0.00157 (target 0.004), heartbeat advancing, export and ftscore units running. flags.env mode restored to 644. Lesson: a switch script must validate every edit before it stops the unit (ft_switch_r2.sh _go edits nothing after the stop except latest.pt).

## 2026-12-01 Arm terms too weak to hold the arms (s3_ft1 metrics.jsonl)
raw/goal/arm_style (match to our Pico arm swing, higher better) 0.276 at 23,000 -> 0.188 at 28,270; raw/goal/arm_pose (odd poses, lower better) 0.014 -> 0.032; raw/goal/arm_wall 0.002 -> 0.004. Weighted per step: style +0.0037, pose -0.0003, wall ~0 vs move2goal ~0.25: the three are ~1.5 % of the walking reward (design cap 5 %), so the arms drift. Most of the change 23,000-24,800 (ramp-in of the new terms and the stand cap / speed band), flat since. Decision (user): raise the weights at the next restart (STATUS TODO).

## 2026-12-01 Planner feedback: admission, newest slot, archive rebalance, quality v2, advantage weights - built, tested on 1 GPU (4x4), switched on acp8 (helper agent)
Problem (user): "the model is barely learning even with increased learning rate - because all that learning is discarded when archived walks are not replaced." Live s3_ft1 (rank 0, rotations 27,750-28,706): archive replaced 42-153 of 1.8k-7.5k candidates per rotation (1-2 %), live replay dropped about half of the pushed walks (planner/replay_dropped ~ replay_added: the tile-share rule in TileReplay._alloc, not the per-route rule), archive at ARCH_MAX since 24,500.
What was built (acp/pool.py header; all default off, flags off = byte-identical behaviour, checked against the code_df copy by acp/pool_feedback_test.py):
- ACP_POOL_ADMIT=age: a walk within the noise band of its route's worst kept walk (same 0.25 key bucket or Q within ACP_POOL_NEAR 0.1) replaces the route's oldest kept walk other than its best (live replay, both the per-route and the tile-share rule, and the archive); a clearly better walk still evicts the worst.
- ACP_POOL_NEWEST=1: one extra archive slot per route for its most recent successful walk. ACP_POOL_REBAL=1 with ACP_POOL_ARCH_K=2, ACP_POOL_ARCH_MAX=6e6: eviction over the cap worst-rank then oldest first (RAM: acp8 1,583 GB free, trainers 88 GB; 6e6 x ~1.5 kB = ~9 GB per rank, ~18 GB at a merge).
- Age stamp: every walk carries the iteration of its flush and its Q; saved in the archive file's "meta" key (old code still reads the 4-tuple table), so ages survive restarts (before: uids reset to -1 on load).
- ACP_POOL_QV2=1 (ranking) / ACP_POOL_QV2_LOG=1 (log only): Q2 = contact severity (peak force / 150 N, light brush 0.1, cap 1 per event) + 0.5 strike severity + trips (1 + stumble part) + 0.5 per marginal descent landing (far / short / nosing, the descent/rate_* definitions) + 0.5 per crossing fault (stance gap < 15 cm, face contact, toe clearance < 3 cm, swing brush) + 0.25 per giant step (> 0.40 m along the heading and > 1.3 x the walk's median; X2 leg hip-ankle 0.60 m) + 0.2 x instability (as today) + 0.5 if not stable within 2 s at the goal; work per metre tie-break; weights ACP_PQ_W. Parts logged as pool/q_*_mean, pool/n_*_mean.
- ACP_POOL_WMODE=adv: within-route planner sample weight exp(2 x (route mean Q - Q)) clipped to exp(+-1.5), replacing 2^-rank (rank_adv multiplies).
- ACP_POOL_ARCH_SHARE is read once at import (process start); 0.2 is what flags_df.env runs; any value in [0, 1] is safe (0 = archive unused).
Evidence: CPU synthetic stream (pool_feedback_test): live admission 4.7 % -> 82 % of walks, archive replacements ~15 -> ~43 per merge; v2 separates walks tied on the v1 bucket. 1-GPU test on node "acp", 4x4 families only (runs/pqv2_4x4_on, from s3_ft1 28,500, 12,000 envs, one archive rank file): rotation 28,500-28,750: 2,774 of 4,525 candidates entered the archive (direct table count, tools/pool_table_check.py; the counter arch_replaced = 1,017 counts replacement events incl. candidates replacing candidates of the same merge, net 452 old walks evicted), 201 newest slots, no crash, 7.5 s/it; v2 broke 101 of 106 same-route v1-bucket ties.
Metric checks against the raw simulator state (tools/verify_pool_metrics.py on the probe dumps, ring-sphere positions from MuJoCo geom_xpos, box geoms, contact forces): (1) stance gap at lift-off: median |logged - raw| 1.9 cm, 67 % within 3 cm, the < 15 cm flag agrees on 85 %; the misses are oblique crossings in beam fields where the ray along the walking direction runs nearly parallel to a beam (small lateral differences between zones' sole points and the ring spheres change the distance a lot); beam fields are left out of approach/rate_* anyway. (2) face contact: the logged flag is a contact > 20 N in ANY phase since the foot's previous crossing (incl. the swing into it), not "before lift" as the name says; with that definition it agrees on 72 % of crossings (52 % vs 54 % rates). (3) swing brush: per env-window totals 102 logged vs 163 raw-candidate contacts; the logged rule (contact not resolving into a loaded foothold on the top within 0.1 s, held back until resolved) is stricter than the raw count - agreement is approximate, kept as a known limitation. (4) planned footholds: the planner target one step before zones' touchdown, distance to the face ahead: median |logged - raw| 1.2 cm, 92 % within 3 cm; executed foot centre vs plan median -0.3 cm along the path (IQR -4 to +2 cm), 3.5 cm sideways - the tracker lands where the planner says, so a stance too close to the face is planned, not a tracker error. TensorBoard link texts corrected (ops/tb/tb_links.py: rate_face_before_lift any phase, rate_stance_gap too close only, rate_swing_brush per crossing) and the new pool/rot_* (per rotation, not cumulative), pool/q_*, pool/n_* keys described.
Switch (user GO): ops_g8/fresh/ft_switch_pqv2.sh, planner feedback only + the user's temporary family pause (ACP_GOAL_FAM_W=ext_homes:0,ext_street_front:0,ext_tight_spots:0,corridor:0); seen footmax, arm weights 3/3/2, beam pile (v5zb imported and published) and wall stations built but left out by the user. Fallback in agentic/state/acp.md. Open: the 4x4 control arm (switches off, parts logged) runs after the on-arm; swing-brush raw definition; LEDGER row 48.

## 2026-12-01 Planned vs executed stance gap compared different foot points (ankle vs toe): the planner targets the toe at the 4x4 face
Evidence (code_pqv2 zones.py ~589-697; see the correction below - the "lands farther" arithmetic was wrong): pool/n_pe_plan_gap (~0.155 m) is the distance from the planned target point plan_w (foot frame origin, ankle) to the face; n_pe_exec_gap (~0.060 m) is df_lift_a, the TOE (TOE_X = 0.148 m ahead of the ankle) to the face at lift-off. On the same point (foot pointing at the face): planned toe ~0.2 cm from the face, executed toe ~6 cm: the tracker lands ~5-6 cm farther than planned; the planner places the toe at the face (matches the user's reading of the 4x4 renders). The earlier "tracker lands 9 cm closer" reading was wrong. planned_near_face (approach metric) also uses the ankle point. Done: metric fix (toe vs toe, planned yaw) requested in the planner-feedback package, to be verified from raw sim state. Consequence: no tracker-side fix needed; the planner change is the right target.
Update 18:50 UTC: (a) the planned-vs-executed log first compared the toe front at lift-off (df_lift_a, ~0.06 m) with the planner's contact point (~0.155 m): a definition mismatch, not a 9 cm landing error. Raw check (planner target one step before touchdown vs the executed foot at touchdown, same frame, distance to the solid box face): executed 0-5 cm closer than planned (median -0.3 cm, IQR -4..+2 cm, 24 crossings; plot of 3 cases 2.4 / 4.8 / 4.8 cm). pe_exec_gap now logs the executed CONTACT POINT at the touchdown (same point and ray as the plan). Consequence: a stance too close to a 4x4 face is mostly planned, the tracker adds a few cm. (b) Added the "retries" part (stall / in-place / backward onsets with a face < 0.8 m ahead, pad envs and stations out, +0.25 each). (c) The arm-weight, seen-footmax, beam-pile (v5zb published) and wall-station items were left out by the user for this restart; ascent-landing part: next restart. (d) Family pause ACP_GOAL_FAM_W (user, temporary): 15 families x 3,200 goal envs, 4 paused at 0 (tools/famw_check.py).
Update 19:00 UTC (metric-only, in the pqv2 package): 4x4 toe-with-toe (approach/plan_toe_gap, exec_toe_gap, exec_minus_plan_toe_gap; planned toe points = the planner target + the foot's current yaw, since the planner gives positions only) and stair landing pose per settled landing, planned and executed (stairs/{down,up}_heel/toe/yaw/run/unsafe/narrow). planned_near_face (a live reward term) measures the planner's target point (ankle) against a 15 cm threshold meant for the toe: it fires only when the planned toe is about at the face, so it under-counts planned near-face stances; unchanged (scored term, next restart's decision). Raw-state verification of the stair metrics still to do (needs a stairs probe run).
Correction (2026-12-01 ~19:50, from the planner-feedback agent's raw-state check): the planned target is accurate (median error 1.2 cm, 92 % within 3 cm) and the executed foot lands 0-5 cm CLOSER to the face than planned (median -0.3 cm), not 5-6 cm farther as the coordinator's ankle-vs-toe arithmetic suggested; on the live pqv2 run the toe-to-face at touchdown is planned 0.097 m, executed 0.075 m. The conclusion holds: the close stance is planned by the planner and executed by the tracker. New (not yet raw-checked): stairs up, planned toe 0.4 cm from the next riser, executed 3.2 cm, 75 % of up-landings unsafe; stairs down heel 0.21 / 0.24 m from the nosing, 1 % unsafe. planned_near_face (live reward term) tests the ankle point against a toe threshold and under-counts: reward decision for the next restart.

## 2026-12-01 The planner's live replay is mostly harvested release walks (pqv2 run, rank 0, 30,000)
planner/replay_share/*: harvest_release@* reference walks ~61 % of the 8.0M-sample live replay (incl. the paused families homes, street front, corridor, tight spots), Pico / other reference sets ~27 %, goal-route walks ~12 %. The quality score and the new admission act on goal-route walks, so ~88 % of what the planner imitates from the live replay is fixed reference footholds - largely the release's own. Rotation 2 (29,750-30,000): live replay dropped 3,506 of 4,098 offered walks (46 %, rotation 1: 11 %) by the per-set share rule (q_drop_route 9); archive +2,059 fresh, 11,973 old remain (288 removed). Analysis requested from the planner-feedback agent (read-only); likely next lever: planner replay share for goal walks.

## 2026-12-01 Why better walks are not picked by the planner (pqv2 run, rank-0 archive at 30,250; planner-feedback agent, read-only)
Sampling path per planner update (80 % live replay, 20 % archive, same rules): type (72 types evenly; 15 goal families -> ~25 % goal walks) -> route (evenly, no Q2) -> walk (weight exp(2 (route mean Q - Q)), clipped at 20x) -> sample. Q2 only reorders walks of the same goal route. Archive: 2,035 goal routes, 1,421 hold one walk (70 % have nothing to rank); 2,665 goal walks, 1,986 legacy (pre-switch, no Q2) vs 679 fresh; in 459 of 508 multi-walk routes legacy and fresh mix and fresh walks get a median 4.7 % of the route's weight. BUG (pool.py): a legacy walk's Q is estimated from its v1 key (key_to_Q), which lacks most v2 terms and so looks better; the ranking then protects it as the route's best, so near-tie admission cannot remove it (288 of ~12,000 legacy walks removed). Net: Q2 influences ~10 % of planner targets. Handed-over walks are getting slightly cleaner since ~29,900 (q2 p50 2.05 -> 1.96, contacts/walk 2.35 -> 2.26), but those walks rarely displace what the planner imitates. Proposed (pqv3, flags, user decides): A legacy walks count as worst and are never protected; B goal types weighted up (ACP_POOL_GOAL_W 4: ~25 % -> ~57 % of samples); C a goal buffer budget so goal tiles keep 3-5 walks (the per-tile share rule dropped 46 % in rotation 2); D later: rank across routes of a family.

## 2026-12-01 Why the planner's 4x4 stance does not move: its feedback carries no information about stance distance (coordinator, measured)
Probe of the planner on 20,000 archive samples (scratch planner_probe.py, node CPU) and the pqv2 walk logs (2,976 walks with exactly one 4x4-type crossing).
1. The planner IS learning: cross-entropy 3.41 (release) -> 3.24 (30,750) against a target-entropy floor of 2.80 (KL 0.61 -> 0.44); 54 % of its decoded footholds differ by a grid cell or more from the release's. Output = top-1 of 187 points on a 10 cm body-fixed grid, target = 10 cm Gaussian; decoded foothold is 7.6 cm (median) from the executed one (grid limit 4.0 cm).
2. The plan prefers the face: planned toe-to-face 0-2 cm in 22.5 % of crossings, 2-4 cm 16 %, median 6.5 cm (a learned mode, not grid noise). Execution deviates from the plan by -9 / +1 / +10 cm (p10 / p50 / p90), corr 0.65 - so there IS variation to learn from (the earlier "tracker lands within 0-5 cm, fixed point" reading was too strong).
3. Stance distance matters physically: executed toe 0-2 cm from the face -> toe-on-face contact in 55 % of crossings, trips 0.56; 4-7 cm -> 15 %; 15-20 cm -> 8 %, trips 0.33.
4. But the walk score the planner is fed (Q2) barely sees it: Q2 mean 9.5 (0-2 cm) vs 7.3-8.2 (>= 7 cm) against a walk-to-walk spread of 5-40; corr(executed gap, Q2) -0.15, corr(PLANNED gap, Q2) -0.02. Low-clearance crossings do not improve with distance (0.45 -> 0.56). The score is per whole walk and dominated by other events; the planner's targets are single footholds weighted by that whole-walk score (within a route only), so the weighting is nearly independent of the stance distance: no net pull.
Cause: credit assignment. The feedback is per walk, the thing to change is one foothold. Proposed (not built; user decides): per-foothold outcome weight in the planner loss - the stance foothold before a crossing weighted by what happened at THAT crossing (toe-on-face / strike / trip -> ~0; clean -> up), using the existing per-target weight path (tw, today 0.25 near a contact event); same for stair landings (unsafe landing -> down). Expected: among stance targets the share at 0-4 cm drops because 40-55 % of them carry a face contact vs 8-15 % beyond 7 cm.
Why corr(planned gap, Q2) is ~0 (3,033 one-crossing walks, parts by planned bin): (1) Q2 is dominated by the whole-walk contact count (corr 0.90 with Q2; ~3 per walk over ~960 steps), which is unrelated to the stance (corr -0.02 with the planned gap; 3.2 at 0-2 cm, 2.5 at 7-15 cm, 3.4 at 20-40 cm); (2) a trade-off: farther stance -> fewer toe-on-face (0.40 -> 0.20), strikes (0.82 -> 0.5), trips (0.54 -> 0.3) but MORE swing-brush steps (3.2 -> 4.4-5.0) and low-clearance crossings (0.46 -> 0.57): the step over the beam gets longer and the swing no higher; (3) noise: Q2 sd ~5 inside every bin vs < 1 between bins. So standing back alone is not a cleaner walk by this score: margin and swing height have to improve together.

## 2026-12-02 Step marks (pqv3 grade) mark 91 % of 4x4 crossings BAD in every stance bin
Evidence: smpf_1gpu (ckpt_031000, ACP_PQ3_W_BAD=0, W_GOOD=1), first 46 iterations: 434 crossings, 90.8 % BAD; by planned stance bin 0-2 cm 96 %, 2-4 93, 4-7 97, 7-10 93, 10-15 92, 15-20 89, 20+ 88 %. Stairs BAD: down 31 %, up 34 %. Targets at weight 0: 8.7 % of 470,815. Raw-state check 8/8 agree (small sample; rerun at 31,500). Cause: the clearance clause (sole under 3 cm over the top edge; median clearance 3.2 cm) and swing contacts mark nearly every crossing, so the grade does not separate stance distances and Part B removes crossing footholds wholesale instead of the close ones. Open: user decision whether weight 0 applies only to stance-tied clauses (toe on face before lift-off, strike/trip at the face, giant step). Detail: $T/runs/smpf_1gpu/progress.log, docs/PLAN_STEP_MARKED_PLANNER_FEEDBACK.md.

## 2026-12-02 Step marks reach only ~14 % of the planner's training samples (reference walks are never graded)
Evidence (smpf_1gpu r2, ckpt 32,000, ACP agent from code and logs): planner batch 80 % live buffer / 20 % archive; live = goal walks 13.7 %, harvest_release reference 32.0 %, other reference sets (pico, tp_*, loco, ...) 54.3 %; archive = goal 15.8 %, reference 84.2 %. zones.py grades goal envs only, so reference and harvest walks enter unmarked at weight 1 (0.25 near a contact event) and their bad steps are still taught. Weight 0: archive goal samples 23.6 %, live 9.4 % of all pushed targets. Window 31,500-32,000 vs 31,000-31,500: 4x4 walks with zero contacts 4.7 -> 6.7 %, low clearance per crossing 0.470 -> 0.476, stairs up unsafe 0.375 -> 0.390, down 0.300 -> 0.307, toe on face 0.205 -> 0.201, planned toe gap p10 3.1 -> 2.9 cm, contacts/walk 2.58 -> 2.56, success 0.492 -> 0.494. Verifier at 32,000: 68/73 agree (93 %). The same limit applies to the walk-score levers (pool rules, BAND): they reach goal walks only. Open: user decision on grading reference walks too.

## 2026-12-02 Low clearance (< 3 cm) does not predict bumps at 4x4 crossings; swing brushes are in ~89 % of crossings
Evidence: smpf_1gpu r3 walks.jsonl, 356 walks with exactly one crossing: clearance < 3 cm (213) vs >= 3 cm (143): any contact 84 vs 83 %, strike 29 vs 36 %, trip 15 vs 22 %, swing brush 89 vs 89 %, contacts per walk 3.97 vs 3.52, toe on face 21 vs 20 %. Per-walk level, one window, small sample. User had questioned it ("it is not that bad.. unless it is resulting in bumps"). Done: the tracker swing-height reward (ACP_PQ3_CLEAR) is held; Part C moved up. Open: breakdown of swing-brush events (foot, part, surface, phase, clearance) by the ACP agent.

## 2026-12-02 Reference-walk marks live (r4); swing-brush detector over-fires; on-top landings are all edge landings; falls lead training failures
Evidence (ACP agent, smpf_1gpu, 07:40 UTC): r4 live 07:26 from ckpt_033250 (BAND+REF_MARKS+CLOSE_W0). Weight 0 of occupied planner targets: reference 12.4 %, harvest 8.4 % (was ~0.5 %), goal 27.7 %, archive 3.8 %; w0 by stance 0-2 cm 93.5 %, 2-4 95.8 % (r3 88 / 81). Draft reference patch graded stair clips with crossing rules (defect, rebuilt as patch_smpf3.py with stair families). pad_routes 23/24 and pool_feedback fail with r2/r3/r4 run flags alike: bisect -> ACP_PAD_SIDEBACK=1 and ACP_PQ_GIANT_M=0.55 (tests assume off); pass with flags off. Swing-brush breakdown (CPU helper rollouts, 5 raw cases checked): 30-38 % of brush events are ordinary touchdowns, 26 % taps, ~43 % real edge/face brushes; ~70 % lead foot, ~60 % after landing, median toe clearance at the brush -0.9 cm. On-top landings: 15 % of 4x4/log/block landings, all 41 seen were edge landings. Failure causes 32,500-33,000: falls 27-51 % per family; timeouts/stalls 13-14 % on stairs up, nosed, real stairs, 4-6 % elsewhere; in-place 0.071. Open: brush metric over-counts (fix the detector before using it as a target); Part C switch ~08:40 UTC.

## 2026-12-02 The fine-tune limits held the tracker at the release: no clean-step progress from 23,000 to 34,500
Evidence:
- Since s3_ft1 started (2026-12-01 04:57 UTC, from release s3_v2 23,000) every restart, including all smpf_1gpu versions, ran with the same fine-tune limits (finetune_ft1/flags*.env, smpf flags): KL anchor to the frozen release actor on the reference envs (ACP_FT_ANCHOR_W 0.1; train.py 182 / 619), action std capped at the release's (ACP_FT_STD_CAP 1), clip 0.1, entropy 0.001, target KL 0.004, LR cap 1.25e-5 (2.5e-5 from 27,000). Set for the user's rule of 2026-12-01: "Any fine tuning has to be delicate and minute alterations."
- The policy barely moved: the LR sat at its cap from 23,000 on with measured KL ~0.001 of the 0.004 target (docs/EXPERIMENTS_4X4_LIFT.md:510).
- Clean-step numbers flat across 11,500 iterations and every planner-side change of 2026-12-02 (step marks, stance-tied weight 0, band, reference-walk marks, close-stance rule, Part C): 4x4 walks with zero contacts 4.7 -> 5.3 %, toe on face 20.5 -> 20.5 %, stairs down/up unsafe 30/38 -> 29/41 %, contacts per walk 2.58 -> 2.59, success 49 -> 51 % (31,000-31,500 vs 34,000-34,500).
- The same approach terms DID teach the behaviour without these limits: local s4x4 (2026-11-29/30, desktop 5090, ~/acp_local_runs/s4x4, from the same release; train.py defaults LR 1e-4, target KL 0.02, entropy 0.006, no anchor, no std cap; straight 4x4s ~72 %, swing_brush on) went from 4/30 to 30/30 clean crossings in ~2,000 iterations (stop 20-25 cm back, lift over). Its costs: lost turns and stairs (apparatus 24/50 vs release 46), low shuffle between obstacles, one giant step; swing_brush raised falls.
- Part C (rank-2 / >= 10 cm alternatives at remembered bad spots) came out no cleaner: 50.5 % vs 51.1 % top choice (82k graded each).
Verdict: the limits are very likely a main reason the tracker did not learn to avoid bumps; the coordinator spent the night on planner-side changes before comparing the fine-tune settings with s4x4 (the user pointed at the s4x4 result). Not separated yet: anchor vs std cap vs LR/KL (loosened together).
Done: r9 restart 2026-12-02 12:04 UTC from ckpt_034500 with LR cap 1e-4 (actor and planner), target KL 0.02, entropy 0.006, clip 0.2, std cap off, anchor weight 0 (user go), Part C off; all 4x4 + stair families kept (not straight-only), swing_brush off, approach terms, strike perturbation, band, reference-walk marks and close-stance rule unchanged. Rollback if success falls > 5 points over two windows, falls rise clearly or stall / in-place doubles.
Open: first windows at 35,000 / 35,500; watch forgetting (turns, flat, stairs), shuffle and giant steps (step length), falls.

## 2026-12-02 Does the tracker place the foot where the planner asks? Roughly yes, but the target is noisy and moves during the swing; Part C's "51 % / 51 %" says nothing about execution (helper agent, CPU only, read-only)
Question (user): "Find out why the tracker is not placing the step where the planner asks it to. I don't believe that is true." Coordinator's claim under test: execution decides clean vs bad steps more than the planned foothold.
Method: CPU MuJoCo rollouts of ckpt_034500 (the r9 start point) with the run code and the live process's ACP_* flags (Part C on, as at 34,500), 64 goal envs x 2,500 control steps, families flat_turns, single beams, beam fields, stairs up / down, ext stairs, nosed stairs, levels sampled from the checkpoint. A = training conditions (observation noise on, strike perturbation on), B = strike perturbation off, C = eval mode (no observation noise). Per touchdown (first contact Fz > 1 N after >= 5 airborne steps; "loaded" Fz > 100 N gives the same numbers): executed sole-centre contact point vs the planner's noise-free target plan_w (also the sole centre: data.POINT; same point, world frame), and vs the noisy target the tracker actually observed (read back from the actor observation). Classes from the terrain under the swing. Scripts were in /tmp on the node (deleted).
Code facts: (1) The planner is re-decoded every control step (env.observe), so the target moves under a swinging foot; in A it changes by > 5 cm 5.5 times per swing on flat, 6.6 at 4x4 approach, 11 at 4x4 landings and stairs up; 1.2-5 times in C. Target at touchdown vs at lift-off differs by 7-16 cm (median), 17-35 cm (p90). Raw cases show it flipping between two footholds a step apart. (2) The tracker sees the target plus fresh U(-0.1, 0.1) m noise per axis every step (env.py ~806, ACP_PAPER_DR=1; paper Table S2), and the planner's inputs are noisy too (proprioception, scan N(0, 0.03)), which is what makes the target flicker in A. (3) Placement precision is close to unrewarded: track_planned_contact = 1.5 exp(-|p - p_hat|^2 / sigma_c^2) with sigma_c = 1 m (paper value), computed every step and not only at touchdown. A 10 cm error costs about 0.015 reward per second against move2goal 40.
Placement error, A (training conditions), executed minus target observed one step before touchdown, cm, along / across the step direction p10/p50/p90, |e| p50/p90:
- flat (n 1,023): along -12.6/-3.0/+3.6, across -4.7/0.0/+4.5, |e| 5.5/13.6; within 3 cm 20 %.
- 4x4 approach stance (n 195): along -49/-4.7/+3.8, across -9.8/+1.1/+12.9, |e| 7.3/54 (the tail is the target already on the next foothold).
- 4x4 landing (n 226): along -18/-5.6/+4.5, across -8.6/-0.5/+6.5, |e| 9.6/21.
- stairs up (n 478): along -24/-2.7/+4.5, |e| 7.0/28. Stairs down (n 463): along -16/-0.9/+9.3, |e| 7.9/22.
- vs the mean of the noisy targets the tracker saw during the swing: |e| 4.5 (flat), 7.5, 8.7, 6.9, 7.9 cm: the foot follows the average command better than any snapshot.
- B (strike perturbation off): the same within about 1 cm in every class, so the perturbation is not the cause.
- C (eval mode, no observation noise): flat |e| 2.9/8.3 (51 % within 3 cm), 4x4 approach 5.3, 4x4 landing 6.6, stairs up 6.3, stairs down 7.0 cm median; along-step bias -2 to -3 cm (lands slightly short).
- 4x4 approach, sole centre to the face along the crossing direction (A, n 142): executed 10.5/17/38.5 cm, planned at touchdown 7.1/21/41.5, at lift-off 7.1/23/44.5. Executed minus planned-at-touchdown -9.0/+1.0/+9.5 cm: this reproduces the coordinator's -9/+1/+10. In C it is -5.6/+0.5/+7.1.
Hand-checked from raw per-step state (rollout A, 5 cases): flat touchdown 6.2 cm short of the last target, which flickered ±5-10 cm each step (about 2 cm from the swing-mean target); 4x4 approach: the target alternated between the stance foothold and one 85 cm ahead during the last 4 steps (the 54 cm tail is switching, not a miss); 4x4 landing: target steady, foot 6 cm to the side; stairs up: 14 cm short of a target that drifted forward 10 cm during the swing; stairs down: 2 cm.
Part C: (a) live metrics, last 400 windows to 34,626: top-1 at bad spot clean 51.8 %, alternative 51.2 %, ALL grades 51.4 %, and the two groups together hold 88 % of all grades (579k of 662k). "At a bad spot" covers almost every graded step, so both groups are the population. (b) A grade is credited to the env's NEXT grade of any foot and any kind within 2 s (pq3_alt.py LAT_T), not to the step that went to the spot. In rollout A the graded foot is not the foot that triggered it in 33 % of cases (B 30 %); the graded foothold lies a median 19 cm from the nearest stored bad spot (p25 8, p75 28 cm), and only 32 % lie within 10 cm. (c) The alternative is at least 10 cm from rank 1 (MIND 0.10), about the size of the placement scatter (±9 cm p10/p90) and of the planner's flicker during a swing.
Verdict: The tracker does follow the planner. The bias is small (median -1 to -6 cm along the step, about 0 across) and it tracks the swing-average command. Per step the scatter is real: 5.5 cm flat, 7-10 cm on obstacles (median), 14-28 cm at p90 in training. About half of that on flat comes from the target noise added by design (eval mode halves it). The rest is tracker imprecision that sigma_c = 1 m does not pay to remove, plus a plan that moves under the foot. The -9/+1/+10 spread does not show that "execution decides more than the plan": it compares against one snapshot of a target that moves 7-16 cm during the swing. The Part C 51 % vs 51 % says nothing about execution or about the alternative foothold, because the metric credits nearly every grade and often a different step. What explains the bad steps is not settled here. The evidence points at the plan (planned stance and landing footholds, re-decoded every step) more than at execution: the median planned-to-executed offset at the approach stance is +1 cm.
Open: (1) per-step planner flicker during a swing (training noise into the planner) is a candidate cause of mid-swing retargeting at obstacles; to quantify, measure crossing outcome against the number of target changes per swing. (2) If Part C comes back, grade the step that actually landed at the spot (same foot, the foothold within a few cm), not the env's next grade. (3) sigma_c = 1 m (paper) gives no landing-precision pressure; a tighter touchdown-only term is a recipe decision for the user. (4) Lag numbers in the rollout's attribution log looked inconsistent (p50 exactly 100 steps) and were not used.

## 2026-12-02 CONFIRMED: the fine-tune limits were the blocker - face bumps fell within ~400 iterations of loosening them (biggest mistake of 2026-12-01/02)
User (2026-12-02): "this could probably be the biggest mistake so far in the past two days".
Evidence (TensorBoard, run node_smpf_1gpu, r9 = restart 12:04 UTC from ckpt_034500 with LR cap 1e-4, target KL 0.02, entropy 0.006, clip 0.2, std cap off, anchor off; running means since the restart, ~34,890 vs the flat 31,000-34,500 level):
- Toe on the face before lift-off (approach/rate_face_before_lift): 0.19-0.21 through all six versions r1-r6 (31,000-34,500) -> ~0.135.
- Strikes per crossing (zone/strikes_per_crossing): ~0.32 -> ~0.19 (-40 %). Trips per crossing: ~0.18 -> ~0.155. Grazes ~0.006 (flat). Strike severity ~0.72 -> ~0.745 (fewer strikes, slightly harder).
- Stance: executed minus planned toe gap -2.7 -> -0.8 cm (the foot no longer creeps toward the face), executed toe gap 6.4 -> 7.7 cm; planned gap ~9 -> ~8.5 cm (unchanged) - the tracker, not the planner, was putting the toe 0-2 cm from the face.
- Swing clearance: toe mean 2.5 -> 4.5 cm, toe p50 3.5 -> ~5 cm, toe p10 -8.7 -> -7.7 cm, heel mean 13 -> 17.6 cm.
- Stairs down: far-from-riser landings 0.85 -> 0.72, rear-foot support 0.225 -> 0.240 m; nosing contact ~0.025 (flat).
- Action std 0.22 -> 0.38 (exploration widened; watch falls / success).
What went wrong:
- The fine-tune from release 23,000 (s3_ft1, 2026-12-01) and every restart since ran with LR <= 2.5e-5 (pinned at the cap, measured KL ~0.001 of 0.004), clip 0.1, entropy 0.001, action std capped at the release's and a KL anchor to the release (0.1), set for the rule "delicate and minute alterations". That held the tracker at the release, which walks into the faces. ~8,000 fine-tune iterations (23,000-31,000) plus 3,500 overnight (31,000-34,500) did not move face contacts.
- The coordinator read the plateau as a planner / credit-assignment problem and spent the night on planner-side changes (step marks, stance clauses, band, reference-walk marks, close-stance rule, Part C) and on a wrong claim that the tracker misplaces footholds (disproved by raw rollouts: median offset 1-6 cm). The optimiser state (LR at its cap, KL far below target) and the local s4x4 run that HAD learned the behaviour with LR 1e-4 / KL 0.02 / no anchor were not compared until the user pointed at s4x4.
How to avoid it: at a plateau, first check whether the LR sits at its cap and the KL far below its target, and diff the limits against the last run that learned the behaviour (memory: check-training-limits-first); verify claims with raw sim data before building on them.
Open: first full r9 windows (35,000 / 35,500) for success, falls, stalls, turning and the walk-log clean-step numbers; official-course and 306-route scores of r9 checkpoints (the desktop scorer does not yet score smpf exports); the planner-side changes stay on in r9, so their own contribution is not separated.

## 2026-12-02 What "instability per handed walk" measures, and why it rose under r9
Definition (acp/pool.py:203 walk_quality, computed by the planner recorder for every successful walk handed to the planner, so during training WITH the policy's sampling noise): S = roll95 / 6 deg + pitch95 (deviation from the walk's median pitch) / 6 deg + rate95 (torso roll/pitch rate) / 60 deg/s + lateral sway / SWAY_REF + 4 x poor footholds / footholds (roll95 etc. = the walk's 95th percentile; each term ~1 at the reference size). Used: 0.2 x S in the walk score (Q = C + 0.2 S; Q2 weight stab 0.2) that ranks walks for the planner's replay; it is NOT a tracker reward term. TensorBoard KEY/instability_per_handed_walk = mean S of the walks handed in each 25-iteration window (ops/tb/key_metrics.py).
Rise under r9 (loosened limits, 12:04 UTC): 5.0-5.1 (31,000-34,500) -> 6.16 at 35,076, together with action std 0.22 -> 0.48. The tracker's own reward terms over the same windows (raw means, 34,000-34,500 -> 35,000-35,250): action_rate penalty -0.0059 -> -0.0206 (3.5x: jerkier step-to-step actions), goal/ang_vel_xy -0.0016 -> -0.0030 (torso roll/pitch rate ~2x), goal/flat_orientation -0.0035 -> -0.0040 (tilt slightly up), err/base_rot ~0.45 rad (flat). Falls flat (~0.40), success 0.51-0.53.
Reading: the rise is mostly jerk and torso rate from the wider sampling noise (sampled actions jitter step to step), not more tilt or worse footholds; the deployed policy uses the mean action, so the evals (deterministic) are the check. Effects: small on the planner (0.2 weight in the walk ranking), none on the reward directly; a real risk only if the mean action also becomes jerky (hardware stress) or falls start rising. Done: r10 halves entropy (0.006 -> 0.003) and caps action std at the restart checkpoint's value (user). Open: confirm S plateaus/falls in r10; check the eval's (mean-action) jerk / torso rate at 35,000 vs 34,500.

## 2026-12-02 Why the planner's foot target moves during a swing, and does it cause face bumps? It moves for three reasons; it does not measurably cause face bumps (helper agent, CPU only, no changes)
Question (user): "why planner keeps changing its contact points so many times", then: no change "unless you think it contributes in any way to bumping into the faces".
Method: CPU MuJoCo rollouts of ckpt_034500 with the run code and the live r9 process's ACP_* flags (Part C off, ACP_PAPER_DR=1, approach terms, strike perturbation): 64 goal envs x 2,500 control steps, families single beams 4, beam fields 4, stairs up / down 2, ext / nosed stairs 1. Seeds 1 and 2 in training conditions (observation noise on), seed 1 in eval mode. Each step the planner was also decoded with clean goal, clean scan, clean history and all clean (open loop on the same states; seed 3, 1,500 steps, float32). Swing = Fz < 1 N for >= 5 steps. Near-face swing = a beam-family swing whose toe was within 40 cm of a face at lift-off (n = 2,269). Bump = the zones face force on that foot (face_contact_any_phase input) or a strike/graze event during the swing. Toe on face = face force in the stance before lift-off. Planned stance distance = planned toe to face one step before the stance touchdown (zones planned_near_face distance minus the toe offset). Scripts: session scratchpad flk/ (flk_roll.py, flk_an.py, flk_q3.py, flk_pre.py); node copies in /tmp deleted.
How the target is made (planner.py decode, env.py observe): every 50 Hz step the planner gives, per body, a log-probability over the 187 points of a 17 x 11, 10 cm grid fixed to the robot (body-yaw frame, centred on the base), and the target is the top-1 point. No hold, no hysteresis, no swing phase. The label it learned (label_core) is each body's next contact onset within 1.5 s: for a swinging foot that is its landing, for a standing foot its next foothold (a step ahead), so near a touchdown or at a stance in front of an obstacle two different footholds are both "right". Noise (paper Table S2): goal U(+-0.2), scan N(0, 0.03), proprioception noise go into the planner; the U(+-0.1 m) contact-target noise is added only to what the tracker sees (ptgt_o), not to plan_w and not to the planner input.
Why it changes (training conditions, > 5 cm step-to-step changes in plan_w): 5.1 per swing over all swings, 6.6 per near-face 4x4 swing, 9.0 per swing over a 4x4, 7.1 on stairs; eval mode about half (0.21 vs 0.45 changes per airborne step). (a) Near-ties: the top-1 point holds a median 12 % of the probability mass; 55 % of changes come when the old top-1 led by < 0.1 log-prob, and in about half the new target was the previous step's second choice. (b) The grid moves with the robot: 88 % of changes are 15 cm or less (median 10 cm, one grid cell). A fixed spot on the ground has to hop to the next cell as the base walks, so some hopping is built in, even without noise. (c) Input noise: with clean inputs the change count falls by 41 % (near-face 6.6 -> 3.9; clean scan alone -1.6, clean history -0.4, clean goal -0.2). (d) Step-index ambiguity: changes > 30 cm are 3 % of changes but occur in 8-11 % of swings (14 % on stairs), and they stay with clean inputs (8 %). Hand case: a foot stuck at a face for 6 steps, and the target jumped 61 cm to the next foothold (the 85 cm flips of the placement check). These causes overlap; the shares are not additive.
Does it cause face bumps? No measurable effect. (1) Swings with more changes do bump more (near-face, stratified by planned stance distance: 5+ vs 0-1 changes +18 +- 3 points), but bump swings are longer (17.5 vs 13.9 steps), and the change rate per airborne step is the same before a bump (0.47), after it (0.46) and in swings without a bump (0.45); eval mode 0.21 / 0.21 / 0.21. (2) Changes in the first 8 airborne steps, before any contact, do not predict a later bump: 3+ vs 0 changes +0.9 +- 4.6 points, stratified; flips before contact -9 +- 3.5. (3) Holding each foot's target from lift-off to touchdown cut the changes from 6.6 to 0.6 per near-face swing and did not change the bumps: bump 36.5 -> 36.4 %, stratified difference +0.4 +- 1.4 points; toe on face 24.1 -> 23.3 %; face before lift per crossing 0.253 -> 0.244; strike severity per crossing 0.288 -> 0.286; success 60.2 -> 59.3 %; falls 35.3 -> 35.7 %; stairs down unsafe 25.4 -> 24.9 %, up 31.2 -> 34.7 % (n about 300 each). Hysteresis (keep the old target unless the new one is at least 2x as likely; 6.6 -> 1.2 changes): bump -1.5 +- 1.4 points, success 59.9 %, stairs down unsafe 31.3 %. The freeze is outside the training distribution, yet success and falls did not change, so that limit seems small here. It is still one checkpoint, two seeds, about 2,100 near-face swings per arm: an effect under about 3 points cannot be ruled out.
What does go with bumps: the planned stance. Near-face bump rate is 48-54 % when the planned toe is under 4 cm from the face or past it, 41-47 % at 4-20 cm, and 28 % when the planned target is not in front of a face. Toe on face is 51-54 % vs 13-19 %. Flicker in the approach swing goes with a closer stance (approach swings with a flip: planned stance median 0.5 cm, executed 2.5 cm, vs 6.5 / 7.5 cm with 0-1 changes), but freezing it did not shift the close-stance share (planned < 5 cm: 0.53 base, 0.53 freeze).
Real robot / deploy: deploy/acp/acp_deploy/core.py runs the planner every policy step with top-1 and no hold, from the depth map refreshed at 25 Hz. In the 2026-11-30 robot logs (s3all8_27000, s4x4_25250) the body-frame foot target jumps by more than 5 cm 7.4-10 times per second per foot while walking, and by more than 30 cm 0.2-0.3 times per second. That is about the sim eval-mode rate (10.5 per second), so the same flicker is on the robot. The paper (our pipeline notes, agentic/state/acp.md stage 2; the PDF is not in the repo and was not re-read) describes a per-step top-1 planner with no hold.
Checked by hand from raw per-step state (5 cases): a 9-change swing hopping between neighbouring cells (indices 125/114/113/102/112, top-1 lead 0.001-0.37) that bumped at touchdown; the 61 cm flip after the foot stalled at the face; a 1-change swing over a 4x4 that landed 14 cm short of a steady target; freeze (target constant while the raw decode hopped; the bump came 2 steps after lift-off from a toe already at the face); hysteresis (target held through 10 cm cell hops). An earlier pass stored the counterfactual targets in float16 (6 cm resolution at 110 m world x) and inflated those counts; it was re-run in float32 and only the float32 numbers are used.
Verdict: the target moves because of near-tie top-1 picks on a 10 cm grid that moves with the robot, input noise (about 40 %), and occasional switches between "this step" and "the next step". It does not measurably contribute to face bumps: holding the target from lift-off removed 90 % of the movement and left bumps, toe on face, strikes and success unchanged within about 1.5 points. Bumps follow where the stance was planned. User decision (2026-12-02): no change.
Options for later, not next steps: (1) If a steadier target is wanted for the real robot (looks, or the student's map), hold the target from lift-off to touchdown or use hysteresis at deploy: no retraining, and offline neutral in sim. (2) Top-k weighted decode (ACP_DECODE_K) or decoding in world coordinates would remove the cell hopping. Both change what the tracker sees and would need a check, possibly retraining. (3) The face-bump lever is the planned stance distance (planner labels / pool), not the swing flicker.
Open: (1) one checkpoint and two seeds; repeat on the newest r9 checkpoint if the question comes back. (2) Stair-landing outcomes per swing were not split by flicker; only totals per arm were compared (above).

## 2026-12-02 ALERT: checkpoint 35,000 (500 iterations into r9's loosened limits) falls at the 4x4s on the official course
Desktop eval (eval-smpf-watch, perfect maps, mean action): official course ours_v2 47/50 at 34,500 -> 24/50 at 35,000; failures: 18 falls (pelvis tilted 60-66 deg) in the 4x4 section, 7 on the ramps, 1 stall; 4x4 section completed 50 -> 32. Our apparatus 35 -> 18/50 (falls 11 -> 23, stalls 4 -> 8); with training's strike perturbation 35 -> 28. 300 routes 274 -> 271, stumble penalty 3.67 -> 4.37; strike routes 275 -> 275 (pen 3.71 -> 4.39). Side hits per trial on the official course 28.1 -> 30.9.
Contrast: training metrics over the same iterations improved (toe on face 0.205 -> 0.11, strikes/crossing 0.33 -> 0.16, stairs down unsafe 0.29 -> 0.20; training falls ~0.40 flat). Training runs with sampling noise (action std 0.22 -> 0.48); the eval and the robot use the mean action.
Not yet known: whether the mean action is the problem (policy adapted to wide noise), forgetting outside the goal families, or a transitional state 500 iterations into the change; renders of the 4x4 falls needed. r10 (entropy 0.003, std ceiling 0.4929) running since 35,099; next eval lines 35,500 (routes) and 36,000 (all).
Renders of the 35,000 4x4 falls (eval/render.py on the saved trajectories, seeds 2001, 2013, 2024; eval/out/smpf_035000_ours_v2/apparatus/perfect_*/renders/): same pattern in the ones checked (2001, 2024): side hits while crossing the V of angled 4x4s with a hard turn (yaw command -0.5 to -1.0 rad/s, waypoint 9/32), then at waypoint 10/32 "A2 region past the back 4x4 (holding)", commanded speed 0, the robot stands with its feet close together right against the back 4x4, a foot kicks the 4x4 side (peak 840-1390 N) and it tips over (pelvis 64 deg). The falls happen while holding still next to a 4x4, not during a giant step or a high lift. CORRECTION (user, 2026-12-02, from the render): "It stepped fine on the 4x4 but fell after taking back step into it" - the crossing itself was fine; at the hold point the robot stepped BACKWARD into the 4x4 it had just crossed and fell. Open: why the back step (overshooting the hold point and backing up to it, the hold heading / yaw correction, the side/back-step pad phases ACP_PAD_SIDEBACK in training) and whether the planner's map covers the area behind the robot.
Route-eval 4x4 falls at 35,000 (renders eval/out/smpf_035000_routes/fall_renders/, all 3 falls among 76 4x4-family routes): beam_fields L5 r3 (final waypoint, holding / turning in place, yaw 0.9-1.0 rad/s, commanded speed 0), beam_pile L9 r11 (waypoint 5/7 "turn in place to -112 deg, stand 1 s"), beam_pile L4 r14 (waypoint 3/7 "turn in place to 150 deg, stand 1 s"). All three fall while TURNING IN PLACE / HOLDING among or next to 4x4s, with foot and knee side hits - the same situation as the official-course falls (hold point past the back 4x4, back step). Crossings themselves were fine. Render note: the beam_fields tile drew no beams (dress missing for that tile; side hits are still listed) - fix before using those renders.
DIAGNOSIS (desktop CPU, 2026-12-02, raw qpos + forward kinematics on the saved trajectories, single-seed re-runs with the planner's outputs logged; scratch scripts not kept): the back step is not commanded and not a turn; the 35,000 TRACKER does not stand still when it has no contact targets, it creeps backward, and at A2 the 4x4 is right behind it.
- Geometry: the A2 hold point (3.37, 1.83), heading 44.3 deg, is 0.227 m from the back 4x4's far face (beam axis at 43 deg, 0.088 m wide, top 0.126 m), and the hold heading points straight away from the beam: the beam is directly behind the robot. Hold = pelvis within 0.20 m, so the pelvis may stand 0.03-0.43 m from the face. Robots arrive with the pelvis 0.20-0.26 m from the face and the rear ankle 0.07-0.25 m from it.
- 35,000, seeds 2024 / 2013 / 2001 (checked by hand): arrival overshoot is small (pelvis past the hold point by 0.035 / 0 / 0.055 m) and the heading error is 1-11 deg. Then, with both feet planted and the eval command zero (goal = 0.02-0.25 toward the point, ahead), the pelvis drifts BACK 0.18 / 0.12 / 0.22 m in 1.0-1.5 s (about 0.1-0.15 m/s) until it is behind both ankles; the robot then takes back steps to catch itself, the pelvis leaves the 0.20 m disc (the eval switches to "walk to the point": vx +0.2, yaw +0.4 to +1.0 rad/s), and the next back step lands on top of or on the edge of the 4x4 (left ankle at -0.087 / -0.022 / -0.077 m past the far face, ankle height 0.19-0.28 m) -> fall (pelvis 64 / 62 / 64 deg).
- Planner during the hold: no foot targets (occupancy of both feet 0.03-0.47, under the 0.5 threshold) at 34,500 and 35,000 alike; it places targets behind the robot (x 0 to -0.3 m, one 0.11 m past the far face) only after the drift has started the stepping. The planner's map covers the area behind (17 x 11 scan, x -0.8..+0.8 m); the TRACKER's scan (9 x 7, x -0.2..+0.6 m) sees only 0.2 m behind the pelvis, so at arrival the beam is at or just past its back edge; the catch steps are made almost blind to it.
- 34,500 on the same seeds: no back steps; the pelvis stays 0.20-0.225 m from the face with both feet planted (drift <= 0.03 m) and all three succeed (32/32). Across all saved trajectories, station holds: A2 mean pelvis speed along the heading -0.057 m/s at 35,000 (n 34, hold lost in 23) vs +0.046 at 34,500 (n 15, lost 0); share of all station holds drifting back faster than 0.05 m/s 22 % vs 1 %. The other stations have nothing behind, so the same drift is harmless there.
- Flat stand, 20 s, zero command (harness --stand, apparatus flat): pair 35,000 moves -0.46 / +0.15 / -0.57 m (3 seeds); pair 34,500 -0.10 / -0.02 / -0.02 m. Swapped pairs, 5 seeds each: tracker 35,000 + planner 34,500 -0.23 / -0.16 / -0.16 / -0.16 / -0.45 m (all backward); tracker 34,500 + planner 35,000 within -0.12..+0.01 m. On the course: tracker 34,500 + planner 35,000 succeeds on seeds 2024 and 2013; tracker 35,000 + planner 34,500 falls on both (2024 at waypoint 30, 2013 at waypoint 7). Cause = the 35,000 tracker's standing (the mean action of a policy trained 500 iterations with action std up to 0.48), made worse by the 35,000 planner.
- 35,500 (r10, entropy 0.003 + std ceiling): flat-stand drift -0.12 / +0.01 / +0.02 / +0.03 / -0.11 m (5 seeds, close to 34,500); A2 seeds 2024 and 2001 pass, 2013 still falls at A2.
- Training vs eval: smpf r9/r10 run ACP_PAD_SIDEBACK=1 with pad routes on 25 % of eligible goal episodes (flat_turns / corridor / ext_slopes at every level plus any goal family at levels 0-4, so with the smpf family weights: the beam and stair tiles at levels 0-4). Back phases put the target 0.8-1.2 m behind at random walk-segment ends, not tied to an obstacle just crossed; no training episode stands at a station 0.2 m past a beam facing away from it. The eval's A2 hold does not ask for a back step (its training analogue is the pad stop phase, goal (0, 0, heading error), paid after 0.8 s planted and capped at 2 s, and the goal-route final stand). The pad back phases may have taught the tracker that drifting backward is cheap, but the trigger here is a standing defect, not a commanded back step.
- Options (none applied): (1) gate every checkpoint on a 20 s flat stand with the mean action (pelvis drift < 0.10 m, few steps) and on the A2 hold seeds before it is called a candidate; 34,500 passes, 35,000 fails, 35,500 borderline. (2) Training: penalise pelvis drift from the anchor in pad stop phases and the final stand (and lengthen them past 2 s), add stops right after a beam or stair crossing on the beam tiles, judge stand quality with the deterministic policy. (3) Lower the action noise (r10 already does; 35,500 stands much better) or roll back to 34,500 for the robot. (4) Longer term: a tracker scan that reaches farther behind (new observation, retrain), so catch steps can see the beam. The course's A2 point is the official layout and stays.

## 2026-12-02: stairs / beam-field renders missing solids: render defect only (physics and training have them)
- User: the nosed-stairs render (smpf 35,500, nosed_stairs_L6_v1 r0) showed treads as floating boards, and the beam_fields_L5_v2 r3 fall render (smpf 35,000) showed no 4x4s although the eval logged 4x4 side hits.
- Cause: `models/acp/render_walk_default_look.py` (the "MuJoCo default look" patch exec'd by the clean-render helper) moves every export box that is in the walk raster (`box_in_raster`) to geom group 5 (not drawn), assuming the physics `phys_flat_*` floor plates draw them. Tile courses have no plates (their physics is the height field + `solid_*` boxes, neither drawn in the dressed view), so all stair_body boxes and all 4x4 beams (every beam on these tiles is in the raster) vanished. eval/dress.py itself draws them correctly (opaque, right pose).
- Eval physics (MuJoCo model from eval/ladder.py tile() + eval/x2.py): nosed_stairs_L6_v1 has 6 `solid_*` (stair_body) + 6 `wall_*` (stair_step) boxes, beam_fields_L5_v2 10 `solid_*` (9 beams + support), every one equal to its npz box (pose, size, quat error 0.0000, contype 1), plus the height field. Horizontal mj_ray at each box's open side face hits that box at exactly the face (0.400 m from a start 0.4 m out); stair risers hit the lower step's body first, as they should.
- Training (node acp, smpf_1gpu, data cfg finetune_ft1/cfg/ft_s3_df.json, goal_tiles_v5z.json): nosed_stairs_L6_v1 is a training tile (8 goal routes) with 12 tile_walls solids equal to the npz boxes (offset +92.0, +152.05). beam_fields_L5_v2 is not a training tile (eval-only); the family ext_beam_fields trains on 10 tiles, e.g. beam_fields_L5_v0: 7 tile_walls solids = its 7 npz beams with full quats. Realism gate in progress.log: solid audit 0 for ext_nosed_stairs and ext_beam_fields; stage-3 object audit loaded 3423/3423 (nosed stairs) and 1830/1830 (beam fields; 77 flat covers < 4 cm left as ground). Not a training issue.
- Fix (render only): the helper re-shows in-raster dress boxes when the model has no `phys_flat_*` plates (stair_zone markers and the ground box stay hidden). Re-rendered: eval/out/smpf_035500_routes/clean_renders_fixed/nosed_stairs_nosed_stairs_L6_v1_r0_chase.mp4 and eval/out/smpf_035000_routes/fall_renders_fixed/beam_fields_beam_fields_L5_v2_r3_chase.mp4; frames checked (stair bodies under treads, all beams present, side-hit ball at the right foot on a 4x4 at t 10.49 s as logged). Helper and probes: eval/out/render_fix_20261202/.
- Open: the same guard belongs in models/acp/render_walk_default_look.py (ACP track's file; not edited by the eval monitor). Every earlier clean render of a tile course made with that patch (beam, stair, block tiles) is missing its in-raster solids and should be re-rendered before it is shown.

## 2026-12-02 The eval's "clean" misses feet on 4x4 tops, half-off stair treads and edge landings; new strict per-step check (eval monitor)
- Defect: the harness's `clean` is success with zero side hits; `edge_landings` is the ground under the sole departing > 3 cm from a plane in the 2 cm walk raster, taken at the first 40 N frame. Neither looks at what the sole actually stands on. User, looking at renders called clean: "That is a step in the beam; stair walk is clean, but foot still halfway out; and that step is the giant step we want to avoid."
- Evidence (smpf 35,500, both harness-clean, side hits 0, edge_landings 0): single_beams L6 v2 r4 - left foot on the 4x4 top at 4.58 s (45 % of the sole on the top, heel tip 2 cm from the edge) and again 5.20 s, right foot tilted on its edge at 5.04 s (sole 1.2 cm over the footprint); render frame 4.98 s shows the left foot standing on the beam. Its crossing step measured 0.45 m ankle separation along the walking direction (stride 0.52 m, ankle 0.28 m above lift-off), under the training's 0.55 m giant limit: the "giant" look is the high, long stride onto the top, not a > 0.55 m straddle. nosed_stairs L6 v1 r0 - six up-landings 2.70-5.70 s with 47-67 % of the sole on the tread (render frame 2.70 s: heel off the board's back edge), plus 2 more at 15.5 s.
- New check: `eval/strict_clean.py RUN_DIR...` (post-processor; harness numbers unchanged). Re-reads traj/<seed>.npz, forward kinematics of the soles, exact course boxes over the raster; per touchdown (>= 3 loaded frames, graded 0.1 s later): on_top (>= 10 % of the sole on a 4x4 / log / block top, or the sole > 1 cm over its footprint) with edge; stairs tread_overhang (down: support < 75 % or heel tip within 3 cm of the nosing; up: < 80 %; level in a stair zone: < 75 %); giant (> 0.55 m at a 4x4 crossing landing). Strictly clean = success, zero side hits, on_top, tread_overhang, giant. Writes strict.json per route, strict_summary.json per eval folder, and ranked tables of the training's placement metrics (toe-to-face at lift-off, face contact, strike, toe / heel clearance, landing past / on top, step, stair support / nosing / heel gap / riser contact) in eval/out/strict_clean_20261202/ (routes_sorted, crossings_sorted, stair_landings_sorted, top_bottom.md; score formulas in the script docstring).
- Result (4x4 + stair routes, 156 per checkpoint, all with trajectories): strictly clean 15 / 14 / 12 at 34,500 / 35,000 / 35,500 against harness-clean 21 / 26 / 22. No route with a 4x4 crossing is strictly clean at any of the three; the only strictly clean beam-family route (single_beams L7 v2 r0) never crosses a beam; strictly clean stair routes have only level landings (no climb). Of 1,112 4x4 foot crossings, 504 land on a top, 568 have a swing strike, 761 lift off with the toe < 5 cm from the face. Stair landings with tread_overhang: 324 / 518 / 501.
- Verified by hand against legs-view frames: the two user cases, real_stairs L3 v4 r6 11.28 s (toe on the step edge, 1 % of sole, slides down), beam_fields L9 v2 r5 6.88 s (giant 0.66 m in a fall), single_beams L9 v1 r0 6.18 s at 35,000 (foot on the 4x4 top; first version of the check missed it at 9 % sole support, fixed by the footprint rule). Renders: eval/out/strict_clean_20261202/verify/ and renders/.
- Watcher: eval/out/smpf_watch/watch_smpf.sh now appends `strict a/b (on_top, overhang, giant)` after each routes number (backup .bak_20261202).
- Open: limits of the check - 50 Hz record (touchdowns re-graded 0.1 s later; clearance from 4x sub-sampled poses), surface tolerance 2 cm, terrain-park "stairs" blocks treated as stair geometry, beam_pile counts stepping on beams as on_top although that tile allows it.

## 2026-12-02 Why r9 learned to step ONTO 4x4 tops and to hang the heel off stair treads: the stance-near-face penalty (lambda 2) became affordable once the fine-tune limits were loosened (helper agent, read-only, live code smpf_1gpu/code)
- Cause (both A and B): `app_stance_near_face` is the largest shaping term (weighted -0.247 / step at 34,000-34,500 vs move2goal +0.258) at 44 x lambda 2.0 = 88 / s per foot, (1 - d / 15 cm)^2 for a planted foot whose toe is within 15 cm of a rise of 4-45 cm ahead (approach_terms.py:65, 223; zones.py:679; face test zones.py:146, 324-336). It has no family mask, so it fires on stair risers (15-17 cm). lambda sits at its cap 2.0 the whole time because the stance-gap rate (0.65-0.83, target 0.20) counts stair risers too (zones.py:759-760, approach_terms.py:244). `liftoff_distance` (+6 per crossing, full at lift-off toe >= 15 cm) pulls the same way (approach_terms.py:77). From r9 (start ckpt_034500) the tracker cut that term in half (-0.247 -> -0.120 / step) by lifting off farther from faces: lift-off toe-to-face median 34,000 -> 35,750: stairs_up 6.1 -> 12.9 cm, nosed stairs 8.0 -> 15.2, real stairs 7.7 -> 12.1, single beams 8.4 -> 11.8, beam fields 8.5 -> 10.4 (metrics zone/lift_toe_to_face_p50/<family>).
- A, 4x4 tops: nothing in the tracker reward charges a landing on a top. on_top (zones.py:585) enters only the step-mark grade; with ACP_PQ3_W0_CLAUSES=stance it is code 3 = planner weight 1 = still taught (zones.py:880-887, pq3.py:41-44, 119). A foot on a top has no rise ahead (dft inf), so no stance charge; face contact / strike need the toe below the top (zones.py:595, 682); liftoff and clearance are paid at the crossing or touchdown, also on a top (zones.py:707-714); swing_clear (the only term with ~on_top, zones.py:895) is off; walk score v2 cross parts are gap / face / clearance / brush only, no on-top part (pool.py:273). Per crossing, foot planted 0.6 s at lift-off toe d: d 3 / 5 / 10 / 15 cm costs -33.8 / -23.5 / -5.9 / 0 plus liftoff 0 / 0 / +3 / +6; a clean step over a 9 cm 4x4 needs d + 33 cm of toe travel (48 cm from 15 cm), landing on top d + 5-9 cm. Landing on top from 15 cm = +6 liftoff +2 clearance, no penalty: cheaper than any clean step-over from < 15 cm and than a strike (176 / s face contact at 200 N, -17.6 per 0.1 s, plus stumbling, planner weight 0). Training trend (zone/landed_on_top_share, per 250 its from 34,000): single beams 0.372, 0.375, 0.404, 0.455, 0.467, 0.486, 0.503, 0.508; beam fields 0.377, 0.385, 0.397, 0.425, 0.438, 0.454, 0.474, 0.476. Not logged as such in pq3 grades (code 3 folded into bad, pq3.py:131) or walks.jsonl parts.
- B, stairs up: treads 24-25 cm vs the 22 cm foot (pq3.py:14), so a fully supported foot has its toe 2-3 cm from the next riser and pays the stance term. Per up landing (0.6 s, lambda 2): toe 3 cm / support 100 % net -33.8; 5 cm / 91 % -23.5; 8 cm / 77 % -9.7; 10 cm / 68 % -2.9; 15 cm / 45 % +6.0. Heel overhang costs nothing in the tracker: the stairs-up grade (support < 80 % or a hit, zones.py:446-448) only sets planner weight 0; there is no up-landing reward (desc_* terms are down only). The term fires on 73-91 % of up riser crossings (approach/rate_stance_gap_trail/stairs_up 0.912 at 34,000 -> 0.731 at 35,750). walks.jsonl stairs-up landings: heel tip to back edge mean 4.0 cm -> 1.2-1.8 cm, toe to riser 4.0 -> 5.3-6.0 cm; planned unsafe share 0.07 -> 0.17; executed unsafe share (includes hits) flat 0.36-0.42. Down landings improved (stairs/down_unsafe_exec_share 0.30 -> 0.18).
- Built and tested, not live: ontop_build/patch_ontop.py (ACP_PQ3_TOP_OK=1: stable top landing = clean code 2, edge landing (support < 75 %, tip within 3 cm of an edge or past it) = BAD weight 0; planner only, no tracker change; tests ALL PASS, CPU smoke 23 / 23 on-top landings at 32,750 were edge landings). stairland_build/patch_stairland.py (ACP_PQ3_STAIR_LAND=1, `stair_land` +8 per settled landing on a new tread, full at support >= 90 %, 0 at <= 80 % up / 75 % down; up AND down, no up-only switch; tests and sim smoke pass, flag-off hash identical). At weight 8 it cannot outweigh the 24-34 stance pull alone.
- Proposed (not done): A = TOP_OK on (planner) + a tracker penalty for an edge landing on a top of about 30 per event (above the 23.5 saved vs a 5 cm stance; < 1 s of stall / in_place at 50 / s, so it does not make refusing cheaper) or void liftoff / clearance on an edge-top landing (removes +8 only). B = mask stair families out of stance_near_face, planned_near_face and liftoff_distance and out of the stance-gap rate (fam_stair3 at zones.py:679, 696, 707, 759; face contact and strike stay), then stair_land up-only (needs one added switch). Alternative for B: tread-aware D like the zone field (zones.py:515: no charge for a centred foot on a tread).
- Open / owner: ACP track to choose and run the reward-hacking table for whichever change goes in (ledger row); detail /tmp scratch tables in the helper's scratchpad, numbers above from metrics.jsonl and walks.jsonl of smpf_1gpu.

## 2026-12-02 The 15 cm near-face terms are the likely root of the bad behaviours (user: "I think the within 15cm values is the cause of bad behavior")
- stance_near_face (44/s x lambda 2.0 per foot, toe within D_STANCE = 0.15 m of any rise of 4-45 cm ahead, (1 - d/0.15)^2), planned_near_face (25 per step, D_PLAN = 0.15) and liftoff_distance (+6, full only for lift-off 15-30 cm before the face, 0 under 5 cm) all push the foot to stand >= 15 cm from a face (acp/approach_terms.py:35-36, 65-80, 223).
- Behaviours that follow once the tracker can move (r9 loosened limits): lift-off toe-to-face 6 -> 13 cm (stairs up), 8 -> 15 cm (nosed stairs), 8.4 -> 11.8 cm (single beams); stairs up: heel off the back of the tread (a fully supported foot has its toe 2-3 cm from the next riser and pays -33.8 per landing vs +6 at 45 % support); 4x4: landing ON the top (no face ahead on a top, so no penalty, and lift-off / clearance still paid) instead of a step-over from closer than 15 cm (on-top share of crossings 37 -> 51 %). The s4x4 behaviour (stop 20-25 cm back, one giant step) is the same pull. 31,000 already had many top landings (297 on the 156 eval routes) - the pull was there under the tight limits too.
- Fix31 (being built, user rules 2026-12-02): near-face terms only inside 2 cm; lift-off reward 0 inside 2 cm, full at ~3 cm, decreasing with distance; stairs masked out of the 4x4 stance / lift-off terms with an up-only tread-support reward; 4x4 preference clean step-over > stable top > edge top > strike.

## 2026-12-02 Strict eval counts per checkpoint and the reason for the fix31 design
On the 156 4x4 + stair eval routes (strict check, true foot): steps landing on a 4x4 top 297 (31,000) -> 270 (34,500) -> 328 / 367 / 375 / 407 (35,000 / 35,500 / 36,000 / 36,500); steps half off a tread 343 -> 324 -> 518 / 501 / 431 / 385; strictly clean routes 14 -> 15 -> 14 / 12 / 15 / 14; no strictly clean route that crosses a 4x4 at any checkpoint. Cause: the 15 cm near-face terms (entry above) push feet away from faces; the loosened limits let the tracker obey them by landing on tops and hanging heels off treads. Next run fix31 (from 31,000): those terms off, a training-only padded foot ring (2 cm beyond the outline) with the existing contact / strike penalties as the only proximity rule, up-only tread support, strike perturbation off, r10 limits with a std ceiling; judged by the strict counts. Full table and reasons: docs/EXPERIMENTS_4X4_LIFT.md, section of the same date.

## 2026-12-02/03 Strict eval: "overlift" replaces step length as the giant-step mark; fix31 lifts its feet more each checkpoint
User (2026-12-02): a 15 cm beam justifies a long step; "giant" should mean raising the feet far more than the obstacle needs (about 10 cm above it). eval/strict_clean.py now marks **overlift**: the swing's clearance > 0.10 m, measured on the true sole (no padding) per 50 Hz frame and maximised over the swing. Crossing a 4x4 / log / block the foot neither leaves from nor lands on: the sole's gap to the solid surface under it while any sole point is over that box. Stair step or other level change > 5 cm: the sole's lowest point above the higher of the lift-off and landing surfaces. Flat steps are not graded. The old rule (ankles > 0.55 m apart) is kept as `long_step`. `strictly_clean` is unchanged; `strictly_clean_v2` swaps long_step for overlift.
- 156 4x4 + stair routes, overlift / graded swings: ft1 31,000 138 / 1158 (12 %); fix31 31,500 223 / 1175 (19 %); fix31 32,000 363 / 1249 (29 %). long_step 4 / 2 / 12.
- Not concentrated on big beams. At 32,000, overlift share of 4x4 crossings by cross-section: <= 6 cm 33 / 63, 6-10 cm 92 / 174, 10-15 cm 20 / 40, > 15 cm 21 / 46 (all about 50 %). Stairs: up 146 / 378, down 0 / 318. Median clearance at 32,000: single_beams 8.3 cm, beam_fields 7.4 cm (p90 25-28 cm), stairs 2-4 cm.
- Checked by hand on legs renders (fix31 32,000): 3 overlifts (0.17 m over a 7.2 cm beam, 0.30 m over a 5.5 cm beam, 0.15 m on a 13 cm stair up) show the knee near hip height; 2 crossings at 4.5-4.8 cm show the foot low over the beam. This was judged by eye; heights were not measured in the pixels.
- Open (ACP owner): fix31's padded foot ring may be pushing the feet higher every checkpoint. Overlift is now on the fix31 watcher line. Detail: eval/out/overlift_20261202/ (per-run txt, overlift_swings tables, renders/montage_mid.jpg).

## 2026-12-03 Flat-floor baby steps and backward arms come from the loosened fine-tune limits with no gait or arm-swing objective (helper agent, analysis only)
**Evidence** (docs/findings/ARMS_FLAT_STEPS_20261203.md, tools in docs/findings/arms_flat_steps_20261203/): flat-floor stride / cadence
from the eval trajectories: 31,000 0.315 m at 2.6 steps/s; fix31 31,500 0.166 m at 4.2/s; 32,500 0.138 m at 5.6/s (speed 0.35 -> 0.40 m/s,
in the band either way). smpf (no padded ring, same 7 families) kept 0.31 m for 3,000 its under the tight limits, then went to 0.15 m at
4.2/s within 500 its of r9 (std 0.22 -> 0.47). So the ring is not the trigger. The trigger is the loosened limits / higher action std
(fix31 0.22 -> 0.35, pinned at 1.6x). The reason the drift goes this way: nothing pays stride (speed band, stall / in-place only catch
< 0.10 m in 2 s). The planner followed: planned stride 0.30 -> 0.17-0.20 m (training probes). Pico flat walks: 0.65-0.82 m at 1.4-1.7/s.
The harvested release references: 0.28-0.30 m, no arm swing.
Arms: shoulder pitch 0.22 -> 0.81 rad backward (Pico 0.05), roll out 0.085 -> 0.16; raw arm_pose 0.027 -> 0.203, arm_style 0.231 -> 0.068.
The three arm terms are < 1 % of move2goal (the 2026-12-01 "raise the arm weights" decision did not reach fix31: still 1 / 0.5 / 0.5). The style
term scores still arms at the Pico mean 0.887 vs real Pico swing 0.743 (pitch weight 0.1), so it can never ask for a swing. The actor has
no arm target (reference-free, planner gives feet only on flat).
**Proposed (not built; default-off flags):** std ceiling 1.0x (arms at least) + entropy 0.001; ACP_GAIT_STRIDE level-ground stride
term (8 / s x speed band, full from 0.40 m, off within 1 m of a face); ACP_PQ_SHORT planner clause; ACP_ARM_SWING reward (shoulder
pitch follows 0.31 x opposite hip, Pico fit) + the 3 / 3 / 2 arm weights; flat families in the big run. Reward-hacking tables in the doc.
**Open (owner coordinator):** the overlift restart from >= 32,500 would inherit the shuffle and the backward arms. Decide the start
point (31,000 recommended) and the std ceiling before it.

## 2026-12-03: fix31's training-success "plateau" was the curriculum working, not a stall
- Evidence (run fix31_1gpu, metrics.jsonl + f31w_win_*.json): window success 0.575 / 0.623 / 0.623 / 0.621 (31,500-33,000) while goal/level_mean rose 5.31 -> 6.07 -> 6.93 -> 7.23 -> 7.36 -> 7.51 (31,001-33,001). Per family: stairs_up 1.5 -> 7.5, ext_nosed_stairs 0.6 -> 4.8, stairs_down 5.8 -> 8.3, ext_stairs 7.6 -> 8.5; beams already near 8.8 from the start. Failures are almost all falls (about 0.30) at the current level; in-place 0.05.
- Consequence: the stop rule "three 500-iteration windows without +1 point of training success" would have stopped a run that was still climbing (count reached 2 of 3 at 33,000). The fixed desktop eval (routes /156: 133 / 141 / 142 / 137) is the level-independent measure.
- Done: new run's window watcher counts a plateau only if success is flat AND the mean level rises under +0.1 per window. Open: the user to confirm the stop rule change (USER_TODO).

## 2026-12-03: what SSR and Hiking in the Wild do about overlift, short steps and arms (docs/findings/SSR_HIKING_GAIT_TERMS_20261203.md)
- Overlift: neither paper caps swing height. Their clearance terms (and our ports') are lower bounds only. Our ACP overlift penalty (upper bound above a 10 cm margin) has no counterpart in either paper.
- Short steps: Hiking pays +0.5 x min(stance time, swing time) in single support; SSR penalises air time over 0.4 s and pays single support. Neither has a cadence term, and AMP style did not stop fast stepping in either port (Hiking 2.9 steps/s, SSR 3.5-5.8 steps/s).
- Arms: Hiking freezes them (L1 to default); SSR relies on its discriminator, with no arm term. Neither gives a swing objective.
- Transferable to ACP: Hiking's single-stance min(stance, swing) term as an alternative or complement to the planned stride reward on acp2. SSR's tables were taken from a fetched summary (they match our 2026-11-13 port audit).

## 2026-12-03: B's training stride counter counts a mid-episode jump of the robot (~150 m) as a stride (interim)
- Evidence (metrics agent, CPU run of B's code from 31,000, 64 envs x 1,500 steps): 160 level strides, mean 0.277 m, p50 0.266, p99 0.72, max 0.76 (physical). Of 4,144 strides, one was 156.6 m: the pelvis moved 156.8 m in the same 21 steps with no env reset, so Gait.reset never fired. B's training log (279 its): stride per level touchdown has median 2.0 m and max 9.6 m, while about 49 % of strides are under 0.20 m. About 1 % of level touchdowns (about 5 envs per iteration) are such outliers, and they decide the mean.
- Effect: the logged mean stride (dbg_gait_stride / dbg_gait_td, readable gait/stride_per_touchdown_m) and the 5090 eval's 2.24 m are meaningless. The reward is barely affected: an outlier saturates stride_score for that env's next 2 strides, about 0.1 % of goal envs at any time.
- Done: fix queued, not live: $T/dev/metrics_v2/patch_stride_smax.py (ACP_GAIT_SMAX, 1.0 m; longer strides are dropped; test passes). The stride gate uses the eval trajectories (flat_gait.py) until then.
- Open: the root cause of the mid-episode jump (a teleport without reset). It may affect other per-swing counters in every run. A 512-env CPU probe is running.

## 2026-12-03: A/B at 31,500: the shuffle is not caused by action std; fix31's update size is twice stage 3's; overlift penalty trims only the tail
- B (stride + arm rewards, std held near 0.22) shuffles like A and fix31: 0.152 m at 4.55 /s vs 0.315 m at 2.63 /s at 31,000. Its
  stride reward acts on only about 4.5 % of goal-env steps (level walking) on the 7 families. The std-growth explanation (ARMS_FLAT_STEPS B3)
  is ruled out.
- The from-scratch stage 3 (release, good walk) ran target KL 0.01 and entropy 0.002, with an adaptive LR that settled at 5-7.6e-5,
  KL 0.012-0.015 and std 0.22 without a ceiling. fix31 / A / B use KL 0.02 (twice that), with the LR pinned at a 1e-4 cap. Run C
  (acp3) uses stage 3's settings on all families except stepping stones / loose debris / gauntlet (user, 2026-12-03).
- Overlift on crossings (the corrected baseline is 22.0 %, not 12 %): A 39.7 % vs fix31 39.3 % at 31,500, so the share is unchanged.
  The tail is trimmed: > 20 cm 4.5 vs 7.0 %, p99 26.4 vs 31.9 cm. Face contacts fall in all runs. A is about 20 % above fix31 in
  31,500-31,750 (0.0046 vs 0.0038 strikes per crossing), with nosed stairs highest. Face contacts rank above overlift (user rule).
- B lands on 4x4 tops 13-28 % more per crossing than A. Stairs are equal per landing. The cause is not attributed (five changes).
  The reference-set measurement is in progress.
- Detail and tables: docs/findings/ARMS_FLAT_STEPS_20261203.md section G (and the correction note at the top of B3).

## 2026-12-03: B's extra 4x4 top landings are not taught by its 4x4 references (docs/findings/ARMS_FLAT_STEPS_20261203.md section F)
- Evidence (measured, kinematic replay of 6,195 v5z reference clips with strict_clean geometry):
  - The 4x4 / 2x2 references B keeps (tp_t4x4u + mir, pico1128 turns_4x4 / 2x2, pico 2x2) land on top in 2 of 452 crossings, with a
    peak clearance of 14-24 cm.
  - The harvested beam crossings A has land on the 4x4 top in 35 % (ext_single_beams, ext_beam_fields) and 46 % (logs) of crossings,
    with 4-6 cm median clearance.
  - Share-weighted 4x4 top share of the reference mix: A 8.1 %, B 0.9 %.
- B does shift toward stepping-stone landings on wide blocks, not 4x4 geometry: the stones sets go from 12.5 % to 19.7 % of planner
  samples (inferred from config weights) and land on top 67-88 %. All-obstacle top share: A 47 %, B 63 %.
- Reference clips feed no goal family; each set is its own replay type (train.py clip_set).
- Open: whether the stones carry over to beams, or whether B's halved 4x4 crossing rate leaves beams under-taught. Untested; a stones-at-A-share
  A/B would settle it. Side finding: x2_loco_blocks shows 0 obstacle events (props may be misaligned), unchecked.
- Owner: ACP track.

## 2026-12-03: reward review, s3_v2 21,000 vs runs A / B / C: 51 differences, ranked per habit (docs/findings/REWARD_REVIEW_20261203.md)
- Baseline: s3_v2 21,000 = release 23,000 setup. The only change inside s3_v2 (goal tiles v2c) went live at 20,332, and no restart
  followed until after 23,000. The node's s3_v2 `code_snapshot/` was overwritten on 2026-11-27..29, so git 7a1bdbc was used for the
  release code. Release goal reward = paper terms only, with 36,000 envs.
- 51 differences since then: 30 tracker terms or modifiers, 9 planner / hindsight rules, 6 command / route rules, 5 physics / DR /
  data changes, plus learning settings and env count. Active: 34 in A, 37 in B, 38 in C. 12 rules were on after 23,000 and are off
  now; those on in s3_ft1 (stance_near_face, planned_near_face, liftoff_distance, strike perturbation) shaped the 31,000 weights.
- Top suspects (common to A, B and C):
  - shuffle: STABLE_MULT (pays up to half of move2goal for low sideways pelvis speed), the planner walk score / PQ3 weight 0
    (stab, giant), update size and envs (36,000 -> 12,000 per update: new, untested);
  - high swings: face_contact 88 / s x lambda with the padded ring, and PQ3 weight 0 for swing contacts;
  - top landings: the giant-step rule plus short strides, and no top-landing cost left anywhere;
  - arms: ARM_STYLE scores still arms above swinging ones, and ARM_POSE leaves the arms free far back.
- Proposed, not started: E0 CPU per-term scoring of the 31,000 gait vs the shuffle; then one-change 500-iteration runs from 31,000
  on the 5090 with C's settings: E1 STABLE_MULT=0, E2 planner hindsight back to the release rule (POOL_QV2=0, PQ3_FHW=0),
  E3 face_contact weight 0, E4 DR2=0, and optionally E5 more envs per update.
- Owner: coordinator / ACP track to choose. Nothing changed in any run.

## 2026-12-03 (~04:30 PT): clean steps improve in all runs; gait and arm swing do not; run A stopped
- Tread overhang per landing 0.32 -> 0.14-0.23; face strikes per crossing about halved; C's crossing overlift back to the baseline's
  22 % at 33,000 (> 20 cm 0.9 %). Flat stride stays 0.12-0.16 m at 4.2-5.6 steps/s in all runs; shoulder swing 0.03-0.07 rad
  (Pico 0.29). B and C bring the shoulders forward (pitch 0.53 -> 0.30-0.33). Run A stopped at 34,000 by the stop rule.
- Detail: docs/findings/ARMS_FLAT_STEPS_20261203.md G7. Culprit experiments running (REWARD_REVIEW_20261203.md, exp_culprit.md).

## 2026-12-03: C 33,000 turn-station stalls are learned (station advances in training without a heading check); homes falls come from the adapter's end-station heading goal (docs/findings/C_TURNS_STANDING_33000.md)
- Evidence: in all 8 stalls the robot turns 14-149 deg in 2-5 s, then stands 20-38 deg short of the target (eval tolerance 20 deg);
  passing stations stop at 10-18 deg (median 12). Every run settles 10-35 deg short (B, A, baseline 31,000 alike: 34/46 baseline vs
  34/45 C). 5 of 8 stalls are on flat ground where rotating the feet changes nothing; 7 of 8 stations pass in another run or checkpoint.
  Re-simulated planner targets are frozen: 3 stalls plan no turn, 5 plan a rotated / offset foothold the tracker never steps to.
- Cause: training `env.py` 1229-1232 advances a station after 1 s in the 0.2 m disc with no heading condition, while turns need
  116-138 deg (median) at ~0.7 rad/s; "finish the last 0.4 rad standing" is never trained. The stall / in-place penalties are not
  involved (eligible only outside the disc with the waypoint ahead, zones.py 832).
- Standing falls: homes L6_v1 / L6_v2 end point is 4-6 cm from a 9-18 cm block edge, wall 0.25-0.35 m away; the ACP adapter
  (`eval/adapters/acp.py` 277-282, 313) clears the held heading whenever the distance re-crosses 0.15 m and then asks the robot to
  face the end point (120-160 deg behind it), so it spins 100 deg+ with zero speed and steps onto the edge. 3 turn-station falls:
  turning while straddling a 4x4 / tread nose / wedge, heels 13-21 cm over the edge, CoM 0.10-0.15 m outside the stance foot.
- Proposed: (training, ours) station advance requires |heading error| < 15 deg with a time-out, and move2goal's at-goal pay at a
  turn station only with the heading right (reward-hacking table first); turn stations beside edges in the goal tiles. (Eval /
  deploy adapter) latch the end-station heading for the whole final station, never a bearing inside the disc - coordinator decision,
  it changes all ACP scores.
- Open: owners ACP track (training fix), eval monitor + coordinator (adapter latch). Tools in eval/out/c_turns_33000/tools/.

## 2026-12-03: eval overlift v2 - the reference is the highest of obstacle top, lift-off and landing surface (user "Yes")
- Defect: `eval/strict_clean.py` `_overlift` measured a crossing swing's clearance only above the obstacle passed over, so a foot that
  lifted off a beam top / stack and stepped down over a 4x4 was charged the drop height. Evidence: C 33,000 single_beams L7_v2 r4
  s5150 left foot, lift-off 21.5 cm above the landing, graded "21.0 cm overlift"; the user watched it and found the motion fine.
  The training penalty (acp/overlift.py) already used the higher of lift-off foothold, terrain and lookahead.
- Fix (eval overlift v2 from 2026-12-03): per sole point, clearance above max(solid top under it, z_lift, z_land); level swings
  unchanged; swing sets and kinds as v1, so v1 -> v2 compare the same swings. v1 kept as clear_m_v1 / overlift_v1 /
  share_v1 / p50-p99_m_v1 / strictly_clean_v2_ol_v1. Unit tests `eval/test_overlift_v2.py` (4 pass): the real swing 21.0 -> 1.2 cm;
  floor-to-floor 4x4 crossing unchanged (13.0 cm both); step up onto a 15 cm beam measured above the landing top.
- Recomputed from saved trajectories for ft1 31,000, fix31, A (fix31ol), B (gait2), C (gaitall) - `eval/out/overlift_v2_recompute.txt`.
  Crossings overlift share v1 -> v2: baseline 31,000 0.220 -> 0.152; A 34,000 0.392 -> 0.310; B 34,000 0.302 -> 0.243;
  C 31,500 0.220 -> 0.135, 32,000 0.364 -> 0.265, 32,500 0.311 -> 0.235, 33,000 0.216 -> 0.161, 33,500 0.324 -> 0.245.
  Ranking between runs is unchanged; strictly clean v2 counts unchanged except C 31,500 (16 -> 17 of 156).
- Open: the training penalty and the eval now share the reference, but the eval still uses the true sole and the training sim the
  collider; the two shares are not comparable (see the A/B entry above).

## 2026-12-03: eval outcome depends on the numpy / onnxruntime versions (acp2 venv)
- C 33,000 seed 2000 stalled at waypoint 4/32 on acp2 (numpy 2.5, onnxruntime 1.31) but succeeded on the desktop (numpy 1.26.4, onnxruntime 1.23.2). With the desktop versions overlaid, acp2 matches the desktop exactly; all acp2 eval jobs now use the overlay.
- Open: node acp's student venvs also have numpy 2.5, so the s3_ft1 student data of 2026-12-01 was collected under the same mismatch; impact unknown (one seed tested).
- Apparatus (ours_v2, perfect maps, full route) for C so far: 32,000 fixed 30/50, vary 33/50; 32,500 fixed 40/48, vary 37/50; 33,000 fixed 33/43, vary 29/50; 33,500 fixed 19/33, vary 22/31 (partial). Desktop reference ft1_026750: fixed 46/50. Detail: agentic/state/acp2.md Phase C.

- 2026-12-03 (eval monitor): C 33,000 turn-station stalls are not a route bug (headings, units, wrap, placement as specified); the policy stops 20-44 deg short of any target heading (heading +-15 deg: 2-3 / 8 pass), while moving the station 0.15 m or a 0.3 m walking turn lets it finish (4-6 / 8, every route passes under some variant). Fix in training (station rule), not the generator. docs/findings/C_STALL_ROUTE_PROBE.md
- 2026-12-03 (eval monitor): Hill slip in the gamepad sim (C 32,500 + c_a, rolling_hills L8). The robot stalled 16 s on a 28-31 deg face at cmd 0.5 m/s (0.2 m net progress, stance slides of 2.5-3.7 cm, right foot worst), then fell. Not reproduced on the extended_v5 ridge: C perfect, C + c_a, release 23,000, the 31,000 baseline and release + y3_last all crossed 20/20 with 0 falls. C shuffles (0.14 m stride, 4.55 steps/s, against 0.28-0.31 m and 2.3-2.5/s) but slips less there. Next: a pad-driven test on the same sustained face. docs/findings/HILL_SLIP_20261203.md

## 2026-12-03: culprit experiments: STABLE_MULT is the main reward lever; the speed band keeps the robot moving; the face penalty is not the cause
- E1 (STABLE_MULT off) flat stride 0.227 m at 3.33/s vs the control 0.157 / 4.17; E7 (plus the release speed rule) 0.145 m at 0.28 m/s: slower, not longer; E3 (face penalties 0) as the control. STABLE_MULT stays off (user). Speed band back on (0.3 floor, no 0.5 cap) at the next restart, together with the style reward and the planner gait ranking. Detail: ARMS_FLAT_STEPS_20261203.md G8.

## 2026-12-03 AMP final tests: two harness bugs; the planner style ranking is weaker than designed
- pq_rank_test: KeyError because disc.json holds pol34000 as _train/_held_out; fixed to fall back to _held_out. With C_amp's weights (PQ_STYLE 0.3, STRIKE 1.0, SHORT 0.5) the recorded 21k-like walk ranks only 1 bucket above the shuffle (2 required); clean short-step ranks above long+strike (ok).
- family_smoke: gaitall_family_smoke.py dropped all dbg_* keys, so the guard check could never pass; fixed to keep dbg_guard_*.
- Open: next restart, try ACP_PQ_SHORT_W 1.0 (hand calculation meets both; rerun pq_rank_test first). C_amp not stopped: guard and ranking are live (metrics pool/q_style_mean, raw/goal/dbg_guard_*).

## 2026-12-03 C_amp stopped (route drop), restarted as C_amp2 at a quarter of the AMP weight
- C_amp (AMP_W 26, ramped to ~13 by 35,500): route eval 35,500 93/156 (C_tg 144-148), extra 95/144 (~138); stalls 22 vs 2, falls 15 vs 9. Gait moved (stride 0.16 -> 0.22 m, cadence 3.65 -> 3.24/s), but giant steps x2-3, tilt95 14 -> 19, exec err 0.69 -> 1.17, pool_hi 0.90 -> 0.36, policy style score 0.27 -> 0.07. Stopped 20:19 UTC by the stop rule.
- C_amp2 (user: "We need to fix the shuffle"): from C_tg 35,250, AMP_W 6.5, PQ_SHORT_W 1.0 (pq_rank_test now passes: 21k-like bucket 2 vs shuffle 4). Launched 20:42 UTC on acp3.
- Bookkeeping defect: C_amp's ACP_POOL_WALKLOG / PROBE_DIR pointed at gaitall_tg_1gpu, so C_amp appended its walks to C_tg's walks.jsonl (rows after 18:57 UTC are C_amp's). C_amp2 writes to its own folder.

## 2026-12-03 Why the AMP style reward had no effect (detail: docs/findings/AMP_WHY_NO_EFFECT_20261203.md)
- Root cause: the discriminator scores every policy walk the same. Good walks (21,000 / 23,000) 0.08-0.31, shuffles 0.06-0.29; gap +0.03 on average with sign flips. The design assumed a gap of 0.52, an artefact of a smoke discriminator trained against one walk (retrained against all five: gap 0.09, AUC 0.48).
- Why: the BONES-SEED reference differs from every policy walk in posture constants and amplitude (shoulder yaw 0.83 vs ~0.3 rad, elbow, hip yaw, ankle pitch offsets; knee range 1.20 vs 0.45 rad). Any single feature group separates with AUC >= 0.996; speed is not the cause (0.55 vs 0.57 m/s).
- Reward path has no bug, but the gate fires on 4 % (C) / 10 % (ST) of goal steps: even style 1.0 is 2.2 % of the goal reward at W 26. Logging bug: amp/pay_per_s_goal is 50x too large (amp.py Amp.update).
- Pool style (pool.py line 285) adds a flat +0.28 to any walk with level walking (style known for 7-16 % of walks): it does not rank and it taxes level walking.
- Fixes tested offline: all raw-window variants fail (AUC 0.34-0.69). Works: discriminator on 12 gait summaries (net 64-64, noise 0.3 sd): gap 0.26, AUC 0.85; or a fixed distance-to-reference score on 9 summaries: gap 0.24, AUC 0.85.
- Open: the tilt / giant-step degradation (occurs with AMP weight 0 and pool style weight 0) is not diagnosed; C_app (C_tg code) is the control. Owner: coordinator, next refresh.

## 2026-12-03 The drift in every AMP run = stride reward x5 + speed band (not AMP, not the code)
- Evidence: flags diff ST_amp vs C_tg shows ACP_GAIT_STRIDE_W 40 (C_tg 8.0) and ACP_SPEED_BAND 1 / VHI 0.3 (C_tg 0) in C_amp, C_amp2, ST_amp, ST_pq. Control C_app (C_tg flags) at 35,500: stride 0.131 m, cadence 3.73/s, unchanged. ST_amp at 35,950: stride 0.273 m, cadence 3.30/s, tilt95 29.7 deg (14.5), giant steps 4.0 per 100 (0.19).
- Meaning: the existing stride reward does lengthen the stride when weighted 5x, but pays for giant, tilted steps (it has no upper bound that bites: stride95 0.53 m; the user's limit is the relaxed-walk step size). The coordinator's earlier statements "the cause is the new code or the restart" were wrong: I had not diffed the flags.
- Open (owner coordinator, today): bounded variant - stride reward with a cap near the Pico / 23,000 stride and a tilt / roll guard cost, at a weight between 8 and 40; fold into the gait-score build (GAIT_STYLE_SCORE_20261203.md).

## 2026-12-04 Apparatus scorers on acp2 were blocked all day by stale RUNNING markers
- Evidence: eval/apparatus_C had 8 RUNNING files of gaitall_032000-033500 from 12:36 UTC with no process; score_Ctg / score_Camp / score_Capp wait while RUNNING count >= MAXP (6-8), so C_tg, C_amp and C_app pairs were never scored (tables empty, load 1 on 24 cores). The coordinator read "scorers waiting" at four refreshes without checking why.
- Done: markers renamed RUNNING.stale_20261204 (note in apparatus_C/NOTES.txt); appCamp stopped (C_amp abandoned). appCtg and appCapp now score.
- Open: make the scorers ignore RUNNING markers older than their process (owner: eval, next scorer edit).

## 2026-12-04 Tight time limits on flat routes did not lengthen the stride (ST_time)
- 800 iterations from C_tg 35,250, single tiles, ACP_GOAL_FLAT_T=1 (leg distance / 0.45 m/s + 1.5 s): flat-budget timeouts 46-48 % throughout, corridor success 0.28-0.37 (C_tg 0.83 with the old limits), stride p50 0.122 -> 0.118 m, p90 0.26 m. The curriculum demoted corridor from level 8.7 to 4.9 instead.
- Why: NOT established (user: "I wouldn't completely buy that argument"). Hypothesis: a timeout is a truncation with no reward cost. Other candidates: the budget was mild (needs ~0.34 m/s, the shuffle does 0.33-0.39), the curriculum demotion relieved the pressure, 800 iterations too short. Detail: docs/findings/ARMS_FLAT_STEPS_20261203.md G9.
- Open (not scheduled): a variant where time costs reward (early-finish bonus or per-step time cost on flat legs).

## 2026-12-04 Render review of C_app 35,500 (user's three observations; detail docs/findings/RENDER_REVIEW_C_APP_20261203.md)
- 2026-12-03 Turns too fast (C line). Station turns at C_app 35,500 / 36,000 average 1.1-1.4 rad/s (peak 3.0-3.4, 36-59 % of turn
- 2026-12-03 Eval adapter: station with a heading loses its heading when the robot leaves the 0.20 m disc; the command jumps
- 2026-12-03 Ramps: riser boxes stick out of the sloped faces in the eval physics of ours_v2 (10.5 % of sloped cells > 2 cm, max
- 2026-12-03 Right arm asymmetry (C line): right shoulder pitch range 2.3-4.4x the left on flat, hand raised on stairs; 1.1-1.3x
- Done: C_app paused (training on the mismatched apparatus map). Open: owners eval monitor (course + tiles + slope gate), ACP track (yaw-rate cap at stations, arm symmetry), today.

## 2026-12-04 Apparatus training tiles: slab cause confirmed and fixed (detail docs/findings/APPARATUS_TILES_20261203.md)
- Cause: eval/tools/build_app_tiles.py wrote each tilted box's highest corner over its whole footprint into the planner's scan raster, so wedge ramps became flat slabs in the map only (not the eval's 16 cm risers, as first suspected).
- Fixed: map takes the exact box top per cell. Sloped cells > 3 cm, map vs physics: nist 198 -> 0, ours 45 -> 0; map vs design: nist 217 -> 23 (lips in the physics itself, inherited from the eval's solid build), ours 46 -> 1. New slope check in the audit stamp and the realism gate (refuses yesterday's build). Gate PASSED 01:58 UTC.
- Regular families (not changed): map vs physics > 3 cm in 0.12 % (ext_wedges), 0.54 % (ext_wedge_field), 0.33 % (ext_slopes) of sloped cells: one-cell seam grooves 3-7 cm, no slabs; isolated 0.5-1.0 m cells not traced. Open, owner ACP track, 2026-12-04: trace the isolated cells and decide on the seams.
- C_app2 (fresh from C_tg 35,250 on the fixed tiles) is prepared, not launched (user paused the apparatus run for the main run).

## 2026-12-04 Eval course ours_v3: ramp slabs removed, slope gate added
- Evidence: ours_v2 had 1,120 of 12,164 sloped cells over 2 cm (9.21 %, max 11.5 cm); ours_v3 has 20 (0.16 %). Done: `slope_tops` in eval/solid_course.py, `Apparatus("ours_v3")`, slope gate in audit, test and harness; nine cells re-scored (docs/EVAL.md): C_tg 34,500 42/42/39, C_app 35,500 44/41/41, C_app 36,000 46/42/38 of 50 (fixed / vary / pad; ours_v2: 34/37/35, 39/45/42, 42/42/40). Open: watchers and acp2 kit still on the old course (repoint, owner eval monitor, today); park_all_v2 has the slabs; harness gate is warn, not strict.

## 2026-12-04 Hold latch v2 (stations with a heading) costs successes; not adopted
- Evidence: C_app 35,500 vary x 50 on ours_v2: 45 -> 30 successes, flips 209 -> 122; 7 stalls and 1 fall at waypoint 13 (asked to walk back up the ramp with the heading held). Done: opt-in `ACP_HOLD_LATCH=2`, default 1. Open: a latch that does not ask for backward walking on a ramp (station rule, needs the user).

## 2026-12-04 Old apparatus 'ours': ramp side strips up to 13 cm below the raster
- Evidence: 502 of 13,415 sloped cells, six edges, both builds. Open: owner eval monitor.

## 2026-12-04 Eval-monitor errors this phase
- The first slope fix (median lowering) dug 8-10 cm holes, caught by the gate's below count. The latch default was 2 in the live tree from 01:10 to 01:47 UTC; no watcher result was written in that window.

## 2026-12-04 Turn-rate cap and arm symmetry terms built (docs/findings/TURN_CAP_ARM_SYM_20261204.md)
- ACP_TURN_RATE_CAP: cost on low-passed yaw rate above 0.8 rad/s at station waypoints; in turns 31,000 costs 0.003-0.015, C_app 35,500 1.4-1.85. The turn gate still fits (165 deg at 0.8 rad/s + 1 s hold = 4.6 s of 8 s). Gamepad turn phases away from stations not covered (open).
- ACP_ARM_SYM + forward excess: on stairs 31,000 costs 0.002 / 0.000, C_app 35,500 1.2 / 0.5. Share of goal reward: 0.33 % at 31,000, 4.7 % at C_app 35,500.
- Mirrored-clip coverage: on stairs only ~21 % of the sampling weight is mirror-paired; x2_chains_far (96 clips, 36 % of the stair weight) and tp_stairs_x10 have no mirrors; tp_t4x4u's mirror is at half weight. Likely cause of the right-arm asymmetry. Open, owner ACP track: add the missing mirrors (data change, needs the usual gates).

## 2026-12-04 Gamepad sim: the C 32,500 + student c_a set walks with a normal stride when driven fast
- Evidence (deploy/hiking/logs/trail_gait.py on the recorder's trails; steps counted from the hip-pitch difference, no foot contacts recorded, so approximate): 3 trails this evening, steady forward walking: speed 0.66-0.72 m/s, 2.0-2.5 steps/s, step length 0.27-0.33 m. The route evals of the same teacher line walk 0.33-0.36 m/s at 4-5 steps/s with 0.14-0.16 m strides.
- Reading (hypothesis, to test): the "shuffle" is tied to the slow pace of waypoint following (carrot distance / goal speed about 0.35 m/s), not a lost ability; at stick speed the stride is normal. User, 2026-12-03: "the robot stride seem fine in the terrain map - monitor it".
- Open, owner coordinator, 2026-12-04: measure stride against commanded speed in the eval (same checkpoint at 0.3 / 0.5 / 0.7 m/s) and in training (stride by speed bin); if confirmed, the fix is the pace the routes ask for (speed band / carrot), and the stride targets must be speed-scaled.

## 2026-12-04 The shuffle switches on among obstacles, at an unchanged stick command (gamepad sim, user: "now its stride went back to small steps again")
- Evidence (trail 20261203_190004.npz, C 32,500 + student c_a, 5 s windows, stick forward 0.45-0.50 throughout): open flat t 60-95 s: 0.61-0.77 m/s, 2.2-2.6 steps/s, step 0.24-0.35 m, hip-pitch amplitude 0.64-0.73 rad; on single_beams / beam_fields / blocks tiles t 95-125 s: 0.37-0.41 m/s, 3.4-4.3 steps/s, step 0.09-0.11 m, hip amplitude 0.16 rad.
- Reading: a mode near obstacles, not a lost ability and not only pace. Corrects the earlier entry "tied to the slow pace of waypoint following". Likely why M_gait lost stride on the full mix while single flat tiles held it.
- Open (owner: the M_gait diagnosis agent, today): stride by distance to the nearest obstacle; which term switches it on (pace_near_obstacle, face ring, strike / overlift, planner's planned stride); does it switch back after the obstacles.
- PC2 audit correction (robot copy agent, read-only): PC2 holds pair s3all8_027000 and student fine_y3_last (student_waist.onnx, active), node.py of commit 06b1420 - not s3_v2 23,000 + fine_w3 as the 2026-11-29 audit entry says. The gamepad daemon runs a fixed start script with hardcoded model paths, so a test needs an in-place swap (with backup), which needs the user's word.

## 2026-12-04 The shuffle looks like a latched gait mode: starts at a turn, persists under a forward command, clears after a stand (user: "its back to normal again")
- Evidence (same trail 20261203_190004.npz): normal at t 90 (step 0.32 m, 2.2 steps/s); the user turns while walking at t 95-100 (turn command up to 0.42) -> step 0.11 m, 3.4-4.3 steps/s, hip amplitude 0.16 until t 121 under a nearly pure forward command; stick released t 126-131 (stand); from t 136 normal again (step 0.23-0.39 m) in the same area (x 19-26, y 2-4.7). One instance: hypothesis.
- Corrects the entry above ("switches on among obstacles"): position does not explain it; the same area is walked normally after a stand.
- Would explain: routes (every route has station turns) shuffle, single straight tiles do not; flat stride measured in route evals is mostly after turns.
- Open (owner M_gait diagnosis agent, today): scripted walk-turn-walk replays on flat for C 32,500 / 31,000 / M_gait; flat stride before vs after the first station turn in route evals; find where the state latches (planner recurrent state / contact schedule, adapter hold-heading latch, PadGoal).

## 2026-12-04 M_gait lost stride while the gait score rose: cause and fix (docs/findings/M_GAIT_STRIDE_DROP_20261204.md)
- Cause: the gait score's step target scaled with the window's own speed and nothing in the route reward pays pace above 0.1 m/s. A 0.20 m/s window with a 0.29 m foot spread scored 0.874 vs 0.886 for a normal walk at 0.40 m/s; on level steps the old score paid M_gait's shuffle 15.4 /s and the 31,000 walk 14.9 /s. pace_near_obstacle paid ~1.1 /s per goal step for slowing.
- Evidence: level stride 0.257 m (31,000) -> 0.192 m (M_gait), in all 18 families; level steps at >= 0.35 m/s 45 % -> 21 %; stride at equal speed -13..15 % below 0.45 m/s, unchanged above; stride 0.170 m in the first 1.2 s of level walking after a non-level stretch vs 0.234 m after 6 s (31,000: 0.25-0.27 m regardless). Turn latch not seen in training rollouts (shortest strides before any station turn).
- Fix (M_gait2): ACP_GAIT_STYLE_VREF 0.35, SMULT 1, V1 0.50, W 200; the fixed score pays the 31,000 walk 18.5 /s and the shuffle 11.8 /s. Tests green. NOT yet verified in training (stopped at 31,050 for the move to 8 GPUs). Pass check: stride at 31,200 not under 0.22 m; if it still falls, stop tuning the score (section 5 of the doc).
- Open: deploy-path walk-turn-walk test (the gamepad trail's turn-then-shuffle, cleared by a stand) - owner coordinator, 2026-12-04.

## 2026-12-04 Live robot test (c_a set, 2026-12-03 evening): joint torque against the limits (user: "did any of the motors go beyond their rated torques")
- Source: black box run_20261204_113259 joint_effort.csv (50 Hz, robot-reported effort), WALK + STAND samples; limits = URDF effort limits (models/hiking/x2_port/robot/x2_ultra_pelvis_root.urdf: hips / knees / waist yaw 120, ankle pitch 36, ankle roll and waist pitch / roll 24 N m). These are the peak limits in the model; the motors' continuous ratings are not in the repo.
- Over the limit: right ankle pitch max 51.7 N m (144 %), 2.1 % of walking time, longest 0.30 s; left ankle pitch 42.8 (119 %), 1.1 %, 0.26 s; waist roll 55.4 (231 %), 1.3 %, 0.26 s; waist pitch 47.2 (197 %), 0.9 %, 0.18 s; left ankle roll 26.9 (112 %), one sample.
- At the limit: both knees max exactly 120.0 (reading saturates or the drive clamps). Hips max 114-117 (95-98 %).
- RMS while walking: hips 20-21 (17 %), knees 12-14, ankle pitch 11-13 (31-35 %), waist roll 9.1 (38 %), waist pitch 7.9 (33 %).
- Open (owner coordinator, with the robot analysis agent): when the peaks happen (bumps into the 4x4 / curb, the ramp, the e-stop transient excluded?), whether the reported effort is measured or commanded, motor temperatures (not logged), and the vendor's continuous ratings.

## 2026-12-04 Real-robot test of the c_a set, 2026-12-03 evening (detail docs/findings/ROBOT_LIVE_C_A_20261203.md)
- X17 (2026-12-03, live C 32,500 + C_c_a, perception): the student's map is right outdoors at night on wet asphalt. Curb seen 0.15 m at the edge (raw depth 0.12-0.15), 4x4s 0.096-0.118 m (real 0.089), agreement with raw depth 1-2 cm; valid depth 84 % (lower half 72 %, mostly own legs). The curb was first seen about 1 s / under 0.5 m before contact because it entered the 0.8 m x +-0.5 m map from the side in a turn. The face screen's plane fit cannot show this. Detail: docs/findings/ROBOT_LIVE_C_A_20261203.md. Open: face screen should show the planner map (deploy).
- X18 (2026-12-03, ramp stall): on the driveway ramp (about 6 deg) the pair stood 15 s under a full walk goal; torques far below limits, command path fine. Planner replay (exact parity): ramp map shortens the planned contacts by a third, a standing body shortens them again (0.098 m against 0.315 m walking). Climbed at 0.22 m/s from a walking start. Open: sim repro from rest on 6-8 deg, starts from rest on slopes in training (ACP).
- X19 (2026-12-03, zero-goal stand on a slope): STAND is the policy with a zero goal, no position hold; 16 of 72 stands kept stepping, the worst 13 steps and 1.2 m backward at the ramp foot. At the curb the robot stood still 39 s; the curb contact was a commanded walk. Open: sim stand test on slopes, stand phases on slopes (ACP).
- X20 (2026-12-03, 4x4 bumps against the clean house step): both seen from 0.7-0.9 m at the right height. At the step the planner holds a raised target on top during the approach; at a 4x4 the targets sit on the floor 0.2 m ahead, against the beam face, and the raised target comes only at the crossing in 9 of 15; toe estimate under 7 cm at the face in 5 of 14. Same defect as the solid-4x4 strikes (ACP).
- X21 (2026-12-03, gait): real walk 0.29-0.43 m/s (best 0.60) with 0.10-0.27 m steps at 1.4-2.3 steps/s against 0.92 m/s and 0.3 m steps in the sim dry run; walking tilt p95 8.9 deg, roll / pitch sd 3.4 / 3.2 deg. `|a|max 20` is head pitch only (99.4 % of steps at the clip); "clipped 0" is a counter the ACP node never updates. Open: sim IMU / joint log in the dry run (eval), explain the speed gap (ACP).
- X22 (2026-12-03, torque): robot-reported effort follows our PD torque (slope 0.82-0.90, r over 0.9); knees clamp at exactly 120, ankle pitch and waist do not clamp at the model's 36 / 24 N m (max 51.7 / 55.4 / 47.2) while training clamps them there; over-limit 1-2 % of walking time, worst at obstacles for the ankles (5.7 %), not at start or stop. Open: sim share at the limit, lower trained limit and limit randomisation for ankles and waist (ACP).
- X23 (2026-12-03, timing): PC2 step p50 11.8 ms = node overhead 3.7 + planner 4.5 + tracker 1.9 + rest; 7.1 % of steps over 20 ms from CPU contention, the same in WALK, STAND and with the recorder idle; no link to tilt spikes. Open: core pinning and priority (deploy).

## 2026-12-04 M_gait2 (fixed gait score, 8 GPUs) loses stride like M_gait; the approach multipliers double in the same window
- Evidence: gs100 31,100 0.221 m -> 31,200 0.202 m (M_gait 0.221 -> 0.203); gait score 0.092 -> 0.081 (now falls with the stride: the score is right but outweighed). metrics.jsonl 50-iteration means 31,050 -> 31,250: approach/lambda_face_before_lift 1.25 -> 2.0 (cap), lambda_stance_gap 1.12 -> 2.0, lambda_desc_short 1.63 -> 2.0; pace_speed_near_face 0.373 -> 0.327 m/s. The baseline had lambda_face_before_lift 0.9 (diagnosis doc 1.3).
- Hypothesis: the multipliers' ramp after a restart from 31,000 shortens the steps (also in C's control, which halved its stride by 31,500). Not proven.
- Done: diagnostic run L_gait (acp2, same flags, multipliers held at the 31,000 values, to 31,750). Open: verdict at 31,200-31,300 of L_gait; any change to the face-contact terms in a real run needs the user (face-contact priority).

## 2026-12-04 4x4 bumps: the deploy sim reproduces them with the robot's stack; planner foothold placement, not sim-to-real (docs/findings/BEAM_BUMP_SIM_VS_REAL_20261204.md)
- X21 (2026-12-04, 4x4 bumps, deploy sim vs robot): the bump is reproduced in the deploy sim with the robot's bundle (C 32,500 + C_c_a, bundle node args, relay, 80 ms depth delay, solid 4x4s) and no added lag: near-face foot contact in 30 of 30 crossings at 0.7 m/s and 43 of 43 at 0.25-0.34 m/s; contact before lift-off 22 of 30 and 41 of 43; nearest stance toe 1.4 cm (fast) and 0.1-0.3 cm (slow) from the face; 39-60 % of the planner's last-second targets are floor targets at or inside the face; raised target in 4 of 82. Cause: planner foothold placement. Not a sim-to-real gap. Detail `docs/findings/BEAM_BUMP_SIM_VS_REAL_20261204.md`, data `eval/out/beam_bump_20261204/`.
- X22 (2026-12-04): depth delay 0 vs 80 ms, 7 % late control steps and 20-40 ms command delay do not change the bump rate (10 of 10 each). A pure 60 or 100 ms command delay makes the first bumped 4x4 a fall (3 of 3 drives); the robot did not fall, so X6's 60-112 ms is not a pure transport delay on top of the sim's joint response.
- X23 (2026-12-04, teacher path, single_beams, perfect maps): any face contact per foot crossing 67 % (31,000) -> 61 % (C 32,500) -> 34 % (C_tg 34,500), all of the gain in swing strikes (49 -> 44 -> 19); stance contacts 22 -> 20 -> 18, toe to face at lift-off 2.3 / 0.8 / 1.4 cm, side hits per trial 3.8-5.9 unchanged since 21,000. The reward work improved the swing, not the foothold. strict_clean could not grade the 21,000 / 23,000 trajectories (open, eval monitor).
- X24 (2026-12-04): the pair does not walk at goal length 0.7 or less in the deploy sim (stands in WALK); 0.80 gives 0.25 m/s, 0.85 gives 0.34, 1.0 gives 0.7. The robot's 0.29-0.43 m/s at goal length 1.0 is unexplained (open, owner deploy). Sim foot collider 24.4 x 16.0 cm against a 22.0 x 12.9 cm visual mesh; real rubber foot not measured (open, user / deploy).
- Process: the 2026-12-03 dry run crossed one 4x4 and did not score contacts; a contact-scored beams10 drive is now the pre-robot gate (owner eval monitor). New sim-only switches SIM_ACT_LAG_MS / SIM_LATE_STEP_P in bridge_run.py, default off, uncommitted.

## 2026-12-04 Correction: the 31,000 baseline already had the approach multipliers at their caps; restarts from 31,000 start them LOW and ramp back
- Evidence (M_GAIT_STRIDE_DROP_20261204.md section 6; runs/s3_ft1/metrics.jsonl 30,400-31,100): face_before_lift 2.0, stance_gap 2.0, desc_far 1.5, desc_short 2.0, desc_nose 0.5. Launchers for C, M_gait, M_gait2 copy only ckpt_031000.pt, no approach_state.json, so the multipliers restart at 0.5-1.0 and climb to the caps in ~150 iterations. The diagnosis doc's "0.9 at the baseline" (1.3) was the restart value, not the baseline's.
- So my "the multipliers double and shorten the steps" was half wrong: their end state equals the baseline's. What differs is a 150-iteration transient with weaker face / descent penalties.
- Test running: L_gait (acp2), multipliers frozen at the baseline values from the first iteration (ACP_APPROACH_FREEZE=1; this is stricter on face contact than the restarts, not weaker). If its stride holds, the transient is the cause and the fix is to carry approach_state.json at every restart. Readings due ~05:07 (31,100) and ~05:22 UTC (31,200).

## 2026-12-04 Freezing the approach multipliers at the baseline's values does not hold the stride (L_gait)
- Evidence: L_gait (M_gait2 flags, multipliers frozen at 2.0 / 2.0 / 1.5 / 2.0 / 0.5 from iteration 0) 0.225 m (31,100) -> 0.209 m (31,200); M_gait2 0.221 -> 0.202; M_gait 0.221 -> 0.203. A small difference, same direction.
- U_gait (same flags from the shuffling C_tg 35,250, full mix): 0.132 -> 0.138 m in 400 iterations: the fixed gait score does not unlearn the shuffle on the full mix.
- Next (running): T_lim (learning limits of the run that produced 31,000) and T_pace (pace_near_obstacle off, diagnostic) from 31,000.

## 2026-12-04 Two single-change tests from 31,000 both hold the stride to 31,300 (T_lim, T_pace)
- Evidence (gs100 level stride, m, 31,100 / 31,200 / 31,300): T_lim (s3_ft1's learning limits) 0.237 / 0.233 / 0.233; T_pace (pace_near_obstacle off) 0.234 / 0.230 / 0.230; failed restarts M_gait2 0.221 / 0.202 / 0.191, M_gait 0.221 / 0.203 / 0.190, L_gait 0.225 / 0.209 / -. Cadence 2.83-2.89 in both. Approach multipliers at 2.0 in both (as L_gait).
- Reading: T_pace differs from L_gait only in pace_near_obstacle off vs the multiplier freeze (which is a no-op when they sit at the cap), so the slow-near-obstacles term is a real contributor. T_lim holds partly because the policy barely moves (KL 0.003 vs 0.014): it slows any drift, good or bad; its in-training success still rose 0.43 -> 0.63.
- Not yet: whether either holds to 31,600 (runs end ~07:00 UTC); face-contact price of T_pace; the exact-s3_ft1 control (C_ft1) and the anchor alone (T_anchor) start after them. Pace term stays on in any real run unless the user decides otherwise (face-contact priority).
- Face-contact price of T_pace (pace_near_obstacle off): face contact before lift-off per crossing 0.074 / 0.068 / 0.066 / 0.069 (31,100-31,400) vs L_gait 0.078 / 0.077 / 0.073 and T_lim 0.075 / 0.077 / 0.080 / 0.084. No increase over 400 iterations: in this window the pace term buys no fewer face contacts. Short window; the eval's strict-clean counts on exported pairs will confirm or not.

## 2026-12-04 The real robot did take short steps on 2026-12-03, at half the eval's step rate (diagnosis only)
- Evidence (black-box joint data, forward kinematics, no odometry; `eval/out/stride_robot_20261204/`): 1,041 steps with the walk goal on, median 0.130 m at 2.6 steps/s; 59 % under 0.15 m, 10 % of 0.25 m or more. Straight on flat 0.163 m; obstacle within 0.5 m 0.09 m; ramp up 0.115 m; turning (60 % of the steps) 0.128 m; first 1.5 s of a bout 0.118 m. 28 of 42 bouts with six or more steps have a median under 0.15 m; one bout strides (1,057 s: 0.28 m, 0.60 m/s).
- Distance scale checked against five obstacle approaches in the depth map (2.33 m): leg odometry x 1.03, sum of step lengths x 1.15. The 0.3 m/s was real.
- Same pair in the gamepad-stack sim on an open flat floor: 0.39-0.40 m at 2.2 /s, 0.87 m/s (3 of 3 drives); route eval 0.14 m at 4.5 /s. Goal length is 1.0 in both, so the goal is not the difference.
- Planner re-run on the robot's inputs (parity 0.0000 m): the planned step follows the body's recent motion, not the map. C 32,500 plans 0.19-0.20 m for the garage-walk body with either map and 0.40-0.44 m for the fast-bout body with either map; 31,000 plans 0.26 and 0.36 m. C has a slow and a fast mode further apart than 31,000.
- Open (owner eval monitor, no date set by the user): why the real robot stays in the slow mode on flat ground when the sim does not; why the route eval steps at 4.5 /s when the open-floor sim steps at 2.2 /s. Detail: `docs/findings/STRIDE_ROBOT_AND_RAMP_20261204.md`, figure `docs/findings/STRIDE_ROBOT_20261204.png`.

## 2026-12-04 Ramp standing start: not reproduced in sim for C 32,500; the stand on a slope broke at the restarts from 31,000 (diagnosis only)
- Test: gamepad-stack deploy sim, plain 6 deg and 12 deg ramps (make_scene's beams10_up without the 4x4s), walk on, stick released 7 s, full stick; 77 drives, `eval/out/ramp_start_20261204/table.md`.
- Standing start, 6 deg, 2 m in: 23,000 6.0 s; 28,000 5.7-5.8 s (3); 31,000 5.8 s (2); C 32,500 6.2-6.4 s with perfect maps (3) and 6.5-7.0 s with student c_a (3); C_tg 34,500 8.9-9.2 s (2); C_app 36,000 13.8 / 6.9 s; B gait2 33,500 13.1 / 10.6 / not in 15 s. 12 deg: all start, no fall. The robot's 15 s stall is not reproduced for its pair (0 of 6).
- Stand with the stick released on the ramp, drift in 6 s (6 deg / 12 deg): 23,000-31,000 0.03 m or less (8 drives); fix31 31,500 -0.14 / -1.40 m; C 31,500 -0.74 / -1.30; C 32,500 -0.10 to -0.35 / -0.65 to -1.37; C_tg 34,500 -0.98 / -2.03; A 34,000 -0.76 / -1.34; B 33,500 -0.45 to -0.67 / -1.57; E1, E2, E3, E6, E7 at 31,500 all drift (-0.14 to -1.18). smpf: 34,500 -0.22 m at 12 deg, 36,000 -1.49, 37,000 -0.67 (limits loosened at 34,620, LEDGER row 54). The robot stepped 1.2 m back at the ramp foot 7 s before its stall (X19).
- Planner on the robot's logged stall inputs (open loop): 23,000 0.217 m; 28,000 0.141; 31,000 0.139; C 31,500 0.118; C 32,000 0.099; C 32,500 0.093; C_app 36,000 0.067.
- Reading: after 31,000 the pair still climbs in sim (0.14 m steps at 0.30 m/s against 0.17 m at 0.35 m/s), but it no longer holds a zero-goal stand on a slope and plans a third shorter from rest. Loosened learning limits with the anchor removed is the one change common to both lines where the drift appears; five single switches of C (E1, E2, E3, E6, E7) do not remove it. Correlation, not a test.
- What went wrong in the study: one analysis pass ran before its drives finished; five drives in parallel made the sim fall behind the clock and cut ten recordings (re-run three at a time, positive-drift drives excluded).
- Open (owner ACP track for the training side, eval monitor for the sim): the T_lim pair (31,000 with the old limits) and an anchor-only pair through the same ramp test when they exist; a ramp with the driveway's lip and a start straight after a 1 m backward drift; whether training has zero-goal stands on slopes. Detail and figure: `docs/findings/STRIDE_ROBOT_AND_RAMP_20261204.md`, `docs/findings/RAMP_START_20261204.png`.
- Final readings to 31,600: T_lim 0.227 / 0.230 / 0.231 m (31,400-31,600), T_pace 0.234 / 0.242 / 0.239 m. Both held for the full 600 iterations; T_pace even lengthened slightly. The failed restarts were at 0.19 m by 31,300 (C's control halved by 31,500).

## 2026-12-04 Anchor alone (T_anchor) and the exact s3_ft1 replay (C_ft1), first readings
- T_anchor (M_gait2 flags + anchor 0.1 to 23,000 only; KL 0.013-0.014 like the failed runs): gs100 0.233 (31,100) / 0.229 m (31,200); failed restarts 0.221 / 0.202. Holding so far; 31,300 due ~07:47-08:00 UTC.
- C_ft1 (s3_ft1's code_pqv2 + flags_pqv2 + 16 families from 31,000; KL 0.0028): pair 31,250 exported 07:4x UTC, desktop route eval + flat_gait pending. Its baseline through the same eval: s3_ft1 31,000 flat stride median 0.318 m at 2.50 steps/s, routes 138/156.
- Launcher check (section 9 of M_GAIT_STRIDE_DROP_20261204.md): no launcher difference explains the split (same checkpoint, seed 0, cfg, empty pool, LR0 1e-4 start in T_pace / T_anchor too). But only L_gait is a like-for-like failed run (M_gait had multipliers reset low and an older tree; M_gait2's readings are from 96,000 envs). The held T runs sit 0.008-0.012 m above L_gait at 31,100 and 0.020-0.024 m at 31,200, so the effect may be within run-to-run spread. T_ctrl (T launcher, no change) decides: >= 0.22 m at 31,200 / 31,300 means the three holds are not evidence; ~0.21 / 0.19 means they are real. Readings ~08:52 / 09:06 / 09:20 UTC.
- 08:22 UTC: T_anchor 0.233 / 0.229 / 0.229 / 0.225 / 0.227 m (31,100-31,500). C_ft1 (exact s3_ft1 replay) route eval flat stride: 31,000 0.318 m at 2.50 steps/s (routes 138/156) -> 31,250 0.321 m at 2.63 steps/s (routes 139/156): the exact original recipe does not lose stride in its first 250 iterations. Note: route-eval flat stride and training gs100 are different measures (0.318 vs ~0.25 for the same 31,000).

## 2026-12-04 ROOT CAUSE (stride after a restart), well supported: the restarts removed what held pace and stride up, and kept the slow-down term
- Control: T_ctrl (T launcher, M_gait2 flags, no change) 0.225 -> 0.202 m at 31,200, like the failed runs (L_gait 0.225 -> 0.209, M_gait2 0.221 -> 0.202). So the drop reproduces and the holds below are real (not launcher or noise).
- Exact s3_ft1 recipe from 31,000 (C_ft1): training probe level stride 0.255 (31,000) / 0.256 / 0.254 / 0.254 m (31,250-31,600), cadence 2.73-2.75; route eval flat stride 0.318 -> 0.321 -> 0.330 m. Holds completely.
- One change each to the failing recipe, all hold to 31,600: anchor to 23,000 at 0.1 (T_anchor) 0.233 ... 0.231 m; s3_ft1's learning limits incl. the anchor (T_lim) 0.237 ... 0.231; pace_near_obstacle off (T_pace) 0.234 ... 0.239.
- Flags: s3_ft1 had ACP_FT_ANCHOR_W 0.1, ACP_SPEED_BAND 1 with VMAX_CAP 0.5 (progress paid fully only from 0.3 m/s), and the stand-back approach terms on (default APPROACH_W); pace_near_obstacle was on there too. Every restart since fix31 / C set ANCHOR_W 0, SPEED_BAND 0, VMAX_CAP 0 and zeroed stance_near_face / planned_near_face / liftoff_distance, and loosened the limits.
- Reading: pace_near_obstacle (acting on ~90 % of goal steps) pulls speed and step length down; in s3_ft1 the anchor to the 0.39 m-stride release and the speed band's 0.3 m/s floor held against it. With both removed nothing does, and the policy drifts within 200 iterations. Removing the pull (pace off) or restoring a hold (anchor) each stops the drift.
- Untested pieces: the speed band alone with the failing recipe; the stand-back terms alone (these produced giant steps before - user, 2026-12-03 - not to be re-tried as a fix). Diagnosis only (user rule); no fix chosen.

## 2026-12-04 Speed band alone halves the stride loss, does not stop it; the slope slide is a separate defect (T_band, slope-stand test)
- T_ctrl complete: 0.225 / 0.202 / 0.194 / 0.187 / 0.187 / 0.193 m (31,100-31,600). T_band (failing recipe + ACP_SPEED_BAND=1, VMAX_CAP 0.5 only; acp, launched 09:25 UTC, realism gate with no override): 0.236 / 0.224 / 0.216 m at 31,100-31,300; the anchor / limits / pace-off runs were 0.229-0.233 there. Three readings; ends 31,600 about 10:56 UTC.
- Slope stand (deploy sim, perfect maps, stick released on the ramp, drift in 6 s; 49 drives, 2 dropped for clock slip). 6 deg: 31,000, C_ft1, T_anchor, T_lim -0.02 to -0.03 m (10 of 10 drives); T_ctrl -0.10, -0.10; T_pace -0.18, -0.69. 12 deg, median (drives over 0.10 m back): 31,000 -0.01 (2 of 7), C_ft1 -0.42 (5 of 6), T_anchor -0.03 (1 of 6), T_lim -0.02 (2 of 5), T_pace -1.11 (6 of 6), T_ctrl -0.43 (6 of 6).
- Reading: the slide does not follow the stride. T_pace keeps the stride and slides most; the exact recipe (C_ft1) keeps the stride and slides on 12 deg like the control. The anchor to 23,000 goes with a good stand; no anchor with a bad one. The 12 deg stand is already marginal at 31,000 (the earlier study had one drive per early pair).
- Planned first step from standing (robot stall inputs): 0.126-0.148 m for all five 31,500 pairs, 0.139 m at 31,000; no separation.
- Went wrong: first wave unit died on a relative path; unit python lacked numpy / mujoco (re-run with the user's PATH); T_pace had no exported pair (exported by hand with the watcher's command). Open: T_band's last three readings; why the stand slides (are there zero-goal stands on slopes in training?); C_ft1 against T_anchor on 12 deg is recipe or spread. Detail: docs/findings/M_GAIT_STRIDE_DROP_20261204.md section 10, docs/findings/STRIDE_ROBOT_AND_RAMP_20261204.md. Diagnosis only; nothing committed.

## 2026-12-04 Slope standing: the robot keeps a flat-ground stand on a slope, CoM 6-8 cm behind the sole centre (docs/findings/SLOPE_STAND_LEAN_20261204.md)
- SL1 (2026-12-04, slope stand, sim + robot): on a slope every ACP pair keeps the flat-ground stand (pelvis vertical to gravity within
- SL2: waist pitch is not the limiter in the stand: kp 40, kd 5, scale 0.485, 3-8 N m of 24, 0 % saturated, angle 0.10-0.15 rad of
- SL3: C 32,500 holds the torso back: -2.6 deg in sim, -3.2 deg on the robot at the ramp foot, -2.4 deg in the stall with straight knees;
- SL4 (training): stand and orientation rewards are gravity- and default-pose-relative (`flat_orientation`, `standatgoal` d_tilt and d_q);
- Open, owner ACP track: share and slope of pad-route stops on ext_slopes; torso-pitch sign of the preflight that set ACP_SW_P0; whether

## 2026-12-04 Stairs lean: the policy leans at the waist going up (pelvis vertical), tips the pelvis back going down (SLOPE_STAND_LEAN_20261204.md, "Stairs")
- Up (torso / pelvis deg, waist rad): 23,000 +11.8 / +1.6 / 0.18; 31,000 +13.1 / +1.9 / 0.20; T_anchor 31,500 +11.2 / +1.3 / 0.17; C 32,500 +7.2 / +3.2 / 0.07. Captured stair walks: torso +10..+13, pelvis +6..+10 (humans lean at the hips). Fitted climbs (gst, gs2lo, chains): torso +20, pelvis +2, waist pinned at its 0.31 rad limit - the policies follow the fitted pattern.
- Down: pelvis -4.6..-5.5 deg, torso about vertical; fitted descents pelvis -7.5 / torso +7.5; captured descents pelvis +2..+3 / torso +13..+15. No reference leans the torso back.
- Terms: in goal episodes (half the envs) the only posture term is flat_orientation on the pelvis (waist lean free, pelvis lean charged); reference episodes track root orientation with a 1.0 rad tolerance, so clip lean is barely enforced.
- Data: stair references 13.3 % of reference episodes (6.6 % of all envs), two thirds fitted (8.7 %) vs captured (4.6 %); Pico 11-28 sets have no stairs. Open (ACP track): the fitted climbs' waist-at-limit pose is a data defect candidate; no intervention test run.

## 2026-12-04 Sim-to-real gaps collected in one doc
- docs/findings/SIM_REAL_GAP_20261204.md: G1 waist / ankle torque past the sim limits (recommended first: limit randomisation + near-limit cost), G2 depth holes (student dropout), G3 camera mount pose (student jitter + floor-plane check), G4 lag (measure first), G5 late steps, G6 foot size (measure), G7 grip (check DR), G8 speed (re-check after the pace fix). Not scheduled.
- 2026-12-04 correction (user): on the robot the slope-stand drift carried it backward into a curb, not only a stall. ROBOT_LIVE_C_A item 5 attributed the curb contact to a commanded walk (715-722 s); the 1.2 m backward drift at 786-797 s is the likelier match. To re-check against the video.

## 2026-12-04 Hip-led lean test launched: terrain-following pelvis target + waist-pitch cost (H_lean_1gpu; docs/findings/HIP_LEAN_TEST_20261204.md)
- Terms (default off, costs only, `acp/hip_lean.py`): ACP_ORIENT_TERRAIN = flat_orientation against a pelvis pitch target th = 0.6 x min(relu(g - 1.5 deg), 12 deg) uphill, 0.2 x the same downhill (forward, never back), g = slope of the height map along the heading over -0.3 ... +0.6 m (stairs: mean rise); cost (-R20 - sin th)^2 + R21^2, weight -10 as before; flat = today's term bit for bit. ACP_WAIST_NEUTRAL = -15 per second x relu(|waist pitch| - 0.06 rad)^2. Log hip_lean/*: waist torque / 24 N m, hip torque / 120 N m, near-limit share, by uphill / downhill / level.
- Tests green on tree 3fd32b2bc0db9a0b (T_anchor's bcea253ca4f0014b + the module): 22 unit checks on the recorded lean states (waist-led stair lean 0.379 per second against hip-led 0.022; today it was 0.011 against 0.296), the 10 C suites and gait tests, flags-off rollout hash identical (3d4aef101b9c), family smoke, realism gate dry run.
- Scale at 31,000 (400 steps x 64 envs): new terms 0.33 % of the positive goal reward on flat tiles (all waist term; orientation unchanged 0.0572), 0.31 % on level steps of the mix, 0.92 % uphill, 0.69 % downhill. Stand at a stair foot 0.157 per second, hip-led climb 0, waist-led climb 0.379: nothing pays for standing.
- Before, training env at 31,000, uphill steps: pelvis +2.1 deg, torso +7.8 deg, waist 0.10 rad, waist torque 40 % of its limit (at or over 90 % on 8.3 % of steps), hip pitch torque 15 % of its limit. Deploy path, T_anchor 31,500 stairs: waist 0.170 rad mean, at or over 0.31 rad on 21.7 % of ascent frames.
- Run: H_lean_1gpu on acp, 11:26:41 UTC, from 31,000, the main run's flags + the two flags (flags_used differs in those eight lines only), END 32,000 (about 13:35 UTC), pairs every 250. First iterations: 7.1-7.6 s per iteration, PPO KL 0.011, anchor KL 0.10, no tracebacks.
- Open, owner ACP track, 2026-12-04: the before / after table at 31,500 and 32,000 against T_anchor (stairs lean and waist-at-limit share, node probe of the torque shares, slope stand at 6 / 12 deg, gs100, 161 + 144 routes); written by `eval/out/hip_lean_20261204/measure.sh` (summary.txt) and `B/dev/h_lean/probe`. Not changed in this test: standatgoal's flat stand pose, the fitted climbs' waist-at-limit references. Went wrong: nothing blocking; the flags-on rollout hash differs from flags-off only because the hash includes the reward (states not hashed separately). Nothing committed.

## 2026-12-04 Correction: pace_near_obstacle charges on ~27-37 % of goal steps, not ~90 %
- The "90 %" in the ROOT CAUSE entry and in my reports was the gait rule's non-level share (steps the gait score does not cover), not the pace term's own share. Measured: 27.2 % of goal steps in a 400-step full-mix rollout of 31,000; about 37 % from T_ctrl's logs (PACE_ZONE_20261204.md). The root-cause tests stand (T_pace held, T_ctrl dropped); the "acts on 90 % of steps" explanation was overstated.
- ACP_PACE_ZONE (face within 0.5 m along the velocity, within ~45 deg, never alongside / after) covers 15.2 % and lowers the charge from -2.29 to -1.33 /s: it removes about 42 % of the pull. ACP_PACE_OPEN pays +1.5 /s at 31,000 (0 at 0.20 m/s, full 0.45-0.60, 0 at 0.80; off in the zone, on finished routes and pad envs). Five Z runs queued on acp / acp2 (Z_pace first, ~14:15 UTC on acp after H_lean).

## 2026-12-04 CLOSED as UNSOLVED: the small-step walk (docs/findings/SMALL_STEP_WALK_UNSOLVED_20261204.md)
- User: "We dont have too much compute budget anymore. Take a loss and note down the weird small step walk is unsolved after repeated attempts and having so many tweaks in place all at once." The slide is explained (pace term with nothing paying a normal pace); the immediate 2-3 cm drop after any recipe change is not; no clean ablation from the paper recipe was run (P_paper prepared, not run). Stopped: Z_pace, the test queues, the 8-GPU retry loop.

## 2026-12-04 In-place turns are no longer aggressive (turn-rate cap in the main run since 31,000)
- Replays of the render-review routes (ours_v2 fixed 2005 / vary 2006, slope gate off for comparability; eval/out/render_review_C_app/turncheck_turn_table.txt), the three big station turns A1 / B1 / B2:
  C_app 35,500 mean 0.57-1.83 rad/s, peak 1.25-3.36, 4.7-6.2 steps/s; base 31,000 mean 0.26-0.74, peak 1.09-2.29, 1.5-3.9 steps/s; release 23,000 mean 0.15-0.53;
  T_anchor 32,500 mean 0.20-0.66, peak 1.03-2.84, 1.2-6.6 steps/s; T_anchor 33,000 mean 0.32-0.40, peak 1.82-2.58; M_main 33,500 mean 0.19-0.71, peak 1.15-1.49 (fixed), 1.51 plus one 8.1 rad/s spike with 88 rad/s^2 (vary; a slip / stumble during a turn, not a commanded rate).
- Turn speed is back at the 31,000 / 23,000 level. Still open: back-and-forth at some stations (e.g. T_anchor wp 9: 9.2 s, 20 reversals; M_main wp 20-21: 9.6-11.2 s) and falls in this two-seed replay: T_anchor 33,000 fixed 2005 at waypoint 9, M_main 33,500 vary 2006 at waypoint 21 (single drives; the 50-seed apparatus score is the real rate).
- The route-eval watcher's per-pair "turn rate" column reads nan (turn_arm.py finds no trajectories); not fixed.
- 2026-12-04 hip-lean test (H_lean) at 32,000: no shift of lean from waist to hips (waist 0.204 vs 0.177 rad on stair ascent, pelvis +1.0 deg both, slope-stand CoM unchanged 6-9 cm behind). Not in the main run. Detail docs/findings/HIP_LEAN_TEST_20261204.md.
- 2026-12-04 ~1:30 pm PT, user review of the M_main 34,500 full-route renders (eval/out/renders_M_main_034500): (1) "the depth view keeps flickering": the render inset colours each frame by a floor plane fitted by RANSAC in that frame (eval/overlays.py depth_height_rgb); on ramps / stairs the fit jumps to another plane, so the whole image recolours. Display-only (teacher pair on perfect maps; the student reads raw depth, not these colours). Proposed fix: colour by the simulator's true world height (render only). (2) "wedges still look messed up": the ours_v3 physics matches the design (ramp-face cells > 3 cm off 571 -> 119 vs ours_v2, the rest are the 0.5 m side rails and CAD parts; eval/out/renders_M_main_034500/wedge_check/); the striped look is the 1,783 thin slope-following riser boxes of the v3 build. (3) The second 4x4 crossing cleared without bumping (good). Open, owner coordinator: render fixes wait for the user's word.
- 2026-12-04 ~2:10 pm PT. Render fixed (render-only; eval/dress.py smooth_slopes and eval/overlays.py true-height inset): on ours_v3, the 1,704 slope-following riser pieces in the wedge zone are hidden from drawing and the design surface is drawn instead. The depth inset is coloured by true world height minus the course height under the robot (RENDER_DEPTH_TRUE_HEIGHT=1 default), not a per-frame RANSAC floor. Re-rendered: eval/out/renders_M_main_034500.
- 2026-12-04 Training ramp audit (user: "make sure no ramp issues in the training"; eval monitor, read-only; agentic/state/eval.md):
  - The main run M_main_1gpu loads the fixed tile build (hashes match): the map matches the physics on every apparatus tile.
  - Issue: the apparatus training tiles were built from the old course builds (ours_v2 / ours) without slope tops. ext_app_nist has 85 sloped cells 2-8.75 cm above the design (riser lips on the ramps, x 4.15-6.03 m); ext_app_ours has 1. The eval course ours_v3 has no lips. 94 of 2,015 route waypoints lie within 15 cm of a lip; no ramp-stand stop does.
  - Regular families: the ramps themselves are clean. The large cells are boxes standing on slopes, or a map one cell wider than a tall object. ext_wedges has 6 map-only cells (a 0.6 m block the physics does not have). The seam grooves are known.
  - Proposed fix (needs the user's word): rebuild the apparatus tiles with Apparatus("ours_v3") / ("ours_s"), re-audit, and swap at the run's next restart.
- 2026-12-04 ~1:15 pm PT. Apparatus tile ramp lips fixed and staged (eval agent; build_app_tiles.py --option-c; agentic/state/eval.md):
  - Method: where a ramp slopes behind an edge box, the box reaches 6 cm into the slope instead of 16 cm (longer only where a step face would be left without a box), and its top never stands above the ramp.
  - Results: ext_app_nist ramp cells > 3 cm off the design 23 -> 0 (worst 8.7 -> 2.7 cm; > 2 cm 85 -> 24); ext_app_ours 1 -> 0. Boxes 723 / 768 against the 768 limit. Map vs physics 0. Solid audit clean; realism gate passed.
  - Ramp-stand routes regenerated on the new geometry: 984 routes.
  - Staged: data/cfg/ft_s3_df_v5zb_app_rs_v2.json (e60d1336) and its goal / hmap files. Not in the running main run: they switch in at its next restart (user, 2026-12-04).
  - Open: the ours apparatus has 527 cells up to 13 cm BELOW the design (not traced); the ramp-stand builder does not run the solid check on regular-family routes (owner eval agent).
- 2026-12-04 ~3:20 pm PT, user: "there are no hilly areas here and just a bunch of boxes. is that tile broken?" Not the tile: the render's tile dressing (eval/dress.py tile()) drew a flat floor + the export boxes and never the physics height field, so every hill / slope tile rendered flat (since the dressing was added 2026-11-14). The walk was on the hills (pelvis 0.36 m up and down; planner map shows the slope). Fixed render-only: a visual copy of the height field (dress_terrain, group 0, no contact) is drawn; physics unchanged. Re-rendered slopes_L8_v2 r8 at 35,500.
- 2026-12-04 ~3:45 pm PT. Hill terrain check (user: "if training is using something like this, that could explain why i was not able to walk the x2 on hills in sim"; eval agent; eval/out/hill_gap_20261204/):
  - The gamepad map's hill lane (park_all, y = 48 m) IS the extended_v5 slopes tiles (driveway, cross_slope, rolling_hills, mound, berms, L4 / L8; 0-2 cm RMS). The main run trains on all 50 of them (811 routes). The difference the user saw is the render's dress (blue checker vs the sim's grass / concrete), not the shape.
  - Real gaps:
    - ext_slopes is only 3.3 % of goal episodes (weight 2 of 60).
    - Training routes are short (5 m or less, 15 s, within 1.8 m of the tile centre); no route crosses a tile join.
    - The tile-edge blend makes steep joins: the 2026-12-03 08:30 PT gamepad sim walk tilted out 0.45 m into L8 rolling_hills, on a 29 deg cross slope at the join with cross_slope.
  - Textures: the sim makes them in deploy/hiking/sim/make_scene.py; terrain-park materials.json has none.
  - Proposed, not done: raise ext_slopes 2 -> 4-6; long joined-tile routes (15-25 m) and routes crossing joins; gamepad-style wandering on the banks; renders that reuse the park_all textures.
- 2026-12-04 ~4:30 pm PT: routes on the user's map: eval/out/hill_gap_20261204/routes_textured_L8.png (83 main-run routes on the L8 hill lane, textured top view + steepness). Typical ground 5-15 deg; the steep rims are the cross_slope top bank (25-35 deg), the driveway and berm edges and the tile-join blends. Routes stay inside tiles; none crosses a join. The squares in the earlier routes_L8.png were the tiles' block props (drawn as bushes in the gamepad map).
- 2026-12-04 ~5:15 pm PT. Hill walks in the user's gamepad sim (park_all, M_main 36,000 teacher, true maps, scripted pad at stick 0.5; eval/out/hill_walks_20261204/):
  - In-tile walks were stable:
    - L8 humps and mound: 16/17 waypoints; the miss was a waypoint inside a bush; body tilt at most 8 deg.
    - cross_slope bank: 11/11; tilt peaked at 14 deg on the way down.
    - whole L4 lane: 42/42.
    - driveway banks: 13/13, but the 28 deg south bank took 29 s of high repeated steps. A 3 s stop on the 12 deg ramp drifted under 0.2 m.
  - Whole L8 lane: stuck 30 s, without falling, at the cross_slope / rolling_hills join (28-33 deg; the user calls it a tile artifact).
  - NEW: turning in place on a 7 deg slope (turn stick only) did not turn in 30 s; turning while walking forward works.
  - NEW: it stops about 1.2 m before a 0.9 m drop.
  - route_pad.py got a waypoint list and a ground-relative fall check (not committed).
- 2026-12-04 ~6:30 pm PT. Hill timeout slopes_L8_v2_r15 (36,000) = ROUTE / TILE ARTEFACT, not a model fault:
  - The turn station sits 0.59 m from the tile edge, on a 34 deg slope.
  - The tile's edge blend drops a 0.46 m hump to 0 over the last 0.8 m (0.08 -> 0.20 -> 0.34 m in 0.4 m).
  - The robot reached the spot (1.8 cm away) but could not turn in place there.
  - Same blend as the user's gamepad tilt-out at the park join.
  - Open: route builders should keep stations (turn / stand) off slopes over ~15 deg and out of the edge-blend band; check how many training and eval stations sit there.
- 2026-12-04 ~7:10 pm PT. Failure review of M_main 36,000, all 24 route-eval failures (eval/out/fail_review_36000/index.md; textured renders, every re-sim reproduces the eval):
  - ROUTE-UNFAIR 8:
    - 3 turn stations on mid-flight stair treads
    - 1 hill turn station on the 34 deg edge blend
    - 2 beam crossings 5-7 cm from the beam end (eval crossing rule)
    - 1 start overlapping a flight corner (raised start: no waypoint can count)
    - 1 start in a 0.3 m lane
  - MODEL 15:
    - 6 nosed-stairs side step-offs / nose bumps on the first steps (user: valid, must be learned)
    - 1 nosed-stairs descent while still turning
    - 3 wedge-field stumbles
    - 3 beam pile
    - 1 single beam
    - 1 log corridor
  - UNCLEAR 1: wedge_field_L6_v1_r14 (falls turning at a station 1 cm from an 8.4 cm wedge face).
  - So at 36,000 the route eval would be 286/300 counting only real failures (not 276/300).
- 2026-12-04 ~8:20 pm PT. Nosed-stairs first-step check (user suspected an artifact; eval/out/fail_review_36000/nose_check/): MODEL, not an artifact.
  - Map and physics agree (edge at the nose tip, 3-5 cm overhang, underside 0.09-0.15 m), the same as in training.
  - In all 6 failures the first climbing foot swings low (toe 2-10 cm up), slides under the nose and catches its underside. Passing runs swing just as low but meet the riser below the nose. Plain stairs have no overhang, so all pass.
  - The planner puts the foot with its sole centre on the nose edge, and its targets drift toward the open side (to within 0-4 cm of the edge).
  - L1_v2_r5 feet clash: the tracker held the feet 0.10 m apart against 0.22-0.36 m targets.
  - Eval collider defects found, neither the cause: the eval toe sphere ends 8.8 cm above the sole vs 5.7 cm real (all 7 still fail with the true size, flag X2_TOE_SPHERE_FIX); no foot-shell box in the eval model.
  - Route builders put stair legs within 0.25 m of an open edge in 36 % of eval and 43 % of training nosed routes, and 46 % of training plain-stairs routes (user: the path should be in the middle).
- 2026-12-04 ~10 pm PT (user, beam pile review): the height map is a top-surface map, so it cannot show the empty space under a hanging beam (or under a stair nose); a foot placed beside it can slide under. Open question, not acted on: whether to give the planner any overhang signal (needs a new input, i.e. retraining).
- 2026-12-04 ~9 pm PT. Station audit and fix (eval monitor; eval/tools/station_audit.py, eval/out/station_audit_20261204/, detail in agentic/state/eval.md):
  - Training goal file v2: 893 of 9,902 stations unfair. 456 are on stair treads mid-flight, 362 in the slopes edge-blend band (ext_slopes 274, ext_rs_slopes 88) and the rest on ground over 20 deg (wedges, wedge field, real_stairs roof_seams).
  - In v3, 692 of those are moved along the route to a spot of 12 deg or less (92 route ends cut back more than 1 m) and 85 are dropped. 116 route ends are kept, because the route has no fair spot anywhere and training always stands at the last waypoint.
  - Eval plans: 37 unfair stations, in 31 changed routes. Re-scored at 36,000 with 5 seeds each, old route vs fixed: nosed L1_v2_r5 2->5/5, nosed L2_v2_r4 1->5/5, nosed L3_v1_r9 3->4/5, real L5_v8_r8 0->5/5, slopes L8_v2_r15 0->5/5. These were route artefacts.
  - Still failing after the fix: nosed L3_v0_r7 (1->2/5), L4_v2_r6 (0->0/5) and L7_v0_r7 (1->0/5). All three fail before reaching a station, so they are model failures.
  - Eval-rule artefacts across both plans (counted, not changed): 5 beam crossings less than 8 cm from a beam end, 16 start discs overlapping a step of 5 cm or more, 2 start lanes with a wall less than 0.20 m away.
  - Realism gate of v3 passed on the desktop (EXIT 0). real_stairs_L6_v6_r8 is refused by sim realism in both the old and fixed route (4 height-field steps outside solids, already the case before this fix).
- 2026-12-04 ~10:35 pm PT, user on the M_main 36,000 walks of the captured garage / home stairs (real size, up both flights, U-turn on top, back down): "both real world stair walks look good".
- 2026-12-04 ~11:10 pm PT: summary of the visual failure review of 36,000 with the user, conclusions and what is being fixed / trained: docs/findings/FAIL_REVIEW_36000_20261204.md.

## 2026-12-05 v3 training data: captured stairs, supported nosed stairs, new-route check at 36,000 (eval monitor; eval/out/v3_stairs_20261205/)
- Built (desktop CPU, M_main's own importer code copied from runs/M_main_1gpu/code): station-fixed v3 + ext_captured_stairs (garage / home
  stairs, real size, 4 tiles, 112 routes: 24 centre-line, 48 near-rail / near-wall shifted 0.08-0.15 m (garage) / 0.09 m (home) both sides,
  40 turn-in-place copies on landings / platform only) + nosed_stairs supports (extended_v5_train variant, 30 tiles: 12 guards+handrail,
  12 solid walls, 6 open; 99 of 184 routes on supported tiles moved into in the stair corridor). Tools: tools/build_v3_stairs.py, stage2.sh.
- What went wrong / found: (1) the run's importer and audit_objects read a terrain-park cylinder (box_shape 1) as radius hh[0] along
  local z; terrain-park cylinders run along local x (radius hh[1]): a garage handrail would become a 1.4 m disc. Captured handrails / bars
  are imported as square bars of the same size; open: fix the importer / audit_objects / ladder in-raster cylinders (loose_debris has
  the same convention). (2) audit_objects maps tile id -> type by the text before "_L"; garage / home ids have none, so the gate refuses
  ("sources not here") unless the stage-3 object-audit cache exists: the cache was made with a patched Source (0 drops, 22,532
  objects loaded) and is staged with the goal file. (3) ladder.tile with an override kept route r's beam-crossing list: replayed
  routes scored "went round a 4x4" falsely (37 of 140 first-sample "failures"); fixed in eval/ladder.py (beams follow the override
  path; override "spawn" added). (4) eval/dress.py could not find tiles of a type file named differently from the id prefix; fixed.
  (5) 433 of 1,124 first-try wedge / 4x4 candidates failed builder checks (not flat, off tile, held-out overlap 37).
- Nosed supports re-score at 36,000 (7 failed routes, 5 seeds, same seeds): original 10/35, rail copy 30/35, wall copy 34/35.
- New-route check at 36,000 (perfect maps, 1 seed): wedge / 4x4 kinds fail 0-8 % (wedges 0/48; single beams beside 2/26, away 1/18;
  beam fields beside 1/26, away 1/18; corner 0/8, cross 0/12): below the 10-15 % bar, NOT added (goal file
  build/goal_tiles_v5zb_app_rs_v3s_pre2.json keeps them). Captured stairs 0/28 (2 home near-side copies refused by the eval seen-map
  gate: scan vs physics at a post); kept as user-requested coverage. Clamped nosed 2/20 fail. Table: newroutes_table.txt, newbeams_table.txt.
- Result: desktop realism gate EXIT 0 (dev/v3stairs_gate, solid audit 0 in every family). Staged on acp2 (new names, run not switched):
  data/goals/goal_tiles_v5zb_app_rs_v3.json 1f3c100a (+ stamp f865b3bf, object-audit cache f50e1892), data/clips/hmap_ext_v5zb_app_v3_40mm.npz
  e357dfe1, _phys 91e3721b, data/cfg/ft_s3_df_v5zb_app_rs_v3.json 48432871, data/terrains_v3_train/nosed_stairs.{npz,json}
  d3f3af39 / 6ba27d7e. Full hashes: eval/out/v3_stairs_20261205/STAGED_SHA256.txt.

## 2026-12-05 ACP depth student C_d: C_c_a fine-tuned against the main run's pair 36,000 (acp2) - routes at the teacher, apparatus 7 short; chosen for the bundle
- What: one DAgger round of the robot's waist student C_c_a against pair_M_main_1gpu_036000 (data_e1, 1024 episodes, D435 noise, seed 44),
  then 100 epochs from C_c_a on the C chain's three sets + data_e1. Same camera, noise, flags as C_c_a. Started 01:59 UTC after the main run
  exited by itself at 37,000 (01:35 UTC) and its 37,000 export (01:58). Teacher check: summaries load "pair_M_main_1gpu_036000, iteration 36000".
- Scoring (desktop, eval/out/student_Cd/table.txt): C_d and the baseline c_a36 (C_c_a unchanged with the same pair) in robot and clean
  modes, 161 + 144 routes and apparatus ours_v3 fixed/vary/pad. Teacher on perfect maps: routes 138/156, apparatus 48/44/41 of 50.
- Result (robot mode = D435 noise + 60-120 ms delay; routes 4x4+stairs / extra, apparatus fixed / vary / pad): teacher on perfect maps
  138/156, 138/144, 48 / 43-44 / 41. c_a36 (no fine-tune) 138, 137, 42 / 40 / 34. **C_d 141, 138, 41 / 41 / 38.** Later rounds (same
  teacher, all data aggregated): C_e (ramp-heavy data_e2) 136, 140, 41; C_f (data_e3, tracker-scan loss x4) 136, 139, 41. Routes reached the
  teacher with the first DAgger round; the apparatus did not move in three rounds (42 -> 41 -> 41 -> 41 fixed).
- Why the apparatus gap (C_d, fixed, robot noise): clean mode (no noise / delay) 39/50 = not the camera noise; student map for the planner
  only 44/50, for the tracker only 40/50 = the tracker's scan (63 points under / around the feet, seen only from the waist camera's memory)
  costs most. Weighting its loss 4x (C_f) lowered the validation tracker error 0.89 -> 0.82 cm but not the failures. Failures are spread
  (ramps, stairs, landing; failure seeds of different students nearly disjoint); the teacher's own failures are on the ramps too.
- Open (owner ACP track): the tracker-scan memory (longer lags / a scan-memory term) or a tracker trained on student-like scans; the
  ~3/50 bar per apparatus variant is not reached by data alone.
- Done: bundle ~/acp_deploy_bundles/student_C_d_pair36000_20261205 (C_d + pair 36,000; ONNX parity 4.2e-05 m, A1 deploy parity PASS;
  the deploy-sim ROS dry run not run because an idle sim stack from 2026-12-03 occupies the slot). STUDENT_DONE written 06:00 UTC.
- What went wrong: the desktop leader rule read no numbers at first (score regex; fixed); post_pkg's deploy parity fails on the node kit
  (missing eval/data/apparatus/ours/route.json, as for C_c_a; run on the desktop instead); A1 parity needs COURSE_SLOPE_GATE=off for the old
  course; round C_g had started collecting before the stop (killed, data_e4 partial and unused).
  Detail: agentic/state/acp2.md "DAgger rounds after C_d"; tables eval/out/student_Cd/table.txt.

## 2026-12-05 Cylinder axis bug: captured handrails / bars read as discs; v3b data with exact cylinders (eval monitor; eval/out/v3b_cyl_20261205/)
- Defect: terrain-park `box_shape 1` is a cylinder along the box's own x (half length half[0], radius half[1]; terrain-park
  make_debris.py / make_garage_stairs.py / make_home_stairs.py docstrings). Three readers took it as radius half[0] about local z:
  models/acp/code/tools/import_extended_v5.py stamp_tile_solid (a 1.43 m garage handrail became a 1.43 m-radius disc 4 cm thick),
  tools/audit_objects.py (object audit sample points) and eval/ladder.py (in-raster cylinders, disc_boxes about z). The eval's fixed
  (non-loose) cylinders were square bars (eval/x2.py drew only loose cylinders as cylinders). Only the captured garage / home stairs carry
  cylinders (120 on the 4 real-size tiles: handrails, bars); the v3 build had worked around it by importing them as square bars.
- Fix: importer and object audit read the x axis (models/acp/code/tools/, the run's code copy is NOT edited; training does not read
  box_shape: it reads tile_walls boxes from the goal file, so the restart needs no code change). eval/ladder.py + eval/x2.py: fixed
  cylinders are MuJoCo cylinders along the box's x (checked: garage 12 / home 36 wall cylinders, axis = box x). Data v3b: the build
  (tools/build_v3_stairs.py stamp_at_cyl) puts each cylinder in as the inscribed octagon prism about its true axis (4 boxes, never larger
  than the bar) and stamps the scan / stand raster from the true cylinder top (max of 4 x 4 sub-samples per 2 cm cell).
- Effect vs v3: routes, stations, every other tile and the physics raster byte-identical; tile_walls of the 4 captured tiles 106-307 ->
  250-389 boxes (<= 768 slots); scan raster 2,158 cells in the captured row only. Object audit 0 dropped (22,532 + 5,695 objects).
- Open: the restart has not trained on it yet; nothing scored on v3b.

## 2026-12-05 Render flicker on wedge tiles: inward-wound wedge meshes (eval/dress.py; render only)
- Cause: every terrain-park wedge mesh (wedge_field: 8 of 8 faces) is wound inward; the renderer culled the tops and showed the inside of
  the bottom face at z = 0, which z-fought the dress "ground" box top (z = 0): a flat tan outline flickering with the grass. Found by
  segmentation of chase frames 0.75-3 s (wedge_field_L7_v0 r14 seed 5640): ground box vs wedge-mesh pixel flips 1.21 M -> 30 k (edges).
- Fix: dress.tile flips a mesh's faces when its signed volume is negative. Re-rendered fail_review_36000/wedge_field_L7_v0_r14
  (old files in _old_flicker/); frames 0.5-2 s checked (chk_strip_fixed.png): wedges solid in all 10 frames, robot visible. Physics unchanged.

## 2026-12-05: training model = gwbc-x2 model files (text-identical) + plant mc_20261024; repo made standalone (acted)
- **Found:** the ACP run `M_main_1gpu` loads MJCF / URDFs that equal gwbc-x2's except for CRLF line ends, and meshes equal to
  AgiBot's X2_URDF v1.3.0 zip (45/45). Its plant `mc_20261024` (vendor MC gains) is not in gwbc-x2; all plant yamls,
  `plant_config.py` and `sim_realism.yaml` were already in `models/acp/runs_code/M_main_1gpu/code`. The user's model differs
  from AgiBot's in waist torque (24 vs 48 N m), wrist torque (6 vs 4.8) and wrist velocity, and in the waist ranges of the MJCF.
  AgiBot no longer serves the v1.3.0 zip; its GitHub v1.3.0 folder differs in 4 meshes.
- **Done:** model files (training bytes) in `third_party/sonic/x2_description_variants/`, run file list + hashes in
  `third_party/x2_training_robot/`, meshes fetched and checked by `setup/fetch_x2_description.sh`; own envs (`setup/`);
  scripts read `config/x2p_paths.*` with gwbc-x2 / SONIC fallbacks. One-trial A/B (gwbc-x2 env + model vs ours): byte-identical.
- **Open:** PC2 switch-over (user, `deploy/acp/robot/STANDALONE_SWITCH.md`); hiking sim bridge still gwbc-x2's.
- **Detail:** `docs/findings/X2_ROBOT_MODEL_SOURCES_20261205.md`.

### 2026-12-05: waist depth students lose 6-7 apparatus runs the teacher wins (eval monitor; analysis open)
- Evidence: ours_v3 fixed, robot mode: c_a36 42/50, C_d 41/50, C_e 41/50; teacher on perfect maps 48/50. Pad: C_d 38/50 vs teacher 41/50. Student-only falls
  cluster at the ramp-end turn stations (B1/B2) and on the stair flight after the turn at its foot (wp 29; C_d and C_e 4-5 there, c_a36 1).
  C_d ablation: student tracker scan only 40/50, student planner map only 44/50. Renders: eval/out/student_app_gap_20261205/ (the student's map beside
  and behind the robot is patchy after a turn; the teacher's is full).
- Likely causes (being quantified): (1) cells beside, behind and under the robot have no fresh view after an in-place turn, because the waist camera
  sees ~0.25-1.15 m ahead only; (2) the student was never trained on the apparatus training tiles (no ext_app_* in ACPD_TYPES).
- Open: failures.csv shares; fix recommendation. Owner: eval monitor.

## 2026-12-05 Persistent failures at M_main 36,000 / 37,500 / 38,000: learnable or limitation (eval monitor; eval/out/persistent_failures_20261205/index.md)
- Routes: 9 fail at all three checkpoints. 4 are route artefacts (nosed L3_v0_r6 and real L9_v4_r2 start spots; real L5_v8_r8 fixed plan 5/5 at 38,000; slopes L8_v2_r15 fixed plan 3/5 at 38,000, down from 5/5 at 36,000: 2 new model failures at the moved station / end stand).
- Model failures, 5 seeds at 38,000, renders at 38,000 (39,000 not scored yet), all reproduced, all the same spot as at 36,000: beam_pile L9_v2_r11 3/5 (passes at 38,500), nosed L3_v1_r3 3/5 (stance foot 0.09 m from the open edge): LEARNABLE. nosed L4_v2_r6 0/5: toe into the 3.4 cm slot under the first nose, then off the open side; LEARNABLE (same slot in training) but the height map draws a nosed riser like a plain one, so the fix is a higher toe at every riser. wedge_field L8_v1_r14 0/5, all at a ~160 deg turn station on a 15 deg wedge 6 cm from its edge (4/5 without that station): LEARNABLE, rare in training (26 such stations).
- Eval-rule defect: wedge_field L6_v1_r14 0/5 at turn station wp6; training's v3 station audit dropped this exact station (4 cm raster: 20.7 deg, unfair) while the eval audit kept it (2 cm grid: 14.2 deg + edge); without it the route is 5/5. The two audits must use one surface. Open: owner eval monitor + coordinator (move the eval station or restore it in training; needs the user since it changes a held-out course).
- Apparatus (ours_v3): 7 of 150 trials fail at both 37,500 and 38,000 (3 also at 38,500); 11 of their 14 failures are at the ramp stations B2 (7) and B1 (4). Renders (fixed 2013 B2, pad 2030 B1): the robot drifts or overshoots on the 15 deg ramp cells, leaves the 0.20 m station disc, and the eval then steers to the point's bearing (120-180 deg away): spin and fall, or 40 s of hold flips and a stall. Both seeds pass with ACP_HOLD_LATCH=2, which is not a fix (cost 15 of 50 on C_app 35,500, 2026-12-04). Open: a station rule that neither faces the bearing nor walks backward up the ramp (with the user since 2026-12-04).
- Addendum (user's visual review of nosed_stairs L4_v2_r6 at 38,000, 2026-12-05): "The tracker stepped a bit deep into the stair step than what planner commanded and then tripped." Measured (traj FK vs the planner's foothold targets, seed 6510): the first-riser right step was commanded to ankle x -2.457, which puts the toe (14.6 cm ahead of the ankle) 1.5 cm inside the riser body (nose tip 1.002, riser face 1.034 along the route); the foot stopped 3.5 cm short of the target (blocked by the riser), toe 1.2 cm under the nose in the 3.2 cm slot; the left foot then swung up into the nose underside and the robot slid off the open side. So the planner's target, not tracker overshoot, put the toe under the nose: it places the foot by the ankle point with no margin for toe length at a riser, and the map shows the edge at the nose tip. (An earlier note here wrongly analysed apparatus seed 2013 for this remark; there the right foot did land 8.4 cm past target on the ramp during the B2 turn, a separate tracker observation.) Fix candidates: drop toe-under-nose contacts from the planner's hindsight labels (the planner has no reward); swing-height near mapped edges. Owner: coordinator, for the next restart.
- Addendum 2 (user, apparatus fixed 2013 at 38,000, 2026-12-05): "This is a really unsafe place to step and planner should never recommend to step in such places which sharp rises on two sides where a foot will find it hard to recover." Measured on the planner's own map (rec plan_h): from 52.16 s the right-foot target sits at (3.92-3.96, 0.39-0.43) in the corner pocket between two ramp blocks, with a 28-39 cm rise within 16 cm on two sides; 30 such two-sided-rise targets in the last 3.5 s. The foot landed in the pocket at 52.2 s and the right knee hit the block at 52.43 s; fall at 53.9 s. Planner fault (foothold choice), not tracker. Fix candidate (the planner has no reward: it learns from hindsight labels of the tracker's successful walks): keep pocket footholds out of its training labels, e.g. ACP_CLEAN_HINDSIGHT (off in the main run) or a pool quality penalty (for targets with a rise > ~10 cm within the foot's half-length on two or more sides, or any such rise in front of the toe), measured on a sample first. Needs the user's go for a training run.
- Tight-spot failure rates at M_main 39,000 (2026-12-05, teacher, perfect maps, short training-tile routes; eval/out/tight_spots_20261205/meas/M_main_039000/summary.txt): nosed stairs 10/110 (9 %): ascents 10/84 (12 %), rail-less ascents 6/11 (55 %), railed/walled ascents 4/73 (5 %), descents 0/26; twin corners 2/40 (5 %): wedge / wedge-field tiles 0/30, NIST-layout training apparatus tile 2/10 (both stopped before the pocket waypoint, possibly route faults). Only 6 of 30 nosed training tiles are rail-less. The one-off T_tight test was NOT started (below the user's 10-15 % bar); 3,087 routes built and kept. Open: user's call on a narrowed test.

## 2026-12-05 Route / eval-rule artefacts fixed on the route plans (eval monitor; eval/out/route_fix_20261205/)
- What went wrong: 55 of the 300 eval routes had route artefacts no policy can pass or that the eval scored unfairly: stations on
  stair treads / blend band / > 20 deg (31, station audit 2026-12-04), beam crossings < 0.25 m from a beam end (10; 5 < 8 cm, scored
  "went round a 4x4" with every waypoint reached), spawns on a step (16; nosed_stairs_L3_v0_r6 raised h0 0.98 m so no ground waypoint
  counted), spawns in a < 0.20 m lane (2), waypoints 0.10-0.14 m from a bench (1), and a station-audit mismatch (training's 4 cm audit
  dropped wedge_field_L6_v1_r14 wp6 at 20.7 deg, the eval's 2 cm audit kept it at 14.2 deg; the policy never trained on it).
- Evidence: fail_review_36000/index.md, persistent_failures_20261205/index.md, station_audit_20261204/rule_artefacts.txt.
- Done: v2 plans (docs/EVAL.md 2026-12-05; changes.md lists every route, reason, old -> new). Re-score, changed routes only, same
  seeds, old -> v2: 36,000 42 -> 51 / 55, 38,000 44 -> 51, 39,000 42 -> 51 (fail->pass 10 / 7 / 9; pass->fail 1 / 0 / 0, nosed_stairs_L7_v0_r7
  at 36,000, station moved off a tread). New 300 baseline at 39,000: 283 / 300 (4x4+stairs 143 / 156, extra 140 / 144); old plans 274.
  Watcher switched (watch_M_main.sh, old script kept as watch_M_main_oldplans_20261205.sh). route_table.py now counts `_fix` courses.
- Training goal file v3c (report only, unchanged): train_scan.json - beam crossings < 0.25 m from an end 368 (single_beams 41,
  beam_fields 41, beam_pile 286 where stepping onto beams is allowed), start on a step 485, start lane < 0.20 m 58, <= 1 waypoint 818
  (slopes 373 split pieces, corridor 120, street_front 89), spawn in a solid 65, waypoint in a solid 141, station < 0.15 m from a wall 43,
  station facing a wall < 0.35 m 138, leg over a step > 0.30 m 499 (real_stairs 261, wedges 106). First pass, not hand-checked.
- Open: user OK for the held-out course changes (all 55; in particular the dropped wedge station and the real_stairs_L9_v4_r2 rewrite);
  5 real_stairs routes never scored (sim-realism refusal of the tile); whether to clean the training goal file with the same rules.

## 2026-12-05 Apparatus turn-station rule: ACP_HOLD_LATCH=3 tested, not adopted (eval monitor; eval/out/station_rule_20261205/index.md)
- What went wrong: 11 of 14 persistent apparatus failures (M_main 37,500-38,500) start at the B1/B2 ramp turn stations: the robot drifts
  out of the 0.20 m circle on the 15 deg ramp and the eval steers it to the circle's bearing, 120-180 deg off its heading (spin, fall or stall).
- Done: latch 3 (eval/adapters/acp.py, opt-in; latch 1 default unchanged, 67 re-run trials identical): after reaching the circle, a drift
  out to 0.35 m keeps the hold command (station heading + slow step back); scoring unchanged (0.20 m, 20 deg, full hold). Persistent
  failures 0/17 -> 13/17; 38,000 50-seed: fixed 41 -> 45, vary 48 -> 46, pad 42 -> 45, all 131 -> 136 / 150 (+10 / -5 paired, p 0.30).
- Open: user decides; new modes (stall inside the band once, drift past 0.35 m still spins, falls while turning at B2); students not covered.
- Bleacher route real_stairs_L9_v4_r2 (2026-12-05, eval/out/bleacher_route_20261205/): the ORIGINAL spawn is 0.15 m from a bench in a 0.51 m lane; at t = 0.003 s the left thigh / knee are inside the bench (69,600 N contact), the robot is thrown over the lower bench and leaves the course at 1.32 s (the log rounds to 0 s) - no policy could pass it (set aside, category F). The v2 route (aisle start) succeeds at 39,000 in 10.9 s, 4/4, but not clean: 20 toe hits on aisle risers (14 in swing, penalty 14.3) and 5 arm brushes on the handrail - same low-toe-at-risers fault as the nosed stairs.
- Student C39 (2026-12-05, eval/out/student_C39/table.txt; robot mode, D435 noise + delay): one DAgger round from C_d with teacher pair 39,000. Routes at the teacher's level for every student (C39 142/156 + 140/144 on v2; teacher 143 + 140). Apparatus fixed / vary / pad: teacher 39,000 perfect maps 46 / 48 / 44 = 138; C39 41 / 34 / 31 = 106; c_d39 (C_d + pair 39,000) 35 / 39 / 35 = 109; C_d + pair 36,000 (robot bundle) 41 / 41 / 38 = 120. Pair 39,000 costs any student 11-14 apparatus runs against C_d + 36,000, although the 39,000 teacher is better on perfect maps (138 vs 133); C39's failures are mostly falls on the ramps (9 on vary, 9 on pad). No bundle built; the robot bundle stays student_C_d_pair36000_20261205. Open: why the 39,000 pair depends more on the perfect map at the ramps (lead: the tracker scan under the feet, as diagnosed for C_d).
- Captured garage / home stairs eval (2026-12-05, eval/out/captured_stairs_20261205/table.md; 19 routes x 3 seeds = 57 trials per model: up-turn-down, up, down, varied starts): teacher 36,000 55/57, teacher 39,000 57/57, robot bundle C_d + 36,000 56/57, c_d39 56/57, C39 + 39,000 57/57; garage 30/30 for every model, all failures on the narrower home stair (1.1 m) by drifting to the inner rail side; no stalls, no falls at the top turn. Differences are within noise. Home-stair arm contacts with the guard 1.3-2.3 per trial (bundle 2.33). Open: terrain-park home_stairs_real_size_wall has one height-map cell at (-1.17, 0.05) reading 2.52 m with no physics under it (seen-map gate refuses routes there) - fix in terrain-park.

## 2026-12-05 T_tight export 39,500 failed: hand-over timeout grows with the goal-tile count (fixed; acp2 state, T_tight section)
- Evidence: export.log "handover failed", handover.out ends after "[data] armfix" with no traceback, 18:50 -> 19:19 UTC = the 1,800 s
  `timeout` in code/ops/export_pair.sh; no OOM (198 GB free). The hand-over's route_seen_maps step took 1,217 s for M_main's 7,501 goal
  tiles (total hand-over 1,259 s, 41 s under the limit); T_tight's goal file has 9,955 tiles, so it crossed the limit.
- Done: limit now `${HANDOVER_TIMEOUT:-3600}` (run snapshot and shared code), partial pair moved to _trash, 39,500 re-exported by the
  running watcher; training untouched. Open: route_seen_maps is ~20 min of CPU per export; cache it per goal file if exports must be faster.
  Any run with a larger goal file than M_main's would have hit the same silent limit.
- T_tight diagnostic verdict, nosed stairs (2026-12-05; eval/out/tight_spots_20261205/ttight/meas/*/summary.txt): 1,500 iterations from 39,000 with ~66 % of goal envs on rail-less nosed ascents + apparatus pockets. Rail-less nose ascents, trained tiles: 18 / 22 / 14 / 18 % fail at 39,000 / 39,500 / 40,000 / 40,500; held-out tiles 16 / 17 / 16 / 21 %; railed 4 % throughout; eval nosed_stairs_L4_v2_r6 0/5 at every checkpoint. -> NOT a lack of training: more training time does not fix the toe-under-nose fault (model / representation limit: the top-surface map draws the edge at the nose tip; the planner places the ankle with no toe margin). Apparatus pockets: trained 41 / 39 / 44 / 41 %, held-out 51 / 46 / 35 / 34 % (mostly stalls at turn stations) - mixed. Apparatus ours_v3 (open risers = the official NIST stair): 138 -> 126 -> 134 -> 131 (42 / 46 / 43 at 40,500). 300-route eval at 40,500 running.
- Apparatus stair = official NIST open-riser stair (2026-12-05, eval/out/nosed_stairs_20261205/): ray tests show ours_v3 physics has only the CAD tread boards (3 x 2x4, 3.8 cm, 3.1 cm overlap), cleats and side panels (rails both sides), open under the treads; the map shows a plain staircase. So existing ours_v3 scores are open-riser results. Failures on the flight / landing per 50 (fixed / vary / pad): teacher 39,000 0/1/0, teacher 36,000 0/1/0, T_tight 40,000 0/3/2, robot bundle C_d + 36,000 6/3/2 (11 of its 30 failures), C39 4/4/4. 27 of 30 stair failures start with the toe striking the front face / edge of the next tread board, then a fall backward; none with the toe going under a tread. The stair is a student (camera map) problem: the teachers almost never fail there. ours_v3_nosed (closed risers 2.5 cm behind the nose) built and gated; scoring queued behind a deadlocked desktop job.

## 2026-12-05 Robot-bundle stair failures come from open risers in the camera map (ACP student C_d; agentic/state/acp2.md "Open-riser stair")
- Evidence: on identical teacher walks (shadow mode, 50 + 50 trials) the student's map on the open-riser stair (ours_v3) has tread tops
  biased low (tracker -2 to -3 cm, planner -7 to -10 cm ahead), the far tread front dragged down (-13 vs -6 cm tracker, -25 vs -7 cm planner)
  and smeared 3-5 cm toward the robot; the same stair with closed risers (ours_v3_nosed) shows almost none of it. The camera sees 18-25 % of
  the flight's pixels under the boards on the approach (closed: 0-1 %). The tracker scan carries the failures (tracker-only student map
  6 stair failures / 50, planner-only 1, teacher 0). C_d's data held 18 open-riser courses of 2,048.
- Done: open_riser_stairs tile family (60 tiles, gate 180/180 PASS), smoke collect ok, DAgger round C_or prepared (run_or.sh), not launched.
- Open: GPU go for C_or (~1.3 h) and its apparatus scoring; closed-riser counterfactual Cd36 on ours_v3_nosed (desktop queue).
  Detail: eval/out/open_riser_student_20261205/.
- Closed-riser control confirms the open-riser diagnosis (2026-12-05, eval/out/nosed_stairs_20261205/table.md): robot bundle C_d + 36,000, robot mode, on ours_v3_nosed (same stair, closed risers 2.5 cm behind the nose) 46 / 44 / 39 = 129 with stair / landing failures 1 / 0 / 1, against 41 / 41 / 38 = 120 with 6 / 3 / 2 on ours_v3 (open risers = the NIST CAD). Closing the risers removes 9 of the student's 11 stair failures: the open risers cost the student ~9 apparatus runs, the ceiling for the C_or fix. Teacher 39,000 nosed 46 / 48 / 44, no stair failures.
- Gamepad sim depth camera ran at 8-16 Hz (2026-12-05; user saw a fall and poor stair walks): root cause = the CPU ray cast (mj_multiRay, no GPU in the sim container) tests every triangle of any robot mesh a ray enters; the robot's visual meshes total 2.3M triangles, so frames with the legs in view took 50-115 ms (13-21 ms without them; MuJoCo 3.17 no faster). The student map followed the camera rate (13-16 Hz vs the 25 Hz it trained and runs with on the robot). Fix: the sim container gets the GPU and the camera renders the depth with OpenGL like the student's training camera (SIM_DEPTH_GPU=1 default, deploy/hiking/sim/run_sim.sh + deploy/acp/sim/acp_depth_pub.py): 3.7 ms a frame, 25 Hz; GPU vs ray cast on 10 recorded poses: median |diff| 0.03-0.5 cm (edges only). The robot is not affected (real D435 frames). Gamepad sim runs before 17:17 PT 12-05 had the slow camera.
- Tracker's foothold reward is nearly flat (2026-12-05, user: "who is going to learn from this error?"): track_planned_contact = exp(-sum |p - p_plan|^2 / (SIG_C^2 n)) with SIG_C = 1.0 m (models/acp/code/acp/env.py lines 45, 909-910), weight 1.5 vs move2goal 40 / standatgoal 20. A 5 / 10 / 30 cm miss keeps 99.75 / 99.0 / 91 % of the term, so the tracker has almost no incentive to land on the planned foothold; foothold error is not logged anywhere. Checked (survey, docs/findings/WALKING_QUALITY_METRICS_SURVEY_20261205.md): the paper itself uses sigma_c = 1 (SI, metres), weight 1.5 - our port matches; the looseness is the paper's choice. Sharper alternatives in the literature: DTC 2309.15462 -ln(err^2 + 1e-5); BeamDojo 2502.10363 foothold penalty = sole samples over a drop; SSR support ratio. Fixed as a setting: ACP_SIG_PLANNED_C (default 1.0 = unchanged), 0.10 m planned for the next run (user, 2026-12-05).

## 2026-12-05 Gamepad sim walks the garage stair worse than the eval: the sim's pelvis - hip_roll contact and the pad goals (eval/out/pad_replay_20261205/)
- **Question (coordinator, user drives 171719 / 172539):** C39 + 39,000 passes 57/57 captured-stair routes in the eval but stumbles in the
  gamepad sim (eval cap_garage_up tilt p95 5 deg, lateral p95 0.16 m/s; sim 11-13 deg, 0.44-0.56 m/s, re-steps and step-backs).
- **Method:** the user's sticks (trail cmd, 50 Hz) replayed open-loop in the eval harness through the deploy node's own PadGoal class
  (exec'd from node.py), garage tile, 5 seeds; models T39 (teacher, perfect maps), C39r (C39 robot mode), C39c (C39 clean, 80 ms), Cd36r;
  the eval's waypoint route and its pad driver (APP_PAD) on the same tile; physics variants of the eval model: hip = pelvis - hip_roll
  contact on (as the bridge scene and training), bridge = 1 ms Euler with explicit PD (as the bridge), bridge_hip = both. New tool
  eval/tools/stair_quality.py (steps per tread, re-steps, step-backs, edge stances, lean, tilt, lateral p95; docs/EVAL.md). Model diff of
  the two stacks: eval/out/pad_replay_20261205/model_diff.md (solver, masses, inertias, armature, gains, sole spheres, stair boxes equal).
- **Straight climb (user's 172539 sticks, flight 1, no turning):** every model in the eval harness walks it perfectly: 1.00 steps per
  tread, 0 re-steps, clean 5/5 (T39, C39r, C39c; Cd36r 4/5). The same sticks with the hip contact on: teacher 1.50 steps per tread,
  4.2 re-steps, clean 1/5, lateral p95 0.30 m/s; bridge_hip 1.31, 2.8 re-steps, lean down to -12.7 deg; bridge physics alone = eval
  (1.00, clean 5/5). The trail itself (deploy sim): 1.12, 2 re-steps, 1 step-back, lateral p95 0.51. **So on a straight climb the
  student map, the pad goal and the integrator are not the cause; the pelvis - hip_roll hull contact that the bridge scene keeps is.**
  The eval excludes it since 2026-11-12 (user's card test: the real parts never touch; the contact stops hip roll at 0.057 rad).
  Waypoint route utd, teacher: eval 1.01 / 0.4 re-steps / lean min -12.9; bridge_hip 1.32 / 8.0 re-steps / lean -24.6 / lateral 0.26.
- **Pad goals (independent second cause):** the eval's own pad driver on the up-turn-down route: 0/5 for every model (T39, C39r, C39c,
  Cd36r) with eval physics; all falls on flight 2 just after the top turn (descending with the target 1 m ahead on a route that folds
  back), against 5/5 with the waypoint goal. The user's 171719 sticks (two full turn-stick pushes while climbing, landing U-turn):
  flight 1 alone degrades every model even with eval physics (1.47-1.66 steps per tread, 2.4-5 re-steps); over the whole drive the
  teacher never falls (5/5) but the students fall often (C39r 0-1/5, C39c 3/5, Cd36r 2-4/5), mostly on flight 2 and the descent.
- **Training pad routes vs the deploy PadGoal (mismatches):** (1) training's walk bearing points at a carrot on the route (refreshed
  every 0.1 s, look-ahead shortened on bends so the line stays within 4 cm of the route), so on stairs |b| is small; the pad gives b =
  stick x 1 rad straight away, with a full 1 m goal while turning (walk-turn up to 57 deg off the heading on a tread); (2) training
  turn phases are in place, |b| 0.3-1.0 for 2-6 s, drawn at walk-segment ends, on flat_turns / corridor / ext_slopes and level 0-4
  goal families; never at a top edge or mid-flight; (3) heading hold: the node holds the torso yaw (waist yaw swings it each step),
  training holds the base yaw; (4) the pad's stick ramps (pad.py ACC_W 2 rad/s^2, ACC_V 0.5 m/s^2) delay turns by up to 0.5 s and keep
  the walk goal on up to ~1 s after the stick is released (the node walks while vx > 0.05) - overshoot at a top edge; training stops at
  once; (5) sim turn settings (expo 1, dead 0.05) vs robot (expo 2, dead 0.12): full stick still gives 1 rad either way; (6) stick speed
  is ignored in both (match); stop = (0, 0, held error) in both (match).
- **Done:** tool, replays, model diff; a prepared scene patch adds the two exclusions (eval/out/pad_replay_20261205/tools/
  hip_exclude_scene.py -> deploy/hiking/sim/scenes/park_all/scene.xml.hipfix; not swapped in, the live sim is the user's).
- **Open:** (a) swap the hip exclusion into the gamepad sim at the next restart and re-drive the garage (user slot); (b) the policy
  was trained WITH the contact (card: "pelvis - hip_roll hull contact ACTIVE") yet walks better without it - training should drop it
  too (ACP track); (c) pad goals on stairs: train pad phases on stair families at all levels (turns at landings and top edges, descents)
  or have the node send a shorter / route-like goal; open-loop stick replays cannot score a mapping change (the user would steer
  differently), so mapping fixes need a closed-loop pad user. (d) stair_quality edge band (5 cm) flags about half of good touchdowns on
  28 cm treads; support ratio is the discriminating measure there.
  (e) Student vs true planner map in these replays (C39r / C39c, route vs the user's sticks; turning vs straight; edge cells): computed
  by eval/out/pad_replay_20261205/tools/map_err.py -> sq/map_err.txt (finished after hand-back). NOT VALIDATED: errors of 11 cm mean on the passing waypoint route and p95 67-180 cm mean the comparison is misaligned (frame, height clipping of the planner map, or wall cells), so it says nothing yet; the error ratio pad-sticks / route (about 4x) and turning / straight (about 1.5-2x) is suggestive only. Physics
  variants for C39r confirm the teacher: straight climb eval 1.00 / 0 re-steps / clean 5/5, hip 1.51 / 3.8 / 1/5, bridge_hip 1.48 /
  3.8 / 3/5, lateral p95 0.15 -> 0.34 m/s.
- Planner-to-tracker contact miss over training (2026-12-05; docs/media/foothold_miss_by_run_20261205.png; from raw/goal/track_planned_contact with sigma 1 m: miss = sqrt(-ln r), RMS lower bound): ~31 -> 27 cm in stage 2 (s2_v5), ~31-33 cm s3_v2, 25-27 cm s3_ft1, 21-29 cm in the 31,000 restarts, ~24-25 cm M_main 33,377-39,000, 24 cm T_tight. Essentially flat for 28,000 iterations: the tracker never got much closer to the planner's contacts (user: "if it is flat, our tracker is not learning as much as planner asked for"). Caveat: the term is computed every step for the bodies the planner marks in contact, so part of the ~25 cm is a foot still in swing toward its next target; the touchdown-only miss is not logged (hand measurements: 0-6 cm clean steps, 8+ cm bad ones). Fix in place: ACP_SIG_PLANNED_C; add a touchdown-only miss metric to training logs.
- Gamepad-sim stair stumbles traced (2026-12-05, eval/out/pad_replay_20261205/): the deploy sim's bridge scene kept the pelvis / hip_roll hull contact that training and the eval exclude (X2_EXCLUDE_PAIRS=hip in the main run's flags; the real parts never touch, card test 2026-11-12). The user's straight-climb sticks replayed in the eval harness through node.py's PadGoal: eval physics 1.00 steps / tread, 0 re-steps, 5/5 clean, lateral p95 0.15 m/s for teacher and students; with the hip contact 1.5 steps / tread, ~4 re-steps, 1/5 clean, lateral 0.30-0.34. Everything else in the model is identical (model_diff.md). Fixed: deploy/hiking/sim/scenes/park_all/scene.xml now has the two exclusions (old file scene.xml.orig_hip_20261205); make_scene.py now adds them too (rebuilds keep the fix). The error was in every gamepad-sim session since the sim was built. Second cause: pad goals on stairs (full 1 m goal at up to 57 deg bearing while turning on treads, turns at landings / top edges never trained, stick ramps keep walking ~1 s after release) - pad-driven up-turn-down 0/5 for every model in eval physics. The student map is not the cause on straight climbs (students = teacher). Stair quality tool: eval/tools/stair_quality.py.
- Student C_or (open-riser stair tiles in one DAgger round from C_d, teacher pair 36,000; 2026-12-05, eval/out/student_Cor/table_app.md): apparatus ours_v3 (the NIST open-riser stair), robot mode, 50 seeds: 48 / 47 / 42 = 137 vs C_d 41 / 41 / 38 = 120 (+17); stair / landing failures 2 / 0 / 0 vs 6 / 3 / 2 (both remaining: nose-edge falls going up); failures elsewhere 11 vs 19. Also above C_d on closed risers (129). Baseline re-run reproduced C_d 41/50 with the same seeds. Routes, map error, stair_quality and the nosed course still running.

## 2026-12-05 Real-robot gantry test C39 + 39,000 at the concrete-block steps the earlier set climbed (detail docs/findings/ROBOT_LIVE_C39_20261205.md)
- User: "very unstable", "broke a concrete step", "first it refused to walk on the step". These are the same blocks that C 32,500 + C_c_a climbed on 2026-12-04 (11 stick-held climbs found in black boxes run_20261205_041854 / _051451). Blocks: rise 19.4 cm, tread 19.4 cm, second tier 38.8 cm.
- Main difference: the approach. On 2026-12-04 the first foot was on the step 0.5-3.3 s after the stick went forward (stall 0.8-2.5 s, approach targets 0.19-0.29 m ahead). Today two of three bouts stalled 0.24-0.40 m short for 6.7-9 s: no lift, targets 0.08-0.10 m. The map is the same (step 0.20-0.27 against 0.20-0.23 m). Swapping planners on the same logged inputs changes little (today 0.09 against 0.11 m; 2026-12-04 0.21-0.29 against 0.22-0.29 m; 32,500 reproduces its own log exactly). So the stall sits in the 39,000 tracker / C39 student closed loop: a stronger form of the 2026-12-03 start-from-rest stall.
- Falls: both began within 0.5 s of the stick being released with one foot on the step. Release came 1.2 / 2.0 s after the first foot went up today, against 2.5-4.6 s on 2026-12-04. Attempt 1 (from near rest 0.19 m from the riser): the right toe hit the edge, the robot pitched 44.7 deg and the gantry caught it.
- Broken block: loads not worse than on 2026-12-04. Fastest landings per climb 1.3-3.9 m/s, knee up to 120 N m, tilt 11-18 deg on 2026-12-04; today's step-up touchdowns were 0.36-1.71 m/s and the 5 m/s landings came when falling off. Likely cause: the front-lip stance (left sole centre 0-9 cm behind the edge for 1.3 s) and slide-off in attempt 2, on possibly pre-damaged shells. Timing, depth, relay and gains were normal.
- Open (owners): the deploy-sim tile with these block dimensions, C39 + 39,000 against C_c_a + 32,500, scored on goal-on to first foot up from rest and from walking, with the 2026-12-04 numbers as the bar (ACP track / eval monitor). Keep the walk goal while the feet differ in height (deploy, gamepad sim first). Operator until then: hold the stick through the climb, start walking from 0.7 m or more, replace the cracked block, run the camera recorder.
- Correction (user, 2026-12-05 ~7:50 pm PT, measured): the block steps rise 0.19 m with treads 0.25 / 0.28 / 0.25 m, so the 21-22 cm foot fits each tread; the 'tread 19.4 cm shorter than the foot' assumption in ROBOT_LIVE_C39_20261205.md was wrong (being corrected by the block-step sim agent).

## 2026-12-06 Q_stairs phase 1 launched: planned-contact sigma 0.10 vs 1.0 on a garage-focused mix (ACP; agentic/state/acp2.md "Q_stairs phase 1")
- **Design (user, 2026-12-05 evening):** one change, ACP_SIG_PLANNED_C=0.10, tested against a sigma 1.0 control, both from M_main 39,000 with
  86.6 % of goal envs on the 56 garage stair routes (ext_garage_stairs split out of ext_captured_stairs by flag; goal file unchanged), 1,500 it each.
  The rest of the quality batch (sole-support term, clean hindsight, face terms, flat-only anchor) was dropped from this phase by the user.
- **Baseline 39,000 on the garage stair (eval/out/q_stairs_20261205/table.md; 10 routes x 5 seeds, teacher, perfect maps):** 50/50 success, 13/50
  clean. Climbs (up) 13/15 clean, support ratio 0.95, 1.2 stances < 75 % per walk. **Descents (down) 0/15 clean**: support ratio 0.76, sfr 0.51,
  17.5 stances < 75 % per walk, every walk has a stance < 50 %; up-turn-down 0/20 clean (19.2 edge stances per walk, from the descent half).
  This agrees with the user's corrected gamepad-sim drive (climbs clean, descents need work).
- **Smoke (20 it, sigma 0.10):** touchdown miss on the garage routes mean 15.7 cm, p90 43 cm (flat_turns 9.9 / 22 cm); track_planned_contact
  raw 0.11 (about 0.94 at sigma 1). Training-side support at contact onset reads low (garage 0.65, flat_turns 0.93 with 15 % "edge"):
  the foot is still rolling in at onset, so fh/td_support is a relative test-vs-control signal, not the eval's settled support.
- **Open:** verdict = test vs control on the garage descents (support, stances < 75 / < 50 %), clean success and fh/td_miss; owner ACP; scores
  arrive by themselves (desktop unit q-stairs-watch). Next candidate (coordinator, not in this run): pad phases on stair families (turns at
  landings and top edges, descents), since pad-driven up-turn-down is 0/5 for every model (eval/out/pad_replay_20261205/).

## 2026-12-05 Real-robot single-step test C_or + 36,000: camera and student read the step right; the learned lift has no toe clearance (detail docs/findings/ROBOT_LIVE_C39_20261205.md "Session 2")
- Found: raw depth (deploy camera model) reads the 0.19 m block at 20.3 cm (97 % valid pixels, no riser holes); the tracker scan reads 20.1 cm on the same frames, low only in the first 0.2-0.4 s after the step comes into view, and 19.3-21.0 cm in the 0.5 s before every lift-off. Toe height passing the riser: median 19.5 cm tonight (margin -4.0 to +1.9 cm), median 19.7 cm on the 2026-12-04 clean climbs (margin -5.6 to +4.5 cm). Both sets lift the toe only to the step height at the edge.
- Not a regression: step-up/down tilt, gyro, re-steps after release, tracking, torque and control timing match 2026-12-04; flat walking is calmer. The bad look came from full-stick (0.5 m/s) up-and-over passes of a 0.8 m top, a climb while turning, and one angled approach (584 s, 20:09:30 PT) where the right foot landed on the lip, slid off (knee 120 N m, pitch 19.9 deg) and the operator e-stopped.
- Open (owner: ACP track, sim): toe-at-riser margin for C_or + 36,000 and C_c_a + 32,500 in sim with perfect maps at 0.25 / 0.5 m/s, square and 30 deg. Near 0 in sim -> training fix (swing clearance over edges or +-2 cm riser noise); 4-6 cm in sim -> robot loses it (swing ankle lag -0.3 to -0.45 rad peaks at 11-33 N m) -> tracker / gains.
- Operator until then: square approach, 0.25-0.3 m/s, stop on the top before stepping down. Scripts eval/out/robot_20261205/cor/, figure eval/out/robot_20261205/cor_step.png.

## 2026-12-05 Block-step sim test: no stall in sim; the 32,500 tracker lifts the toe 5-6 cm higher over a 0.19 m riser than 36,000 / 39,000 (detail docs/findings/ROBOT_LIVE_C39_20261205.md "Sim reproduction")
- Built: `eval/tools/block_step_test.py`, which drives the robot through node.py's own PadGoal with the robot's turn settings. Courses: the single 0.19 m step (1.0 m top), and 3 x 0.19 m with treads 0.25 / 0.28 / 0.25 (user's measurement). Students in robot mode, teachers on perfect maps, pairs 39,000 / 36,000 x students C39 / C_or / C_d (off-pair runs are diagnostic only), plus C_c_a + 32,500. Gamepad-sim scene `deploy/hiking/sim/scenes/park_all_next` has both steps and spawns block_step_* / block_one_*; it passed the realism gate and keeps the hip exclusion. Not swapped in while the user's sim runs.
- Found: single step, 1,500 runs: every set climbs from rest (first foot up 0.7-2.5 s) and from walking; 0 falls, 0 stalls. 3-step so far (600 runs): all reach the top; 1 fall (C39 + 39,000, standing on the top 3.8 s after a release). Releasing with one foot up never caused a fall in sim (0/480).
- Toe height at the riser: 36,000 / 39,000 trackers 0.20-0.21 m median (min 0.18), 32,500 0.25-0.27 m from 0.7 m and walking. The robot measured 19.5 cm (C_or + 36,000) tonight. The tracker sets it; every student matches its pair's teacher. This is the best lead for the robot stall and lip landings: a 0-2 cm margin that the eval physics forgives.
- Not reproduced: the stall itself. The release-hold candidate (`node.py --release-hold`, default off, `deploy/acp/acp_deploy/release_hold.py`) showed no effect in sim. It is not for the robot.
- Recommendation for the next robot try: C_c_a + 32,500 (`~/acp_deploy_bundles/student_C_c_a_20261203`), a square approach walking from at least 0.7 m at a moderate stick, the stick held until both feet are on the top, a stop on the top before stepping down.
- Open (owner: ACP track): a swing-clearance fix for 36,000 / 39,000 over edges (training: riser-height noise or an edge clearance term, which needs the reward-hacking table first). Still running: the 3-step remaining sets, the cores geometry, and the single step under the bridge's 1 ms Euler physics (`eval/out/block_step_20261205/main_bridge`).

## X4 (2026-12-05) Waist mount wiggle: v1 finger 1.1 mm short of the 13.0 mm vent window; v2 built
- **Evidence:** a fine ray scan of the robot's waist mesh shows each vent window is 13.0 mm tall (z 29.6-42.6) in a 2.5 mm skin. The v1 finger was 11.9 mm, leaving 1.1 mm of play before print shrink. In the live wiggle test the user's hand moved the read step height by 1.5 cm and changed the robot's posture.
- **Done:** v2 (`cad/waist_camera_mount/build_waist_mount_v2.py`): a body without teeth plus two separate jaws on 2 x M3 inserts each; finger 8.75 mm wide (section x2.0, bending x2.3-3.6), 1.5 mm root fillet, height SLOT_H-0.2 with crush ribs; camera pose unchanged (88.4, 22.0, 18.06 mm; 65 deg). The v1 README pose (92.8, 17.5, 17.2) was stale and is corrected. New fitting order: jaws first, then slide the body in, then 4 screws.
- **Open:** the user's caliper measurement of the window (and optionally a printed v1 finger) before printing; after fitting, a floor-plane check for camera pitch (floor read 3-4 deg tilted, 5-7 cm low under the feet).

## X5 (2026-12-05) C_or student: better on open risers, possibly worse on closed/nosed risers
- **Evidence** (robot mode, pair 36,000, 50 seeds per cell; `eval/out/student_Cor/`):
  - Open-riser apparatus: 137 vs C_d 120; stair failures 2 vs 11.
  - Nosed apparatus: 133 vs 129, but stair failures 6 vs 2.
  - Routes: nosed_stairs 19/28 vs 22/28. Paired routes: lost 14, won 6 (p 0.12).
  - Tracker-scan tread bias: -0.6 to +0.2 cm (C_d -1.6 to -3.2). The planner map still reads 4-5 cm low at 0.45-1.0 m ahead.
- **Open:**
  - A DAgger round mixing open-riser, closed-riser and nosed courses.
  - The acp2 package check kit lacks the apparatus route.json and has no pair recording. Owner: ACP track.
  - Whether `student.pt` is the best epoch or the last is not recorded.

## X6 (2026-12-05) Short toe clearance on the robot is not a stiffness gap
- **Evidence** (C_c_a + 32,500 session, 21:35 PT; `docs/findings/ROBOT_LIVE_C39_20261205.md`, Session 3):
  - Applied kp/kd equal the trained values.
  - No leg joint is near its torque limit in swing (ankle pitch >= 97 % in 0.6 % of samples, the same as sim).
  - Hip pitch lags its target by 162-182 ms on the robot (196-200 ms in the deploy sim with the same gains); the targets lead the joints by design.
  - Toe margin at the riser: -4 to +2.5 cm, the same as C_or + 36,000.
  - The big rise the user saw (21:37:23 PT, right foot) peaked after the edge; the toe still crossed the riser 4.1 cm low.
- **Open:**
  - Deploy-sim block test with leg kp x1.0 vs x1.15 before any robot gain change.
  - Clearance from training (swing-clearance reward or riser-height noise).

## X7 (2026-12-05) Landing loads: C_c_a + 32,500 lands softest on step-ups; step-downs drive the ankle pitch to its limit
- **Evidence** (robot, 50 Hz blackbox; `docs/findings/ROBOT_LIVE_C39_20261205.md`, Session 3; `eval/out/robot_20261205/cca/land2.py`):
  - **Step-ups:** C_c_a stays at <= 1.0 body weight and no joint reaches its limit. C_or and C39 put the ankle at its limit on 43-50 % of step-ups and the knee near its limit. C39 is the session where the block cracked.
  - **Step-downs:** all 7 C_c_a step-downs hold the ankle pitch at >= 97 % of 36 N m for up to 120 ms; touchdown speed -1.3 to -1.6 m/s.
  - **Recovery steps:** force p95 1.75 vs 1.27 body weights for normal steps; knee p95 47 % of its limit.
- **Open:** a slower step-down (training, or a lower speed before stepping off).

## X8 (2026-12-05) Low toe at the riser comes from the policy on near starts, not from the robot
- **Evidence:** C_c_a + 32,500, lead toe at the 19 cm riser; robot vs sim at matched starts. `docs/findings/ROBOT_LIVE_C39_20261205.md`, Session 3.
  - Robot step-ups started 0.39-0.51 m out at 0.16-0.23 m/s; toe 14.9 / 15.7 / 22.0 / 22.6 cm.
  - Sim from rest: 0.4 m out 19.0-20.0 cm (margin 0 to +1); 0.2 m out +1.3 to +5.6.
  - Sim from farther: 0.7 m out or walking, 24.6-26.7 cm (+5.6 to +7.7). The trailing foot clears by 5-13 cm in every case.
  - The student read the step at 19.3-21.0 cm (truth 19), so the map is not the cause.
  - Gyro and joint efforts at 50 Hz show one probable contact (13.7 s) and no strong strike elsewhere. Light scrapes can't be ruled out: the log lacks acceleration and runs at 50 Hz.
- **Open:**
  - Lead-foot clearance from near or slow starts: training (step-ups from rest near a riser).
  - Operating rule until then: start 0.7-1 m back and walk on.
  - Sim face-contact count (block agent).
  - Faster log with acceleration on the robot (needs the user's OK).

## X9 (2026-12-05) The sim bumps too: its toe is a 2 cm sphere that rolls up faces, so bumps cost nothing; toe_single.md withdrawn
- **Evidence:** block-step sim replay (`eval/out/block_step_20261205/face_*.md`, tools/face_contacts.py).
  - From rest 0.2-0.4 m: the lead toe hits the riser face below the top in 4-5/5 runs for C_c_a + 32,500 and 3-5/5 for the 36k/39k sets. Forward speed drops to ~0 for up to 0.13 s, then the toe rolls up.
  - Corrected toe heights at the riser: C_c_a 14.1-14.5 cm from 0.2-0.4 m, the same as the robot's 14.9-15.7. From 0.7 m or walking: 27-28 cm.
  - toe_single.md measured 0.85 cm behind the collision front and read the height after the slide-up. X8's "0-1 cm margin at 0.4 m" is replaced by these numbers.
  - The eval course has no strike perturbation: the block is a solid prim, not a stair/4x4 class.
- **Implication:** in sim a face hit is nearly free (sphere toe, no perturbation on this class), so training has no reason to keep a buffer. The clearance penalty (ACP_ZONE) has been at stage 0 (W 0) in every deployed run since 2026-11-30.
- **Open:**
  - Toe collision shape in training vs the real blunt cap.
  - Strike perturbation on all risers.
  - A gentle zone stage.

## X10 (2026-12-05) Why the tracker and planner stopped learning: the anchor pins the action std; planner loss flat in every stage-3 run
- **Evidence** (metrics.jsonl on acp2, 20-30 iteration windows):
  - **Anchored runs** (M_main, Q_s010, s3_ft1, pqv2_*): action std is frozen at 0.2215-0.2228 for thousands of iterations. In M_main and Q_s010 the anchor KL to 23,000 stays at 0.18-0.20 and the adaptive LR sits at 5-6e-5 (update KL 0.0147 > target 0.01). The std cap (ACP_FT_STD_CAP) is off in M_main, so the anchor alone holds the std at 23,000's value (0.2217).
  - **Runs without anchor or cap** (s3_all8, s3_v5/v6, s3_z4_*, gaitall_tg): std moves 0.22 -> 0.29-0.34 and LR stays at 1e-4.
  - **Planner:** affordance loss sits at 3.1-3.2 in every stage-3 run, anchored or not, from shortly after each start to the end. It is lower (1.8-2.3) only in the first window after a start.
- **Decision (user, 2026-12-05):** anchor only on flat ground; learn freely before, on and after obstacles.
- **Open:**
  - Implement the flat-only anchor mask.
  - Find out why the planner loss does not fall: labels copied from bumped walks, ACP_CLEAN_HINDSIGHT off.

## X11 (2026-12-05) 19 cm slab investigation opened (user: no anchor, slab contacts first)
- Doc: `docs/findings/SLAB_19CM_INVESTIGATION_20261205.md` (where we are, causes, target swing arc and pass marks, plan, sigma).

## X12 (2026-12-06) Slab scorer missed near starts; the policy steps up during the zero-command stand
- **Evidence:** at B 34,000, from 0.02 / 0.05 m, the robot steps onto the slab during the first 1.5 s stand, while the stick is centred, before the analyzer's T_ON = 1.5 s (eval/tools/block_step_test.py). In r0.05 seed 3 the left foot is already on top when the stand ends. The scorer showed "0 (0/0)" for those rows. Measured from t = 0: lead toe at the face about +10 cm, with lip / face touches in all 5 seeds.
- **Open:**
  - The broad eval analyses swings from t = 0.
  - It measures uncommanded motion: a foot lifting off or the pelvis moving while the command is zero. On the robot that would be stepping onto a slab without being asked.
- **Cause (X12, coordinator, 2026-12-06):**
  - With the stick centred, the node's PadGoal gives the policy the goal (0, 0, heading hold), i.e. "stand here".
  - Step-ups counted after the 1.5 s stand from 0.02 / 0.05 m: 32,500 10 / 11; B 33,000 10 / 10; B 33,500 8 / 6; B 34,000 0 / 0.
  - So the uncommanded step-up appeared during slab-only training (33,500 -> 34,000). The frozen planner did not change, so the tracker learned it.
  - Likely reason: every slab episode starts with the goal already across the slab. The slab curriculum has no "stand still next to the slab" goal, so near a slab the tracker learned "climb", whatever the goal says.
- **Fix candidate:** slab episodes that begin (and pause mid-route) with a zero goal next to the slab for 1-3 s, and a cost for stepping while the goal is zero (standatgoal already exists for stations). Also score uncommanded motion.

## X13 (2026-12-06) B 34,000's clean step-ups come with backing away, leaning back and uncommanded walking
- **Evidence:**
  - Broad eval (eval/out/slab19_broad/compare_B.md; 100 random approaches, the same for each checkpoint):
    - toe misses 32,500 88 %, B 33,500 57 %, **B 34,000 1 % (noisy 3 %)**, 34,500 68 %, 35,000 69 %;
    - heel rule unlearned (66-100 % misses);
    - 100/100 success, no falls.
  - But 34,000 moved with the stick centred in 100/100 episodes (89 lifted a foot; pelvis p90 43 cm). During the stand it mostly backs away from the step, from 0.7 / 0.95 m to 0.83 / 1.08 m. Its first foot reaches the top at 4.9 s, against 2.0 s at 32,500.
  - Torso lean on the slab (FK, scorer trajectories): 32,500 p50 -1.3 deg, 12 % of frames below -5 deg; B 33,000 -4.9 deg, 49 %; B 34,000 -6.0 deg (p10 -18), 52 %. The user saw it fall back with no stable stance.
  - Planned targets behind the pelvis by more than 5 cm, first 3 s: 11 % of targets at 34,000 (down to -21 cm), 0 % at 32,500 / 33,000. The frozen planner follows the robot backing away.
- **Reading:** to meet the toe rule from near starts, 34,000 learned to retreat during the zero-goal stand and take a run-up, leaning back. That is reward hacking of the toe gate plus the missing "stand here" practice (X12). Without the anchor nothing holds the posture.
- **Fix candidates for slab19C:**
  - zero-goal stand / pause episodes beside the slab;
  - a cost on moving while the goal is zero and on stepping away from the goal;
  - a torso-pitch band (backward lean beyond 5 deg costs);
  - judging checkpoints on the broad eval (which now includes uncommanded motion and time to the top).

## X14 (2026-12-06) What the student can see of the NIST contacts (seed 2008, ours_v3, C_c_a + 32,500 robot mode)
- **In the camera's view within 1 s before contact:** wedge foot hits 24/24, 4x4 foot hits 13/13; the B1 partition 4/9 (its bottom 8/9); stair-wall arm contacts 0/6 (at 0.68-1.62 m, above the waist camera).
- **Student maps:** they cover every spot. Height within 5 cm: wedges 46-56 %, 4x4 53 % (the student reads them about 5 cm low). Walls show above 0.40 m in 95-97 % of frames, but a 1.6 cm panel lands in a neighbouring 10 cm cell.
- **Decision (user rule: train only on what the student sees):** in slab19D, ACP_SIDEHIT is on for low obstacles, and wall proximity (feet and pelvis near cells above 0.40 m in the map) is charged instead of wall contact. arm_wall is not raised.
- **Open:** the student's -5 cm bias on low obstacles goes to the next DAgger round. Detail: agentic/state/eval.md.

## X15 (2026-12-06) Why the planner loss does not fall: it is at the label-entropy floor; the restart "dip" is zero rows (asked for as X14; X14 was taken)
- **Verdict:** no bug, and the planner is being trained. The affordance loss is a cross-entropy to soft labels (a Gaussian, sigma 0.1 m, on a 0.1 m scan grid; planner.py `planner_loss`), so it includes the labels' own entropy. That entropy is about 2.84 nats inside the footprint and 2.7 averaged over it, near edges and steps (CPU calculation). A planner that matches every label exactly scores about 2.8. The logged 3.1-3.2 is therefore only 0.3-0.4 nats of real error. The loss fell from 5.23 (= ln 187, uniform) to 3.24 in the first 900 iterations of s2_v1 and has been near the floor since stage 2.
- **Restart "dip" (1.8-2.3) is a logging artifact.** The replay is not saved in checkpoints. After each restart it refills from 0, and until it holds 1,000 samples (6-7 iterations) `pstat` logs `loss_affordance = 0.0` with `updates = 0` (train.py, about line 659). Window means that include those rows look low. The first real update after a restart is 3.17 (M_main 33,384) or 3.33-3.50 (s3_ft1), and then 3.2 again.
- **It is being updated:** Adam at 1e-4 (no schedule), 10 x 4,096 per iteration, never frozen in these runs. Parameter change between checkpoints (|dw|/|w|): M_main 33,500 -> 36,000 0.33; 36,000 -> 39,000 0.32. On fixed synthetic maps from 36,000 -> 39,000 (flat, 15 cm step up/down, 19 cm slab, gap), foot-target KL was 0.03-0.21. Decoded foot targets moved 4-16 cm on average, and 29-57 % of them changed (the slab and the step up changed most). From s2_v1 4,000 -> M_main 39,000 the targets moved 17-25 cm. Script: `/tmp/claude-1000/-home-stickbot--claude-spares-spare-qi3Bol/6e3fe5b7-4b53-4768-86bb-e8c6258e406f/scratchpad/pl/cmp.py` (temporary).
- **Labels:** aligned (history, scan, goal and root all sampled at the same even step; labels in the body-yaw frame of that step; scan is terrain minus root z, as are the labels). Remaining error comes from (a) many walks for similar maps landing on different footholds (tracker std 0.22-0.34, bumped walks admitted, ACP_CLEAN_HINDSIGHT off in M_main), which the loss cannot go below, and (b) a 1M buffer that turns over about every 140 iterations. So the planner follows the current data (32 % weight change, targets moving cm on slab/step maps) instead of converging.
- **Open / to make it learn (next run after slab19D):**
  - Log `l_aff - H(label)` (the reducible KL) and top-1 foot-target error in cm per family on a fixed held-out label set. Skip the logging of rows with `updates == 0`.
  - Save the replay with the checkpoint, or require 100k+ samples before updates: today the first ~20 updates after a restart reuse 1-300k samples 10 x 4,096 times.
  - Make the labels consistent: clean hindsight on, outcome weights (pqv3), and fewer bumped walks for the same map.
  - LR decay or an EMA planner for exports, so exported targets stop drifting 4-16 cm per 3,000 iterations.
- **Correction to X10 (2026-12-06, see X15):** "the planner loss is flat, so it is not learning" was wrong. The loss is a cross-entropy to soft Gaussian labels, whose own entropy is about 2.8 nats, so 3.1-3.2 leaves only 0.3-0.4 nats of real error. The planner is updated every iteration (weights change about 33 % per 3,000 iterations; foot targets move 4-16 cm between checkpoints). The low values after restarts are logging artifacts (rows with 0 updates while the replay refills).

## X16 (2026-12-06) The student misses the NIST partition, and the teacher's eval map has no walls at all
- **Evidence:** NIST seed 2008, B1 station, t 38.0 s and 46.4 s (eval/out/nist_spectator/why_wall.py).
  - The overlay places cells correctly: on the ramp the student matches the teacher raster within 1-3 cm.
  - The 0.79 m partition's own cells read +0.05-0.09 m in the student map. Cells 0.1 m beside or behind it read +1.20-1.65 m, two of them over bare floor.
  - On ours_v2 / v3 the teacher's perfect-map raster has no walls (they are separate collision boxes), so those cells read 0.00.
- **Implication:** if training maps and student labels also lack walls, the policy never saw walls in its inputs, which would explain the wall bumps. Being checked before slab19D launches.
- **Overlay now:** student cells coloured by height; no-go cells (> 0.45 m) as solid red columns.
- **X16 update (slab19D build agent):** the training teacher maps DO include walls. route_seen_maps patches take the maximum of the physics raster, tile_walls and props (NIST 0.93 m panel reads 0.93; garage side wall 3.6). Only the eval course raster (ours_v2 / v3) lacks them. The student's DAgger labels are collected on eval / park courses (models/acp_depth collect.py / park_sims.py), so they likely lack walls. The student would then never learn walls, while the policy was trained with them: a likely cause of the wall bumps in student runs. **Fix after slab19D:** stamp wall boxes into the eval / park height rasters, regenerate the student labels, retrain the student. Owner: student / eval track.

## X17 (2026-12-06) The slab arms' broad-eval swings were measured outside training: the eval uses the pad goal, slab training never did
- **Evidence:**
  - The broad eval drives like the robot: a 1.5 s zero-goal stand, then the deploy PadGoal 1 m ahead. B / C slab episodes never had a pad goal or a stand (pad routes at levels 0-4 only; slab episodes are level 9; dbg_pad* = 0).
  - Same weights, same lift-off bucket (5-15 cm): C 35,000 misses 89/91 in the eval but 22 % in training. C's training misses fell in every bucket over 34,000 -> 35,000.
  - No reward conflict, no det-vs-noisy gap, no instability (LR 5.7 -> 4.7e-5, KL at target).
  - B 34,000's 1 % came from backing away during the stand and a run-up. C's zero-goal-motion cost removed the back-off, and the misses came back.
- **Fix:** slab19D puts pad routes (stand plus PadGoal) on every family and level; logs pad episodes separately; regression alarm and scoring every 250 iterations. Detail: investigation doc, last section.

## X18 (2026-12-06) The NIST training tile still has wedge teeth (the 12-04 "fix" was partial)
- **Evidence:** independent check, eval/out/slab19D/wedge_check/ (a 1 cm ray on the built training MuJoCo model, sloped ramp cells):
  - slab19D's ext_app_nist is the 12-04 option-C build (ours_v2 with shortened risers), not slope_tops. Goal tiles 38d84c2e...; physics hmap 91e3721b...; scan hmap 0b649727....
  - 461 points > 2 cm, 126 > 3 cm, max 4.15 cm; the worst is a flat-topped 16 cm riser (box 682) at the top edge of a 15 deg ramp. The scan patch shows the same (46 cells > 2 cm).
  - ours_v3 (slope_tops): 19 points > 2 cm, max 3.3 cm. The 12-04 report (">3 cm 23 -> 0") used a coarser grid and missed this.
  - Open: a seam at y = 1.24 m where the scan reads up to 13 cm above the design.
- **Action:** rebuild the app tiles from ours_v3 before slab19D; independent re-measure; launch only on the coordinator's "wedge OK".
- **One canonical NIST source (2026-12-06, eval monitor):** NIST r3 is the only NIST apparatus: eval course `ours_v4` (= the r3 tile's own 720 boxes and physics raster, eval/data/apparatus/ours_v4), training tile app_nist md5 5baa9186, sim tile apparatus:ours_v4 with the drone build's photo textures. Registry eval/nist_canonical.py (+ byte copy models/acp/code/acp/nist_canonical.py); load-time refusal of ours_v2 / ours_v3 / *_nosed / nist / source tile / r1 / r2 in eval/apparatus.py, acp/realism_gate.py (training), deploy/hiking/sim/run_sim.sh + make_scene.py (sim), override only NIST_NONCANONICAL_REASON. Proof per consumer (1 cm ray on a wedge row, 108 ramp-face points, 0 > 2 cm, max 0.22 cm from the CAD design; sim scenes within 0.001 cm of the eval): eval/out/nist_r3_consumers/; test eval/test_nist_canonical.py. Open: node run cfgs other than slab19D still name the source tile (reported, not edited); the node code copy of realism_gate gets the check at the next ACP sync.
- **X17 confirmed (2026-12-06):** removing the eval's 1.5 s centred-stick stand (and nothing else) gives toe misses of 0-1 / 200 for B 34,000, B 34,500 and C 35,000 (deterministic; noisy 0-2 %), with the pad goal or the training goal. With the stand: 1 % / 68 % / 92 %. The stand alone caused the swings; no slab episode in B / C ever had a zero goal. slab19D's start stops train exactly this. The heel rule still fails without the stand (C 35,000 85 %, B 34,500 42 %). Eval switches: BST_GOAL=station, BST_T_ON=0 (eval/tools/block_step_test.py, opt-in).
- X19 (2026-12-06) NIST r3 (ours_v4) apparatus, 150 trials each: robot bundle (pair 32,500 + depth student C_c_a) 87/150 to the end (58 %), 32,500 on the teacher map 134 (89 %), M_main 35,500 141 (94 %). NIST stairs up, of the climbs that reached the stairs: bundle 88/104 (85 %), teacher 134/137 (98 %). The stair losses come from the student's TRACKER scan (student scan to the tracker only: 32/38; student map to the planner only: 43/44): tread edges smeared (points within 4 cm of an edge off 5-6 cm, p90 17-21 cm), toe below the nose in 10-35 % of crossings, knee / shin hits on the tread above, all 16 failures are falls (treads 1-4). Open: student retrain with sharper stair edges for the tracker scan (owner: coordinator, needs the user's go). Detail: eval/out/nist_v4_app_20261206/.
- X20 (2026-12-06) "Skipped a tread" on stairs was a scorer label, not a gait fault: arcs_D counted the second foot's floor-to-tread-2 swing of a normal step-over-step climb. slab19D 35,250 lands a foot on every tread, up and down (0 untouched treads on block and garage stairs); real descent skips existed only in B 34,000 (23/40, with its 24 falls) and C 34,500 (2/40), and slab19D removed them. Weak spot: toe / heel clearance over the landing nose p10 3.8 cm (block stairs) and 2.9 cm (garage), below the 10 cm rule. Label fixed in arcs_D.py ("step-over-step (foot to tread 2)"). Evidence: scratchpad seq.py / clr.py outputs.
- 4x4 toe scrape cause (2026-12-06, slab19D 35,250): the step-over swing starts with the toe already at the face (median 2.6 cm) and slides up it; the toe gate only charges after the toe moves 1 cm closer than its lift-off point inside a 10 cm zone, and face / lip contact cost 0 (ACP_SLAB_W_FACE=0, strike 0, stand-back terms 0), so a scrape from the face pays ~0 while a swing from further back pays 4-6 (gate replay on the arcs: 0-3 cm lift-off 0.00, 6-10 cm 5.75). History: 32,500 toe at face p50 +5.6 cm / 0.85 contacts per crossing; lost in B / C (2,000 its slab-only goals: beams weight 0) to -0.4 / 1.38-1.47; D brought beams back (levels 8.3-8.5 = 10.5-14 cm beams; the 8.9 cm eval 4x4 is barely drawn) but the gate gap keeps it. Not the cause: reference clips (tp_t4x4u toe at face +11.9 cm p50), the solid audit, a disabled rule. Open risk: tracker scan U(+-0.10 m) noise vs an 8.9 cm step. Proposed fix: a low-face (rise < 12 cm) face-line event charging W x max(0, top + 6 cm - toe)/0.10 at the face line regardless of lift-off, W ~100; then pin some beam episodes at L4-6. Detail: scratchpad gc.py / a1-a4.
- Raw planner vs cleanup (2026-12-06, slab19D 35,250, same episodes; eval/out/slab19D/raw_35250.md): success identical in every family (slab 100, stairs 40/40 up and down, 4x4 20/20, garage 20/20, 0 falls); NIST det 6/10 raw vs 5/10. The cleanup helps on: block-stairs second swing over riser 2 (toe p50 +8.3 raw vs +19.1 cm cleaned; misses 54 % vs 3 %), slab toe misses 44 % vs 36 %, toe over the edge before step-down (slab p90 +2.1 vs -2.7 cm), slab heel misses 72 vs 66 %, more rolls on garage down / NIST. Unchanged: face / lip contacts, unsafe landings, NIST toe-under-tread (15 % vs 13 %). So the tracker carries most of the quality; the cleanup mainly adds stair / top-support margin - what phase 2 must teach the planner.
- NIST toe-under-tread cause (2026-12-06, slab19E build): (a) top_support counted the cells under the next tread's nose as support (D share 0.78 with the toe 5 cm behind the nose, 1.0 at or past it), so pushing the foot forward only gained; (b) foothold_clean failed on every r3 tread (32 cm padded footprint vs ~24 cm nose to nose) and passed the raw target through. Fixes behind flags: ACP_SLAB_E (overhang-free support), ACP_SLAB_W_NOSE=60 (penalty), ACP_FC_OPEN (cleanup fallback: toe 3 cm behind the nose). Going into phase 2.
- X21 (2026-12-06) slab19D 35,750 on the full NIST r3 eval (150 trials, teacher maps): 86/150 (57 %, CI 49-65 %) vs 32,500 134 and M_main 35,500 141. Stairs up 86/86 (100 %), toe hits on tread fronts 0.07-0.22 per trial (32,500: 1.6-2.0); toe past the next nose 11 % of stair stances (max 5.7 cm). Failures: wedges 52 (falls in the left turn in place at B2 with feet hitting wedge sides, stalls / falls toward B1 at x 5.5-5.9), flat 12 (vary / pad). Cause: forgetting from the narrowed slab19D mix (wedge families 0, apparatus 4). Action (decision without the user): phase 2 restores the wedge / apparatus / turn coverage at M_main-like weights, with no new wedge rules. Detail: eval/out/nist_v4_app_20261206/D35750_table.md.
- X22 (2026-12-07) Why slab19D trails on NIST (eval/out/slab19D/why_D36000.md): the loss is in the TRACKER (fixed, 50 seeds, teacher maps: D tracker + M_main planner 34/50, M_main tracker + D planner 43/50; D 36, M 44). It was lost in the C/D line, not during D (C 34,500 5/50, 35,750 27, 36,000 36: recovering). Failures = turns in place on the ramps: B1 stalls (the tracker refuses to step; the student map's smoothed wedge edges remove them: tracker-only student 38/50 vs 27, B1 stalls 8 -> 0) and B2 left-turn falls (~10 / 50 either way, a tracker skill gap). Wedge families 0 in D's mix, apparatus 4 %, vs ~27 % ramps in M_main's. "Moved with zero goal" at 36,000 = a 20-40 ms right-foot unload <= 8 mm at spawn (trend 0 / 14 / 36 / 42 per 100 from 35,250 to 36,000), not a step; zero-goal costs start 0.5 s into a stop. Proposed metric fix: count a lift-off only above 1 cm or 60 ms.
- X23 (2026-12-07) Pair exports on the 8-GPU node time out: tools/handover.py runs CPU-only at nice 19, while 8 training ranks at 96k envs keep the node at load ~195 on 192 cores (36,250 hit the 2 h limit). Fix: run the export watcher on acp2 (24 cores, idle CPU) with a 3 h limit. For every 8-GPU run, put exports on another machine.
- X24 (2026-12-07) The B1 "fence" hits are the kitchen counter's end (eval/out/slab19D/fence_B1.md): a thin end panel (1.2 cm, 0.79 m tall, x 6.09, y 1.22-2.44) and the 0.88 m counter edge, 0.5 m east of B1. Wall contact at B1 in 150 / 150 trials for S4 + 36,000 (foot on panel 90 %, arm on counter / panel 100 %), 147 for S2 + 35,750, 148 for 36,000 on teacher maps, 103 for M_main 35,500 (41 % / 36 %). Pelvis drift in the B1 turn p50 0.22 m (S4) vs 0.15 (M_main), 0.19 m of it toward the wall. Causes: the training map lacks the thin panel tail (y 1.22-1.81, where the feet hit), so the wall-proximity term is blind to it; the eval teacher map has no walls at all; the student shows the counter as floor in 95 % of samples (camera height vs counter top?); ACP_ARM_WALL is flat 0.5 (force mode off since 12-06). Smallest fix: rasterise wall boxes > 0.45 m (thin ones widened to one 4 cm cell) into the ext_app_nist training map and the eval teacher map, and turn ACP_ARM_WALL_FORCE=1 on.

### Correction 2026-12-07 ~10:40 PT: the P2 garage-descent "roll-off" was a metric artifact
- Claim withdrawn: "P2 36,500/36,750 rolls off the garage stairs (toe +20 cm past the next edge, 19–20/20 episodes)".
- What the arcs show (eval/out/slab19D/arcs/garage_down_D36000_vs_P2_36750.png):
  - D 36,000 and P2 36,750 both: 20/20 ok, 0 falls, step-over-step to the floor, heel about 30 cm past the first edge.
  - Cause: toe_over_next measured floor landings against the lower riser.
- Real difference: 3/20 low-support landings (support p10 5 % vs 99 %) and one lip contact in P2.
- Action: overhang term paused (agent ae62799c69f48d77f); P2b stays as stair-alignment only, held for the user.
- Addendum 18:35 UTC: a replay probe that judges each landing on its own tread (floor landings excluded) found real overhangs in P2 36,750: 6 % of garage-down landings had the toe more than 8 cm past that tread's edge, against 0 % for D 36,000 (`~/acp_local/slab19SA/probe_over_lag1.json`). That is small but real, consistent with the 3/20 low-support landings. The overhang term stays paused. P2b staged = stair alignment only (tree ea900a005c684136), DISARM in place. The hash run slab19SA-hash4 is still running to prove the alignment flags take effect.

### X25 (2026-12-07): garage descent edge landings come from the student map; the stall and slide are not reproduced in sim
- Evidence (eval/out/slab19D/stepdown_stall.md, 568 sim trials, S4 + D 36,000 vs teacher maps):
  - 0 step-down refusals and 0 falls.
  - Garage-down landings with less than 75 % of the sole on the tread: student 8 % det / 15 % noisy, teacher 3.6 % / 3.5 %.
  - Slides over 2 cm: up to 6 % of landings, none over 5 cm.
  - Both feet slipping together: 1 / 284 for each map.
- The planner aims 4–5 cm from the nose. The student map's nose error is within one 10 cm cell, which is enough to put the feet on the edge.
- Open: the real-depth difference at the drop (sunlit concrete, the orange nosing strips, the 0.3 m minimum range).
- Next:
  - run the next robot session with --blackbox and replay its depth offline;
  - add student data at the top of descents with D435-like dropouts past the nose;
  - a sole-support term on descents, only if the replay clears the map.
- Side fix: the S4 bundle lacked release_hold.py (node.py imports it). Copied into the desktop bundle. The robot copy was not touched; it already runs.

### X26 (2026-12-07): first wedge-experiment pairs are no better than the baselines; the wedge panel is too noisy to tell
- Wedge panel (20 routes, teacher maps): W 36,250 fails 10/20 and WP 36,500 fails 9/20. The baselines on the same node and code: D 36,000 fails 7 and M 35,500 fails 5. Turn-in-place routes: W 4/6 and WP 3/6, against 6/6 for both baselines (the clearest signal).
- WP has the fewest back-face toe passes below the face (12 %, against 21–32 %), but its heel-down clearance is worse.
- Panel defects:
  - The same pair varies by 2–3 fails per 20 between runs.
  - Route ew_1.65 falls at 0 s for every pair (a spawn defect).
  - The we_ routes time out for nearly every pair.
  - So the panel caps at about 15/20.
- Detail: eval/out/slab19W/wedge_table.md and eval/out/slab19WP/wedge_table.md. The NIST 150 runs for both pairs are running on node acp.

### X27 (2026-12-07, corrected same day after the user pointed at both feet in the air): real garage descent slip = the stance foot slid off the tread nose after a late, short first step (both ankles unloaded ~0.25 s); the stalls at the top are the planner holding its targets on the landing
- Evidence: run_20261207_230049, synced to the phone clip within ±0.06 s (eval/out/robot_20261207/slip_analysis.md, slip_analysis_stitched.mp4).
  - Pelvis roll 4 → 18–20° in 0.26 s over the right foot, which rolls 21–23° onto its outer edge with the heel at the nosing.
  - The leg splay seen in the clip is the recovery step: 0.23 m outboard, and roll is under 5° by 2.75 s.
  - The planner pulled the first step-down target back mid-swing, from 0.45–0.50 m to 0.20 m.
  - The student map read the edge correctly (2.6 cm off raw depth).
- Stalls: 8.0 / 7.3 / 7.8 s at the top of the three descents, shuffling with the stick forward. The drop shows on the map 0.4–0.5 m ahead, but the planner keeps its targets on the landing until the edge is about 0.2 m away.
- All three descents roll 16–20° (climbs 7–15°), with the feet as close as 4–7 cm apart.
- Open: why the planner hesitates at the top. The coarse scan reads the far risers 13–16 cm against 18 cm true (unproven as the cause). The sim does not reproduce it (X25).

### X28 (2026-12-07): the depth student shows most thin NIST walls as floor
- S4 + 36,000, robot mode, NIST r3, about 51,000 planner-map frames (eval/out/slab19D/fence_B1_maps/student_walls.png, student_walls.py).
- Raised boards (fence rails, frame boards; bottoms 0.7–1.2 m; 338 boxes) were first left out by the coordinator's filter (bottom < 0.3 m); 165 of 234 sampled are also seen less than half the time.
- 47 of 58 sampled wall boxes (over 0.45 m) are shown as a wall in fewer than half of the samples. Many are at 0–1 %: door stiles (1.9 cm), 3.8 cm frame boards, the 2.2 cm group_36 boards and the 0.6 cm door panel.
- Where walls do show (the B1 panel, the A1 and C1 walls), the high band sits 5–10 cm behind the true wall.
- Only the thick walls beside the stairs and landing are reliably seen.
- So the planner on the robot cannot keep clear of most thin walls. This is open: next step is student data and label checks for thin walls (whether a 2 cm wall survives the 10 cm planner sampling), alongside the map fix for the teacher maps.

### X29 (2026-12-07): garage descents started off-centre stall at the top in sim, like the robot
- New stair-start route set (node acp dev/stair_starts: 431 routes, 4 levels; realism audit passed), evaluated with D 36,000 (teacher maps).
- garage_down: 27 of 48 side-start episodes never begin the descent, with no falls. Centred starts all get past the last nose.
- Success by level, base / +1 / +2 / +3: 16 / 14 / 7 / 8 of 24.
- garage_up and NIST stairs are 22–24 of 24 at every level.
- Pattern (per route): all 29 that never entered the flight are SIDE starts at 0.51–0.71 of the half-width (about 0.24–0.33 m off centre, 0.14–0.23 m from the rail). They never reach waypoint 1 in 36 s, with no falls. Pure angled starts (up to 23°, centred): 24/24 entered. L2 side 11/12 stuck; L3 side+angle 14/24 stuck. Garage up and open-sided block stairs down with the same offsets: fine. So the trigger is a descent start near a rail, not the angle.
- Likely the same refusal as on the robot (X27). Trajectories not yet checked (shuffle vs stand); the descent-costs agent uses these routes as the stall test.
- X29 update (same day): measured from the robot's raw depth (eval/out/robot_20261207/slip_analysis.md section 5), the robot was right of centre at all three real stalls but not near a rail. Offsets: −0.04 / −0.16 / −0.07 m (±0.07), nearest side 0.59 / 0.58 (0.41 in the last second of D2) / 0.63 m, heading within 5°. It stalled 5–8 s even nearly centred. So the sim's rail-side freeze (0.14–0.23 m from the rail) does NOT explain the robot's stalls.
- New mismatch: the real garage flight measures 1.42–1.52 m wide (phone about 1.6 m), against the sim garage model's 0.47 m (stair_align) / 0.55 m (scorer edges) half-width, i.e. about 1.0–1.1 m. To check whether the sim garage staircase is narrower than the real one.

### X30 (2026-12-07): the garage descent stalls are not caused by the depth
- Evidence: eval/out/robot_20261207/depth_real_vs_sim/. 50 real stall frames against sim renders at the same measured poses, both fed through S4 → planner/tracker ONNX. The logged replay reproduces the robot exactly.
- Real depth past the nose is shallower than sim (median 1.2 against 1.05 m to the camera; heights below the landing p0.5 −1.7 against −3.2 m), and real dropouts (13–15 %) are fewer than the training noise model's (~20 %).
- Student maps agree. The planner keeps its targets on the landing with either depth; it picks a step down in 15/50 frames with real depth against 5–7/50 with sim depth.
- The real readings are inside the training range (descent frames reach −1.81 m).
- Clamps: the ±2 m scan clip is already identical in training, eval and deploy. Raw depth is unclipped on the robot (proposal: zero pixels beyond 6 m, matching sim). Even a tight −0.95 m height clamp leaves the step-down frames unchanged (15/50).
- So the hold comes from the planner and tracker given proprio history and goal, not from perception. Next: replay the planner with varied proprio and goal; look at the tracker (targets 0.2–0.3 m ahead, no foot lifts more than 3.4 cm).
- Sim garage width is an estimate: 1.30 m tread, 1.02 m between the rails, against a real 1.42–1.52 m. Only the riser and tread were measured.

### X31 (2026-12-07): P2b 38,500's first slab falls are tangled feet on the slab top
- Broad slab, det, cleanup on: 2 falls in 100 (k34: 0.45 m, −29°, 18 cm; k67: 0.93 m, −16°, 18.5 cm).
- Replays match the scored trajectories exactly (eval/out/slab19D/broad/Pb38500/slab_fall_renders/).
- Both falls happen after a clean step-up. On the top, 0.3–0.4 m past the face and well short of the far edge, the stance narrows to 10–13 cm (18–20 cm before), and the right foot points 30–40° out.
- The ankle links of the two feet touch from the moment both feet are up. One sole carries the weight tilted 21–25°, the other lands on its outer edge, and the robot tips over to its left.
- Open: whether successful slab episodes also show foot-on-foot contact. If so, a narrow-stance / foot-collision issue specific to P2b.

### X32 (2026-12-07): the NIST 150 "pad" column was mostly vary trials again; the slab19 line fails gamepad-driven runs
- The tea()/stu() protocol set APP_PAD=1 without APP_PAD_EVERY=1, so only seeds % 5 == 0 were pad-driven: 10 of 50. The other 40 duplicated the vary trials.
- Every NIST 150 table of 2026-12-06/07 (D35750, D36000, M355, P2_36250 / 37,500 / 38,250, P2b 38,500, P2w2 39,000, S32, T32) is really 110 independent trials.
- Pad-driven trials only, of 10: M355 10, P2w2 39,000 5, P2_37500 4, P2_38250 3, P2b 2, D36000 1, P2_36250 0. Of 110 independent: P2w2 92, P2b 91, D36000 73, M355 102.
- Fixed: a "padall" variant (APP_PAD_EVERY=1), test test_tea_pad.py, and table.py warns on old runs.
- The gamepad finding matters for demo day (the user drives with the gamepad). A padall rerun is needed for the candidates.
- X32 update (19:30 PT): the full gamepad-driven test (all 50 trials pad-driven, acpc):
  - P2w2 39,000: 27/50
  - M355: 25/50 (its old 10/10 was a lucky subset)
  - P2b 38,500: 15/50
  - D36000: 10/50
  - Fixed routes for comparison: 45 / 44 / 44 / 36.
  Nearly all failures are at the wedge stations: B2 turn-in-place falls or stalls, and B1 stalls. Open: how the simulated pad driver performs the station turns against how the user drives them on the real course.

### X33 (2026-12-07): P2w2's 4x4 falls come from turning at A1 and stepping back over the beam while still turning
- Renders (eval/out/nist_v4_app_20261206/renders_P2w2_4x4/) of fixed 2002, vary 2003, 2014 and 2017, and pad 2025:
  - At the A1 turn in place the left foot presses against the front 4x4's side face (10–440 N).
  - Leaving for "back over the front 4x4" still yawing at about 1 rad/s, the foot catches the side face (560–3,000 N) and the robot pitches back over the beam.
  - Several edge landings just before.
- No foot is trapped under a beam.

### X34 (2026-12-07): P2b 38,500's pair falls in the deploy sim; the likely cause is training on cleaned targets only
- Headless runs through the real deploy stack (docker, bridge, depth, acp_deploy, RTF 1.00, scripted pad; NIST ramps and flat):
  - S5 bundle: falls;
  - S4 bundle: no falls;
  - S4 student + P2b pair: falls on the ramps;
  - S5 student + 36,000 pair: no falls.
- So the pair is at fault, not the student or the packaging. Files are sha-identical, and the deploy core matches the eval adapter (3.7e-05).
- Lead: P2b trained with ACP_SLAB_FH_MIX clean:1.0, so its tracker only ever saw foothold-cleaned targets, while the deploy node feeds raw planner targets with no cleaner. slab19D (36,000) trained with clean 0.6 / raw 0.3 / script 0.1.
- Also new in P2b: ACP_P2, ACP_SLAB_E, ACP_FC_OPEN, and the unfrozen planner.
- The eval harness scores P2b well (126/150); why the harness doesn't show the failure is open.
- Consequence: P2b, P2w2 and S5 are not robot-ready until the cleaner runs in the deploy node (or raw targets are back in training). S4 + 36,000 stays on the robot.

### X35 (2026-12-07): under the gamepad, the M_main line is more drivable than the slab19 line
- User, driving the deploy sim: C39 + M_main 39,000 is walkable around the apparatus. The S4 / S5 (slab19) models are hard to navigate and stand still at station 1 for about 15 s.
- This agrees with the padall eval: M355 25/50 against D36000 10/50 and P2b 15/50 (P2w2 27/50).
- The slab19 line's stair gains came with worse gamepad drivability: refusals and stalls at the stations.

## X36 (2026-12-07 22:00 PT) The slab line (D -> P2 -> P2b -> P2w2) broke the flat gait; success-rate evals never showed it
- User saw torso sway and high swing on flat floor in the gamepad sim (P2w2 39,750 and earlier P2 pairs).
- Measured on flat straight walking (cmd vx > 0.3, |yaw| < 0.25, stance foot level within 1.5 cm, 1 s windows), NIST r3 fixed, 50 routes per model, perfect maps, torso_link FK:
  torso roll p95 M_main 35,500 6 deg vs P2 line 10-16 deg; sway per second median 8 vs 9-12 (p95 12 vs 22-31); foot lift median 3.3 cm vs 6.5-10.9 cm.
- D 36,000 already worse (roll p95 8, lift median 8 cm): the regression started with the narrowed slab tiles, before phase 2.
- Evals score only reach/fall, so these pairs scored 94-126/150 while the gait degraded. Open: add these gait metrics to every eval (awaiting user). Plot + script: eval/out/gait_sway_20261207/.
- X36 update (2026-12-07 ~22:05 PT): real robot flat walk with S4 + D 36,000 (blackbox run_20261208_134813, 40 s straight at 0.5 m/s, ~/acp_robot_logs/20261207_flatwalk_S4): foot lift median 4.5 cm (p95 28), sway median 8.4 deg, torso roll p95 7.6 deg. Same as M_main in sim (3.3 cm, 7.8 deg, 6 deg) and the robot's 12-03 C_c_a + M_main 32,500 walk (6.6 cm, 8.6 deg); much lower than D 36,000 in sim (flat 7.9 cm, all-terrain 15.8 cm at 0.5 m/s). So D's high swing does not show on the real robot on flat ground; the P2 line has not been on the robot. Scripts: eval/out/gait_sway_20261207/real.py, real_v05.py.

## X37 (2026-12-07 22:30 PT) Robot depth capture stalls every ~1,600 s (26.6 min) after it starts -> DAMP if the robot is up
- 22:14:36 PT (robot clock 14:14:36, it runs 8 h ahead) the robot (standing) went DAMP: depth age reached 5.36 s. depth.log: "no depth for 1 s (capture stalled)"; d435_pub.py exits, the ritual's loop restarts it (~3.4 s), the deploy node had already damped.
- Not random: every capture session in every robot log (12-03 to 12-08, 13 stalls) stalls 1,595-1,603 s after "capture attempt" (v4l2-ctl still alive, no frames). D435 is on USB 3 (5000M). Root cause inside v4l2-ctl / uvcvideo / camera not found yet.
- Not caused by the coordinator's backup copy (last ssh 22:01:42 PT, next 22:15:30).
- Risk for the competition: a trial that crosses the 26.6-min mark of the depth node damps the robot. Workaround: restart the depth capture (or the stack) shortly before each trial. Fix candidates need the user's OK (robot code).

## X38 (2026-12-07 23:10 PT) Real-robot forward stalls in every robot session (stick forward >= 0.15 m/s, hips/knees nearly still >= 2 s)
- From the blackbox logs (tick vx, joint_vel hip pitch + knee mean |v| < 0.3 rad/s): 12-04 C_c_a + 32,500: 3 (2.1-3.7 s); 12-05 stairs assist: 2; 12-06 C39: 3 (up to 7.1 s); 12-07 garage S4 + D 36,000: 9 (up to 6.3 s; run 230049 = the stair-descent stalls of X30); 12-07 flat walk S4 + D 36,000: 2 on flat ground (2.6 s, 2.2 s).
- Turn stalls are not measured (hip yaw not in the test). Terrain per event unknown (no map in the logs): match to the videos.
- Sim never reproduced them (X30). The sim stall eval (per pair, robot-like variant) is meant to provoke them. Open: terrain of each event (user / video).

### 2026-12-08 Turning in place on the robot: the body pivots on the hips, the waist barely leads (ACP_TURN_LOOK not visible)
Evidence: models/acp/code/tools/robot_turn_style.py on the blackbox logs of 12/07-12/08 (in-place turn commands > 1 s: |wz| > 0.2, speed < 0.1). This morning's 38k run (20261208_S4_38000, 28 turns): waist-yaw lead peaks at a median 0.08 rad (4 deg; the reward asks up to 0.5 rad) and reaches 10 deg before the first foot lift in 2 / 28; the pelvis rotates a median 0.15 rad (8 deg) on the hip-yaw joints with both feet down before the first lift; first foot inner 7 / outer 12 / none 9. Other runs alike (lead 1-4 deg, pivot 3-8 deg, outer foot first more often). What the user saw as "waist and upper body first" is the whole body twisting over planted feet, not a waist lead. Turn-look rewards (on since 29,750) have not produced their intended style; never A/B'd. Open (after the competition): A/B without TURN_LOOK, or drop it per CLEANUP_CANDIDATES.

### 2026-12-08 Stairs session on the robot (nist_challenge, 38k): D435 drops out under stair walking; robot TTS fails offline
Evidence: ~/acp_robot_logs/20261208_stairs_nist_challenge (blackbox run_20261209_083745, video run_20261209_083734, logs). Depth age > 300 ms in 7 spells of ~4 s (d435_pub "capture stalled" -> exit -> restart 2 s), 5 of them while walking the stairs (segments walk_t1810.9: 8 / 82 / 87 s in; walk_t1951.4: 29 / 46 s in); the D435's colour stream failed at the same times (6 "read failed; reopening" this session vs 0-1 in every earlier recorder run), so it is the camera / its USB link, not the recording switch (one stall during recording off). Earlier days: 24 restarts on 2026-12-04 (stairs assist), 1-3 on other days. The node handled it: depth older than 0.2 s -> STAND with zero command ("depth stale"), so each stall froze the robot ~4 s on the stairs; no fall under the policy (the two tilts > 25 deg came after a SAFE e-stop, robot damped). Voice: at the stairs Wi-Fi (no internet, 08:55-09:31 robot clock) PlayTts returned offline_cache_miss for every note except "Recording off. Video stops." and "Emergency stop cleared ..."; "All joints in damping mode." played once all day. Open (2026-12-09 before 9 AM): secure the D435 USB cable / connector (user); faster depth recovery (detect 0.3 s, restart at once); a voice fallback through aimdk PlayAudio (raw audio bytes) for offline venues.
Update (same evening, kernel log via sudo dmesg on PC2): every freeze is a burst of USB protocol errors on the D435 ("uvcvideo 1-3.3:1.1 / 1.4: Non-zero status (-71) in video completion handler", -71 = EPROTO, bit errors on the wire), on the depth (1.1) and colour (1.4) interfaces at once: 7 bursts (09:05:53, 09:06:23, 09:07:37, 09:07:42, 09:09:04, 09:09:22, 09:10:39 robot dmesg clock, 4 s behind the wall clock): 6 match depth freezes to the second, 1 hit the colour stream only; the first freeze (robot limp) had no USB error. None before or after. Detail: docs/findings/D435_FREEZES_20261208.md. No USB disconnect (device nodes unchanged since boot). The D435 runs at USB 2 (480 Mbit/s) behind a USB 2.0 hub (1-3 -> 1-3.3). Not recording load: a signal-integrity fault in the cable / connector / hub path. Fix: reseat or replace the D435 cable (short, shielded, strain-relieved), check the hub; the faster recovery (a6f0d99) limits each burst to ~0.5-1 s.
Update 18:10 PT: a second cause in our code: d435_pub.py piped v4l2-ctl's stderr and never read it; its ~41 B/s progress output filled the 64 KiB pipe after ~1600 s and the stream stopped (stalls exactly 1597-1603 s apart since 12-04, no USB error, including freeze 1 and two more at 17:37 / 18:04 PT). Fixed: stderr to a file; reproduced and verified with a fake v4l2-ctl on the desktop.

### 2026-12-08 Gamepad pairing reset on the robot
The Xbox pad's pair button was likely bumped while loading the robot: the pad dropped the link and forgot its pairing; the robot's old record gave a half link (buzz out, no input in). Fixed by removing the robot's record and pairing again. Detail and recovery steps: docs/findings/GAMEPAD_PAIRING_RESET_20261208.md. Open: a "connected but no input" warning in pad.py.

### 2026-12-08 Waist camera misaligned by the weak, worn mount
Old mount drifted to 6.5 deg off (pitch +4.5 / roll -1.5 vs -2.0 / 0.0): floor read tilted 6.8 deg, leg-mask overlap 0.00. New sturdy mount: 0.0 / -1.0 measured (robot still runs -2.0 / 0.0). Calibration tool and rule: docs/findings/WAIST_CAMERA_MISALIGNMENT_20261208.md.

### 2026-12-15 Training on the model's own walks did not help; not used for fine-tuning
Idea (2026-11-30): record the release ACP pair's clean sim walks on every training route ("reference-motions", 19 family sets) as
reference clips for a fresh training from scratch. That fresh run never happened. The walks went into the fix31 / smpf fine-tunes
instead, where they took ~61 % of the planner's replay (the quality scoring only acts on goal walks) and slowed the data loader
from 49,944 to 7,427 env-steps/s (entries above). No eval showed a gain from them. From 2026-12-03 (run B, gait2) every run trains
without them (data `*_nh`, "v5z minus the 19 harvest_release sets"), including the main run and the slab line that produced the
robot model of 2026-12-09. The single-change test (with vs without them, nothing else changed) was dropped by the user, so this
is "no improvement seen", not a measured loss. User, 2026-12-15: using the model's output motions for further training did not
improve anything, so that route was not taken for further fine-tuning. The data set was deleted (2026-12-15, dataset licence risk).
