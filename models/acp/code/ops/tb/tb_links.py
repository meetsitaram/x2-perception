"""TensorBoard links page for an ACP training run: one link per view (a run + tag-regex filter) with a line on what to look for and
a one-line meaning of every graph in it (user, 2026-12-01: "make sure this html page with all the metrics sections with description
goes to the repo for later use anytime we run training jobs").

  python ops/tb/tb_links.py OUT.html [--host http://<desktop>:6006/] [--run node_smpf_1gpu] [--key smpf_KEY_contacts] [--tail smpf_TAIL_placement]
                            [--eval ft1_EVAL_scores] [--title ...] [--note ...]

--run is the TensorBoard run name (or a prefix: the filter is a regex, so it matches every per-restart sub-run of ops/tb/tb_split.sh);
--key is the run written by ops/tb/key_metrics.py. Serve OUT.html with python -m http.server, or open it as a file. Addresses are
arguments, never in the repo (RULES.md 8 and agentic/docs/USER_RULES.md).
2026-12-02 (smpf_1gpu, user: "if you had new metrics included, make sure to update the web UI with metric sections and TensorBoard links
with one-liner descriptions"): sections "Is the tracker improving?", "Step marks", "Close-stance rule", "Part C alternatives",
"Fine-tune limits", "Clean steps per window"; sections that only applied to s3_ft1 are marked in their titles."""
import urllib.parse, html, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--host", default="http://<public-ip>:6006/"); ap.add_argument("--run", default="node_smpf_1gpu")
ap.add_argument("--key", default="smpf_KEY_contacts"); ap.add_argument("--eval", default="ft1_EVAL_scores"); ap.add_argument("--tail", default="smpf_TAIL_placement"); ap.add_argument("--title", default="ACP training: TensorBoard views")
ap.add_argument("--note", default="")
ap.add_argument("--ab", action="store_true", help="A/B page: sections for run A, run B and the reference (2026-12-02); ignores --run/--key/--tail")
A = ap.parse_args()
B = A.host if A.host.endswith("/") else A.host + "/"
RUN, KEYRUN, EVALRUN, TAILRUN = A.run, A.key, A.eval, A.tail
def u(run, rx): return B + "?runFilter=" + urllib.parse.quote(run) + "&tagFilter=" + urllib.parse.quote(rx, safe="") + "#timeseries"
FAM = "<family> is one of the 19 obstacle families (stairs_up, ext_real_stairs, ext_wedges, ...)."
G = [("Start here", [
 ("Your metric: contacts per handed-over walk", KEYRUN, "KEY", "Should go down within each 250-iteration route batch. Not comparable across the 23,250 switch.", [
  ("KEY/contacts_per_handed_walk", "obstacle contacts per walk the tracker hands to the planner after a success: any of the 10 foot-ring spheres touching something, stair-nosing touches, stumbles (x2), non-foot body or wall contacts (x2); averaged per 25 iterations"),
  ("KEY/quality_Q_per_handed_walk", "the pool's ranking score per walk: contacts + 0.2 x instability (lower = better)"),
  ("KEY/instability_per_handed_walk", "torso roll, pitch and rate, sideways sway and footholds near an edge, per walk (lower = steadier)"),
  ("KEY/walks_handed_per_25it", "how many successful walks were handed over in those 25 iterations (more = more to learn from)"),
  ("KEY/route_batch_index", "which 250-iteration route batch the point belongs to; compare contacts only within one batch"),
  ("KEY/archive_walks_merged_at_rotation / _replaced_by_better_at_rotation", "at each 250-iteration rotation: walks saved to the archive, and how many replaced a worse walk on the same route (rises as routes fill their 3 slots and cleaner walks come in)"),
  ("KEY/archive_routes, archive_walks", "routes with at least one archived walk (of 5,683) and walks archived in total (up to 3 per route)"),
  ("KEY/envs_total_all_gpus", "robots training in total over all GPUs (s3_ft1: 96,000 on 8 GPUs; smpf_1gpu: one GPU)")]),
 ("Is the planner improving? (its own targets)", RUN, "^approach/(plan_toe_gap|exec_minus_plan_toe_gap)$|^stairs/(up_toe_plan_mean|up_unsafe_plan_share|down_heel_plan_mean|down_unsafe_plan_share)$", "What the planner ASKS for, independent of the tracker. If it learns cleaner placements: plan_toe_gap up, the stair unsafe_plan shares down. The worst-case version (p10 / p1 of the planned toe gap) is in the Worst cases section - the quickest to move. Running means since the trainer started.", [
  ("approach/plan_toe_gap", "planner's average toe-to-face target before a 4x4 crossing (m); now ~0.09; should rise"),
  ("approach/exec_minus_plan_toe_gap", "where the foot lands vs the plan (m); ~0 = the tracker follows the plan"),
  ("stairs/up_toe_plan_mean, up_unsafe_plan_share", "going up: planned toe to the next riser (m; ~0.004 now) and share of planned landings that are unsafe (~70 %); should rise / fall"),
  ("stairs/down_heel_plan_mean, down_unsafe_plan_share", "going down: planned heel to the edge (m) and unsafe share (~1 %); should stay good")]),
]), ("Is the tracker improving? (what the loosened fine-tune limits should move)", [
 # added 2026-12-02 (user): the tracker is what r9's loosened limits (KL 0.02, LR up to 1e-4, no anchor, no std cap) should now move.
 # The first five are the ones to watch: the eval's stumble penalty and the real-robot risks come from them. Running means since the
 # trainer started unless the run is the TAIL run (per 25-iteration window). Compare within one restart sub-run.
 ("1. Strikes, trips and toe on the face per crossing", RUN, "^zone/(strikes_per_crossing|trips_per_crossing|grazes_per_crossing|strike_severity_mean)$|^approach/rate_face_before_lift$", "Watch first: these are what the eval's stumble penalty counts. Improving = all four falling. Not affected by the planner's targets directly: a clean placement that the swing still clips is the tracker's fault.", [
  ("zone/strikes_per_crossing", "swing-foot strikes into an obstacle face per crossing; lower = better (~0.26 at 34,660)"),
  ("zone/trips_per_crossing", "strikes that became a trip by the eval's stumble rule (pelvis jolt 0.3 m/s or 5 deg within 0.3 s); lower = better"),
  ("zone/grazes_per_crossing, strike_severity_mean", "light touches per crossing / how hard the strikes are (0-1); lower = better"),
  ("approach/rate_face_before_lift", "share of crossings where that foot pushed on the face with > 20 N (toe within 3 cm, below the top) since its previous crossing; lower = better")]),
 ("2. Following the planned foothold", RUN, "^approach/(exec_toe_gap|exec_minus_plan_toe_gap)$|^err/contact_placement_at_onset_m$", "Does the foot land where the planner asked? Improving = exec_minus_plan near 0 (not negative), placement error falling. The worst-case version is the next link.", [
  ("approach/exec_minus_plan_toe_gap", "executed minus planned toe-to-face before a crossing (m); negative = the foot lands closer to the face than asked (-1.5 cm at 34,660); toward 0 = better"),
  ("approach/exec_toe_gap", "executed toe-to-face at the stance touchdown before a crossing (m); higher (up to ~0.10-0.15) = better"),
  ("err/contact_placement_at_onset_m", "distance between where a foot touches down and its commanded contact point, at the onset (m, all steps); lower = better")]),
 ("2b. Following the plan: worst walks (p10 / p1)", TAILRUN, "^TAIL/walk_(exec|plan)_toe_gap_p(1|10)$", "Per 25-iteration window. Improving = exec p10 / p1 rising toward the plan's p10 / p1.", [
  ("TAIL/walk_exec_toe_gap_p10, p1", "executed toe-to-face (m), worst 10 % / 1 % of 4x4 walks; higher = better"),
  ("TAIL/walk_plan_toe_gap_p10, p1", "the planner's version, for comparison: the gap between the two is the tracker's share")]),
 ("3. Swing clearance over the obstacle top", RUN, "^zone/(margin_toe_p10|margin_toe_p50|margin_toe_mean|margin_heel_mean)$", "Improving = p10 rising above 0 (-7.5 cm at 34,660: the worst 10 % of swings pass the toe below the top edge, i.e. into the face).", [
  ("zone/margin_toe_p10, p50, mean", "toe height over the obstacle's top edge as the swing passes the face (m); worst 10 % / median / mean; higher = better, < 0 = toe below the top"),
  ("zone/margin_heel_mean", "the same for the heel (m); higher = better")]),
 ("4. Stair landings: unsafe shares and support", RUN, "^stairs/(down_unsafe_exec_share|up_unsafe_exec_share)$|^descent/(support_mean|rate_desc_nose|rate_desc_far)$", "Improving = unsafe shares falling, support rising. Executed landings, i.e. the tracker's result (the planned shares are in the planner section).", [
  ("stairs/down_unsafe_exec_share", "stairs down: landings with the heel within 3 cm of the edge or past it; lower = better (0.31 at 34,660)"),
  ("stairs/up_unsafe_exec_share", "stairs up: toe within 3 cm of the next riser or heel off the back edge; lower = better"),
  ("descent/support_mean", "average share of the sole on the landing tread going down; higher = better (the step marks call < 0.75 bad)"),
  ("descent/rate_desc_nose, rate_desc_far", "share of descent landings touching the nosing / too far forward; lower = better")]),
 ("5. Falls and success on goal routes", RUN, "^goal/(success|fall)$|^reward_by_grade/share_(clean|bumped|stalled)$", "Improving = success up, falls down, share of clean crossings up. A restart reads high falls for ~35 iterations.", [
  ("goal/success, goal/fall", "share of finished goal-route episodes that reached the end / fell; up / down = better"),
  ("reward_by_grade/share_clean, share_bumped, share_stalled", "share of crossings with no contact / a foot bump / a stall; clean up = better")]),
 ("Penalty sums: face contact, strikes, stumbles, clearance, stairs", RUN, "^weighted/goal/(app_face_contact_any_phase|strike|stumbling|app_clearance|app_desc_land|app_desc_support|app_desc_nosing|app_stance_near_face|slippage)$", "Weighted reward terms per step (penalties are negative): closer to 0 = better. Shows which fault the tracker is being charged for.", [
  ("app_face_contact_any_phase", "toe pushing on an obstacle face in any phase (the side-hit penalty)"),
  ("strike, stumbling", "swing strikes into a face / stumbles (strike reads 0 when the strike term's weight is 0)"),
  ("app_clearance", "low clearance over obstacle tops"),
  ("app_desc_land, app_desc_support, app_desc_nosing", "stairs down: landing position, sole support, nosing contact"),
  ("app_stance_near_face, slippage", "standing too near a face before stepping over / foot sliding")]),
 ("Swing brush (over-fires)", RUN, "^approach/rate_swing_brush$|^pool/n_swing_brush_mean$", "Read with care: the detector also fires on about 1 in 3 ordinary touchdowns, so its level is inflated; only its trend means anything (lower = better).", [
  ("approach/rate_swing_brush", "swing contacts with an obstacle that do not become a loaded foothold within 0.1 s, per crossing (can exceed 1)"),
  ("pool/n_swing_brush_mean", "the same per handed walk")]),
 ("Stalls, stepping in place, step length", RUN, "^approach/(stall_rate|inplace_rate)$|^pool/(n_giant_mean|step_median_mean|n_retry_mean)$", "Shuffling (tiny steps) and giant steps both cost on the real robot. Improving = stall / in-place low, giant steps and retries falling, median step steady.", [
  ("approach/stall_rate, inplace_rate", "share of approaches where the robot stopped / stepped in place in front of an obstacle; lower = better"),
  ("pool/n_giant_mean", "giant steps per handed walk (longer than 0.55 m and 1.3 x the walk's median); lower = better"),
  ("pool/step_median_mean", "the walk's median step length (m); a fall toward ~0.1 = shuffling"),
  ("pool/n_retry_mean", "steps with no forward progress or backward near an obstacle or stair, per walk; lower = better")]),
 ("Approach speed", RUN, "^speed/(base_xy_mps|ref_xy_mps)$|^approach/(pace_speed_near_face|pace_mean|pace_over_050_share)$", "Full reward between 0.3 and 0.5 m/s; rushing at a face raises strikes.", [
  ("speed/base_xy_mps, ref_xy_mps", "actual / commanded walking speed (m/s); actual should track commanded"),
  ("approach/pace_speed_near_face", "speed close to an obstacle face (m/s); within the band, not above 0.5"),
  ("approach/pace_over_050_share", "share of near-face steps faster than 0.5 m/s; lower = better")]),
 ("Turning", RUN, "^weighted/goal/(turn_prog|turn_head|turn_drift|turn_lead|turn_inner|turn_alt|pad_turn)$", "Turning reward terms per step; steady or rising = turning in place still works.", [
  ("turn_prog, turn_head, turn_drift", "progress to the commanded heading / heading held / staying in place while turning"),
  ("turn_lead, turn_inner, turn_alt, pad_turn", "waist leads, inner foot first, alternating steps, gamepad turns")]),
 ("Success per family (tracker on each terrain)", RUN, "^goal/success_rate/", "No family losing ground after the loosened limits; up = better. Falls per family are in the Per obstacle family section.", [
  ("goal/success_rate/<family>", "share of that family's finished goal episodes that reached the end. " + FAM)]),
 ("Learning health: how far the policy moves", RUN, "^ppo/(lr|kl|action_std|value_loss|value_loss_goal)$|^ft/anchor_kl$", "Gauges for the loosened limits (details in the Fine-tune limits section). Watch for kl at the 0.02 target with no spikes and value loss settling.", [
  ("ppo/lr, ppo/kl", "learning rate and size of each policy update"),
  ("ppo/action_std", "exploration noise (r9: no cap, starts at 0.30)"),
  ("ft/anchor_kl", "drift from the release model (0 from r9 on: the anchor term is off, not zero drift)"),
  ("ppo/value_loss, value_loss_goal", "value prediction error; should settle")]),
]), ("Last night's planner changes (smpf_1gpu, 2026-12-02)", [
 # pq3/* from acp/pq3.py Log.rows (running sums since the trainer process started; reset at each restart) and acp/pq3_alt.py
 # State.rows (per log row, except _tot). Restarts: r2 31,500 step marks (weight 0 for stance-tied faults); r3 32,500 band 5 cm;
 # r4 33,250 reference-walk marks + close-stance rule; r5 34,000 Part C; r6 34,500 Part C wider gap; r9 34,500 loosened fine-tune limits (Part C off).
 ("Step marks: what the planner stops copying (overall and per source)", RUN, "^pq3/tgt_", "Each successful walk's footholds become planner targets; a foothold tied to a bad step gets weight 0, so the planner stops copying it. Falling weight-0 shares over a restart = the tracker is producing fewer bad steps.", [
  ("pq3/tgt_w0_share", "share of the occupied planner targets (footholds) in the recorded walks that got weight 0 (~0.15); lower = fewer bad footholds in the training data"),
  ("pq3/tgt_n", "occupied planner targets counted since the process started (the base of the share)"),
  ("pq3/tgt_w0_share_goal, _harvest, _ref", "the same per source: goal-route walks / harvested release walks / other reference clips (graded from r4 on)"),
  ("pq3/tgt_w0_share_archive", "the same for the archive's planner samples (best walks per route)"),
  ("pq3/tgt_n_goal, _harvest, _ref, _archive", "targets counted per source")]),
 ("Step marks per stance bin (planned toe-to-face before a crossing)", RUN, "^pq3/(w0_bin|bad_bin|w_bin|n_bin)_", "Crossings binned by the planned toe-to-face of the stance before the obstacle: 0-2, 2-4, 4-7, 7-10, 10-15, 15-20, 20+ cm. Close bins should be bad more often and dropped more; a falling bad share in the 7-20 cm bins = the tracker executes good plans cleanly.", [
  ("pq3/bad_bin_<bin>", "share of crossings from that bin graded BAD (strike, graze, trip, toe on face, clearance < 3 cm, swing brush, landing on top, giant step, close stance); lower = better"),
  ("pq3/w0_bin_<bin>", "share of those crossings whose stance target got weight 0 (dropped from planner training)"),
  ("pq3/w_bin_<bin>", "mean weight the planner loss gave that stance target (1 = normal, 0 = dropped, x0.25 near a contact event)"),
  ("pq3/n_bin_<bin>", "crossings counted in that bin")]),
 ("Step grades: bad shares by kind, clearance, step length", RUN, "^pq3/(cross|down|up|riser)_(bad_share|graded)$|^pq3/(clear_p10|clear_p50|cross_step_p50|cross_step_p90)$", "Grades of the steps in walks recorded for the planner. Lower bad shares = better. cross_bad_share reads ~0.96 because swing brush (over-firing) and landing on top count as bad; read its trend.", [
  ("pq3/cross_bad_share", "share of graded 4x4 / log / block crossings graded BAD (any clause above); lower = better"),
  ("pq3/down_bad_share", "stairs down: landings with sole support < 75 %, heel within 3 cm of the nosing or past it, or a nosing contact; lower = better"),
  ("pq3/up_bad_share", "stairs up: sole support < 80 % (heel off the back) or a strike / graze / trip in that swing; lower = better"),
  ("pq3/riser_bad_share", "toe crossings of a stair riser with a strike / graze / trip or a giant step; lower = better"),
  ("pq3/<kind>_graded", "how many of each were graded since the process started"),
  ("pq3/clear_p10, clear_p50", "sole clearance over the face top at the toe crossing, last 20,000 graded goal-route crossings (m); higher = better, < 0 = toe below the top"),
  ("pq3/cross_step_p50, p90", "feet apart along the walking direction at the crossing landing (m); p90 above 0.55 = giant steps")]),
 ("Close-stance rule (r4 on, 33,250)", RUN, "^approach/(rate_stance_gap|settled_stance_gap)$|^zone/lift_toe_to_face_p10$|^pq3/w0_bin_(0_2|2_4|4_7)$", "From r4 a crossing whose stance toe lifted off less than 5 cm from the face is graded BAD and that stance target gets weight 0, contact or not. There is no separate counter for the rule; it shows here and as CLEAN/close_stance_per_crossing in the Clean steps link. Improving = fewer close stances, lift-off p10 rising.", [
  ("approach/rate_stance_gap", "share of crossings with the toe closer than 15 cm to the face at lift-off; lower = better"),
  ("zone/lift_toe_to_face_p10", "toe-to-face at lift-off, worst 10 % of crossings (m); above 0.05 = no crossing would trip the rule; higher = better"),
  ("pq3/w0_bin_0_2, 2_4, 4_7", "weight-0 share of the stance targets planned 0-7 cm from the face (the rule drops most of these)")]),
 ("Part C: alternative point vs top choice at a bad spot (r5-r6, 34,000-34,500)", RUN, "^pq3/(alt_|top1_|all_)", "At a stored bad spot the robot sometimes (30 %) steps on the planner's 2nd-best point instead. Better = alt_clean above top1_clean_at_bad. Off from r9 (no rows after 34,500 in that sub-run).", [
  ("pq3/alt_n, alt_n_tot", "new substitutions applied to a commanded step, per log row / since the process started"),
  ("pq3/alt_near_n, alt_spots", "robots arriving at a stored bad spot per log row / live bad spots stored (per route, forgotten after 300 its)"),
  ("pq3/alt_rank_mean", "mean planner rank of the substituted point (2 = second best)"),
  ("pq3/alt_graded, alt_clean (+_tot)", "steps that followed a substitution and were graded / their clean share; higher clean = better"),
  ("pq3/top1_graded_at_bad, top1_clean_at_bad (+_tot)", "the same for robots at a bad spot that kept the top choice (the comparison group)"),
  ("pq3/all_graded, all_clean", "all graded steps / clean share, for scale")]),
 ("Fine-tune limits: how far the policy moves", RUN, "^ppo/(lr|kl|action_std)$|^ft/(anchor_kl|ramp)$", "r2-r6 (31,500-34,500): tight (KL target 0.004, clip 0.1, LR <= 2.5e-5, std capped, anchor to the release 0.1); r9 (34,500, 12:04 UTC): loosened to KL 0.02, LR <= 1e-4, entropy 0.006, no anchor, no std cap. Expect kl, lr and action_std to step up at r9.", [
  ("ppo/lr", "adaptive actor learning rate, raised x1.5 / cut when the update KL is under / over target; ceiling 2.5e-5 (r2-r6) or 1e-4 (r9)"),
  ("ppo/kl", "size of each policy update (mean KL old->new); sits near the target (0.004 tight, 0.02 loose); spikes = unstable"),
  ("ft/anchor_kl", "KL from the frozen release actor on the reference envs (r2-r6, weight 0.1); rising = drifting from the release; logged 0 when the anchor is off (r9)"),
  ("ppo/action_std", "mean exploration noise of the actions; capped at the start's value in r2-r6, free in r9 (0.30 at 34,660)"),
  ("ft/ramp", "ramp factor of the fine-tune terms (1 = fully on; reached long ago)")]),
 ("Clean steps per window (walk log)", TAILRUN, "^CLEAN/|^TAIL/stairs_(up|down)_unsafe_share$|^HANDED/contacts_per_walk$", "Per 25-iteration window from walks.jsonl (one sub-run per restart). '4x4 walk' = a handed walk with at least one face crossing (as clean_report.py). The direct count of clean steps.", [
  ("CLEAN/zero_contact_share_4x4_walks", "share of 4x4 walks with zero obstacle contacts; higher = better"),
  ("CLEAN/contacts_per_4x4_walk", "obstacle contacts per 4x4 walk; lower = better"),
  ("CLEAN/toe_on_face_per_crossing", "crossings with a toe-on-face contact / crossings; lower = better"),
  ("CLEAN/low_clear_per_crossing", "crossings with the swinging sole under 3 cm over the top / crossings; lower = better"),
  ("CLEAN/close_stance_per_crossing", "crossings whose stance toe lifted off < 5 cm from the face (15 cm in r2) / crossings: what the close-stance rule drops; lower = better"),
  ("CLEAN/swing_brush_per_crossing", "swing brushes / crossings (detector over-fires; trend only); lower = better"),
  ("CLEAN/walks_with_crossings", "4x4 walks in the window (the base of the shares)"),
  ("TAIL/stairs_down_unsafe_share, stairs_up_unsafe_share", "executed unsafe stair landings / landings in the window; lower = better"),
  ("HANDED/contacts_per_walk", "obstacle contacts per handed walk, all walks; lower = better")]),
]), ("Walk quality, evals and overall", [
 ("Handed-over walks: quality per window", TAILRUN, "^HANDED/", "Quality of the walks the tracker hands to the planner, per 25-iteration window from the walk log (not running means). Lower q2 = cleaner; these should improve if the planner learns.", [
  ("HANDED/q2_p50, q2_p90", "quality score v2 of the handed walks: median and worst 10 % (lower = cleaner)"),
  ("HANDED/share_clean_q2_lt5", "share of handed walks with q2 under 5 (few or no faults)"),
  ("HANDED/contacts_per_walk", "obstacle contacts per handed walk in the window"),
  ("HANDED/low_clearance_crossings_per_walk", "crossings under 3 cm clearance per handed walk in the window")]),
 ("Worst cases: placement tails (p1 / p10)", TAILRUN, "^TAIL/", "Averages hide the near-zero tail; watch the LOW percentiles of distance rise (p10 / p1 of distance = p90 / p99 of closeness) and the shares fall. Per-walk means from the walk log; true per-crossing percentiles come at the next restart.", [
  ("TAIL/walk_plan_toe_gap_p1 / p10 / p50", "4x4: the planner's toe-to-face (m), worst 1 % / 10 % / median of walks; should rise if the planner steps back"),
  ("TAIL/walk_exec_toe_gap_p1 / p10 / p50", "4x4: the executed toe-to-face (m), same percentiles"),
  ("TAIL/lift_toe_to_face_p10, touch_toe_to_face_p10", "per crossing (training histogram): toe-to-face at lift-off and at the last touchdown, worst 10 %"),
  ("TAIL/swing_clearance_p10", "per crossing: toe height over the top edge as the swing passes the face, worst 10 %; below 0 = the toe hits the face"),
  ("TAIL/share_walks_low_clearance, share_walks_with_contact", "share of walks with at least one crossing under 3 cm clearance / at least one obstacle contact; should fall"),
  ("TAIL/stairs_up_unsafe_share, stairs_down_unsafe_share", "executed stair landings counted unsafe (up: toe < 3 cm from the next riser or heel off; down: heel < 3 cm from the edge)")]),
 ("Checkpoint evals: success and stumbles (s3_ft1 only)", EVALRUN, "^eval_", "s3_ft1 only: the desktop eval watcher scored s3_ft1 checkpoints and is stopped; no desktop eval scores smpf_1gpu checkpoints yet (its window reports are ckpt_reports.jsonl on the node). One point per scored checkpoint (release at 23,000). Success up, stumble penalty down; targets 98-99 % success, clean >= 90 %, penalty <= 0.5.", [
  ("eval_apparatus/success", "share of the 50 apparatus runs (perfect maps) that finished every station without a fall"),
  ("eval_apparatus/clean", "share of apparatus runs with no side hit on an obstacle"),
  ("eval_apparatus/stumble_penalty", "mean stumble penalty per apparatus run: side hits on 4x4s, wedges, stairs, blocks, stones, loose pieces, weighted by how hard"),
  ("eval_routes/passed, clean, stumble_penalty", "the same three on the 306 extended_v5 routes (18 per terrain type)"),
  ("eval_routes/routes_walked", "routes actually scored (the solid-object check refuses a few courses)"),
  ("eval_apparatus_strike/*, eval_routes_strike/*", "the same with the training's stumble perturbation on (a foot hitting a face is held back, as in training)")]),
 ("Stumbles in training", RUN, "^zone/(strikes_per_crossing|trips_per_crossing|trip_rate_perturbed|trip_rate_unperturbed|strike_severity_mean|strike_severity_p90)$", "Training's own stumble counts on goal routes; should go down. Read beside the eval stumble penalty above.", [
  ("zone/strikes_per_crossing", "swing-foot strikes into an obstacle face per obstacle crossing"),
  ("zone/trips_per_crossing", "strikes that became a trip (pelvis speed changes by 0.3 m/s or tilts 5 deg within 0.3 s; the eval's stumble rule)"),
  ("zone/trip_rate_perturbed, trip_rate_unperturbed", "share of strikes that tripped, with and without the stumble perturbation holding the foot"),
  ("zone/strike_severity_mean, p90", "how hard the strikes are (0-1)")]),
 ("Goal routes overall", RUN, "^goal/(success|fall|level_mean|waypoint_index_mean)$", "Success up, falls down, level up.", [
  ("goal/success", "share of finished goal-route episodes that reached the last waypoint"),
  ("goal/fall", "share of finished goal-route episodes that ended in a fall (reads high for ~35 iterations after any restart)"),
  ("goal/level_mean", "average curriculum difficulty level the robots are on (0-9; stepping stones go to 19)"),
  ("goal/waypoint_index_mean", "how far along their route the robots get on average (waypoints passed)")]),
]), ("Per obstacle family", [
 ("Success per family", RUN, "^goal/success_rate/", "No family losing ground; weak families stand out. A family appears once it logs episodes.", [
  ("goal/success_rate/<family>", "share of that family's finished goal episodes that reached the end. " + FAM)]),
 ("Falls per family", RUN, "^goal/fall_rate/", "Which families fall most.", [
  ("goal/fall_rate/<family>", "share of that family's finished goal episodes that ended in a fall")]),
 ("Difficulty level per family", RUN, "^goal/level/", "Families moving up the levels.", [
  ("goal/level/<family>", "average curriculum level within that family; it rises as the family gets mastered")]),
]), ("Behaviour", [
 ("Obstacle approach (overall, 9 graphs)", RUN, "^approach/(crossings|rate_face_before_lift|rate_stance_gap|rate_swing_brush|stall_rate|inplace_rate|rate_desc_far|rate_desc_short|rate_desc_nose)$", "The rates should go down.", [
  ("approach/crossings", "obstacle crossings counted (how much data the rates below are based on)"),
  ("approach/rate_face_before_lift", "share of crossings (toe over a face; cluttered families such as beam fields left out) where that foot pushed on the obstacle's face with > 20 N (toe within 3 cm of it, below its top) at any time since its previous crossing - in stance or in the swing into this crossing (checked against the physics 2026-12-01: the name says 'before lift', the measure is any phase)"),
  ("approach/rate_stance_gap", "share of crossings where the foot's toe was closer than 15 cm to the face when it lifted off for the crossing (too close only; measured along the walking direction from the nearest toe point)"),
  ("approach/rate_swing_brush", "swing brushes per crossing (not a share of swings; can exceed 1): a foot contact with an obstacle during a swing that does not become a loaded foothold on its top within 0.1 s"),
  ("approach/stall_rate", "share of approaches where the robot stopped in front of an obstacle instead of crossing"),
  ("approach/inplace_rate", "share of approaches where it stepped in place instead of moving on"),
  ("approach/rate_desc_far / _short / _nose", "stairs down: landing too far out on the tread / too short / on the nosing (also under Stairs down)")]),
 ("Obstacle approach per family and per foot", RUN, "^approach/(crossings|rate_face_before_lift|rate_stance_gap)_(lead|trail)", "Several pages: the same rates split by foot and family, to find where a problem is.", [
  ("..._lead / ..._trail", "the first (leading) / second (trailing) foot over the obstacle"),
  ("..._lead/<family>", "the same, for one obstacle family only")]),
 ("Stairs down", RUN, "^descent/", "Heel on the tread, toe may overhang; landings neither too far nor too short.", [
  ("descent/landings", "stair-down landings counted"),
  ("descent/heel_gap_mean", "average gap between the heel and the back of the tread on landing (smaller = heel properly on the tread)"),
  ("descent/support_mean", "average share of the foot supported by the tread (higher = safer)"),
  ("descent/rate_desc_far", "share of landings too far forward, near the next edge (the real-robot problem)"),
  ("descent/rate_desc_short", "share of landings too far back"),
  ("descent/rate_desc_nose", "share of landings touching the nosing (edge) of a step")]),
 ("Speed band", RUN, "^speed/", "Full reward between 0.3 and 0.5 m/s, nothing at 0.7.", [
  ("speed/base_xy_mps", "the robot's actual walking speed (m/s)"),
  ("speed/ref_xy_mps", "the speed asked for by the route or reference")]),
 ("Adaptive route sampling", RUN, "^adapt/", "About 30 % of goal-route picks favour routes that fail a lot; the rest are uniform. The picked routes' failure rate should sit above the pool's, and both should fall over time.", [
  ("adapt/route_pick_share", "share of goal-route picks drawn by recent failure rate (target 0.3)"),
  ("adapt/picked_route_fail_rate", "average recent failure rate of the routes those picks chose"),
  ("adapt/pool_mean_fail_rate", "average failure rate of all candidate routes; the gap to the line above shows how strongly picks lean toward hard routes"),
  ("adapt/routes_given_up", "routes that kept failing and were sent back to the minimum weight (suspects: possibly impossible routes)"),
  ("adapt/give_ups_total", "how many times that happened (since the process started)")]),
 ("Planner pool and gamepad walks", RUN, "^pool/|^planner/(replay_pad|recorded_pad|recorded_successes$|replay_size)", "Archive growing, gamepad walks admitted.", [
  ("pool/contacts_mean, q_mean, instability_mean", "the same as the KEY metrics but averaged since the process started (sluggish; use the KEY run)"),
  ("pool/walks", "successful walks handed to the planner since the process started"),
  ("pool/arch_routes, arch_walks, arch_samples", "the archive (best 3 walks per route; planner-feedback runs: best 2 + the newest): routes covered, walks kept, samples"),
  ("pool/arch_merged, arch_replaced", "running totals since the process started (with ACP_POOL_ADMIT=age, replaced also counts replacements by a same-quality newer walk); they only move at a route-batch rotation (every 250 iterations: 23,250, 23,500, ...) when each route's best walks are saved to the archive, so flat in between is expected. merged = walks saved; replaced = a saved walk pushed out by a cleaner one on the same route. Per-rotation numbers: KEY/archive_*"),
  ("pool/batch_rot", "route-batch number = iteration / 250 (92 = 23,000-23,249); each step up is a rotation: best walks archived, new routes drawn"),
  ("pool/batch_routes", "routes in this GPU's current batch (~331 on GPU 0; ~2,650 over the 8 GPUs)"),
  ("pool/batch_picks, batch_batch_picks", "running count of goal-episode starts (all / on batch routes) since the process started: episodes, not routes; a batch route gets ~20-25 handed-over walks per batch on each GPU"),
  ("pool/routes_in_replay", "routes that currently have walks in the planner's learning buffer"),
  ("pool/rot_*", "planner-feedback runs (2026-12-01 switches): the LAST rotation's numbers, not running totals - arch_merged / arch_replaced / arch_age_replaced (replaced by a walk of about the same quality, oldest first) / arch_newest / arch_evict_cap, replay_added / replay_dropped / replay_q_admit_age, and tab_* counted directly from the archive table (new entries, walks stamped after the previous rotation, legacy walks without an age)"),
  ("pool/replay_age_median", "median age in iterations of the walks in the planner's live replay (planner-feedback runs)"),
  ("planner/recorded_successes", "successful walks recorded this iteration"),
  ("planner/recorded_pad_episodes, recorded_pad_successes", "gamepad-style route episodes recorded / succeeded"),
  ("planner/replay_pad_added, replay_pad_share", "gamepad-style walks admitted to the planner's buffer / their share of it"),
  ("planner/replay_size", "samples in the planner's learning buffer")]),
]), ("Under the hood", [
 ("Walk quality v2: the score and its parts", RUN, "^pool/(q2_mean|q_(contact|strike|trip|desc|cross|giant|retry|stab|stand)_mean)$", "The planner-feedback score each handed walk gets (lower = better; compared only between walks of the same route). Running means since the process started: compare levels across restarts with care; per-window values are in the TAIL run.", [
  ("pool/q2_mean", "total quality score v2 per walk: the sum of the weighted parts below (lower = a cleaner walk)"),
  ("pool/q_contact_mean", "obstacle contacts weighted by severity (light brush ~0.1, hard hit up to 1 each)"),
  ("pool/q_strike_mean", "swing-foot strikes into a face (x0.5 each)"),
  ("pool/q_trip_mean", "trips by the eval's stumble rule (pelvis jolt after a strike; 1 each)"),
  ("pool/q_desc_mean", "marginal stair landings going down (heel near or past the edge; 0.5 each)"),
  ("pool/q_cross_mean", "faulty 4x4 / log / block crossings: close stance, toe on the face, swing brush, clearance < 3 cm (0.5 each)"),
  ("pool/q_giant_mean", "giant steps: longer than 0.40 m and 1.3 x the walk's median step (0.25 each)"),
  ("pool/q_retry_mean", "retries: steps with no forward progress or backward near an obstacle or stair (0.25 each)"),
  ("pool/q_stab_mean", "body instability (roll, pitch, rate peaks, sway) x 0.2"),
  ("pool/q_stand_mean", "not standing stable within 2 s at the goal (0.5)")]),
 ("Walk quality v2: raw counts per walk", RUN, "^pool/n_(contact|strike|trip|stumble|cross|cross_gap|cross_face|cross_clear|swing_brush|giant|retry|desc_land|desc_marg|desc_far|desc_short|desc_nose)_mean$|^pool/step_median_mean$", "The counts behind the score, per handed walk (running means since the process started). The crossing counts should fall if the planner learns cleaner placements.", [
  ("pool/n_contact_mean", "obstacle contacts per walk (foot-ring spheres on an obstacle face; unweighted)"),
  ("pool/n_strike_mean, n_trip_mean, n_stumble_mean", "face strikes / trips / stumble events per walk"),
  ("pool/n_cross_mean", "4x4 / log / block crossings per walk"),
  ("pool/n_cross_gap_mean", "crossings whose stance toe was closer than 15 cm to the face before lifting"),
  ("pool/n_cross_face_mean", "crossings with a toe-on-face contact (any phase of the crossing)"),
  ("pool/n_cross_clear_mean", "crossings where the swinging sole passed less than 3 cm over the top edge (or below it)"),
  ("pool/n_swing_brush_mean", "swing steps that brushed an obstacle"),
  ("pool/n_giant_mean, step_median_mean", "giant steps per walk; the walk's median step length (m)"),
  ("pool/n_retry_mean", "retry steps per walk (no progress / backward near an obstacle or stair)"),
  ("pool/n_desc_land_mean, n_desc_marg_mean", "stair landings going down per walk / the marginal ones (heel near or past the edge)"),
  ("pool/n_desc_far_mean, n_desc_short_mean, n_desc_nose_mean", "descent landings too far / too short / with nosing contact")]),
 ("Planned vs executed placement on 4x4s", RUN, "^approach/(plan_toe_gap|exec_toe_gap|exec_minus_plan_toe_gap)$|^pool/n_pe_(plan_toe|exec_toe|toe_n|plan_gap|exec_gap|absdiff|n)_mean$", "Where the planner asks the foot to stand before a crossing vs where it lands (toe to the face, same foot point). If the planner learns, plan_toe_gap rises. Worst cases (p1 / p10) are in the TAIL section.", [
  ("approach/plan_toe_gap", "planned: toe-to-face (m) at the stance foot's touchdown before a crossing (toe placed on the planner's target with the foot yaw)"),
  ("approach/exec_toe_gap", "executed: the real toe-to-face (m) at that touchdown"),
  ("approach/exec_minus_plan_toe_gap", "executed minus planned (m): negative = the foot lands closer to the face than planned (raw-checked median about -0.3 cm)"),
  ("pool/n_pe_plan_toe_mean, n_pe_exec_toe_mean, n_pe_toe_n_mean", "per walk: summed planned / executed toe gaps and the number of crossings measured (divide sums by the count)"),
  ("pool/n_pe_plan_gap_mean, n_pe_exec_gap_mean, n_pe_absdiff_mean, n_pe_n_mean", "the same at the foot's target point (ankle) - kept for reference; use the toe metrics")]),
 ("Stairs: where the feet land", RUN, "^stairs/", "Planned and executed, per settled stair landing. Down: heel safely behind the edge, toe overhang allowed. Up: heel on the tread, toe clear of the next riser. Unsafe shares should fall.", [
  ("stairs/down_heel_exec_mean, down_heel_plan_mean", "going down: heel tip to the landing tread's front edge (m); positive = heel on the tread"),
  ("stairs/down_toe_exec_mean, down_toe_plan_mean", "going down: toe tip to that edge (m); negative = toe overhanging (allowed)"),
  ("stairs/down_unsafe_exec_share, down_unsafe_plan_share", "going down: landings with the heel within 3 cm of the edge or past it (executed / planned)"),
  ("stairs/up_heel_exec_mean, up_heel_plan_mean", "going up: heel tip to the tread's back edge (m); negative = heel hanging off"),
  ("stairs/up_toe_exec_mean, up_toe_plan_mean", "going up: toe tip to the next riser (m); near 0 = toe against the riser"),
  ("stairs/up_unsafe_exec_share, up_unsafe_plan_share", "going up: landings with the toe within 3 cm of the next riser or the heel off the back edge"),
  ("stairs/{down,up}_yaw_mean_deg", "foot angle to the stair direction (deg); a turned foot shortens the margins"),
  ("stairs/{down,up}_run_mean, narrow_share, narrow_unsafe_exec_share", "tread depth (m); share of narrow treads (shallower than the 0.22 m foot) and the unsafe share on them"),
  ("stairs/{down,up}_landings", "settled stair landings counted")]),
 ("Run health", RUN, "^(iter_s|env_steps_per_s|envs)$", "A jump means a slowdown or a restart.", [
  ("iter_s", "seconds per training iteration"),
  ("env_steps_per_s", "simulator steps per second over all GPUs"),
  ("envs", "robots training")]),
 ("Learning health (PPO)", RUN, "^ppo/", "No spikes; value loss settling.", [
  ("ppo/policy_loss", "the policy update's loss (noisy; watch for spikes)"),
  ("ppo/value_loss, value_loss_goal", "how well the value network predicts returns (all / goal routes); should settle"),
  ("ppo/value_mean, return_mean", "predicted and actual returns; should move together")]),
 ("Total reward", RUN, "^(reward_per_step|reward_max_per_step|ppo/return_mean|reward_by_grade/)", "The sum of all rewards and penalties; per-term breakdown in the next two sections. Clean crossings should earn clearly more than bumped ones.", [
  ("reward_per_step", "total reward (all terms, rewards minus penalties) per robot per control step, averaged over all robots"),
  ("reward_max_per_step", "the most a step can earn; reward_per_step / this = how close to perfect"),
  ("ppo/return_mean", "discounted sum of future reward per step, what PPO optimises"),
  ("reward_by_grade/clean, bumped, stalled", "total reward per obstacle crossing, by how the crossing went (no contact / foot bumped the obstacle / stalled)"),
  ("reward_by_grade/share_*, n_*", "share and count of crossings in each grade; share_clean should rise")]),
 ("Goal reward terms", RUN, "^weighted/goal/", "Which term moves when the total reward moves. dbg_* are diagnostics with weight 0.", [
  ("move2goal", "progress toward the next waypoint, with the speed band and the stability multiplier"),
  ("standatgoal", "standing still and stable at the goal (capped at 2 s)"),
  ("turn_prog, turn_head, turn_drift, turn_lead, turn_inner, turn_alt, pad_turn", "turning: progress toward the commanded heading, heading kept, staying in place, waist leading the turn, inner foot first, alternating steps, gamepad turns"),
  ("app_* (approach)", "obstacle approach: clearance over obstacles, toe contact with faces, standing too near a face, pace near obstacles, stalls, stepping in place, lift-off distance, stairs-down landing / nosing / support"),
  ("strike, stumbling, slippage", "penalties for hitting an obstacle in a swing, stumbling, foot slipping"),
  ("arm_style, arm_pose, arm_wall", "arms: swing like the Pico walks, no odd poses, no wall contact (together at most 5 % of the walking reward)"),
  ("zone", "foothold zone term (weight 0 in this run)"),
  ("action_rate, joint_torque, dof_*_limits, ...", "smoothness and limits on goal routes (as in the tracking group below)")]),
 ("Tracking and smoothness terms", RUN, "^weighted/(track|action|joint|torque|dof)", "Steady; a big change means the motion style is drifting.", [
  ("track_base_pos / track_base_vel", "following the reference clip's body position / velocity"),
  ("track_joint_pos / track_joint_vel", "following the reference clip's joint angles / speeds"),
  ("track_contact_label / track_contact_pos_*", "putting feet down when and where the reference does"),
  ("track_planned_contact", "putting feet where the planner asked"),
  ("action_rate, action_rate_2nd", "penalty for jerky actions"),
  ("joint_torque, torque_limits, dof_pos_limits, dof_vel_limits", "penalties for effort and for running into joint limits")]),
 ("Reference clips: finish rate per set", RUN, "^probe/finish/", "Tracking of the reference sets not degrading.", [
  ("probe/finish/<set>", "share of test episodes on that reference clip set (Pico walks, stairs, harvested walks per family, ...) that the tracker finishes without falling")]),
])]
if A.ab:
    # 2026-12-02 A/B page (user: follow the fix31ol / gait2 A/B live). TB run names come from acp-tb's --logdir_spec; the main run's per-restart
    # sub-runs are "<name>/start_*", so the main filter is anchored with a slash. Metric names are those the runs log (fix31_1gpu metrics.jsonl;
    # gait2: acp/gait.py, acp/overlift.py): weighted/goal/gait_stride, arm_swing, raw/goal/dbg_gait_*, dbg_arm_dev, overlift/*, ring_pad/*.
    def views(main, key, tail):
        m = "^" + main + "/"
        rd = "^" + tail + "/readable$"
        return [
         ("Start here: readable gait, arm and overlift numbers", rd, "^(gait|arms|overlift)/", "Already divided and labelled; one number per question, updated every 5 min.", [
          ("gait/stride_per_touchdown_m", "how far a foot travels per step on level ground (m). Pico walks 0.65-0.8; shuffle 0.14; target 0.40+. MEAN, so a few bad outliers can inflate it (under investigation)"),
          ("gait/short_step_share", "share of level steps shorter than 20 cm. Lower is better"),
          ("gait/touchdowns_per_s_level", "steps per second on level ground, both feet. Casual walk about 2-3; shuffle 5+"),
          ("gait/level_walk_share", "share of time spent walking on level / walkable ground (where the stride and arm rewards apply)"),
          ("gait/stride_reward_score", "stride reward earned per level step, 0-1 before weight (1 = full speed with 0.40 m+ strides). B only"),
          ("arms/swing_score_level", "how well the arms follow the Pico-like swing on level ground, 0-1. Higher is better. B only"),
          ("overlift/share_all_swings", "share of ALL swings that rise more than 10 cm above what they step over. Lower is better (the route eval counts crossings only, so its share is higher)"),
          ("overlift/excess_per_swing_cm", "average cm above the 10 cm limit over ALL swings (0 when under). Lower is better: the honest overlift trend"),
          ("overlift/peak_over_limit_cm", "average cm above the limit for the swings that DO go over. Can rise while things improve (fewer, but only the worst, stay over); read with the share"),
          ("overlift/cost_per_swing_weighted", "overlift penalty actually paid per swing. Lower is better")]),
         ("Success, falls and curriculum level per family", m, "^goal/(success|fall|level_mean)$|^goal/(success_rate|fall_rate|level)/", "Overall success / falls / level first, then one graph per family. Success up, falls down, level up.", [
          ("goal/success, goal/fall, goal/level_mean", "share of finished goal episodes that reached the end / fell; mean curriculum level"),
          ("goal/success_rate/<family>, fall_rate/<family>, level/<family>", "the same per obstacle family. " + FAM)]),
         ("Overlift", m, "^overlift/", "Swings that lift the foot more than 10 cm over the reference (gait2 and fix31ol; the penalty is on in the run that has ACP_OVERLIFT). Share and excess should fall without success dropping.", [
          ("overlift/share, excess_mean, cost_per_swing", "share of ALL graded swings over 10 cm; excess_mean = metres above the limit for the over-limit swings ONLY (misleading alone, see Start here); penalty per swing BEFORE the weight 3"),
          ("overlift/flat_share, swings", "the same on flat ground (no surface change seen) / graded swings counted")]),
         ("Gait: stride and cadence", m, "^weighted/goal/gait_stride$|^raw/goal/dbg_gait_|^weighted/goal/dbg_gait_", "gait2 only (stride reward on level ground, 8 / s). Longer strides and fewer, longer touchdowns per second = Pico-like gait. Empty in the fix31 runs.", [
          ("weighted/goal/gait_stride", "stride reward paid per control step (raw x 8 x 0.02 s); raw/goal/gait_stride is the same before weight"),
          ("raw/goal/dbg_gait_td, dbg_gait_stride, dbg_gait_short, dbg_gait_walk", "dbg_ = diagnostic counters, weight 0, never paid. Per step: level touchdowns, sum of their strides, touchdowns under 20 cm, level-walking share. Use the Start-here board for the divided values")]),
         ("Arm swing and arm terms", m, "^(weighted|raw)/goal/(arm_|dbg_arm_)", "Arms swinging against the legs like the Pico walks, no odd poses, no wall contact. arm_swing is gait2 only; arm_style / pose / wall exist in all runs.", [
          ("weighted/goal/arm_swing, dbg_arm_dev", "swing reward and the mean deviation from the reference swing (gait2 only)"),
          ("weighted/goal/arm_style, arm_pose, arm_wall", "arm terms of the goal reward (swing like the walks / no odd poses / no wall contact)")]),
         ("ring_pad face contacts", m, "^ring_pad/", "Contacts of the padded foot ring with obstacle faces. Lower = the feet clear the faces.", [
          ("ring_pad/strikes, grazes, trips", "strikes / grazes / trips counted by the padded ring"),
          ("ring_pad/rate_face_before_lift", "share of crossings where the foot pushed on the face before lift-off"),
          ("approach/share_face_contact_any_phase", "share of steps with a face contact in any phase")]),
         ("Std, KL and learning rate", m, "^ppo/(action_std|kl|lr)$", "Gauges for how far the policy moves; spikes in kl or a std that runs away mean instability. Check these first at a plateau.", [
          ("ppo/action_std", "exploration noise"), ("ppo/kl, ppo/lr", "size of each policy update and the adaptive learning rate")]),
         ("Planner targets", m, "^approach/(plan_toe_gap|exec_minus_plan_toe_gap)$|^planner/(loss_|fed_to_tracker_share|new_samples)|^pq3/tgt_", "What the planner asks for and how the tracker follows. exec_minus_plan near 0 = follows the plan.", [
          ("approach/plan_toe_gap, exec_minus_plan_toe_gap", "planned toe-to-face (m) and executed minus planned"),
          ("planner/loss_*, fed_to_tracker_share, new_samples", "planner losses, share of planner targets fed to the tracker, new samples per window")]),
         ("Key metrics and per-window tails", key, "^KEY/", "Contacts per handed walk (KEY run) and per-25-iteration walk quality (TAIL run: CLEAN/, HANDED/, TAIL/). Open the TAIL run here: " + u(tail, "^(CLEAN|HANDED|TAIL)/"), [
          ("KEY/contacts_per_handed_walk", "obstacle contacts per walk handed to the planner; lower = better"),
          ("CLEAN/*, HANDED/*, TAIL/* (TAIL run)", "clean-step shares, handed-walk quality, worst-case placement per window")]),
        ]
    EV = "Desktop eval tables (scores per checkpoint): eval/out/fix31ol_watch (A), eval/out/gait2_watch (B), eval/out/ab_fixedlevel (A vs B at a fixed level), in the repo's eval/out folder; browsable from the links above."
    ALL = "(A_fix31ol|B_gait2|ref_fix31)"   # 2026-12-03 user: both runs in the same panels (+ fix31 as the no-penalty reference)
    G = [("A vs B vs reference: every panel overlays run A (overlift only), run B (gait + arms + overlift, no harvest) and fix31 (no penalty, stopped at 33,450)",
          views(ALL, ALL + "_KEY", ALL + "_TAIL")),
         ("A: fix31ol_1gpu alone (padded ring + overlift, node acp)", views("A_fix31ol", "A_fix31ol_KEY", "A_fix31ol_TAIL")),
         ("B: gait2_1gpu alone (gait stride + arm swing + overlift, node acp2)", views("B_gait2", "B_gait2_KEY", "B_gait2_TAIL")),
         ("Reference: fix31_1gpu alone (stopped at 33,450)", views("ref_fix31", "ref_fix31_KEY", "ref_fix31_TAIL")),
         ("Desktop eval tables", [("Eval tables folder", "", "", EV, [("eval/out/fix31ol_watch, gait2_watch, ab_fixedlevel", "watcher scripts and score tables, written when checkpoints are scored")])])]
    EVLINKS = [("A: fix31ol_watch", "eval_fix31ol_watch/"), ("B: gait2_watch", "eval/gait2_watch/"), ("A vs B: ab_fixedlevel", "eval/ab_fixedlevel/")]
G = sorted(G, key=lambda s: 0 if s[0].startswith("Is the tracker improving") else 1)   # user 2026-12-02: tracker section first
rows, toc = "", []
for i, (sec, items) in enumerate(G):
    toc.append(f'<a href="#s{i}">{html.escape(sec.split(" (")[0])}</a>')
    rows += f'<h2 id="s{i}">{sec}</h2>\n<ul>\n'
    for name, run, rx, desc, mets in items:
        ms = "".join(f'<div class="m"><code>{html.escape(k)}</code> &mdash; {html.escape(v)}</div>' for k, v in mets)
        if A.ab and not run:
            rows += "<li>" + " &middot; ".join(f'<a href="{l}" target="_blank">{html.escape(n)}</a>' for n, l in EVLINKS) + f"<p>{html.escape(desc)}</p></li>\n"; continue
        rows += f'<li><a href="{html.escape(u(run, rx))}" target="_blank">{html.escape(name)}</a><p>{html.escape(desc)}</p>{ms}</li>\n'
    rows += '</ul>\n'
page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(A.title)}</title>
<style>
:root{{color-scheme:dark;--bg:#1a1a19;--fg:#ecebe6;--muted:#a3a19a;--link:#7fb0ff;--card:#232321;--line:#3a3936;--code:#e6b566}}  /* always dark (user, 2026-12-01) */
body{{background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px;max-width:860px;margin-inline:auto}}
h1{{font-size:1.5rem;margin:0 0 4px}} h2{{font-size:1.05rem;margin:28px 0 8px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
ul{{list-style:none;padding:0;margin:0}} li{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}}
a{{color:var(--link);font-weight:600;text-decoration:none;font-size:1.05rem}} a:hover{{text-decoration:underline}}
p{{margin:4px 0 8px;color:var(--muted)}} .m{{font-size:.92rem;margin:3px 0 3px 4px;padding-left:10px;border-left:2px solid var(--line)}}
code{{color:var(--code);font-size:.85rem;word-break:break-word}} .note{{color:var(--muted);font-size:.9rem}}
</style></head><body>
<h1>{html.escape(A.title)}</h1>
<p class="note">TensorBoard: <a href="{B}" target="_blank">{B}</a> &middot; run <code>{html.escape(RUN)}</code> &middot; key run <code>{html.escape(KEYRUN)}</code> &middot; eval run <code>{html.escape(EVALRUN)}</code>. {html.escape(A.note)} Suggested order: the key metric, the tracker section (top five), the planner section, clean steps per window, fine-tune limits. Each restart is its own sub-run (start_MMDD_HHMMZ in the main run, segK_from_IT in the KEY and TAIL runs).</p>
<p class="note">Sections: {" &middot; ".join(toc)}</p>
{rows}
</body></html>
"""
open(A.out, "w").write(page)
print("wrote", A.out)
