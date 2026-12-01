"""TensorBoard links page for an ACP training run: one link per view (a run + tag-regex filter) with a line on what to look for and
a one-line meaning of every graph in it (user, 2026-12-01: "make sure this html page with all the metrics sections with description
goes to the repo for later use anytime we run training jobs").

  python ops/tb/tb_links.py OUT.html [--host http://<desktop>:6006/] [--run node_s3_ft1] [--key ft1_KEY_contacts] [--title ...] [--note ...]

--run is the TensorBoard run name (or a prefix: the filter is a regex, so it matches every per-restart sub-run of ops/tb/tb_split.sh);
--key is the run written by ops/tb/key_metrics.py. Serve OUT.html with python -m http.server, or open it as a file. Addresses are
arguments, never in the repo (RULES.md 8 and agentic/docs/USER_RULES.md)."""
import urllib.parse, html, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--host", default="http://127.0.0.1:6006/"); ap.add_argument("--run", default="node_s3_ft1")
ap.add_argument("--key", default="ft1_KEY_contacts"); ap.add_argument("--title", default="ACP training: TensorBoard views")
ap.add_argument("--note", default="")
A = ap.parse_args()
B = A.host if A.host.endswith("/") else A.host + "/"
RUN, KEYRUN = A.run, A.key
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
  ("KEY/envs_total_all_gpus", "robots training in total (96,000 = 12,000 on each of 8 GPUs)")]),
 ("Goal routes overall", RUN, "^goal/(success|fall|level_mean|waypoint_index_mean)$", "Success up, falls down, level up.", [
  ("goal/success", "share of finished goal-route episodes that reached the last waypoint"),
  ("goal/fall", "share of finished goal-route episodes that ended in a fall (reads high for ~35 iterations after any restart)"),
  ("goal/level_mean", "average curriculum difficulty level the robots are on (0-9; stepping stones go to 19)"),
  ("goal/waypoint_index_mean", "how far along their route the robots get on average (waypoints passed)")]),
 ("Gentleness: drift from the release", RUN, "^ft/|^ppo/(kl|lr|action_std)$", "A climbing anchor KL means the fine-tune is moving away from the release.", [
  ("ft/anchor_kl", "how different the current policy's actions are from the release model's on the reference clips (small = still close)"),
  ("ft/ramp", "how far the new reward terms, gamepad-route share and stumble bumps have ramped in: 0 at 23,000, 1 at 24,000"),
  ("ppo/kl", "size of each policy update; the fine-tune keeps it near 0.004 or below"),
  ("ppo/lr", "learning rate (1.25e-5, a quarter of where the release ended)"),
  ("ppo/action_std", "exploration noise on the actions (capped at the release's 0.222)")]),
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
  ("approach/rate_face_before_lift", "share of crossings where the toe touched the obstacle's face before the foot lifted over it (a trip in the making)"),
  ("approach/rate_stance_gap", "share of crossings where the standing foot was too far from (or too close to) the obstacle for a clean step over"),
  ("approach/rate_swing_brush", "share of swings where the foot brushed an obstacle on its way over"),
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
  ("pool/arch_routes, arch_walks, arch_samples", "the archive of the best 3 walks per route: routes covered, walks kept, samples"),
  ("pool/arch_merged, arch_replaced", "running totals since the process started; they only move at a route-batch rotation (every 250 iterations: 23,250, 23,500, ...) when each route's best walks are saved to the archive, so flat in between is expected. merged = walks saved; replaced = a saved walk pushed out by a cleaner one on the same route. Per-rotation numbers: KEY/archive_*"),
  ("pool/batch_rot", "route-batch number = iteration / 250 (92 = 23,000-23,249); each step up is a rotation: best walks archived, new routes drawn"),
  ("pool/batch_routes", "routes in this GPU's current batch (~331 on GPU 0; ~2,650 over the 8 GPUs)"),
  ("pool/batch_picks, batch_batch_picks", "running count of goal-episode starts (all / on batch routes) since the process started: episodes, not routes; each batch route is walked ~150 times per batch"),
  ("pool/routes_in_replay", "routes that currently have walks in the planner's learning buffer"),
  ("planner/recorded_successes", "successful walks recorded this iteration"),
  ("planner/recorded_pad_episodes, recorded_pad_successes", "gamepad-style route episodes recorded / succeeded"),
  ("planner/replay_pad_added, replay_pad_share", "gamepad-style walks admitted to the planner's buffer / their share of it"),
  ("planner/replay_size", "samples in the planner's learning buffer")]),
]), ("Under the hood", [
 ("Run health", RUN, "^(iter_s|env_steps_per_s|envs)$", "A jump means a slowdown or a restart.", [
  ("iter_s", "seconds per training iteration (~7)"),
  ("env_steps_per_s", "simulator steps per second over all GPUs (~330,000)"),
  ("envs", "robots training (96,000)")]),
 ("Learning health (PPO)", RUN, "^ppo/", "No spikes; value loss settling.", [
  ("ppo/policy_loss", "the policy update's loss (noisy; watch for spikes)"),
  ("ppo/value_loss, value_loss_goal", "how well the value network predicts returns (all / goal routes); should settle"),
  ("ppo/value_mean, return_mean", "predicted and actual returns; should move together")]),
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
rows = ""
for sec, items in G:
    rows += f'<h2>{sec}</h2>\n<ul>\n'
    for name, run, rx, desc, mets in items:
        ms = "".join(f'<div class="m"><code>{html.escape(k)}</code> &mdash; {html.escape(v)}</div>' for k, v in mets)
        rows += f'<li><a href="{html.escape(u(run, rx))}" target="_blank">{html.escape(name)}</a><p>{html.escape(desc)}</p>{ms}</li>\n'
    rows += '</ul>\n'
page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(A.title)}</title>
<style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--muted:#66645e;--link:#1f5fbf;--card:#fff;--line:#e3e1db;--code:#7a4b00}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--fg:#ecebe6;--muted:#a3a19a;--link:#7fb0ff;--card:#232321;--line:#3a3936;--code:#e6b566}}}}
body{{background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px;max-width:860px;margin-inline:auto}}
h1{{font-size:1.5rem;margin:0 0 4px}} h2{{font-size:1.05rem;margin:28px 0 8px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
ul{{list-style:none;padding:0;margin:0}} li{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}}
a{{color:var(--link);font-weight:600;text-decoration:none;font-size:1.05rem}} a:hover{{text-decoration:underline}}
p{{margin:4px 0 8px;color:var(--muted)}} .m{{font-size:.92rem;margin:3px 0 3px 4px;padding-left:10px;border-left:2px solid var(--line)}}
code{{color:var(--code);font-size:.85rem;word-break:break-word}} .note{{color:var(--muted);font-size:.9rem}}
</style></head><body>
<h1>{html.escape(A.title)}</h1>
<p class="note">TensorBoard: <a href="{B}" target="_blank">{B}</a> &middot; run <code>{html.escape(RUN)}</code> &middot; key run <code>{html.escape(KEYRUN)}</code>. {html.escape(A.note)} Suggested order: the key metric, goal routes overall, gentleness.</p>
{rows}
</body></html>
"""
open(A.out, "w").write(page)
print("wrote", A.out)
