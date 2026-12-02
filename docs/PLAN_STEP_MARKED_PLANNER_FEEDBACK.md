# Plan: step-marked planner feedback (ACP)

Written 2026-12-02 at the end of the coordinator session that ran the s3_ft1 fine-tune. For a new session on this PC to build and
test. Read this file, then `agentic/docs/TOKEN_EFFICIENCY.md` and `RULES.md`. Nothing here is built yet beyond the parts marked
"exists".

## 1. Goal (user's words)

The robot already finishes 40 of 50 official-course runs (ours_v2) and 264 of 300 training routes on perfect maps (checkpoint
31,000). The problem is the quality of successful walks: the toe bumps 4x4 faces, swings clip the top edge, feet land on stair edges.

User, 2026-12-02: "we are at a phase where falls are rare, and at a stage where we are focusing the quality of the successful walk";
"these tweaks are not for falls only, but for better quality walks". The idea: when the tracker hands a walk to the planner, "give
the list of all the steps taken by the tracker, and mark the steps that were bad, so the planner knows where to improve", and at a
bad spot the planner should "keep recommending better steps until it lands where there is no bump".

Constraints the user set: stay with the walk-quality definitions already designed; keep it simple, no open unknowns ("too
complicated ... too many unknowns"); do not turn ideas into builds without the user's word ("please slow down").

## 2. Why the planner has not improved (measured 2026-12-01)

ACP's planner learns only by imitating the footholds of successful walks (hindsight labels). Measured on the s3_ft1 run:

- The planner does learn: its fit to its training walks improved steadily since the release (KL to the target 0.61 -> 0.44), and 54 %
  of its footholds moved by a grid cell or more.
- But it is taught every step of a successful walk as good, the bad ones included. A successful 4x4 walk has about 3 obstacle
  contacts; about half of all successful walks have at least one.
- Stance distance matters: toe 0-2 cm from a 4x4 face before the crossing -> toe hits the face in 55 % of crossings; 4-7 cm -> 15 %;
  15-20 cm -> 8 %. The planner plans the toe 0-2 cm from the face in 22 % of crossings.
- The whole-walk quality score (Q2) cannot tell these apart: correlation between the planned toe distance and Q2 is -0.02. Q2 is
  dominated by the walk's total contact count, which does not depend on the stance.
- Pool / admission changes (planner-feedback "pqv2" rules, buffer reset) changed nothing measurable (single-node A/B, 2026-12-01).

Detail: `docs/FINDINGS.md` entries of 2026-12-01 "Why the planner's 4x4 stance does not move", "Why corr(planned gap, Q2) is ~0",
"Why better walks are not picked by the planner".

## 3. Design (three parts, built and switched one at a time)

### Part A - mark each step (exists, needs one fix)

At each 4x4 / log / block crossing and each stair landing, the training code grades the step the moment the foot lands. This is the
"pqv3" grading code, already written and unit-tested:

- Crossing BAD: strike, graze or trip in that swing; toe on the face before lift-off; sole clearance over the top edge under 3 cm;
  swing brush; landing on the obstacle top; feet more than 0.55 m apart at the landing (giant step). CLEAN otherwise.
- Stairs down BAD: under 75 % of the sole on the tread, heel within 3 cm of the nosing or past it, or nosing contact.
- Stairs up BAD: under 80 % of the sole on the tread, or a strike on the riser / nosing in that swing. NOT toe distance to the next
  riser (the X2 foot is 0.22 m, treads are 0.24-0.25 m: a good landing always has the toe near the riser).
- The grade attaches to three footholds: the crossing foot's stance before the obstacle, its landing, and the other foot's stance
  during the swing.

Code (on the shared filesystem, `T=/mnt/filesystem-g4/tracks/acp`): `$T/runs/pqv3_1gpu/code_snapshot/` = the current version
(code_pqv2 + `acp/pq3.py` with every switch + edits in `planner.py`, `env.py`, `zones.py`, `approach_terms.py`, `pool.py`,
`train.py`). Flags: `ACP_PQ3_FHW=1` turns the marks into planner weights; `ACP_PQ3_LOG=1` logs them only.

FIX FIRST: that snapshot crashed on the first simulator step at `acp/zones.py:869` (`P[gi, [1, 0], :2]`, shapes do not broadcast).
The fix (`pg_ = P[gi, :2, :2]; pg_.flip(1)`) is in `$T/runs/pqv3_1gpu/code_snapshot` per the agent's report and also in
`$T/runs/pqv4_prep/code_pqv4/acp/zones.py`; verify which copy has it before running. Test that catches it:
`$T/runs/pqv3_1gpu/code_snapshot/tests/pq3_sim_smoke.sh` (64 envs, CPU, runs a real simulator step; 15/15 on the fixed code).

### Part B - bad steps are not taught (small change to Part A's weights)

Use the marks as planner target weights with the simplest values: BAD step -> weight 0 (not taught), every other step -> weight 1
(as today). Set `ACP_PQ3_W_BAD=0` and `ACP_PQ3_W_GOOD=1` (pqv3 defaults were 0.1 / 2.0; the user asked for "not taught", not
"taught extra"). Walks still enter the planner only if they succeed (falls are rare; no change there).

Do NOT turn on with Part B: the stance band (`ACP_PQ3_BAND`), the swing-height reward (`ACP_PQ3_CLEAR`), the bump multiplier
(`ACP_PQ3_BUMP`, user: "keep it off"). Those change the tracker or the score; Part B changes only what the planner imitates.

Expected effect: among stance footholds before a crossing, the close ones (0-4 cm) lose 40-55 % of their training weight, the 7-15
cm ones 8-16 %. The planner should drift back from the faces over a few rotations.

### Part C - try another contact point at a bad spot (new code, after B is seen working)

Part B removes the wrong answer; Part C looks for a better one. Today the planner sends exactly one contact point per foot (the top
of 187 grid points, `decode` in `acp/planner.py`, `ACP_DECODE_K=1`), no randomness, so robots at the same spot all get the same
step. Its top choice holds only about 11 % of its score, so close alternatives exist.

- Remember bad spots: when a step is marked BAD, store (route id, stance xy in the route frame, iteration) in a small per-route list
  (keep the last few hundred iterations).
- When a robot on that route is within ~0.3 m of a stored bad spot, with probability P (start 0.3) send it the planner's
  second-best candidate for that foot instead of the top one (pick rank 2, or sample among ranks 2-3).
- No rewinding: about 20 robots walk each route per batch, so the retry comes on a later visit.
- The alternative step is marked by Part A like any other. If clean, Part B teaches it; if bad, it is not taught.
- Log every substituted step with its rank and outcome, so we can see whether alternatives come out cleaner than the step they
  replaced (that is the test of Part C).

Open point to check while building: `decode` runs on all robots at once; the substitution must be a per-robot override of the chosen
index after `logp.topk`, not a change to the planner.

### Not in this plan

Quicker planner-tracker loop (labels per step instead of at the end of the walk) and removing the pool were discussed and left out:
they change how fast the planner hears, not what it hears. Revisit only if B and C work but too slowly.

## 4. Metrics that decide (quality, not falls)

Success must hold (about 0.65-0.70 in training, 40-48 of 50 on the official course). The numbers that must move:

| Metric | Now (s3_ft1 ~31,000) | Should |
|---|---|---|
| Planned toe-to-face before a 4x4 crossing, worst 10 % (`TAIL/walk_plan_toe_gap_p10`) | ~2.5 cm | rise |
| Share of crossings with toe on the face | ~0.25-0.40 depending on stance | fall |
| Swing clearance over the top edge, worst 10 % (`zone/margin_toe_p10`) | -7.5 cm (toe below the top) | rise above 0 |
| Face contacts per handed walk (`HANDED/contacts_per_walk`) | ~2.2-2.4 | fall |
| Stairs down unsafe share (new rule) | not yet measured | fall |
| Official course and routes: side hits per run, runs with no obstacle contact, stumble penalty (routes 3.84 at 31,000) | read the 31,000 score files under `eval/out/ft1_watch/` first | fall / rise / fall |

Add for this feature: share of planner targets marked BAD by planned stance bin (0-2, 2-4, 4-7, 7-10, 10-15, 15-20, 20+ cm) and,
for Part C, alternative steps: count, share clean vs the share clean of the replaced top choice at the same spots.

Verify each new metric against the raw simulator state on a few cases before trusting it (user rule: "if metrics are not accurate,
our results will fall apart"). Earlier errors to avoid: comparing the planned ankle point with the executed toe; reading running
means as per-window values; counters that count candidates replacing candidates.

## 5. Build and test steps

1. Copy `$T/runs/pqv3_1gpu/code_snapshot` to a new folder `code_smpf` (step-marked planner feedback). Confirm the zones.py:869 fix.
2. Part B: set the two weight flags; add a unit test that a BAD-marked target gets weight 0 and an ungraded one weight 1.
3. Run all CPU unit tests with `env -u ACP_GOAL_FAM_W` (the family-weight flag breaks tests on synthetic data), the simulator
   smoke `pq3_sim_smoke.sh`, and `acp.pad_routes_test` (it checks that `planner.py` / `env.py` with their marked blocks stripped
   equal the previous file: keep edits inside `# POOL>` blocks).
4. Realism gate (solid, riser_reach, seen_phys, sim_realism: 0, no override).
5. Run (section 6). Watch the first 50 iterations for tracebacks.
6. After about 500 iterations, report the section 4 metrics. If they move and success holds, show the user; Part C only after that,
   with the user's word.

## 6. Where to run

- Single node "acp" (1x RTX PRO 6000): `bash agentic/scripts/node_addr.sh acp`, login robogym, no sudo needed for files under
  `$T/runs`. Python `~/acp_env`. Template launcher: `$T/runs/pqv3_1gpu/run.sh` (12,000 envs, goal families = the two 4x4 families
  and the five stair families, from a checkpoint, planner archive empty) and `export_watch.sh` (exports deploy pairs).
- 8-GPU node "acp8": stopped by the user on 2026-12-01 ~23:42 UTC. If restarted, its address changes: `agentic/scripts/set_node_ip.sh
  acp8`. On acp8 the run user is uid 1001; agents were refused `sudo setpriv` to it, so the coordinator or the user runs the switch.
- One GPU job per node. Never `pkill -f`. Long jobs detached (tmux / systemd-run) with a status file.

Start checkpoint: `ckpt_031000.pt` (end of s3_ft1). Copies: `$T/runs/s3_ft1/`, `$T/backups/s3_ft1_20261201/ckpt/` (all 36
checkpoint files + sha256), desktop `~/acp_backups/s3_ft1_20261201/ckpt/ckpt_031000.pt` with its exported pair. Baseline scores of
31,000: official course 40/50 full run, routes 264/300 (penalty 3.84), old course 36/50.

Run settings to keep from s3_ft1 (`$T/runs/finetune_ft1/flags_pqv2.env`): LR cap 2.5e-5 and the other fine-tune limits, archive
share 0.2, data v5z (`cfg/ft_s3_df.json`).

## 7. Desktop tooling to repoint

These desktop services still poll acp8 and idle while it is off: `eval-ft1-watch` (scorer, `eval/out/ft1_watch/watch4.sh`; pinned
solid code via `ACP_TOOLS_DIR`), `acp-tb-ft1-sync` and `acp-tb-ft1-tail` (TensorBoard runs; links page http://192.168.1.222:6007/,
generator `models/acp/code/ops/tb/tb_links.py`). For a single-node run, point them at the new run dir and exported pairs.

## 8. State and history

- `agentic/state/acp.md`, last sections: "pqv3 build brief" and "pqv3 single-GPU run, HOW TO RESUME".
- `docs/EXPERIMENTS_4X4_LIFT.md`, section "2026-12-01 What changed during the fine-tune s3_ft1".
- `agentic/docs/USER_RULES.md`, entries of 2026-12-01 and 2026-12-02.
- Nothing from 2026-12-01 is committed; commits only on the user's word.
