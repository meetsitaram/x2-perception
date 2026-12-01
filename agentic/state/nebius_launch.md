# Nebius fresh-run launch: parallel work and file ownership (2026-11-30 late)

User: "Do all including the planner pool redesign - run with parallel agents. It's been more than 8 hrs and we are not yet ready for the run."
Plan of record: docs/EXPERIMENTS_4X4_LIFT.md ("What next3 contains vs what the Nebius fresh run will contain", items 1-6),
docs/PLANNER_POOL_DESIGN.md, agentic/docs/USER_RULES.md (2026-11-30 late), ops flags: models/acp/code/ops/nebius_flags.env.

File ownership (only the owner edits these; others read):
- POOL agent: models/acp/code/acp/planner.py, the replay construction in acp/train.py, env.py blocks marked `# POOL>` ... `# <POOL`.
- STRIKE+PAD agent: acp/zones.py strike ranges, config/sim_realism.yaml strike section, deploy/hiking/sim/bridge_run.py strike,
  acp/pad_routes.py and env.py blocks marked `# PAD>` ... `# <PAD`.
- LAUNCH agent: models/acp/code/ops/* (new fresh-run launchers / flags / stage configs), data cfgs for stages 1-2, deploy compatibility
  notes, node address updates in scripts; edits nebius_flags.env LAST, merging the other agents' switches.
- EVAL agent: eval/ outputs only (baseline scoring), desktop GPU until the smoke test needs it.
- COMMIT agent: git only (scrub, commit, push); no code edits except removing addresses / logins from files.
Everyone: one GPU job per machine; never pkill -f / pgrep -f; no robot, no G1 run; the 8-GPU node is started only by the coordinator.

Status lines (append): <time> <agent> <what>
