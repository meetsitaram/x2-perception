# ops_g8: the 8-GPU node (2026-11-30)

Copies of the node-side scripts in /mnt/filesystem-g4/tracks/acp/ops_g8/ (the node runs those; this folder keeps them in the repo).
- run_g8.sh: one run per GPU as a systemd service (16 CPUs on the GPU's socket, NUMA-bound, 160 GB cap, uid 1001), frozen code per run.
- supervise_g8_frozen.sh: supervisor running the trainer from <run>/code_frozen; gives up after more than 2 restarts in an hour.
- export_g8.sh: export loop (CPU only, in acp-aux.slice).
- watch_g8.py: watchdog (runs/pbt_status.txt every 2 min, ALERT lines) and population selection / refill (runs/pbt_log.md).
- eval_g8.sh, score_g8.sh, card_g8.py: scoring scheduler, chunked score job (perfect maps, fine_y1 and fine_w3 in the loop), scorecard.
- route_eval.py: probe_routes_perfect.py with ROUTE_ADAPTER and a 64 GB worker cap; routes_plan_4x4_stairs.json: the 126-route subset.
- memcap.py: the eval kit's eval/memcap.py with the cap from MEMCAP_GB (torch cu128 deadlocks MuJoCo compile under the 6 GB cap).
- runs.txt: GPU -> run (G0 fixed reference).
- fresh_run.sh + fresh/ (2026-11-30 late, LAUNCH agent): the Nebius fresh run from random weights, stage 1 -> 2 -> 3 as one 8-rank
  data-parallel run (prepare / smoke / start / status / stop; stage chain, cfgs, gate, export loop, deploy compat test): fresh/README.md.
