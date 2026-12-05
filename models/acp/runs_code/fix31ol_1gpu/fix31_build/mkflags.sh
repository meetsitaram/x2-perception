#!/bin/bash
# builds fix31_1gpu/flags_fix31.env (2026-12-02)
B=/mnt/filesystem-g4/tracks/acp/runs; N=$B/fix31_1gpu
GF=$(grep "^ACP_GOAL_FAM_W=stairs_up" $B/smpf_1gpu/flags_r10.env)
{ cat $B/finetune_ft1/flags_pqv2.env; cat <<EOF
# ===== fix31_1gpu (2026-12-02; user: "restart from the 31,000 baseline with the fixes"). Built from finetune_ft1/flags_pqv2.env (the flags that
# trained s3_ft1 ckpt_031000) + the lines below, which override the ones above. Code: fix31_1gpu/code (smpf_1gpu/code + ontop + stairland + fix31 patches).
# Fine-tune limits = smpf r10 balanced (user decision 2026-12-02): LR cap 1e-4, planner LR 1e-4, KL 0.02, entropy 0.003, PPO clip default 0.2
# (ACP_FT_CLIP empty), anchor KL off. Std ceiling: ACP_FT_STD_CAP=1 caps at the start weights per-joint std (31,000: mean 0.221);
# ACP_FT_STD_MULT=1.6 raises that ceiling to 1.6 x per joint (mean 0.354; fix31 train.py patch, unset = cap at 1.0 x).
ACP_FT_KL=0.02 ACP_FT_ENT=0.003 ACP_FT_LR_MAX=1e-4 ACP_FT_PLR0=1e-4 ACP_FT_CLIP= ACP_FT_ANCHOR_W=0 ACP_FT_ANCHOR_CKPT=
ACP_FT_STD_CAP=1 ACP_FT_STD_MULT=1.6
# goal families as smpf: the two 4x4 families and the five stair families at 1, every other goal family 0
$GF
ACP_POOL_WALKLOG=$N/walks.jsonl ACP_POOL_PROBE_K=16 ACP_POOL_PROBE_DIR=$N/probe
# step marks (pqv3/smpf Part B): needed by TOP_OK (edge landing = BAD weight 0) and by stair_land (hit in the swing). Weight 0 only for
# the stance-tied clauses. Off (did not help on their own; fewer moving parts): stance band, reference marks, close rule, Part C, clearance reward, bump.
ACP_PQ3_FHW=1 ACP_PQ3_LOG=1 ACP_PQ3_W_BAD=0 ACP_PQ3_W_GOOD=1 ACP_PQ3_W0_CLAUSES=stance ACP_PQ3_IT0=31000 ACP_PQ_GIANT_M=0.55 ACP_PQ3_SUP_DOWN=0.75
ACP_PQ3_BAND=0 ACP_PQ3_REF_MARKS=0 ACP_PQ3_CLOSE_W0=0 ACP_PQ3_ALT=0 ACP_PQ3_CLEAR=0 ACP_PQ3_BUMP=1.0
# Planner-side distance rules aligned with the 2 cm limit (coordinator 2026-12-02): BAND_M 0.05 -> 0.02 for both the walk-score stance fault
# (ACP_PQ3_BAND=1; with BAND off the walk score faulted every lift-off < 15 cm, zones.py pq_step 9) and the close-stance rule (lift-off < 2 cm
# -> planner weight 0, ACP_PQ3_CLOSE_W0=1). Flags only (BAND_M is already a flag). Strike / graze / trip / toe-on-face marks unchanged.
ACP_PQ3_BAND=1 ACP_PQ3_CLOSE_W0=1 ACP_PQ3_BAND_M=0.02
# Fix A as a PREFERENCE (user 2026-12-02: "a step over the beam is cleaner than stepping on it"): planner weight 1 clean step-over,
# 0.5 stable top landing, 0.25 edge top landing, 0 strike / graze / trip / toe on face / giant (TOP_OK + TOP_W); tracker: +12 per clean
# step-over (progress-latched, approach term step_over), -4 per edge landing on a top (top_edge), stable top 0.
ACP_PQ3_TOP_OK=1 ACP_PQ3_TOP_W=0.5,0.25 ACP_FIX_STEP_OVER_W=12 ACP_FIX_STEP_OVER_DMIN=0.2 ACP_FIX_TOP_EDGE_W=4
# Near-face limits (user 2026-12-02: "the closer from object, the better reward as long as it is not within 2 cm"): stance / planned
# near-face penalty only inside 2 cm; lift-off reward 0 at <= 2 cm, full at 3 cm, linear down to 0 at 30 cm; stance-gap rate = lift-offs
# within 2 cm, target 0.05 band 0.02 (was 0.20 / 0.05 for 15 cm). Lift-off-bin strike metrics on (liftbin/*, watched).
ACP_AT_D_STANCE=0.02 ACP_AT_D_PLAN=0.02 ACP_AT_LIFT_NEAR=0.02,0.03,0.30 ACP_AT_GAP_TARGET=0.05,0.02 ACP_FIX_LIFTBIN=1
# Fix B (stairs up). User 2026-12-02: "Once we are at 2cm threshold, it applies even to stairs": stair mask OFF (code kept behind
# ACP_FIX_STAIR_MASK); the 2 cm stance / plan rules and the reshaped lift-off reward apply on risers too. stair_land up only ON:
# 8 per settled landing on a new tread at support >= 90 % (0 at <= 80 %, 0 after a strike / graze / trip in that swing), ramped over 250 its from 31,000
ACP_FIX_STAIR_MASK=0 ACP_PQ3_STAIR_LAND=1 ACP_PQ3_STAIR_LAND_UP_ONLY=1 ACP_PQ3_STAIR_LAND_W=8
# fix31r (2026-12-02): this run's config/sim_realism.yaml now describes the ring run (strike perturbation off, training ring pad
# 2 cm). This earlier set keeps the perturbation and the true ring, stated as overrides (printed in red, recorded by the gate).
SIM_REALISM_OVERRIDE=training_enabled=true,training_release=true,training_ring_r_m=0.015,training_beyond_outline_m=0
EOF
} > $N/flags_fix31.env
( set -a; . <(grep -v "^#" $N/flags_fix31.env); set +a; env | grep -E "^ACP_FT|^ACP_PQ3_TOP|^ACP_FIX|^ACP_GOAL_FAM|^ACP_PQ3_STAIR" | sort )
