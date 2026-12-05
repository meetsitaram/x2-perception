#!/bin/bash
# builds fix31_1gpu/flags_fix31_ring.env and flags_fix31_ring_gentle.env (2026-12-02; user: "switch the build to the simple padded-ring
# design - yes switch to ring design and let's turn off the perturbation as well for this run"). Base = flags_fix31.env (mkflags.sh);
# the block below overrides it. Code: patch_fix31r.py (ACP_RING_PAD, ACP_RING_FACE_ALL) on top of the fix31 / fix31b patches.
N=/mnt/filesystem-g4/tracks/acp/runs/fix31_1gpu
{ grep -v "^SIM_REALISM_OVERRIDE=" $N/flags_fix31.env; cat <<'X'
# ===== flags_fix31_ring.env (2026-12-02): padded foot ring, face contact as the only proximity rule, no strike perturbation.
# Padded ring (TRAINING ONLY; config/sim_realism.yaml foot_ring_pad, stated and checked by the realism gate): r 2.0 cm spheres centred
# on the foot outline at 3.0 cm above the sole = 2 cm beyond the outline, bottom 1.0 cm above the sole; props + tile_walls only.
# Face contact charges the horizontal force on ALL ring spheres (toe, heel, side) over 20 N, no toe-near-face gate (ACP_RING_FACE_ALL).
ACP_RING_PAD=1 ACP_RING_FACE_ALL=1
# strike perturbation OFF for this run (config strike_perturbation training_enabled / training_release false in this run's config);
# ACP_STRIKE_RELEASE only acts inside the perturbation (zones._apply_pert), so it goes off with it
ACP_STRIKE_PERT=0 ACP_STRIKE_RELEASE=0
# OFF: stance_near_face, planned_near_face, liftoff_distance (weight 0; the stance-gap multiplier scales stance_near_face, so it acts
# on nothing), clean step-over bonus, edge-top penalty, swing_clear. Planner: top landings full weight (TOP_OK off = code 3, weight 1),
# close-stance and band distance rules off; strike / graze / trip / toe-on-face / giant stay weight 0 (W0_CLAUSES stance).
ACP_APPROACH_W='{"stance_near_face":0,"planned_near_face":0,"liftoff_distance":0}'
ACP_FIX_STEP_OVER_W=0 ACP_FIX_TOP_EDGE_W=0 ACP_PQ3_TOP_OK=0 ACP_PQ3_TOP_W= ACP_PQ3_CLEAR=0
ACP_PQ3_BAND=0 ACP_PQ3_CLOSE_W0=0
# stair_land fix (fix31 smoke 2026-12-02: up-only stair_land paid back steps UP on stairs_down routes): a settled up-landing pays only
# when the touchdown is >= 5 cm ahead of the foot's lift-off along the walking direction
ACP_FIX_STAIR_LAND_FWD=1
# kept from flags_fix31.env: face_contact_any_phase, clearance, pace_near_obstacle, stall / in-place, descent terms, stair_land up-only 8,
# giant-step rule, r10 limits + std ceiling 1.6 x, step marks (FHW / LOG), lift-off-bin metrics (ACP_FIX_LIFTBIN), goal families 2 x 4x4 + 5 stairs
X
} > $N/flags_fix31_ring.env
{ cat $N/flags_fix31_ring.env; cat <<'X'
# ===== flags_fix31_ring_gentle.env (2026-12-02): the watcher's ONE automatic fallback for the ring run. Same ring set; fine-tune limits
# back to the s3_ft1 gentle values that trained 31,000 (KL 0.004, clip 0.1, entropy 0.001, LR cap 2.5e-5, planner LR 2.5e-5, std cap x 1.0).
ACP_FT_KL=0.004 ACP_FT_CLIP=0.1 ACP_FT_ENT=0.001 ACP_FT_LR_MAX=2.5e-5 ACP_FT_PLR0=2.5e-5 ACP_FT_STD_CAP=1 ACP_FT_STD_MULT=
X
} > $N/flags_fix31_ring_gentle.env
( set -a; . <(grep -v "^#" $N/flags_fix31_ring.env); set +a; env | grep -E "^ACP_RING|^ACP_STRIKE|^ACP_APPROACH_W|^ACP_FIX_STEP|^ACP_FIX_TOP|^ACP_PQ3_(TOP|BAND|CLOSE|CLEAR)|^SIM_REALISM" | sort )
