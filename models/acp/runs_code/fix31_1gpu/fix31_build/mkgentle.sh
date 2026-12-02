N=/mnt/filesystem-g4/tracks/acp/runs/fix31_1gpu
{ cat $N/flags_fix31.env; cat <<'X'
# ===== flags_fix31_gentle.env (2026-12-02): the watcher's ONE automatic fallback. Same fixes; fine-tune limits back to the s3_ft1 gentle values
# that trained 31,000 (KL 0.004, clip 0.1, entropy 0.001, LR cap 2.5e-5, planner LR 2.5e-5, std capped at the start std x 1.0); anchor KL stays off.
ACP_FT_KL=0.004 ACP_FT_CLIP=0.1 ACP_FT_ENT=0.001 ACP_FT_LR_MAX=2.5e-5 ACP_FT_PLR0=2.5e-5 ACP_FT_STD_CAP=1 ACP_FT_STD_MULT=
X
} > $N/flags_fix31_gentle.env
