#!/bin/bash
# builds flags_fix31_ring_ol.env (2026-12-03; user: "add the mild overlift penalty - add it and restart"; restart point "Use 31,000"):
# flags_fix31_ring.env unchanged + the overlift block (patch_fix31ol.py, acp/overlift.py). Nothing else changes.
N=/mnt/filesystem-g4/tracks/acp/runs/fix31_1gpu
{ cat $N/flags_fix31_ring.env; cat <<'Y'
# ===== flags_fix31_ring_ol.env (2026-12-03): overlift penalty (acp/overlift.py). Per swing, per foot: peak of the TRUE sole's lowest point
# above the reference surface (lift-off foothold, terrain under the sole, 0.25 m lookahead capped at the planned landing, look-back to the
# lift-off; height field + solid boxes); cost W x Huber(peak - 0.10 m), 10 cm excess = W = 3 (5 / 10 / 15 / 20 cm: 1 / 3 / 5 / 7), paid at
# the touchdown (EVENT term "overlift"). Metrics overlift/* (true sole).
ACP_OVERLIFT=1 ACP_OVERLIFT_W=3.0 ACP_OVERLIFT_M=0.10
Y
} > $N/flags_fix31_ring_ol.env
