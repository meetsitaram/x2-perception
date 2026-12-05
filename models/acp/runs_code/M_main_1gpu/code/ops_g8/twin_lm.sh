#!/usr/bin/env bash
# Training A/B for late maps (2026-11-30, user: "we need to find out and confirm if late maps improve or not"): when s3_v6z4 has been
# switched to data v5s, start its exact twin s3_v6z4_lm on GPU 5 (s3_z4_dsz2 stops there): same checkpoint (s3_v6z4's latest at the
# switch), zone_state.json, zone_ctrl.txt, frozen code, settings and seed; the ONLY difference ACP_MAP_DELAY=1 (both maps 60-120 ms
# late). Both fixed in runs.txt (no selection).      sudo bash twin_lm.sh
set -u
T=/mnt/filesystem-g4/tracks/acp; R=$T/runs; S=$R/s3_v6z4; N=$R/s3_v6z4_lm; U="setpriv --reuid=1001 --regid=1001 --clear-groups env HOME=/opt/acp_home"
until grep -q "DATA | s3_v6z4 restarted" $R/pbt_log.md; do sleep 30; done
$U touch $R/s3_z4_dsz2/STOP
for i in $(seq 1 90); do systemctl is-active --quiet acp-s3_z4_dsz2 || break; sleep 5; done
$U mkdir -p $N
CK=$(ls $S/ckpt_*.pt | sort | tail -1)
$U cp -p $CK $N/latest.pt; $U cp -p $S/forked_from_*.pt $N/; $U cp -p $S/zone_state.json $S/zone_ctrl.txt $S/code_hash.txt $N/; $U cp -a $S/code_frozen $N/code_frozen
source <(sed 's/^/export /' $S/profile.env)
cd /tmp && GPU=5 RUN_NAME=s3_v6z4_lm FAMW="$FAMW" PROFILE_ENV="$PROFILE_ENV ACP_MAP_DELAY=1" SEED=$SEED DATA_CFG=$DATA_CFG \
  LABEL="TEST: exact twin of s3_v6z4 from $(basename $CK) with late maps (ACP_MAP_DELAY=1) as the only difference" \
  bash $T/ops_g8/run_g8.sh $T/runs/s3_v6f/ckpt_034500.pt 3000 > /tmp/twin_lm.out 2>&1
$U sed -i "s/^5 s3_z4_dsz2.*/5 s3_v6z4_lm fixed data=v5s twin=s3_v6z4 (late maps the only difference)/; s/^0 s3_v6z4 fixed data=v5s.*/0 s3_v6z4 fixed data=v5s twin=s3_v6z4_lm/" $T/ops_g8/runs.txt
printf '| %s | NEW | GPU5: s3_z4_dsz2 stopped; s3_v6z4_lm started from s3_v6z4 %s (zone state, code, settings, seed the same; + ACP_MAP_DELAY=1 only); both fixed | %s |\n' "$(date -u +'%Y-%m-%d %H:%M UTC')" "$(basename $CK)" "$(tail -1 /tmp/twin_lm.out)" | $U tee -a $R/pbt_log.md > /dev/null
