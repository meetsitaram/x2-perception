#!/bin/bash
# stage the v3b files on the shared FS (new names only; never overwrite; the v3 files stay). The phys raster is byte-identical to v3
# (hmap_ext_v5zb_app_v3_phys_40mm.npz, already staged): checked, not copied. Also puts tools/restart_v3.sh (hashes filled in) at
# dev/m_main_1gpu/restart_v3.sh. Marker STAGE_FS_V3B.DONE / STAGE_FS_V3B.FAILED
set -u
O=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3b_cyl_20261205; F=$O/build/final
C=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/agentic/config/nodes.local.json
U=$(python3 -c "import json;print(json.load(open('$C'))['ssh_user'])"); K=$(python3 -c "import json,os;print(os.path.expanduser(json.load(open('$C'))['ssh_key']))"); H=$(python3 -c "import json;print(json.load(open('$C'))['nodes']['acp2'])")
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes"; D=/mnt/filesystem-g4/tracks/acp/data
GOAL=goal_tiles_v5zb_app_rs_v3b.json; SCAN=hmap_ext_v5zb_app_v3b_40mm.npz; PHYS=hmap_ext_v5zb_app_v3_phys_40mm.npz; CFG=ft_s3_df_v5zb_app_rs_v3b.json
fail(){ echo "$*" > $O/STAGE_FS_V3B.FAILED; exit 1; }
rm -f $O/STAGE_FS_V3B.*
[ -f $O/STAGE2B.DONE ] || fail "stage 2b not done"
cmp -s $F/$GOAL $HOME/acp_gate_mirror/data_v3b/goals/$GOAL || fail "goal differs from gated copy"
OBJ=$(cd $F && ls $GOAL.objaudit_s3_ws768_*.json | head -1); [ -n "$OBJ" ] || fail "no objaudit cache"
timeout 120 $SSH $U@$H "ls $D/goals/$GOAL $D/clips/$SCAN $D/cfg/$CFG 2>/dev/null" | grep -q . && fail "exists on FS: not overwritten"
timeout 120 $SSH $U@$H "sha256sum $D/clips/$PHYS" | grep -q "^$(sha256sum $F/$PHYS | cut -c1-64)" || fail "phys on FS differs"
R="timeout 900 rsync -a -e \"$SSH\""
eval $R $F/$GOAL $F/$GOAL.app_solid_audit.json $F/$OBJ $U@$H:$D/goals/ || fail "rsync goals"
eval $R $F/$SCAN $U@$H:$D/clips/ || fail "rsync clips"
eval $R $F/$CFG $U@$H:$D/cfg/ || fail "rsync cfg"
h(){ sha256sum $F/$1 | cut -c1-16; }
sed -e "s/@H_CFG@/$(h $CFG)/" -e "s/@H_GOAL@/$(h $GOAL)/" -e "s/@H_SCAN@/$(h $SCAN)/" -e "s/@H_STAMP@/$(h $GOAL.app_solid_audit.json)/" -e "s/@H_OBJ@/$(h $OBJ)/" \
  $O/tools/restart_v3.sh > $O/restart_v3.sh
grep -q "@H_" $O/restart_v3.sh && fail "restart_v3.sh placeholders left"
timeout 120 $SSH $U@$H "ls /mnt/filesystem-g4/tracks/acp/dev/m_main_1gpu/restart_v3.sh 2>/dev/null" | grep -q . && fail "restart_v3.sh exists on FS: not overwritten"
eval $R $O/restart_v3.sh $U@$H:/mnt/filesystem-g4/tracks/acp/dev/m_main_1gpu/restart_v3.sh || fail "rsync restart"
timeout 300 $SSH $U@$H "cd $D && sha256sum goals/$GOAL goals/$GOAL.app_solid_audit.json goals/$OBJ clips/$SCAN clips/$PHYS cfg/$CFG /mnt/filesystem-g4/tracks/acp/dev/m_main_1gpu/restart_v3.sh" \
  | sed "s#/mnt/filesystem-g4/tracks/acp/##" > $O/STAGED_SHA256.txt || fail "remote sha"
for f in $GOAL $GOAL.app_solid_audit.json $OBJ $SCAN $PHYS $CFG; do grep -q "$(sha256sum $F/$f | cut -c1-64)" $O/STAGED_SHA256.txt || fail "hash mismatch $f"; done
grep -q "$(sha256sum $O/restart_v3.sh | cut -c1-64)" $O/STAGED_SHA256.txt || fail "hash mismatch restart_v3.sh"
touch $O/STAGE_FS_V3B.DONE
