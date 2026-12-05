#!/bin/bash
# stage the v3 files on the shared FS (new names only; never overwrite). Marker STAGE_FS.DONE / STAGE_FS.FAILED
set -u
O=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3_stairs_20261205; F=$O/build/final
C=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/agentic/config/nodes.local.json
U=$(python3 -c "import json;print(json.load(open('$C'))['ssh_user'])"); K=$(python3 -c "import json,os;print(os.path.expanduser(json.load(open('$C'))['ssh_key']))"); H=$(python3 -c "import json;print(json.load(open('$C'))['nodes']['acp2'])")
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes"; D=/mnt/filesystem-g4/tracks/acp/data
rm -f $O/STAGE_FS.*
cp -p $HOME/acp_gate_mirror/data_v3s/goals/goal_tiles_v5zb_app_rs_v3.json.objaudit_s3_ws768_*.json $F/
cmp -s $F/goal_tiles_v5zb_app_rs_v3.json $HOME/acp_gate_mirror/data_v3s/goals/goal_tiles_v5zb_app_rs_v3.json || { echo "goal differs from gated copy" > $O/STAGE_FS.FAILED; exit 1; }
timeout 120 $SSH $U@$H "ls $D/goals/goal_tiles_v5zb_app_rs_v3.json $D/clips/hmap_ext_v5zb_app_v3_40mm.npz $D/cfg/ft_s3_df_v5zb_app_rs_v3.json 2>/dev/null" | grep -q . && { echo "exists on FS: not overwritten" > $O/STAGE_FS.FAILED; exit 1; }
R="timeout 900 rsync -a -e \"$SSH\""
eval $R $F/goal_tiles_v5zb_app_rs_v3.json $F/goal_tiles_v5zb_app_rs_v3.json.app_solid_audit.json $F/goal_tiles_v5zb_app_rs_v3.json.objaudit_s3_ws768_*.json $U@$H:$D/goals/ || { echo rsync goals > $O/STAGE_FS.FAILED; exit 1; }
eval $R $F/hmap_ext_v5zb_app_v3_40mm.npz $F/hmap_ext_v5zb_app_v3_phys_40mm.npz $U@$H:$D/clips/ || { echo rsync clips > $O/STAGE_FS.FAILED; exit 1; }
eval $R $F/ft_s3_df_v5zb_app_rs_v3.json $U@$H:$D/cfg/ || { echo rsync cfg > $O/STAGE_FS.FAILED; exit 1; }
timeout 120 $SSH $U@$H "mkdir -p $D/terrains_v3_train" && eval $R $O/terrain_train/nosed_stairs.npz $O/terrain_train/nosed_stairs.json $U@$H:$D/terrains_v3_train/ || { echo rsync terrains > $O/STAGE_FS.FAILED; exit 1; }
timeout 300 $SSH $U@$H "cd $D && sha256sum goals/goal_tiles_v5zb_app_rs_v3.json goals/goal_tiles_v5zb_app_rs_v3.json.app_solid_audit.json goals/goal_tiles_v5zb_app_rs_v3.json.objaudit_s3_ws768_* clips/hmap_ext_v5zb_app_v3_40mm.npz clips/hmap_ext_v5zb_app_v3_phys_40mm.npz cfg/ft_s3_df_v5zb_app_rs_v3.json terrains_v3_train/nosed_stairs.npz terrains_v3_train/nosed_stairs.json" > $O/STAGED_SHA256.txt
(cd $F && sha256sum goal_tiles_v5zb_app_rs_v3.json hmap_ext_v5zb_app_v3_40mm.npz hmap_ext_v5zb_app_v3_phys_40mm.npz ft_s3_df_v5zb_app_rs_v3.json) | awk '{print $1}' > $O/local_sha.txt
for h in $(cat $O/local_sha.txt); do grep -q $h $O/STAGED_SHA256.txt || { echo "hash mismatch $h" > $O/STAGE_FS.FAILED; exit 1; }; done
touch $O/STAGE_FS.DONE
