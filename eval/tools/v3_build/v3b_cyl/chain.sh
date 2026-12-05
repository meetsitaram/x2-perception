#!/bin/bash
# waits for stage 2b, stages on the FS, runs restart_v3.sh DRY=1 on acp2 (output -> dry_run.txt, login scrubbed). Marker CHAIN.DONE / CHAIN.FAILED
O=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3b_cyl_20261205
C=/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/agentic/config/nodes.local.json
rm -f $O/CHAIN.*
for i in $(seq 1 1440); do [ -f $O/STAGE2B.DONE ] || [ -f $O/STAGE2B.FAILED ] && break; sleep 10; done
[ -f $O/STAGE2B.DONE ] || { echo "stage2b not done" > $O/CHAIN.FAILED; exit 1; }
bash $O/tools/stage_fs_v3b.sh; [ -f $O/STAGE_FS_V3B.DONE ] || { echo "stage_fs: $(cat $O/STAGE_FS_V3B.FAILED)" > $O/CHAIN.FAILED; exit 1; }
U=$(python3 -c "import json;print(json.load(open('$C'))['ssh_user'])"); K=$(python3 -c "import json,os;print(os.path.expanduser(json.load(open('$C'))['ssh_key']))"); H=$(python3 -c "import json;print(json.load(open('$C'))['nodes']['acp2'])")
timeout 300 ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes $U@$H "DRY=1 bash /mnt/filesystem-g4/tracks/acp/dev/m_main_1gpu/restart_v3.sh; echo RC \$?" 2>&1 \
  | sed -e "s#/home/$U#\$HOME#g" -e "s#$U#<user>#g" -e "s#$H#<node>#g" > $O/dry_run.txt
touch $O/CHAIN.DONE
