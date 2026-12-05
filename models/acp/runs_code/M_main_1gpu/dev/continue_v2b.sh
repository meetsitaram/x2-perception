#!/bin/bash
# M_main_1gpu past 36,000 to 37,000 on the lip-free apparatus tiles (user, 2026-12-04 ~2:25 pm PT: "continue on v2 to 38,000 until v3 is staged (coordinator decision, user away)"). Same folder, same
# recipe and flags; only --data (ft_s3_df_v5zb_app_rs_v2.json: hmap / hmap_phys / goal file names) and --iters change. Waits for the
# trainer to exit at 36,000 by itself (no kill), then resumes from latest.pt in tmux M_main_train3.  DRY=1: build and show, do not wait/launch.
set -u
B=/mnt/filesystem-g4/tracks/acp; T=$B/runs/M_main_1gpu; V2=ft_s3_df_v5zb_app_rs_v2.json; END=${END:-38000}; DRY=${DRY:-0}
log(){ echo "$(date -u +%FT%TZ) $*"; [ "$DRY" = 1 ] || echo "$(date -u +%FT%TZ) $*" >> $T/progress.log; }
sha256sum $B/data/cfg/$V2 | grep -q "^e60d1336" || { log "continue_v2 refused: cfg v2 sha"; exit 7; }
sha256sum $B/data/goals/goal_tiles_v5zb_app_rs_v2.json | grep -q "^d2bda47e" || { log "continue_v2 refused: goal v2 sha"; exit 7; }
sha256sum $B/data/clips/hmap_ext_v5zb_app_v2_40mm.npz | grep -q "^4d37c601" || { log "continue_v2 refused: hmap v2 sha"; exit 7; }
sha256sum $B/data/clips/hmap_ext_v5zb_app_v2_phys_40mm.npz | grep -q "^d984ed9c" || { log "continue_v2 refused: phys v2 sha"; exit 7; }
cp -n $B/data/cfg/$V2 $T/cfg/$V2
[ -f $T/cfg/labels_$V2.pt ] || cp $T/cfg/labels_ft_s3_df_v5zb_app_rs.json.pt $T/cfg/labels_$V2.pt     # same reference sets, only tiles differ
sed -e "s#--data [^ ]*#--data $T/cfg/$V2#" -e "s#--iters [0-9]*#--iters $END#" $T/train_args.txt > $T/train_args_v2b.txt
sed -e "s#cfg/ft_s3_df_v5zb_app_rs.json#cfg/$V2#" -e "s#train -> 36000#train -> $END (v2 tiles)#" -e "s#train_args.txt#train_args_v2b.txt#" \
    -e "s#^\# M_main_1gpu: continuation#\# run_v2b.sh (2026-12-04): run.sh with the v2 cfg and --iters $END. M_main_1gpu: continuation#" $T/run.sh > $T/run_v2b.sh
echo "--- train_args diff:"; diff <(tr " " "\n" < $T/train_args.txt) <(tr " " "\n" < $T/train_args_v2b.txt); echo "--- run.sh diff:"; diff $T/run.sh $T/run_v2b.sh
[ "$DRY" = 1 ] && exit 0
log "continue_v2 armed: waiting for the trainer to exit at 36,000"
for i in $(seq 1 1080); do ps -eo cmd | grep -E "python -m [a]cp\.train" | grep -q M_main_1gpu || break; sleep 10; done
ps -eo cmd | grep -E "python -m [a]cp\.train" | grep -q M_main_1gpu && { log "continue_v2: trainer still alive after 3 h: not continued"; exit 2; }
sleep 15; tail -2 $T/progress.log | grep -q "train exit 0" || { log "continue_v2: trainer did not exit 0 ($(tail -1 $T/progress.log | cut -c1-80)): not continued"; exit 2; }
for i in $(seq 1 30); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 2; done
log "continue_v2: resuming from $(ls $T/ckpt_0*.pt | tail -1 | sed "s#.*/##") to $END on $V2"
tmux kill-session -t M_main_train2 2>/dev/null
tmux new-session -d -s M_main_train3 "HOME=$HOME bash $T/run_v2b.sh"
