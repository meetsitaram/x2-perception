"""Writes move_main_app_from_Mmain.sh = a copy of move_main_app.sh (left untouched) for moving runs/M_main_1gpu to the 8-GPU node:
SRC = M_main_1gpu, the same data cfg (apparatus tiles + ramp-stand routes) and the same family weights as the 1-GPU run."""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
rep("SRC=${SRC:-$B/runs/T_anchor_1gpu}", "SRC=${SRC:-$B/runs/M_main_1gpu}")
rep("APPSRC=${APPSRC:-$B/runs/C_app2_1gpu/cfg}; DATA=ft_s3_df_v5zb_app.json", "APPSRC=${APPSRC:-$B/runs/M_main_1gpu/cfg}; DATA=ft_s3_df_v5zb_app_rs.json")
rep("LAB=$B/runs/C_app_1gpu/cfg/labels_$DATA.pt", "LAB=$B/runs/M_main_1gpu/cfg/labels_$DATA.pt")
rep('sha256sum $B/data/goals/goal_tiles_v5zb_app.json | grep -q "^4f34ea53" || { say "refused: goal file is not 4f34ea53"',
    'sha256sum $B/data/goals/goal_tiles_v5zb_app_rs.json | grep -q "^98fed146" || { say "refused: goal file is not 98fed146"')
rep("[ -f $B/data/goals/goal_tiles_v5zb_app.json.app_solid_audit.json ]", "[ -f $B/data/goals/goal_tiles_v5zb_app_rs.json.app_solid_audit.json ]")
rep('ok = diff == ["goal_tiles.file", "hmap", "hmap_phys", "wall_slots"] and fb["wall_slots"] == 768 and fb["goal_tiles.file"].endswith("goal_tiles_v5zb_app.json")',
    'ok = diff == [] and fb["wall_slots"] == 768 and fb["goal_tiles.file"].endswith("goal_tiles_v5zb_app_rs.json")')
rep("""TL=$(grep -- "-m acp.train" $SRC/run.sh | head -1 | sed -e 's/.*-m acp.train //' -e 's/ *>>.*//')""", "TL=$(cat $SRC/train_args.txt)")
rep("""echo "$OFW" | tr , '\\n' | grep -vq ':1$' && { say "refused: the 1-GPU run's family weights are not all 1: $OFW"; exit 5; }""",
    """echo "$OFW" | grep -q "ext_app_ours:$APP_W,ext_app_nist:$APP_W,ext_rs_slopes:" || { say "refused: the 1-GPU run's family weights are not M_main_1gpu's: $OFW"; exit 5; }""")
rep("""NF=$(echo "$OFW" | tr , '\\n' | grep -c .)""", """NF=$(echo "$OFW" | tr , '\\n' | grep -c ":$BASE_W\\$")""")
rep("""FAM_W=${FAM_W:-$(echo "$OFW" | sed "s/:1/:$BASE_W/g"),ext_app_ours:$APP_W,ext_app_nist:$APP_W}""", "FAM_W=${FAM_W:-$OFW}")
rep("""SHARE=$(awk -v n=$NF -v b=$BASE_W -v a=$APP_W 'BEGIN{printf "%.1f", 100 * 2 * a / (n * b + 2 * a)}')""",
    """SHARE=$(echo "$FAM_W" | tr , '\\n' | awk -F: '{t += $2} /ext_app_/{a += $2} END{printf "%.1f", 100 * a / t}')""")
rep('[ "$NAH" = "$AH" ] && [ "$CDIFF" = "tools/audit_objects.py" ] ||', '[ "$NAH" = "$AH" ] && { [ "$CDIFF" = "tools/audit_objects.py" ] || [ -z "$CDIFF" ]; } ||')   # M_main_1gpu already carries the audit file
s = s.replace("#!/bin/bash\n", "#!/bin/bash\n# COPY of move_main_app.sh for SRC = runs/M_main_1gpu (2026-12-04): the main run already has the apparatus tiles and the ramp-stand routes on acp2;\n"
              "# this copy only moves it to 8 GPUs: same cfg (ft_s3_df_v5zb_app_rs.json, cfg diff must be empty), same family weights (22 at 2 incl. ext_rs_*, ext_app_* at 8), train line from train_args.txt.\n"
              "# After a move the pairs are pair_M_main_<it> again: revert the pair names in evalkit_C/score_Mmain.sh and eval/out/M_main_watch/watch_M_main.sh.\n", 1)
open(dst, "w").write(s)
print("written", dst)
