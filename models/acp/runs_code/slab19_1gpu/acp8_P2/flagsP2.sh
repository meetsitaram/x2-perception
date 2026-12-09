# sourced: flagsP2 RUN_DIR -> the slab19P2 flags = slab19D_8gpu's composition (launch8.sh flags(): M_main v3 + slab19 block +
# ACP_SLAB_GATE_FAIL=0 + C + D) + flags_slab19E.env + flags_slab19P2.env (later lines win) + this run's walk log / probe dir
flagsP2(){ local B=/mnt/filesystem-g4/tracks/acp; local D=$B/dev/slab19D E=$B/dev/slab19E P=$B/dev/slab19P2 MM=$B/runs/M_main_1gpu
  echo "# slab19P2 flags $(date -u +%FT%TZ): slab19D_8gpu's (M_main v3 + slab19 block + GATE_FAIL=0 + C + D) + slab19E + slab19P2"
  cat $MM/flags_M_main_v3.env; echo; cat $D/flags_slab19_block.env; echo; echo "ACP_SLAB_GATE_FAIL=0"; cat $D/flags_slab19C.env; echo; cat $D/flags_slab19D.env; echo
  cat $E/flags_slab19E.env; echo; cat $P/flags_slab19P2.env; echo
  echo "ACP_POOL_WALKLOG=$1/walks.jsonl ACP_POOL_PROBE_DIR=$1/probe"; }
