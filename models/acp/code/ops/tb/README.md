# ops/tb: TensorBoard for ACP training runs (desktop side)

Added 2026-12-01 (user: "make sure this html page with all the metrics sections with description goes to the repo for later use
anytime we run training jobs"). Addresses are never written into the repo: pass them as arguments (node address:
`agentic/scripts/node_addr.sh <name>` from the gitignored `agentic/config/nodes.local.json`).

| file | what it does |
|---|---|
| `tb_links.py` | writes the links page: one link per view (run + tag regex) with what to look for and a one-line meaning of every graph |
| `key_metrics.py` | from a run's `metrics.jsonl`: the user's key metric (obstacle contacts per walk handed to the planner, per 25 its), quality / instability per walk, robots in total, route-batch index, archive changes per 250-it rotation, as a TensorBoard run |
| `tb_split.sh` | one TensorBoard sub-run per trainer process (a restart repeats steps from its checkpoint; one run would draw a line that doubles back) |

Example page: `docs/tensorboard_ft1.html` (fine-tune s3_ft1, 2026-12-01).

## Set up for a run (desktop)

```bash
RUN=s3_ft1; NODE=$(bash agentic/scripts/node_addr.sh acp8); C=$PWD/models/acp/code/ops/tb
RAW=$HOME/acp_node_tb_${RUN}_raw; TB=$HOME/acp_node_tb_$RUN; KEY=$HOME/acp_node_tb_${RUN}_key; M=$HOME/acp_node_${RUN}_metrics.jsonl
mkdir -p $RAW $TB $KEY
SSH="ssh -i $HOME/.ssh/id_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20"
systemd-run --user --unit acp-tb-$RUN-sync -p MemoryMax=2G bash -c "while true; do \
  rsync -a -e '$SSH' $NODE:/mnt/filesystem-g4/tracks/acp/runs/$RUN/tb/ $RAW/; bash $C/tb_split.sh $RAW $TB; \
  rsync -a -e '$SSH' $NODE:/mnt/filesystem-g4/tracks/acp/runs/$RUN/metrics.jsonl $M; \
  $HOME/miniconda3/bin/python $C/key_metrics.py $M $KEY; sleep 120; done"
```

TensorBoard itself is the user unit `acp-tb` (port 6006, all interfaces); its run list is the drop-in
`~/.config/systemd/user/acp-tb.service.d/*.conf` (`--logdir_spec name:dir,...`): add `node_$RUN:$TB` and `${RUN}_KEY:$KEY`, then
`systemctl --user daemon-reload && systemctl --user restart acp-tb`.

Links page, served on the home network (port 6007):

```bash
python3 $C/tb_links.py $HOME/acp_links/index.html --host http://<desktop-lan-ip>:6006 --run node_$RUN --key ${RUN}_KEY --title "ACP $RUN"
systemd-run --user --unit acp-links $HOME/miniconda3/bin/python -m http.server 6007 --bind 0.0.0.0 --directory $HOME/acp_links
```

When the logged metrics change (new terms, new prefixes), update the views and meanings in `tb_links.py` in the same change.
