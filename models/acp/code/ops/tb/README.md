# ops/tb: TensorBoard for ACP training runs (desktop side)

Added 2026-12-01 (user: "make sure this html page with all the metrics sections with description goes to the repo for later use
anytime we run training jobs"). Addresses are never written into the repo: pass them as arguments (node address:
`agentic/scripts/node_addr.sh <name>` from the gitignored `agentic/config/nodes.local.json`).

| file | what it does |
|---|---|
| `tb_links.py` | writes the links page: one link per view (run + tag regex) with what to look for and a one-line meaning of every graph |
| `tail_metrics.py` | from a run's walk log (`walks.jsonl`, or `walks_rank*.jsonl` on 8-GPU runs) and `metrics.jsonl`: per 25-it window, placement tails (TAIL/*), handed-walk quality (HANDED/*) and clean-step shares (CLEAN/*) as a TensorBoard run |
| `seg.py` | splits a jsonl log into one segment per trainer process (a restart makes `it` drop); KEY and TAIL write one sub-run per segment, `seg<k>_from_<restart ckpt>` |
| `key_metrics.py` | from a run's `metrics.jsonl`: the user's key metric (obstacle contacts per walk handed to the planner, per 25 its), quality / instability per walk, robots in total, route-batch index, archive changes per 250-it rotation, as a TensorBoard run |
| `eval_metrics.py` | checkpoint eval scores (apparatus and 306 routes, plain and with the training's strike perturbation: success, clean share, mean stumble penalty) from `eval/out` as a TensorBoard run, x = iteration; desktop unit re-runs it every 5 min |
| `tb_split.sh` | one TensorBoard sub-run per trainer process (a restart repeats steps from its checkpoint; one run would draw a line that doubles back) |

Example pages: `docs/tensorboard_ft1.html` (fine-tune s3_ft1, 2026-12-01), `docs/tensorboard_smpf.html` (smpf_1gpu, step-marked
planner feedback, 2026-12-02; the current page).

## Set up for a run (desktop)

Units for smpf_1gpu on node `acp` (2026-12-02): `acp-tb-smpf-sync` (event files + metrics.jsonl + KEY, every 2 min, MemoryMax 2G) and
`acp-tb-smpf-tail` (walks.jsonl + TAIL/CLEAN, every 5 min, MemoryMax 3G; peak ~1 GB on 105k walks). TensorBoard runs: `node_smpf_1gpu`,
`smpf_KEY_contacts`, `smpf_TAIL_placement`. The s3_ft1 units (acp-tb-ft1-sync / -tail / -eval, eval-ft1-watch) are stopped; their
data stays in TensorBoard. For a 1-GPU run the tail unit is:
`rsync $NODE:.../$RUN/walks.jsonl $HOME/acp_node_${RUN}_walks.jsonl; python $C/tail_metrics.py $M $HOME/acp_node_${RUN}_walks.jsonl $TAIL`.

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

## Metrics added for smpf_1gpu (2026-12-02)

New tags in smpf_1gpu's `metrics.jsonl` that s3_ft1 did not log (all `pq3/*`, 65 tags; code: `acp/pq3.py` Log.rows = running sums since the
trainer process started; `acp/pq3_alt.py` State.rows = per log row except `_tot`), plus the walk-log views built on the desktop:

| tag | what it measures | better |
|---|---|---|
| `pq3/tgt_w0_share` (`tgt_n`) | share of occupied planner targets (footholds of recorded walks) given weight 0 by the step marks (count) | lower |
| `pq3/tgt_w0_share_{goal,harvest,ref,archive}` (`tgt_n_*`) | the same per source: goal-route walks, harvested release walks, other reference clips (r4 on), archive samples | lower |
| `pq3/bad_bin_<bin>` | share of crossings, binned by the planned toe-to-face of the stance before the obstacle (0_2 ... 20p cm), graded BAD | lower |
| `pq3/w0_bin_<bin>` | share of those stance targets dropped (weight 0) | - |
| `pq3/w_bin_<bin>`, `n_bin_<bin>` | mean planner-loss weight of those stance targets; crossings in the bin | - |
| `pq3/cross_bad_share` (`cross_graded`) | 4x4 / log / block crossings graded BAD: strike, graze, trip, toe on face, clearance < 3 cm, swing brush, landing on top, giant step, close stance | lower |
| `pq3/down_bad_share` | stairs down: sole support < 75 %, heel within 3 cm of the nosing or past it, or nosing contact | lower |
| `pq3/up_bad_share` | stairs up: sole support < 80 % or strike / graze / trip in the swing | lower |
| `pq3/riser_bad_share` | stair-riser toe crossings with strike / graze / trip or giant step | lower |
| `pq3/clear_p10`, `clear_p50` | sole clearance over the face top at the toe crossing, last 20,000 graded goal crossings (m) | higher |
| `pq3/cross_step_p50`, `p90` | feet apart along the walking direction at the crossing landing (m); > 0.55 = giant | lower p90 |
| `pq3/alt_n` (`_tot`), `alt_near_n`, `alt_spots`, `alt_rank_mean` | Part C: substitutions applied, robots arriving at a stored bad spot, live bad spots, mean rank used | - |
| `pq3/alt_graded`, `alt_clean` (`_tot`) | Part C: graded steps after a substitution / their clean share | higher clean |
| `pq3/top1_graded_at_bad`, `top1_clean_at_bad` (`_tot`) | the same for robots at a bad spot that kept the top choice (comparison) | - |
| `pq3/all_graded`, `all_clean` | all graded steps / clean share | higher |
| `CLEAN/zero_contact_share_4x4_walks` | (walk log) share of walks with a face crossing that had zero obstacle contacts | higher |
| `CLEAN/contacts_per_4x4_walk` | (walk log) obstacle contacts per such walk | lower |
| `CLEAN/{toe_on_face,low_clear,close_stance,swing_brush}_per_crossing` | (walk log) crossings with toe on face / clearance < 3 cm / lift-off toe < 5 cm from the face / swing brushes, per crossing | lower |
| `CLEAN/walks_with_crossings` | (walk log) walks with a face crossing in the window | - |

No separate counter exists for the close-stance rule (r4); it shows in `CLEAN/close_stance_per_crossing`, `zone/lift_toe_to_face_p10` and
the low `w0_bin_*`. `ft/anchor_kl` logs 0 whenever the anchor term is off (r9), not zero drift. Part C rows exist only in the r5-r6
sub-runs (ACP_PQ3_ALT=0 from r9). The page also has an "Is the tracker improving?" section (user, 2026-12-02) built from existing tags.
