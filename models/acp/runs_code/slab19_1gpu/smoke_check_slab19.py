"""slab19 smoke gate: python smoke_check_slab19.py SMOKE_RUN_DIR OUT_DIR -> OUT_DIR/SMOKE_OK or SMOKE_FAILED + smoke_summary.txt.
Gates: >= 15 metric rows; no non-finite core metric; slab/* metrics logged and finite; slab19 goal episodes > 90 % of the finished
goal episodes; iteration time median <= 13 s; planner weights identical in ckpt_start.pt and the final checkpoint (frozen); the
realism gate passed (gate.log, run.sh refuses otherwise)."""
import glob, hashlib, json, math, os, statistics, sys
import torch
N, O = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(N + "/metrics.jsonl") if l.strip()]
CORE = ("reward", "loss", "kl", "std", "fh/", "value", "slab/")
bad = sorted({k for r in rows for k, v in r.items() if isinstance(v, float) and any(c in k for c in CORE) and not math.isfinite(v)})
it_s = [r["iter_s"] for r in rows if isinstance(r.get("iter_s"), (int, float))][2:]
med = statistics.median(it_s) if it_s else float("nan")
slab_keys = sorted({k for r in rows for k in r if k.startswith("slab/")})
ep = {}
for r in rows:
    for k, v in r.items():
        if k.startswith("goal/episodes/"):
            ep[k[14:]] = ep.get(k[14:], 0) + v
tot = sum(ep.values()) or 1
slab_share = (ep.get("slab19", 0) + ep.get("slab19_stairs", 0)) / tot
def phash(p):
    sd = torch.load(p, map_location="cpu", weights_only=False)["planner"]
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]
cks = sorted(glob.glob(N + "/ckpt_[0-9]*.pt"))
last = cks[-1] if cks else N + "/latest.pt"
h0, h1 = phash(N + "/ckpt_start.pt"), phash(last)
gate_ok = os.path.exists(N + "/gate.log") and "refused" not in open(N + "/gate.log").read().lower()
def mean(k):
    v = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
    return round(sum(v) / len(v), 4) if v else None
want = ("slab/gate_swings/all", "slab/gate_deficit_mean_cm/all", "slab/gate_fail_share/all", "slab/crossings/all")
lines = ["rows %d, its %s-%s" % (len(rows), rows[0]["it"] if rows else "-", rows[-1]["it"] if rows else "-"),
         "iter_s median %.2f s (main run 39,000: 10.17 s)" % med,
         "non-finite core metrics: %s" % (bad or "none"),
         "slab/* keys logged: %d (%s)" % (len(slab_keys), ", ".join(k for k in want if k in slab_keys) or "none of the gate keys"),
         "slab share of finished goal episodes %.3f (%d of %d)" % (slab_share, ep.get("slab19", 0) + ep.get("slab19_stairs", 0), tot),
         "planner hash start %s end %s (%s) -> %s" % (h0, h1, os.path.basename(last), "frozen" if h0 == h1 else "CHANGED"),
         "realism gate: %s" % ("passed" if gate_ok else "NOT passed"),
         "ppo/action_std %s  ppo/lr %s  ppo/kl %s  planner/loss_affordance %s" % (mean("ppo/action_std"), mean("ppo/lr"), mean("ppo/kl"), mean("planner/loss_affordance"))]
for k in sorted(k for k in slab_keys if k.endswith("/all")):
    lines.append("  %s %s" % (k, mean(k)))
# r2 (coordinator 2026-12-06): judged on the PER-SWING miss share (toe and heel gate swings), each under SMOKE_MAX_SWING_MISS (0.90).
# The gate-miss EPISODE share is logged only: a 20-iteration smoke is ~10 s of sim time, so only fast-failing episodes finish in it.
fe = mean("slab/gate_fail_episode_share/all")
lines.append("gate-miss episode share (logged only, biased in a 20-it smoke) %s" % fe)
MAXS = float(os.environ.get("SMOKE_MAX_SWING_MISS", "0.90"))
mu, md = mean("slab/gate_fail_share/all"), mean("slab/down_gate_fail_share/all")
lines.append("per-swing miss share: toe %s, heel %s (limit %s each)" % (mu, md, MAXS))
for k in ("slab/gate_stage", "slab/gate_fail_h_toe_cm", "slab/gate_fail_h_heel_cm", "slab/gate_fail_share/all", "slab/down_gate_fail_share/all"):
    lines.append("  %s %s" % (k, mean(k)))
ok = (mu is not None and mu < MAXS and (md is None or md < MAXS) and len(rows) >= 15 and not bad and med <= 13.0 and h0 == h1 and gate_ok and slab_share > 0.9
      and any(k in slab_keys for k in ("slab/gate_swings/all", "slab/crossings/all")))
open(O + "/smoke_summary.txt", "w").write("\n".join(lines) + "\nVERDICT " + ("OK" if ok else "FAILED") + "\n")
for f in ("SMOKE_OK", "SMOKE_FAILED"):
    if os.path.exists(os.path.join(O, f)):
        os.rename(os.path.join(O, f), os.path.join(O, f + ".prev"))
open(O + ("/SMOKE_OK" if ok else "/SMOKE_FAILED"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines)); print("VERDICT", "OK" if ok else "FAILED")
