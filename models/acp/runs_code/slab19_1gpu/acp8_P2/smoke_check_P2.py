"""slab19P2 smoke check: smoke_check_P2.py RUN START_CKPT [RANKS]. Pass =
- no Traceback / nan in train.out or any rank*.out;
- [dbg] lines (keys 'wac' actor sum, 'wpl' planner sum: the names train.py prints) for every rank in RANKS (default "0"; acp8 "0,3,7"),
  equal across those ranks at every common iteration;
- the planner TRAINS: its [dbg] sum changes over the run, and the final checkpoint's planner differs from the start checkpoint's;
- the phase-2 metric is logged: metrics.jsonl rows with p2/all/dist_p90 and p2/all/graded, and per-family p2/<fam>/dist_p90 rows for
  at least 3 families; the [phase2] start line says "planner trained".
Prints the last row's p2 numbers and the planner losses."""
import glob, json, re, sys, torch

R, CK = sys.argv[1], sys.argv[2]
RANKS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0").split(",")]
bad = []
logs = [R + "/train.out"] + sorted(glob.glob(R + "/rank*.out"))
dbg = {}
txt0 = ""
for f in logs:
    t = open(f, errors="replace").read()
    if f.endswith("train.out"):
        txt0 = t
    if "Traceback" in t or re.search(r"\bnan\b", t, re.I):
        bad.append("Traceback/nan in " + f.split("/")[-1])
    for m in re.finditer(r"\[dbg\] r(\d+) it (\d+) .*?wac ([-\d.e+]+) wpl ([-\d.e+]+)", t):
        dbg.setdefault(int(m.group(2)), {})[int(m.group(1))] = (m.group(3), m.group(4))
its = sorted(i for i, v in dbg.items() if all(k in v for k in RANKS))
print("debug iterations with ranks %s: %d" % (RANKS, len(its)))
if len(its) < 3:
    bad.append("fewer than 3 [dbg] iterations for ranks %s (regex keys wac / wpl)" % RANKS)
for i in its:
    if len({dbg[i][k] for k in RANKS}) != 1:
        bad.append("rank sums differ at it %d: %s" % (i, {k: dbg[i][k] for k in RANKS}))
if its:
    wp = [dbg[i][RANKS[0]][1] for i in its]
    print("planner sum first / last [dbg]:", wp[0], wp[-1], "distinct values:", len(set(wp)))
    if len(set(wp)) < 2:
        bad.append("planner [dbg] sum never changed (planner not training)")
if "[phase2]" not in txt0 or "planner trained" not in txt0:
    bad.append("no '[phase2] ... planner trained' line")
a = torch.load(CK, map_location="cpu", weights_only=False)["planner"]
last = sorted(glob.glob(R + "/ckpt_0*.pt")) or [R + "/latest.pt"]
b = torch.load(last[-1], map_location="cpu", weights_only=False)
print("final ckpt", last[-1].split("/")[-1], "it", b.get("it"))
same = all(torch.equal(a[k], b["planner"][k]) for k in a)
print("final planner identical to start:", same)
if same:
    bad.append("final checkpoint planner == start planner (not trained or not saved)")
rows = [json.loads(x) for x in open(R + "/metrics.jsonl") if x.strip()]
p2 = [r for r in rows if "p2/all/dist_p90" in r]
print("metrics rows %d, with p2/all/dist_p90 %d" % (len(rows), len(p2)))
if not p2:
    bad.append("no p2/all/dist_p90 in metrics.jsonl")
else:
    r = p2[-1]
    fams = sorted({k.split("/")[1] for k in r if k.startswith("p2/") and k.endswith("/dist_p90") and k.split("/")[1] not in ("all",)})
    print("last p2 row it %s: all p50 %s p90 %s moved %s failed %s n %s" % (r["it"], r.get("p2/all/dist_p50"), r.get("p2/all/dist_p90"),
          r.get("p2/all/moved"), r.get("p2/all/failed"), r.get("p2/all/n")))
    print("families / groups with dist_p90:", fams)
    if len(fams) < 3:
        bad.append("p2 dist_p90 for fewer than 3 families")
    g = [x for x in p2 if "p2/all/graded" in x]
    print("rows with graded landings: %d; last: %s" % (len(g), {k: v for k, v in (g[-1] if g else {}).items() if k.startswith("p2/all/") or k.startswith("p2/rec/")}))
    if not g:
        bad.append("no graded landings logged (p2/all/graded)")
pl = [(r["it"], r.get("planner/loss_affordance")) for r in rows]
print("planner affordance loss (it, value), last 3:", pl[-3:])
fps = re.findall(r"fps[ =:]+([\d,]+)", txt0)
print("env-steps/s (last row):", fps[-1] if fps else "n/a")
print("FAILED: " + "; ".join(bad) if bad else "PASS")
sys.exit(1 if bad else 0)
