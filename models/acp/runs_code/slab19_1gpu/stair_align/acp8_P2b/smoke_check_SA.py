"""slab19P2b smoke check (first 30-40 iterations of the run itself): smoke_check_SA.py RUN START_IT [RANKS=0,3,7]. Pass =
- no Traceback / nan in train.out or rank*.out;
- [dbg] actor / planner sums ('wac' / 'wpl', ACP_DIST_DEBUG=1) equal on RANKS at every common iteration, >= 3 such iterations, and the
  planner sum changes (planner trains; P2's planner + Adam state resumed: "[resume]" from latest.pt at START_IT, no fresh popt);
- "[phase2] ... " line, p2/all/dist_p90 + p2/all/graded rows, p2 dist_p90 for >= 3 families / groups;
- stair alignment live: "[stair_align] N clips with M flights" with N > 0; metrics rows carry raw/goal/stair_yaw, raw/goal/stair_lat and
  raw/goal/dbg_sa_zone > 0 in the last rows; no NaN in any logged value of the last rows.
- if a checkpoint newer than START exists (latest.pt it > START), its planner differs from the start checkpoint's."""
import glob, json, math, re, sys, torch

R, S = sys.argv[1], int(sys.argv[2])
RANKS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,3,7").split(",")]
bad = []
txt0 = open(R + "/train.out", errors="replace").read()
dbg = {}
def _cur(t):                                                          # this start only: the text from the last start marker on
    i = t.rfind("[stair_align] side starts")                        # printed at env build, before [resume], once per start
    j = t.rfind("\n", 0, i) if i > 0 else -1
    return t[j + 1:] if i > 0 else t


txt0 = _cur(txt0)
for f in [R + "/train.out"] + sorted(glob.glob(R + "/rank*.out")):
    t = _cur(open(f, errors="replace").read())
    if "Traceback" in t or re.search(r"\bnan\b", t, re.I):
        bad.append("Traceback/nan in " + f.split("/")[-1])
    for m in re.finditer(r"\[dbg\] r(\d+) it (\d+) .*?wac ([-\d.e+]+) wpl ([-\d.e+]+)", t):
        dbg.setdefault(int(m.group(2)), {})[int(m.group(1))] = (m.group(3), m.group(4))
its = sorted(i for i, v in dbg.items() if all(k in v for k in RANKS))
print("[dbg] iterations with ranks %s: %d (%s..%s)" % (RANKS, len(its), its[0] if its else "-", its[-1] if its else "-"))
if len(its) < 3:
    bad.append("fewer than 3 [dbg] iterations")
for i in its:
    if len({dbg[i][k] for k in RANKS}) != 1:
        bad.append("rank sums differ at it %d" % i); break
wp = [dbg[i][RANKS[0]][1] for i in its]
if its and len(set(wp)) < 2:
    bad.append("planner [dbg] sum never changed")
print("planner sum first / last:", wp[:1], wp[-1:])
m = re.search(r"\[resume\] (\S+) at iteration (\d+)", txt0)
print("resume:", m.group(0) if m else None)
if not m or int(m.group(2)) != S:
    bad.append("no [resume] at iteration %d" % S)
if "[phase2]" not in txt0:
    bad.append("no [phase2] line")
sa = re.findall(r"\[stair_align\] (\d+) clips with (\d+) flights", txt0 + "".join(open(f, errors="replace").read() for f in glob.glob(R + "/rank*.out")))
print("stair_align lines:", sa[:2], "x", len(sa))
if not sa or int(sa[0][0]) == 0:
    bad.append("no stair_align table")
rows = [json.loads(x) for x in open(R + "/metrics.jsonl") if x.strip()]
rows = [r for r in rows if r.get("it", 0) > S]
print("metrics rows after start:", len(rows))
if len(rows) < 20:
    bad.append("fewer than 20 rows")
else:
    last = rows[-10:]
    for k in ("raw/goal/stair_yaw", "raw/goal/stair_lat", "raw/goal/dbg_sa_zone", "p2/all/dist_p90"):
        if not all(k in r for r in last):
            bad.append("missing " + k)
    if any("raw/goal/slab_over" in r for r in last):                  # landing overhang (ACP_STAIR_OVER) live: judged landings logged
        on_ = [r.get("raw/goal/dbg_over_n", 0) for r in rows[-30:]]
        print("overhang: judged landings per goal step (last 30 rows) max %.5f; slab_over %.5f; bad_over share %s" % (
            max(on_), last[-1].get("raw/goal/slab_over", 0), last[-1].get("p2/all/bad_over_share")))
        if not max(on_) > 0:
            bad.append("dbg_over_n = 0 (overhang rule never judged a landing)")
    z = [r.get("raw/goal/dbg_sa_zone", 0) for r in last]
    if not max(z) > 0:
        bad.append("dbg_sa_zone = 0 (term never active)")
    # NaN / inf in any value except goal/level/<family> (a family with no environments logs NaN in P2 too: the false alarm of 21:13 UTC)
    nan = [k for r in last for k, v in r.items() if isinstance(v, float) and (math.isnan(v) or math.isinf(v)) and not k.startswith("goal/level/")]
    if nan:
        bad.append("NaN / inf in " + ",".join(sorted(set(nan))[:5]))
    r = last[-1]
    zz = max(r.get("raw/goal/dbg_sa_zone", 0), 1e-9)
    print("last row it %s: zone share %.4f, |e| %.2f deg, >4 deg %.2f, >15 deg %.2f, |lat| %.3f m, excess %.3f m; stair_yaw %.5f stair_lat %.5f; p2 p90 %s"
          % (r["it"], r.get("raw/goal/dbg_sa_zone", 0), math.degrees(r.get("raw/goal/dbg_sa_eabs", 0) / zz), r.get("raw/goal/dbg_sa_e4", 0) / zz,
             r.get("raw/goal/dbg_sa_e15", 0) / zz, r.get("raw/goal/dbg_sa_lat", 0) / zz, r.get("raw/goal/dbg_sa_latx", 0) / zz,
             r.get("raw/goal/stair_yaw", 0), r.get("raw/goal/stair_lat", 0), r.get("p2/all/dist_p90")))
    fams = {k.split("/")[1] for k in r if k.startswith("p2/") and k.endswith("/dist_p90") and k.split("/")[1] != "all"}
    if len(fams) < 3:
        bad.append("p2 dist_p90 for < 3 families")
try:
    b = torch.load(R + "/latest.pt", map_location="cpu", weights_only=False)
    if int(b.get("it", S)) > S:
        a = torch.load(R + "/ckpt_start.pt", map_location="cpu", weights_only=False)["planner"]
        same = all(torch.equal(a[k], b["planner"][k]) for k in a)
        print("latest.pt it %s planner identical to start: %s" % (b.get("it"), same))
        if same:
            bad.append("planner unchanged in latest.pt")
    else:
        print("latest.pt not rewritten yet (planner change shown by the [dbg] sums)")
except Exception as e:  # noqa: BLE001
    print("latest.pt read:", e)
print("FAILED: " + "; ".join(bad) if bad else "PASS")
sys.exit(1 if bad else 0)
