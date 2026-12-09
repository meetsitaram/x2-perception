"""slab19D acp8 smoke check: smoke_check8.py RUN START_CKPT. Pass = rc lines free of Traceback / nan on every rank log, iterations logged,
[dbg] actor (wac) and planner (wp) sums identical on ranks 0 / 3 / 7 at each common iteration, the final checkpoint's planner weights
equal the start's (frozen), env-steps/s from the last logged row."""
import glob, re, sys, torch
R, CK = sys.argv[1], sys.argv[2]
bad = []
logs = [R + "/train.out"] + sorted(glob.glob(R + "/rank*.out"))
dbg = {}
for f in logs:
    t = open(f, errors="replace").read()
    if "Traceback" in t or re.search(r"\bnan\b", t, re.I):
        bad.append("Traceback/nan in " + f.split("/")[-1])
    r = 0 if f.endswith("train.out") else int(re.findall(r"rank(\d+)", f)[-1])
    for m in re.finditer(r"\[dbg\] r(\d+) it (\d+) .*?wac ([-\d.e+]+).*?wp ([-\d.e+]+)", t):
        dbg.setdefault(int(m.group(2)), {})[int(m.group(1))] = (m.group(3), m.group(4))
its = sorted(i for i, v in dbg.items() if all(k in v for k in (0, 3, 7)))
print("debug iterations with ranks 0/3/7:", len(its))
if not its:
    bad.append("no [dbg] lines for ranks 0/3/7")
for i in its:
    if len({dbg[i][k] for k in (0, 3, 7)}) != 1:
        bad.append("rank sums differ at it %d: %s" % (i, {k: dbg[i][k] for k in (0, 3, 7)}))
if its:
    print("it %d ranks 0/3/7 (wac, wp):" % its[-1], {k: dbg[its[-1]][k] for k in (0, 3, 7)})
a = torch.load(CK, map_location="cpu", weights_only=False)["planner"]
last = sorted(glob.glob(R + "/ckpt_0*.pt")) or [R + "/latest.pt"]
b = torch.load(last[-1], map_location="cpu", weights_only=False)
print("final ckpt", last[-1].split("/")[-1], "it", b.get("it"))
b = b["planner"]
sa = sum(float(v.double().sum()) for v in a.values() if v.is_floating_point()); sb = sum(float(v.double().sum()) for v in b.values() if v.is_floating_point())
same = all(torch.equal(a[k], b[k]) for k in a)
print("planner weight sum start %.9f final %.9f identical %s" % (sa, sb, same))
if not same:
    bad.append("planner changed (frozen path broken)")
fps = re.findall(r"fps[ =:]+([\d,]+)", open(R + "/train.out", errors="replace").read())
print("env-steps/s (last row):", fps[-1] if fps else "n/a")
print("FAILED: " + "; ".join(bad) if bad else "PASS")
sys.exit(1 if bad else 0)
