"""slab19RN 1-GPU smoke check: smoke_check1.py RUN START_CKPT. Pass = train.out free of Traceback / nan, >= 10 iteration rows, the
final checkpoint's planner weights equal the start's (frozen)."""
import glob, re, sys, torch
R, CK = sys.argv[1], sys.argv[2]
bad = []
t = open(R + "/train.out", errors="replace").read()
if "Traceback" in t or re.search(r"\bnan\b", t, re.I):
    bad.append("Traceback/nan in train.out")
n = len(re.findall(r"^it ", t, re.M)); print("iteration rows", n)
if n < 10:
    bad.append("only %d iteration rows" % n)
a = torch.load(CK, map_location="cpu", weights_only=False)["planner"]
last = sorted(glob.glob(R + "/ckpt_0*.pt")) or [R + "/latest.pt"]
b = torch.load(last[-1], map_location="cpu", weights_only=False); print("final ckpt", last[-1].split("/")[-1], "it", b.get("it"))
same = all(torch.equal(a[k], b["planner"][k]) for k in a); print("planner identical", same)
if not same:
    bad.append("planner changed")
fps = re.findall(r"fps[ =:]+([\d,]+)", t); print("env-steps/s (last row):", fps[-1] if fps else "n/a")
print("FAILED: " + "; ".join(bad) if bad else "PASS")
sys.exit(1 if bad else 0)
