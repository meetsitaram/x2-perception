"""route-seen cache identity test (CPU): python -m acp.route_seen_cache_test DATA_CFG -> ROUTE_SEEN_CACHE_OK.
Builds the Dataset with ACP_ROUTE_SEEN_CACHE=1 and no cache file (miss: from-scratch build, written atomically), then loads the file
(hit) and compares every tensor / list byte for byte with the from-scratch build. Prints build and load times."""
import os, sys, time, glob
import torch
os.environ["ACP_ROUTE_SEEN_CACHE"] = "1"
from acp import route_seen as RS
from acp.data import Dataset
cfg = sys.argv[1]
import json
gf = json.load(open(cfg))["goal_tiles"]["file"]
for f in glob.glob(gf + ".routeseen_*.pt"):
    os.remove(f); print("removed old cache", f)
cap = {}
_b = RS._build_cpu
def wrapped(*a, **k):
    t0 = time.time(); out = _b(*a, **k); cap["t"] = time.time() - t0; cap["out"] = out; return out
RS._build_cpu = wrapped
ds = Dataset(cfg, torch.device("cpu"), cache=os.path.join(os.path.dirname(cfg), "labels_" + os.path.basename(cfg) + ".pt"))
files = glob.glob(gf + ".routeseen_*.pt")
assert len(files) == 1 and "out" in cap, (files, list(cap))
t0 = time.time(); got = RS.load_or_build(files[0], None); tl = time.time() - t0
b = cap["out"]
ok = True
for name, x, y in zip(("flat", "off", "i0", "j0", "nx", "ny", "flat_seen"), b, got):
    if x is None and y is None:
        same = True; print(f"{name}: None in both (SEEN_GROW 0)")
    elif torch.is_tensor(x) or torch.is_tensor(y):
        same = (x is None and y is None) or (x is not None and y is not None and x.dtype == y.dtype and x.shape == y.shape and torch.equal(x.cpu(), y.cpu()))
        md = float((x.cpu().double() - y.cpu().double()).abs().max()) if (x is not None and y is not None and x.shape == y.shape) else float("nan")
        print(f"{name}: {tuple(x.shape) if x is not None else None} {x.dtype if x is not None else ''} identical {same} max abs diff {md}")
    else:
        same = list(x) == list(y); print(f"{name}: {len(x)} entries identical {same}")
    ok = ok and same
print(f"build (from scratch) {cap['t']:.1f} s; load {tl:.2f} s; file {os.path.basename(files[0])} {os.path.getsize(files[0]) / 2**20:.0f} MB")
print("ROUTE_SEEN_CACHE_OK" if ok else "ROUTE_SEEN_CACHE_FAIL")
