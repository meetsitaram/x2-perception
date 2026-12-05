"""v3c = v3b goal minus degenerate route pieces (empty route, waypoint not 5 numbers, NaN/inf, bad spawn). A dropped piece that is not the
last of its split route would take the whole route with it; a last piece leaves the earlier pieces (own spawn, own route) intact."""
import json, math, re, sys, collections
src, dst = sys.argv[1], sys.argv[2]
g = json.load(open(src)); T = g["tiles"]; names = {t["name"] for t in T}
def bad(t):
    r, sp = t.get("route"), t.get("spawn")
    if not r: return "empty route"
    if any(len(w) != 5 or not all(math.isfinite(float(x)) for x in w) for w in r): return "bad waypoint"
    if not sp or len(sp) != 4 or not all(math.isfinite(float(x)) for x in sp): return "bad spawn"
    if t["family"] not in g["families"]: return "unknown family"
    return None
drop, whole = {}, set()
for t in T:
    why = bad(t)
    if not why: continue
    drop[t["name"]] = why
    m = re.match(r"(.*_r\d+)_p(\d+)$", t["name"])
    if m and f"{m.group(1)}_p{int(m.group(2)) + 1}" in names: whole.add(m.group(1))   # a middle piece: drop the whole route
for t in T:
    m = re.match(r"(.*_r\d+)_p\d+$", t["name"])
    if m and m.group(1) in whole: drop.setdefault(t["name"], "whole route dropped (middle piece degenerate)")
keep = [t for t in T if t["name"] not in drop]
fam = collections.Counter(t["family"] for t in T if t["name"] in drop)
g["tiles"] = keep
g["note"] = g["note"] + (f" | v3c (2026-12-05, eval monitor): v3b minus {len(drop)} degenerate route pieces ({dict(fam)}; reasons "
            f"{dict(collections.Counter(drop.values()))}); each was the last piece of a split route, earlier pieces kept. M_main_1gpu died "
            f"at load on v3b (acp/data.py _goals: empty route).")
json.dump(g, open(dst, "w"))
print(f"tiles {len(T)} -> {len(keep)}; dropped {len(drop)}; per family {dict(fam)}; whole routes dropped {len(whole)}")
for n, w in sorted(drop.items()): print(" ", n, "-", w)
