import json, sys, math, numpy as np, collections
sys.path.insert(0, sys.argv[1] + "/tools"); import nosed_geo as NG
E5 = "/home/stickbot/Projects/terrain-park/terrains/extended_v5"
z = np.load(E5 + "/nosed_stairs.npz"); m = json.load(open(sys.argv[2]))
G = json.load(open(sys.argv[3]))
geo = {t["tile_id"]: NG.stair(z, t["index"]) for t in m["tiles"]}
B = np.load("/home/stickbot/acp_gate_mirror/data/clips/hmap_ext_v2h_40mm.npz"); gy0 = float(B["y0"]); yb = gy0 + B["grid"].shape[1] * 0.04 + 4.0
rows = {"over_and_down": 5, "up_to_deck": 6, "open_side": 7}
kinds = {t["tile_id"]: t["variant_kind"] for t in m["tiles"]}
res = collections.Counter(); ex = []
for t in G["tiles"]:
    if t["family"] != "ext_nosed_stairs": continue
    tid = t["info"]["tile_id"]; L = int(tid.split("_L")[1].split("_")[0]); g = geo[tid]
    cx, cy = 40 + 8 * L + 4, yb + 8 * rows[kinds[tid]] + 4
    P = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]]) - [cx, cy]
    # samples every 2 cm; inside stair x-extent and |y| within [W-0.40, W+0.05] (too close) or crossing |y| = W
    S = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.02)))[:, None] for a, b in zip(P[:-1], P[1:])])
    inx = (S[:, 0] > g["x0"] - 0.05) & (S[:, 0] < g["x1"] + 0.05)
    W = max(abs(g["y0"]), abs(g["y1"]))
    cross = inx & (np.abs(S[:, 1]) > W - 0.02)
    near = inx & (np.abs(S[:, 1]) > W - 0.38) & ~cross
    k = "cross" if cross.any() else ("near" if near.any() else "ok")
    res[(kinds[tid], k)] += 1
    if k != "ok" and len(ex) < 6: ex.append((t["name"], k, round(W, 2), round(float(np.abs(S[inx, 1]).max()) if inx.any() else -1, 2)))
print(sorted(res.items())); print(ex)
# check tile centre guess against tile_walls
for tid in list(geo)[:3]:
    W_ = np.array(G["tile_walls"][tid]); L = int(tid.split("_L")[1].split("_")[0]); cx, cy = 40 + 8 * L + 4, yb + 8 * rows[kinds[tid]] + 4
    print(tid, "walls", len(W_), "x range", W_[:, 0].min() - cx, W_[:, 0].max() - cx, "y", W_[:, 1].min() - cy, W_[:, 1].max() - cy, geo[tid]["x0"], geo[tid]["x1"], geo[tid]["guide"])
# where crossings happen: on a sloped guide segment (flight) or a flat one (landing / deck), or beyond
loc = collections.Counter(); per_kind_tiles = collections.Counter()
for t in G["tiles"]:
    if t["family"] != "ext_nosed_stairs": continue
    tid = t["info"]["tile_id"]; L = int(tid.split("_L")[1].split("_")[0]); g = geo[tid]
    cx, cy = 40 + 8 * L + 4, yb + 8 * rows[kinds[tid]] + 4
    P = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]]) - [cx, cy]
    S = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.02)))[:, None] for a, b in zip(P[:-1], P[1:])])
    W = max(abs(g["y0"]), abs(g["y1"]))
    sgn = np.sign(np.abs(S[:, 1]) - W)
    idx = np.nonzero(np.diff(sgn) != 0)[0]
    kinds_here = set()
    for j in idx:
        x = S[j, 0]
        if not (g["x0"] - 0.05 < x < g["x1"] + 0.05): continue
        gp = g["guide"]; seg = "beyond"
        for (a, za), (b, zb) in zip(gp[:-1], gp[1:]):
            if a <= x <= b: seg = "flight" if abs(zb - za) > 0.05 else "flat"
        kinds_here.add(seg)
    for s in kinds_here: loc[(kinds[tid], s)] += 1
print("crossing location (routes):", sorted(loc.items()))
