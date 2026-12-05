import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
G = json.load(open("build/goal_tiles_v5zb_app_rs_v3s_pre.json")); Z = np.load("build/hmap_ext_v5zb_app_v3_40mm.npz")
g, x0, y0 = Z["grid"], float(Z["x0"]), float(Z["y0"])
want = ["nosed_stairs_L3_v0", "nosed_stairs_L4_v2", "nosed_stairs_L7_v2", "garage_stairs_real_size_wall", "home_stairs_real_size_rails_only", "nosed_stairs_L1_v2"]
fig, ax = plt.subplots(2, 3, figsize=(18, 11))
for a, tid in zip(ax.flat, want):
    T = [t for t in G["tiles"] if (t.get("info") or {}).get("tile_id") == tid]
    W = np.array(G["tile_walls"][tid]); cx, cy = W[:, 0].mean(), W[:, 1].mean()
    i0, i1 = int((cx - 4.5 - x0) / .04), int((cx + 4.5 - x0) / .04); j0, j1 = int((cy - 4.5 - y0) / .04), int((cy + 4.5 - y0) / .04)
    a.imshow(g[i0:i1, j0:j1].T, origin="lower", extent=[x0 + i0 * .04, x0 + i1 * .04, y0 + j0 * .04, y0 + j1 * .04], cmap="gray")
    for w in W:   # solids' xy centres
        a.plot(w[0], w[1], ",", color="orange")
    for k, t in enumerate(T[:40]):
        P = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]])
        st = np.array([w[:2] for w in t["route"] if w[4] > 0.5])
        a.plot(P[:, 0], P[:, 1], "-", lw=0.8, color="cyan" if "_n" not in t["name"][-4:] else "magenta")
        if len(st): a.plot(st[:, 0], st[:, 1], "r.", ms=5)
    sup = T[0]["info"].get("support", "-") if T else "-"
    a.set_title("%s  support=%s  routes=%d" % (tid, sup, len(T))); a.set_xlim(cx - 4.2, cx + 4.2); a.set_ylim(cy - 4.2, cy + 4.2)
plt.tight_layout(); plt.savefig("topview_check.png", dpi=70)
