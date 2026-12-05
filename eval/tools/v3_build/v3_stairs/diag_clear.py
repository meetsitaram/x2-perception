import sys, numpy as np, json, math
sys.argv = [sys.argv[0], sys.argv[1]]
src = open("tools/build_v3_stairs.py").read()
cut = src.index("cap_tiles = []")
exec(compile(src[:cut], "b", "exec"))
for typ, t, zc, cx, cy in CAP:
    BX, BL = side_boxes(zc, t["index"])
    r = t["routes"][2]; P0 = np.array([r["start"][:2]] + [w[:2] for w in r["waypoints"]], float)
    S = dense(P0); Hs = np.array([zstand(x + cx, y + cy) for x, y in S])
    dx = np.maximum(np.maximum(BX[None, :, 0] - S[:, None, 0], S[:, None, 0] - BX[None, :, 1]), 0)
    dy = np.maximum(np.maximum(BX[None, :, 2] - S[:, None, 1], S[:, None, 1] - BX[None, :, 3]), 0)
    d = np.hypot(dx, dy)
    hi = (BX[None, :, 5] > Hs[:, None] + 0.5) & (BX[None, :, 4] < Hs[:, None] + 1.4)
    bad = np.argwhere(hi & (d < HAND))
    print(t["tile_id"], "bad", len(bad))
    for s, b in bad[:: max(1, len(bad) // 6)][:6]:
        print("  sample", S[s].round(2), "h", round(Hs[s], 2), BL[b], BX[b].round(2), "d", round(float(d[s, b]), 3))
