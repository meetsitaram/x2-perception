"""Slope check of training tiles (2026-12-04, after the wedge slabs in the apparatus tiles' planner map): on sloped walkable cells the
map the planner sees (scan raster), the physics (physics raster + solid box tops, exact for tilted boxes) and the design must agree.

  sloped walkable cells = cells of the DESIGN with a slope between LO and HI degrees, eroded by one cell (the face interiors: the edges
  of a face are steps, not slopes), and below WALK_TOP (apparatus: 0.30 m in the course frame, so walls and posts are out).
  TOL 3 cm. A family passes with at most SHARE_PHYS (0.1 %) of its sloped cells at |map - physics| > TOL and at most SHARE_DESIGN (1 %)
  at |map - design| > TOL. Why 1 % against the design: the physics itself is over the design on two edge strips of ext_app_nist (23 of
  2,386 cells, 0.96 %, 3-9 cm: riser lips of the eval's solid build beside a wall and at a ramp foot) and the map must show what the
  physics has; the slabs this check is for were 9.1 % (ext_app_nist) and 1.75 % (ext_app_ours) of the sloped cells.

    python eval/tools/slope_check.py app BUILD_DIR                      -> BUILD_DIR/slope_check.json (the audit calls app_check)
    python eval/tools/slope_check.py regular BUILD_DIR TERRAIN_ROOT OUT.json   (ext_wedges, ext_wedge_field, ext_slopes of the goal file)
"""
import json
import pathlib
import sys

import numpy as np
import scipy.ndimage as ndi

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
import solid_course as SC  # noqa: E402

TOL, SHARE_PHYS, SHARE_DESIGN = 0.03, 0.001, 0.01
import os  # noqa: E402
GF, SF, PF = os.environ.get("APP_GOAL_FILE", "goal_tiles_v5zb_app.json"), "hmap_ext_v5zb_app_40mm.npz", "hmap_ext_v5zb_app_phys_40mm.npz"


def pool4(h):
    if h.shape[0] % 2:
        h = np.pad(h, ((0, 1), (0, 0)), mode="edge")
    if h.shape[1] % 2:
        h = np.pad(h, ((0, 0), (0, 1)), mode="edge")
    return h.reshape(h.shape[0] // 2, 2, h.shape[1] // 2, 2).max(axis=(1, 3))


def sloped(design, res, lo, hi, also=None):
    gx, gy = np.gradient(design, res); sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    m = ndi.binary_erosion((sl > lo) & (sl < hi), iterations=1)
    return m if also is None else m & also


def built(P, x, y, walls, top_max=None):
    bx = [(np.asarray(w[:3], float), np.asarray(w[3:6], float), SC.quat_R(w[6:10])) for w in walls]
    if top_max is not None:
        bx = [b for b in bx if b[0][2] + (np.abs(b[2][2]) @ b[1]) < top_max]
    return np.maximum(P, SC.top_surface(x, y, bx)) if bx else P.copy()


def stats(mp, ph, de, m):
    r = dict(cells=int(m.sum()))
    for k, d in (("map_phys", mp - ph), ("map_design", mp - de), ("phys_design", ph - de)):
        a = np.abs(d[m]); r[k + "_over3"] = int((a > TOL).sum()); r[k + "_max"] = round(float(a.max()), 4) if a.size else 0.0
    r["bad"] = int(((np.abs(mp - ph) > TOL) | (np.abs(mp - de) > TOL))[m].sum())
    r["bad_share"] = round(r["bad"] / max(r["cells"], 1), 5)
    r["map_phys_share"] = round(r["map_phys_over3"] / max(r["cells"], 1), 5); r["map_design_share"] = round(r["map_design_over3"] / max(r["cells"], 1), 5)
    return r


def passes(r):
    return r["cells"] > 0 and r["map_phys_share"] <= SHARE_PHYS and r["map_design_share"] <= SHARE_DESIGN


def app_check(B, scan_file=SF, dump=None):
    """{family: stats} for the apparatus tiles of a build dir (design: the course's CAD raster, placed with the build's own offset)"""
    from apparatus import Apparatus
    B = pathlib.Path(B)
    rep = json.load(open(B / "build_report.json")); G = json.load(open(B / GF))
    Zs, Zp = np.load(B / scan_file), np.load(B / PF)
    S, P = Zs["grid"], Zp["grid"]; gx0, gy0, res = float(Zs["x0"]), float(Zs["y0"]), float(Zs["res"])
    out = {}
    for fam, v in rep["families"].items():
        app = Apparatus(v["apparatus"])
        i0, j0, nx, ny = v["raster_cells"]
        D = pool4(np.asarray(app.grid, np.float64))
        assert D.shape == (nx, ny), "design raster shape %s != tile %s" % (D.shape, (nx, ny))
        x = gx0 + res * (i0 + np.arange(nx)); y = gy0 + res * (j0 + np.arange(ny))
        tid = "app_%s" % ("ours" if v["apparatus"] == "ours" else "nist")
        mp = S[i0:i0 + nx, j0:j0 + ny].astype(np.float64); ph = built(P[i0:i0 + nx, j0:j0 + ny].astype(np.float64), x, y, G["tile_walls"][tid])
        de = D + float(v["z_shift"])
        m = sloped(D, res, 8.0, 25.0, D < 0.30)
        out[fam] = stats(mp, ph, de, m)
        if dump is not None:
            dump[fam] = dict(map=mp, phys=ph, design=de, mask=m, x=x - v["offset"][0], y=y - v["offset"][1])
    return out


def regular(B, root, fams=(("ext_wedges", "wedges"), ("ext_wedge_field", "wedge_field"), ("ext_slopes", "slopes")), src_goal=None):
    """map vs physics vs design (terrain-park source raster `height`, 2 cm, max-pooled to 4 cm) for the regular sloped families"""
    B = pathlib.Path(B); G = json.load(open(src_goal or B / GF))
    Zs, Zp = np.load(B / SF), np.load(B / PF)
    S, P = Zs["grid"], Zp["grid"]; gx0, gy0, res = float(Zs["x0"]), float(Zs["y0"]), float(Zs["res"])
    out = {}
    for fam, typ in fams:
        tiles = {}
        for t in G["tiles"]:
            if t["family"] == fam:
                tiles.setdefault(t["info"]["tile_id"], t)
        agg = None; per = []; srcs = {}
        for tid, t in sorted(tiles.items()):
            vers = [t["info"].get("source") or "extended_v5", "extended_v5", "extended_v5_train", "extended_v1"]
            si, sj = int((t["spawn"][0] - gx0) / res), int((t["spawn"][1] - gy0) / res)
            best = None
            for ver in dict.fromkeys(vers):
                p = pathlib.Path(root) / ver / (typ + ".npz")
                if not p.exists():
                    continue
                if p not in srcs:
                    z = np.load(p); srcs[p] = (z["height"], {str(n): k for k, n in enumerate(z["tile_id"])}, z["obstacle_mask"], z["height_top"])
                H, idx, OM, HT = srcs[p]
                if tid not in idx:
                    continue
                D = pool4(H[idx[tid]].astype(np.float64))
                # the 200 x 200 block that holds the spawn: search its origin on a coarse sample, then refine
                sub = D[::8, ::8]
                for a in range(max(si - 199, 0), min(si, S.shape[0] - 200) + 1):
                    for b in range(max(sj - 199, 0), min(sj, S.shape[1] - 200) + 1):
                        f = float((np.abs(S[a:a + 200:8, b:b + 200:8] - sub) <= 0.02).mean())
                        if best is None or f > best[0]:
                            best = (f, a, b, ver, D, pool4((OM[idx[tid]] != 0).astype(np.float64)) > 0, pool4(HT[idx[tid]].astype(np.float64)))
                if best and best[0] > 0.97:
                    break
            if best is None:
                per.append(dict(tile=tid, note="no source")); continue
            f, a, b, ver, D, om, ht = best
            mp = S[a:a + 200, b:b + 200].astype(np.float64)
            x = gx0 + res * (a + np.arange(200)); y = gy0 + res * (b + np.arange(200))
            ph = built(P[a:a + 200, b:b + 200].astype(np.float64), x, y, G["tile_walls"].get(tid, []))
            dz = float(np.median(mp - D))
            # walkable sloped floor: not an obstacle cell of the source (nor next to one), and nothing standing on it (height_top = height)
            m = sloped(D, res, 5.0, 35.0, ~ndi.binary_dilation(om | (ht - D > 0.01), iterations=2))
            r = stats(mp, ph, D + dz, m); r.update(tile=tid, source=ver, match=round(float((np.abs(mp - D - dz) <= 0.02).mean()), 4), origin=[a, b])
            per.append(r)
            if agg is None:
                agg = {k: 0 for k in r if k.endswith("over3") or k in ("cells", "bad")}; agg.update({k: 0.0 for k in r if k.endswith("_max")})
            for k in agg:
                agg[k] = max(agg[k], r[k]) if k.endswith("_max") else agg[k] + r[k]
        if agg:
            agg["bad_share"] = round(agg["bad"] / max(agg["cells"], 1), 5)
            agg["tiles"] = len(per); agg["min_match"] = min(r.get("match", 0) for r in per)
        out[fam] = dict(total=agg, tiles=per)
        print(fam, json.dumps(agg), flush=True)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "app":
        r = app_check(sys.argv[2]); json.dump(r, open(pathlib.Path(sys.argv[2]) / "slope_check.json", "w"), indent=1)
        for k, v in r.items():
            print(k, json.dumps(v))
        sys.exit(0 if all(passes(v) for v in r.values()) else 1)
    r = regular(sys.argv[2], sys.argv[3]); json.dump(r, open(sys.argv[4], "w"), indent=1)
