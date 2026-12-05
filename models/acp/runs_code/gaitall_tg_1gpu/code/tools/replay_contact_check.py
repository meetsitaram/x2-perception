"""Physics-truth foot penetration of harvested reference clips (ACP agent 2026-11-30 night, diagnosis for clip_props_check.py).

Replays the recorded qpos of each clip (raw drive file, frames from the manifest's source) in a CPU MuJoCo model of its own goal tile
exactly as the harvest drive built it (X2 + phys raster as height field, crop around the tile + the tile's boxes and walls as
static boxes, full rotation) and reads MuJoCo's own contacts: the deepest foot-geom contact per frame (sole spheres, foot terrain box)
and whether it is the height field or a box. A clip deep in the props check but not here = props / check mismatch; deep here too =
the walk itself penetrates in the simulator (soft contact or a real fault).

    CUDA_VISIBLE_DEVICES= python tools/replay_contact_check.py <manifest.json> <goal_tiles.json> <phys raster.npz> <out.json>
        --raw d1:d2 [--families a,b] [--per-family N] [--clips c1,c2]
"""
import argparse, collections, json, os, sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gear_sonic.supermimic.assets import build_x2  # noqa: E402

CROP = 7.0
HALF_MIN = 0.005


def box_q(b):
    if b.get("quat") is not None:
        return [float(x) for x in b["quat"]]
    y = float(b.get("yaw", 0.0)); return [np.cos(y / 2), 0.0, 0.0, np.sin(y / 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("goals"); ap.add_argument("phys"); ap.add_argument("out")
    ap.add_argument("--raw", required=True); ap.add_argument("--families", default=""); ap.add_argument("--per-family", type=int, default=0)
    ap.add_argument("--clips", default="")
    ap.add_argument("--src-prefix", default="", help="only clips whose raw file starts with this (ba = v5s drive, bt = v5t, bu = v5u)")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th selected clip from k (parallel CPU runs)")
    a = ap.parse_args()
    os.environ.setdefault("ACP_HF_FIX", "1")
    M = json.load(open(a.manifest)); G = json.load(open(a.goals)); TW = G.get("tile_walls") or {}
    by = {t["name"]: t for t in G["tiles"]}
    z = np.load(a.phys); grid = np.nan_to_num(np.maximum(z["grid"], 0.0)).astype(np.float32); x0, y0, res = float(z["x0"]), float(z["y0"]), float(z["res"])
    fs = set(x for x in a.families.split(",") if x); cs = set(x for x in a.clips.split(",") if x)
    sel, cnt = [], collections.Counter()
    for c in M["clips"]:
        if cs and c["clip"] not in cs:
            continue
        if fs and c["family"] not in fs:
            continue
        if a.per_family and cnt[c["family"]] >= a.per_family:
            continue
        if c["route"] not in by:
            continue
        if a.src_prefix and not str((c.get("source") or {}).get("raw", "")).startswith(a.src_prefix):
            continue
        cnt[c["family"]] += 1; sel.append(c)
    sel.sort(key=lambda c: c["route"])
    k_, n_ = map(int, a.shard.split("/"))
    rts = sorted({c["route"] for c in sel})
    keep_r = set(rts[k_::n_])
    sel = [c for c in sel if c["route"] in keep_r]
    raws = [d for d in a.raw.split(":") if d]
    rows, models, rawc = [], {}, {}
    for c in sel:
        t = by[c["route"]]
        if c["route"] not in models:
            P = np.array([t["spawn"][:2]] + [w[:2] for w in t["route"]], float)
            lo, hi = P.min(0) - CROP, P.max(0) + CROP
            i0, i1 = max(0, int((lo[0] - x0) / res)), min(grid.shape[0], int((hi[0] - x0) / res) + 1)
            j0, j1 = max(0, int((lo[1] - y0) / res)), min(grid.shape[1], int((hi[1] - y0) / res) + 1)
            ras = dict(grid=grid[i0:i1, j0:j1], x0=x0 + i0 * res, y0=y0 + j0 * res, res=res)
            walls = [dict(center=[float(v) for v in b["center"]], half=[float(v) for v in b["half"]], quat=box_q(b)) for b in t.get("boxes", [])]
            walls += [dict(center=[float(v) for v in w[:3]], half=[float(v) for v in w[3:6]], quat=[float(v) for v in w[6:10]])
                      for w in TW.get((t.get("info") or {}).get("tile_id"), [])]
            for w_ in walls:                                          # v5u homes: 12 zero-thickness panels (half 0); MuJoCo needs > 0
                w_["half"] = [max(v, HALF_MIN) for v in w_["half"]]
            models.clear()
            x = build_x2(os.environ.get("ACP_PLANT") or None, raster=ras, foot_terrain=True, walls=walls)
            m = x.model; d = mujoco.MjData(m)
            foot_b = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")}
            hf = {i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_HFIELD}
            models[c["route"]] = (m, d, foot_b, hf)
        m, d, foot_b, hf = models[c["route"]]
        s = c.get("source") or {}
        f = s.get("raw")
        p = next((os.path.join(r, f) for r in raws if f and os.path.exists(os.path.join(r, f))), None)
        if p is None:
            rows.append(dict(clip=c["clip"], family=c["family"], error="no raw")); continue
        if p not in rawc:
            rawc.clear(); zz = np.load(p); rawc[p] = (zz["X"], zz["off"], json.loads(str(zz["layout"])))
        X, off, lay = rawc[p]
        fa, fb = s["frames"]
        Q = X[off[s["idx"]]:off[s["idx"] + 1]][fa:fb, lay["qpos"][0]:lay["qpos"][1]]
        Fz = X[off[s["idx"]]:off[s["idx"] + 1]][fa:fb, lay["Fz"][0]:lay["Fz"][0] + 2]
        n = len(Q); dep = np.zeros(n); kind = np.zeros(n, int); dep_sph = np.zeros(n)
        for k in range(n):
            d.qpos[:] = Q[k, :m.nq]
            mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
            for i in range(d.ncon):
                ct = d.contact[i]
                b1, b2 = m.geom_bodyid[ct.geom1], m.geom_bodyid[ct.geom2]
                if (b1 in foot_b) == (b2 in foot_b):
                    continue
                g_other = ct.geom2 if b1 in foot_b else ct.geom1
                g_foot = ct.geom1 if b1 in foot_b else ct.geom2
                if m.geom_bodyid[g_other] != 0:
                    continue
                pen = -float(ct.dist)
                if pen > dep[k]:
                    dep[k] = pen; kind[k] = 1 if g_other in hf else 2
                if m.geom_type[g_foot] == mujoco.mjtGeom.mjGEOM_SPHERE and pen > dep_sph[k]:
                    dep_sph[k] = pen
        kmax = int(dep.argmax())
        rows.append(dict(clip=c["clip"], family=c["family"], frames=n, max_depth_m=round(float(dep.max()), 4), frame=kmax,
                         on=["none", "hfield", "box"][kind[kmax]], max_sphere_depth_m=round(float(dep_sph.max()), 4),
                         p99_depth_m=round(float(np.percentile(dep, 99)), 4), frames_over_1cm=int((dep > 0.01).sum()),
                         fz_at_max=[round(float(v), 1) for v in Fz[kmax]]))
    per = collections.defaultdict(list)
    for r in rows:
        if "max_depth_m" in r:
            per[r["family"]].append(r)
    summ = {f: dict(clips=len(v), over_1cm=sum(r["max_depth_m"] > 0.01 for r in v), median_max_depth_m=float(np.median([r["max_depth_m"] for r in v])),
                    p90_max_depth_m=float(np.percentile([r["max_depth_m"] for r in v], 90)), on=dict(collections.Counter(r["on"] for r in v)))
            for f, v in sorted(per.items())}
    json.dump(dict(families=summ, clips=rows), open(a.out, "w"), indent=1)
    for f, v in summ.items():
        print(f, v)


if __name__ == "__main__":
    main()
