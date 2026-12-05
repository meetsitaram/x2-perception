"""Feet-through / floating check of reference clips against their own terrain (ACP agent 2026-11-30; user's bar of 2026-11-30 night).

Builds the stage-1 Dataset of a cfg (CPU), runs the clips' kinematics and compares the feet with the terrain the trainer loads: the
clip's props boxes (full rotation, Terrain) and the cfg's raster (hmap, bilinear like the MuJoCo height field).
Feet = the 12 collision spheres per foot of the X2 model (ankle_roll_link sphere geoms), the underside of the foot terrain box
(collides with boxes) and the 4 sole corners.

  THROUGH  = a foot sphere deeper than THROUGH_M (1 cm) in any box (exact sphere-box distance) or under the raster, or the foot
             terrain box's underside deeper than THROUGH_M in a box, on ANY frame. Collision geometry only (user 2026-11-30 late: pass /
             fail by spheres + foot box); the 4 sole-outline corners are reported apart (through_by_corners), not pass / fail.
  FLOATING = a planted foot whose lowest sphere or foot-box point is more than FLOAT_M (2 cm) above the surface on ANY planted frame. Planted = the
             recorded vertical foot force > 30 N (harvested clips: raw drive files, frames from the manifest's source), else (clips
             without raw data) sole speed < 0.15 m/s for >= 5 consecutive frames.
  FACE CONTACTS (reported, user 2026-11-30 late): frames where the foot terrain box's front (toe) or back (heel) face is within
             FACE_M (5 mm) of / inside an obstacle box: toe_face_frames / heel_face_frames per clip, clips with any per family.
Per family: clips, through, floating; per clip the worst depth / gap with its frame, foot, and the box (centre, half, kind) or raster.

    CUDA_VISIBLE_DEVICES= python tools/clip_props_check.py <cfg.json> <manifest.json> <out.json> [--raw dir1:dir2] [--families a,b]
"""
import argparse, collections, json, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from acp.data import Dataset  # noqa: E402
from gear_sonic.supermimic.kinematics import mv3  # noqa: E402

THROUGH_M, FLOAT_M, STANCE_V, STANCE_RUN, F_LOAD, FACE_M = 0.01, 0.02, 0.15, 5, 30.0, 0.005


def foot_spheres(model):
    import mujoco
    out = []
    for side in ("left", "right"):
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
        g = [i for i in range(model.ngeom) if model.geom_bodyid[i] == b and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]
        out.append((model.geom_pos[g].copy(), model.geom_size[g, 0].copy()))
    assert len(out[0][0]) == len(out[1][0]) > 0, "no foot spheres"
    return out


def foot_box_points(model):
    """(2, 15, 3) points on the underside of each foot's terrain box (assets._add_terrain_feet: collides with every box, not the
    height field) in the ankle frame. 2026-11-30 night: a loaded foot can rest on an obstacle edge on this box with every sole
    sphere past the edge (MuJoCo replay of 'floating' clips), so the support check needs it."""
    import mujoco
    out = []
    for side in ("left", "right"):
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_terrain")
        assert g >= 0, "no foot terrain box"
        q = model.geom_quat[g]; h = model.geom_size[g]
        Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, q); Rg = Rg.reshape(3, 3)
        u = np.array([[x, y, -1.0] for x in np.linspace(-1, 1, 5) for y in np.linspace(-1, 1, 3)]) * h
        out.append(model.geom_pos[g] + u @ Rg.T)
    return np.stack(out)


def foot_face_points(model):
    """(2, 2, 9, 3) points on the front (index 0, toe) and back (1, heel) faces of each foot's terrain box, ankle frame"""
    import mujoco
    out = []
    for side in ("left", "right"):
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_foot_terrain")
        q = model.geom_quat[g]; h = model.geom_size[g]
        Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, q); Rg = Rg.reshape(3, 3)
        f = []
        for sx in (1.0, -1.0):
            u = np.array([[sx, y, z] for y in np.linspace(-0.8, 0.8, 3) for z in np.linspace(-0.8, 0.8, 3)]) * h
            f.append(model.geom_pos[g] + u @ Rg.T)
        out.append(np.stack(f))
    return np.stack(out)


def raster_h(r, x, y):
    g = r["t"]; nx, ny = g.shape
    fx, fy = (x - r["x0"]) / r["res"], (y - r["y0"]) / r["res"]
    i0, j0 = torch.floor(fx).long(), torch.floor(fy).long()
    tx, ty = fx - i0, fy - j0

    def at(i, j):
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        return torch.where(ok, g[i.clamp(0, nx - 1), j.clamp(0, ny - 1)], torch.zeros_like(fx))
    return at(i0, j0) * (1 - tx) * (1 - ty) + at(i0 + 1, j0) * tx * (1 - ty) + at(i0, j0 + 1) * (1 - tx) * ty + at(i0 + 1, j0 + 1) * tx * ty


def box_sd(p, c, h, R):
    """signed distance of points p (n, 3) to boxes (K): outside Euclidean, inside -depth; (n, K)"""
    loc = torch.einsum("kji,nkj->nki", R, p[:, None, :] - c[None])
    q = loc.abs() - h[None]
    out = q.clamp(min=0).norm(dim=-1)
    ins = q.amax(-1).clamp(max=0)
    return out + ins


def box_top(x, y, c, h, R):
    """top z of each box along the vertical line through (x, y) (n,), -inf where the line misses; (n, K)"""
    BIG = 1e6
    dx, dy = x[:, None] - c[None, :, 0], y[:, None] - c[None, :, 1]
    lo = torch.full_like(dx, -BIG); hi = torch.full_like(dx, BIG)
    for k in range(3):
        ak = R[None, :, 0, k] * dx + R[None, :, 1, k] * dy - R[None, :, 2, k] * c[None, :, 2]
        dk = R[None, :, 2, k].expand_as(ak)
        hk = h[None, :, k]
        par = dk.abs() < 1e-6
        ds = torch.where(par, torch.ones_like(dk), dk)
        t1, t2 = (-hk - ak) / ds, (hk - ak) / ds
        inl = ak.abs() <= hk
        lo = torch.maximum(lo, torch.where(par, torch.where(inl, -BIG, BIG), torch.minimum(t1, t2)))
        hi = torch.minimum(hi, torch.where(par, torch.where(inl, BIG, -BIG), torch.maximum(t1, t2)))
    return torch.where(lo <= hi, hi, torch.full_like(hi, -1e9))


def raw_force(raw_dirs, src, cache):
    """(frames, 2) recorded vertical foot force of a harvested clip, or None"""
    if not src or "raw" not in src:
        return None
    f = src["raw"]
    if f not in cache:
        cache.clear()
        p = next((os.path.join(d, f) for d in raw_dirs if os.path.exists(os.path.join(d, f))), None)
        if p is None:
            cache[f] = None
        else:
            z = np.load(p); cache[f] = (z["X"], z["off"], json.loads(str(z["layout"])))
    if cache[f] is None:
        return None
    X, off, lay = cache[f]
    a, b = src["frames"]
    W = X[off[src["idx"]]:off[src["idx"] + 1]]
    return W[a:b, lay["Fz"][0]:lay["Fz"][0] + 2].astype(np.float32)          # columns 0, 1 = left, right foot (harvest_metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg"); ap.add_argument("manifest"); ap.add_argument("out")
    ap.add_argument("--raw", default=os.environ.get("CLIPCHECK_RAW", ""))
    ap.add_argument("--families", default="")
    ap.add_argument("--fz-shift", type=int, default=0, help="diagnosis: planted from Fz shifted by this many frames (+ = later)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    M = json.load(open(a.manifest))
    fam = {c["clip"]: c["family"] for c in M["clips"]}; src = {c["clip"]: c.get("source") for c in M["clips"]}
    fsel = set(x for x in a.families.split(",") if x)
    raw_dirs = [d for d in a.raw.split(":") if d]
    data = Dataset(a.cfg, torch.device("cpu"))
    m, T = data.motion, data.terrain
    link = data.kin.body_index(["left_ankle_roll_link", "right_ankle_roll_link"])
    sph = foot_spheres(data.x2.model)
    SP = torch.tensor(np.stack([s[0] for s in sph]), dtype=torch.float32)            # (2, S, 3) ankle frame
    SR = torch.tensor(np.stack([s[1] for s in sph]), dtype=torch.float32)            # (2, S)
    nS = SP.shape[1]
    FB = torch.tensor(foot_box_points(data.x2.model), dtype=torch.float32)          # (2, 15, 3)
    FF = torch.tensor(foot_face_points(data.x2.model), dtype=torch.float32).reshape(2, 18, 3)   # (2, 18, 3): 9 toe, 9 heel
    corners = data.corners
    rows, per, cache = [], collections.defaultdict(lambda: collections.defaultdict(list)), {}
    no_raw = collections.Counter()
    for ci, name in enumerate(m.names):
        base = name.split("/", 1)[-1].split("#")[0]
        fm = fam.get(base)
        if fm is None or (fsel and fm not in fsel):
            continue
        s, n = int(m.clip_start[ci]), int(m.clip_len[ci])
        f = torch.arange(s, s + n)
        P, Rb, _, _ = data.kin.forward(*m.ref_state(f))
        Pa, Ra = P[:, link], Rb[:, link]                                             # (n, 2, 3), (n, 2, 3, 3)
        ps = Pa[:, :, None, :] + torch.einsum("nfij,fsj->nfsi", Ra, SP)                # (n, 2, S, 3) sphere centres
        pc = Pa[:, :, None, :] + mv3(Ra[:, :, None, :, :], corners)                   # (n, 2, 4, 3)
        pb = Pa[:, :, None, :] + torch.einsum("nfij,fsj->nfsi", Ra, FB)                # (n, 2, 15, 3) foot box underside
        flat_s, flat_c = ps.reshape(-1, 3), pc.reshape(-1, 3)
        flat_b = pb.reshape(-1, 3)
        flat_f = (Pa[:, :, None, :] + torch.einsum("nfij,fsj->nfsi", Ra, FF)).reshape(-1, 3)   # (n*2*18, 3)
        sd_f = torch.full((len(flat_f),), 9.0)
        pen_b = torch.zeros(len(flat_b)); gap_b = torch.full((len(flat_b),), 9.0)
        rr = SR[None].expand(n, 2, nS).reshape(-1)
        # raster
        hr_s = raster_h(T.raster, flat_s[:, 0], flat_s[:, 1]) if T.raster is not None else torch.zeros(len(flat_s))
        hr_c = raster_h(T.raster, flat_c[:, 0], flat_c[:, 1]) if T.raster is not None else torch.zeros(len(flat_c))
        pen_s = hr_s - (flat_s[:, 2] - rr)                                           # sphere bottom under the raster
        gap_s = (flat_s[:, 2] - rr) - hr_s
        top_c = hr_c.clone()
        kind_s = torch.full((len(flat_s),), -1, dtype=torch.long)
        act = T.boxes[ci, :, 4] > 0
        if bool(act.any()):
            c, h = T.boxes[ci, act, :3], T.bhalf[ci, act]
            R = T.rot[ci, act] if T.rot is not None else None
            if R is None:
                yw = T.boxes[ci, act, 3]; cy, sy = torch.cos(yw), torch.sin(yw); z0, o1 = torch.zeros_like(cy), torch.ones_like(cy)
                R = torch.stack((torch.stack((cy, -sy, z0), -1), torch.stack((sy, cy, z0), -1), torch.stack((z0, z0, o1), -1)), -2)
            # only boxes near the feet's path
            fxy = flat_s[:, :2]
            lo_, hi_ = fxy.min(0).values - 1.0, fxy.max(0).values + 1.0
            ext = (R.abs() @ h[..., None])[..., 0]
            near = ((c[:, :2] + ext[:, :2]) >= lo_).all(-1) & ((c[:, :2] - ext[:, :2]) <= hi_).all(-1)
            idx_all = torch.nonzero(act).squeeze(-1)[near]
            c, h, R = c[near], h[near], R[near]
            if len(c):
                for k0 in range(0, len(flat_s), 24000):
                    sl = slice(k0, k0 + 24000)
                    sd = box_sd(flat_s[sl], c, h, R) - rr[sl, None]                  # < 0: sphere inside the box by -sd
                    dmin, kk = sd.min(-1)
                    better = -dmin > pen_s[sl]
                    pen_s[sl] = torch.where(better, -dmin, pen_s[sl]); kind_s[sl] = torch.where(better, idx_all[kk], kind_s[sl])
                    tb = box_top(flat_s[sl, 0], flat_s[sl, 1], c, h, R).amax(-1)
                    gap_s[sl] = torch.minimum(gap_s[sl], (flat_s[sl, 2] - rr[sl]) - torch.maximum(tb, hr_s[sl]))
                for k0 in range(0, len(flat_c), 24000):
                    sl = slice(k0, k0 + 24000)
                    top_c[sl] = torch.maximum(top_c[sl], box_top(flat_c[sl, 0], flat_c[sl, 1], c, h, R).amax(-1))
                for k0 in range(0, len(flat_b), 24000):
                    sl = slice(k0, k0 + 24000)
                    pen_b[sl] = (-box_sd(flat_b[sl], c, h, R).amin(-1)).clamp(min=0)
                    tb = box_top(flat_b[sl, 0], flat_b[sl, 1], c, h, R).amax(-1)
                    gap_b[sl] = torch.where(tb > -1e8, flat_b[sl, 2] - tb, gap_b[sl])
                for k0 in range(0, len(flat_f), 24000):
                    sl = slice(k0, k0 + 24000)
                    sd_f[sl] = box_sd(flat_f[sl], c, h, R).amin(-1)
        pen_s = pen_s.view(n, 2, nS); gap_s = gap_s.view(n, 2, nS); kind_s = kind_s.view(n, 2, nS)
        pen_c = (top_c - flat_c[:, 2]).view(n, 2, 4)
        pen_fb = pen_b.view(n, 2, -1).amax(-1)
        pen = torch.maximum(pen_s.amax(-1), pen_fb)                                  # (n, 2) collision geometry: spheres + foot box
        pen_sp, pen_cn = pen_s.amax(-1), pen_c.amax(-1)                              # corners: reported only
        face = (sd_f < FACE_M).view(n, 2, 2, 9).any(-1)                              # (n, 2 feet, toe / heel)
        toe_ff, heel_ff = int(face[:, :, 0].any(-1).sum()), int(face[:, :, 1].any(-1).sum())
        gapf = torch.minimum(gap_s.amin(-1), gap_b.view(n, 2, -1).amin(-1))          # (n, 2) lowest sphere / foot-box point above the surface
        Fz = raw_force(raw_dirs, src.get(base), cache) if raw_dirs else None
        if Fz is not None:                                                          # loader segments (acp.data SEG_S / SEG_MAX_S): name#i
            from acp.data import SEG_S, SEG_MAX_S
            Tf = len(Fz); k_ = 1 if (Tf - 1) / 50.0 <= SEG_MAX_S else int(np.ceil(((Tf - 1) / 50.0) / SEG_S))
            e_ = np.linspace(0, Tf - 1, k_ + 1).round().astype(int)
            i_ = int(name.split("#")[1]) if "#" in name else 0
            Fz = Fz[e_[i_]:e_[i_ + 1] + 1] if i_ < k_ else None
            if Fz is not None and a.fz_shift:
                Fz = np.roll(Fz, a.fz_shift, axis=0)
        if Fz is not None and len(Fz) == n:
            planted = torch.as_tensor(Fz > F_LOAD); pk = "force"
        else:
            no_raw[fm] += 1; pk = "speed"
            ctr = pc.mean(2); v = torch.zeros(n, 2); v[1:] = (ctr[1:] - ctr[:-1]).norm(dim=-1) * 50.0; v[0] = 1.0
            st = (v < STANCE_V).numpy(); planted = np.zeros_like(st)
            for ft in range(2):
                run = 0
                for t in range(n):
                    run = run + 1 if st[t, ft] else 0
                    if run >= STANCE_RUN:
                        planted[t - run + 1:t + 1, ft] = True
            planted = torch.as_tensor(planted)
        thr = bool((pen > THROUGH_M).any()); gp = torch.where(planted, gapf, torch.full_like(gapf, -1.0))
        flt = bool((gp > FLOAT_M).any())
        t_p = int(pen.max(-1).values.argmax()); f_p = int(pen[t_p].argmax())
        t_g = int(gp.max(-1).values.argmax()); f_g = int(gp[t_g].argmax())
        kb = int(kind_s[t_p, f_p].max())
        r = dict(clip=name, family=fm, through=thr, floating=flt, planted_by=pk, max_depth_m=round(float(pen.max()), 4), depth_frame=t_p, depth_foot=f_p,
                 depth_frames_over=int((pen > THROUGH_M).any(-1).sum()), max_planted_gap_m=round(float(gp.max()), 4), gap_frame=t_g, gap_foot=f_g,
                 gap_frames_over=int((gp > FLOAT_M).any(-1).sum()), frames=n, toe_face_frames=toe_ff, heel_face_frames=heel_ff,
                 sphere_max_depth_m=round(float(pen_sp.max()), 4), footbox_max_depth_m=round(float(pen_fb.max()), 4), corner_max_depth_m=round(float(pen_cn.max()), 4),
                 depth_box=None if kb < 0 else dict(k=kb, center=[round(float(x), 3) for x in T.boxes[ci, kb, :3]],
                                                    half=[round(float(x), 3) for x in T.bhalf[ci, kb]]))
        rows.append(r)
        q = per[fm]; q["through"].append(thr); q["floating"].append(flt); q["depth"].append(r["max_depth_m"]); q["gap"].append(r["max_planted_gap_m"])
        q["sph"].append(r["sphere_max_depth_m"] > THROUGH_M); q["cor"].append(r["corner_max_depth_m"] > THROUGH_M)
        q["fb"].append(r["footbox_max_depth_m"] > THROUGH_M); q["toe"].append(toe_ff > 0); q["heel"].append(heel_ff > 0)
    summ = {f: dict(clips=len(q["through"]), through=int(sum(q["through"])), floating=int(sum(q["floating"])), planted_by_speed=no_raw.get(f, 0), through_by_spheres=int(sum(q["sph"])), through_by_footbox=int(sum(q["fb"])), corners_over_1cm_reported=int(sum(q["cor"])),
                    clips_toe_face_contact=int(sum(q["toe"])), clips_heel_face_contact=int(sum(q["heel"])),
                    median_max_depth_m=sorted(q["depth"])[len(q["depth"]) // 2], median_max_planted_gap_m=sorted(q["gap"])[len(q["gap"]) // 2])
            for f, q in sorted(per.items())}
    json.dump(dict(cfg=a.cfg, rule=__doc__.split("\n\n")[1], families=summ, clips=rows), open(a.out, "w"), indent=1)
    for f, v in summ.items():
        print(f, v)
    print("TOTAL through", sum(v["through"] for v in summ.values()), "floating", sum(v["floating"] for v in summ.values()))


if __name__ == "__main__":
    main()
