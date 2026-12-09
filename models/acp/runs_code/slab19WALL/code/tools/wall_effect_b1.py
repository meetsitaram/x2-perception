"""Effect check (2026-12-07, X24): replay saved B1 approach + turn episodes (body positions from the eval's qpos, ours_v4 frame) through the
slab19 wall-proximity term as training computes it on the ext_app_nist route map: max(exact box tops at the probe point, bilinear patch).
  A  map before (ACP_SEEN_TALL_WALLS off), radii before (all bodies 1 at <= 0.05 m, 0 at 0.29 m), feet + pelvis  = what runs trained with
  B  map after, radii before
  C  map after, proposed radii (feet 0.17 / 0.33, pelvis 0.25 / 0.41) + elbows and wrists (0.08 / 0.24, wall up to the arm)
Per episode: the term's cost per second (weight 30) summed over bodies, mean over B1 frames; and split by the replayed clearance of the
feet / hands to the panel (touching < 1 cm, near 1-10 cm, clear > 15 cm).
Usage: python tools/wall_effect_b1.py <data cfg> <b1_bodies.npz> <out.md>"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import acp.route_seen as RS  # noqa: E402
import audit_seen_phys as AS  # noqa: E402
from gear_sonic.supermimic.terrain import Terrain  # noqa: E402

# ours_v4 -> training tile frame offset and the B1 station / panel probe point (ours_v4 frame): local values, never in tracked files
DX, DY, DZ = (float(v) for v in os.environ["NIST_TILE_OFFSET"].split(","))      # eval/out/slab19D/fence_B1_maps/maps_b1.py
B1X, B1Y, PX, PY = (float(v) for v in os.environ["NIST_B1_PROBE"].split(","))
W, WALL_H, DT = 30.0, 0.45, 0.02


def main():
    cfg, bod, out = sys.argv[1:4]
    c = json.load(open(cfg)); d = c["dir"]
    J = lambda f: f if os.path.isabs(f) else os.path.join(d, f)
    g = c["goal_tiles"]; gt = json.load(open(J(g["file"] if isinstance(g, dict) else g)))
    PH = AS.load(J(c["hmap_phys"])); grid, phys = PH[:3], PH[3]
    TW = gt.get("tile_walls", {})
    B1 = np.array([B1X + DX, B1Y + DY])
    tile = None
    for t in gt["tiles"]:
        if t["family"] != "ext_app_nist":
            continue
        win = RS.patch_window(t["spawn"], t["route"], grid, phys.shape)
        i, j = (B1 - np.array(grid[:2])) / grid[2]
        if win[0] + 10 < i < win[0] + win[2] - 10 and win[1] + 10 < j < win[1] + win[3] - 10:
            tile = t; break
    assert tile is not None, "no ext_app_nist tile whose patch holds B1"
    pts = np.array([tile["spawn"][:3]] + [w[:3] for w in tile["route"]], float)
    boxes = AS.wall_rows(TW.get((tile.get("info") or {}).get("tile_id"), []), int(c.get("wall_slots", 0)), pts[:, :2]) + list(tile["boxes"])
    win = RS.patch_window(tile["spawn"], tile["route"], grid, phys.shape)
    rz = RS.route_z([tile["spawn"][:3]] + [w[:3] for w in tile["route"]])
    P = {}
    for on in (0, 1):
        RS.TALL_WALLS = bool(on)
        P[on] = RS.tile_patch(boxes, phys, grid, win, "cpu", route=rz)
    T = Terrain(["t"], {"t": boxes}, "cpu", "", world_slots=True)
    x0, y0, res = grid; i0, j0, nx, ny = win

    def hfun(on):
        Pt = P[on]

        def f(wx, wy):
            top = T.height(wx.reshape(1, -1), wy.reshape(1, -1), torch.zeros(1, dtype=torch.long), with_raster=False)[0].reshape(wx.shape)
            fi, fj = (wx - x0) / res - i0, (wy - y0) / res - j0
            a, b = fi.floor().long(), fj.floor().long(); ax, ay = fi - a, fj - b
            at = lambda ii, jj: Pt[ii.clamp(0, nx - 1), jj.clamp(0, ny - 1)]
            h = at(a, b) * (1 - ax) * (1 - ay) + at(a + 1, b) * ax * (1 - ay) + at(a, b + 1) * (1 - ax) * ay + at(a + 1, b + 1) * ax * ay
            return torch.maximum(top, h)
        return f

    def cost(f, X_, radii, arms):
        """X_ (n, 7, 3) ankles L R, pelvis, elbows L R, wrists L R (training frame) -> (n,) summed charge"""
        n = X_.shape[0]
        ctr = X_[:, :3, :2]
        gp = f(X_[:, 2, 0], X_[:, 2, 1])
        ref = torch.stack((X_[:, 0, 2] - 0.073, X_[:, 1, 2] - 0.073, gp), 1)
        thr = ref + WALL_H
        r0 = [radii["feet"][0]] * 2 + [radii["pelvis"][0]]; r1 = [radii["feet"][1]] * 2 + [radii["pelvis"][1]]; wb = [1.0] * 3
        if arms:
            ctr = torch.cat((ctr, X_[:, 3:, :2]), 1)
            thr = torch.cat((thr, torch.maximum(gp[:, None] + WALL_H, X_[:, 3:, 2] - 0.10)), 1)
            r0 += [0.08] * 4; r1 += [0.24] * 4; wb += [1.0] * 4
        r0, r1, wb = torch.tensor(r0), torch.tensor(r1), torch.tensor(wb)
        rad = torch.arange(0.05, float(r1.max()) + 0.001, 0.04)
        ang = torch.arange(8).float() * math.pi / 4
        dx = (rad[:, None] * torch.cos(ang)[None]).flatten(); dy = (rad[:, None] * torch.sin(ang)[None]).flatten()
        nb = ctr.shape[1]
        hh = f((ctr[..., 0:1] + dx).reshape(n, -1), (ctr[..., 1:2] + dy).reshape(n, -1)).reshape(n, nb, len(rad), 8)
        tall = (hh > thr[..., None, None]).any(-1) & (rad[None, None] <= r1[None, :, None] + 1e-6)
        rmin = torch.where(tall, rad[None, None], torch.full_like(rad[None, None].expand_as(tall), 9.0)).amin(-1)
        cc = ((r1[None] - rmin) / (r1[None] - r0[None])).clamp(0.0, 1.0)
        return (cc * wb[None]).sum(-1), cc

    Z = np.load(bod)
    eps = sorted(set(k.split("|")[0] for k in Z.files))
    OLD = dict(feet=(0.05, 0.29), pelvis=(0.05, 0.29)); NEW = dict(feet=(0.17, 0.33), pelvis=(0.25, 0.41))
    agg = {}
    for e in eps:
        X_ = torch.as_tensor(Z[e + "|P"]) + torch.tensor([DX, DY, DZ])
        clr = Z[e + "|clr"]                                     # foot, hand, arm clearance to the panel (m)
        res_ = {}
        for nm, on, rad, arms in (("A", 0, OLD, False), ("B", 1, OLD, False), ("C", 1, NEW, True)):
            s, cc = cost(hfun(on), X_, rad, arms)
            res_[nm] = (W * s).numpy(); res_[nm + "_foot"] = cc[:, :2].amax(1).numpy()
            if arms:
                res_[nm + "_arm"] = cc[:, 3:].amax(1).numpy()
        lab = e.split("/")[0]
        A_ = agg.setdefault(lab, dict(eps=0, frames=0, A=[], B=[], C=[], ft_touch=[], ft_clear=[], hd_touch=[], hd_clear=[]))
        A_["eps"] += 1; A_["frames"] += len(clr)
        for nm in "ABC":
            A_[nm].append(float(res_[nm].mean()))
        tf, cf = clr[:, 0] < 0.01, clr[:, 0] > 0.15
        th, ch = clr[:, 1] < 0.01, clr[:, 1] > 0.15
        A_["ft_touch"].append([float(res_[k + "_foot"][tf].mean()) if tf.any() else np.nan for k in "ABC"])
        A_["ft_clear"].append([float(res_[k + "_foot"][cf].mean()) if cf.any() else np.nan for k in "ABC"])
        A_["hd_touch"].append([float(res_["C_arm"][th].mean()) if th.any() else np.nan])
        A_["hd_clear"].append([float(res_["C_arm"][ch].mean()) if ch.any() else np.nan])
    L = ["# Effect check: the wall term on replayed B1 episodes (tile %s; map at B1 panel tail before %.2f m / after %.2f m)" % (
        tile["name"], float(hfun(0)(torch.tensor([PX + DX]), torch.tensor([PY + DY]))[0]) - DZ, float(hfun(1)(torch.tensor([PX + DX]), torch.tensor([PY + DY]))[0]) - DZ), "",
         "A = as trained (map before, radii before, feet + pelvis); B = map after, radii before; C = map after, proposed radii + elbows / wrists.", "",
         "| episodes | B1 frames | term cost / s, mean over B1 frames: A / B / C | foot charge (0-1) when a foot touches the panel: A / B / C | ... when the feet are > 15 cm clear: A / B / C | arm charge (C) when a hand touches / is > 15 cm clear |",
         "|---|---|---|---|---|---|"]
    for lab, A_ in agg.items():
        ft, fc = np.nanmean(np.array(A_["ft_touch"]), 0), np.nanmean(np.array(A_["ft_clear"]), 0)
        L.append("| %s (%d) | %d | %.1f / %.1f / %.1f | %.2f / %.2f / %.2f | %.2f / %.2f / %.2f | %.2f / %.2f |" % (
            lab, A_["eps"], A_["frames"], np.mean(A_["A"]), np.mean(A_["B"]), np.mean(A_["C"]), *ft, *fc,
            float(np.nanmean(A_["hd_touch"])), float(np.nanmean(A_["hd_clear"]))))
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
