"""T2 / T3 / T4 of the student stairs plan (5b), CPU only, on recorded NIST r3 stairs clips (kit_S/clip_rec.sh: teacher on true maps,
waist camera pitch -2.0, delay 60-120 ms, ray-cast depth) -> OUT.json + a printed verdict.

T2 sampling: the label's fine map (2.5 cm) read at the tracker's 63 points bilinear vs nearest-cell, against the true scan at the
   points, tracker points within 4 cm of a true step > 3 cm: |err| p50 / p90 and bias. Decides --track-sample.
T3 coverage: on stair frames, share of tracker points whose 2.5 cm world cell had a depth return in the last 0.5 s (frames t-12..t,
   the student's memory) and in the last 1.0 s (t-25..t). Plan rule: lags 16 / 20 / 25 only if >= 20 % of the points are unseen in
   0.5 s but seen within 1.0 s.
T4 loss tests on the same clips (label y as the "prediction" with controlled defects):
   a) a riser smeared into a ramp (3-cell box filter along x) scores worse than a sharp map with 0.5 cm noise, by a larger factor
      under the new tracker loss (edge w 8, under x2) than under the old one, and the grad loss sees it
   b) an edge moved 1 cell (2.5 cm) ahead: edge position |shift| p50 = 2.5 cm (the val metric measures what it says)
   c) nearest and bilinear agree on a flat map; model.track_nearest survives TorchScript export
   d) zero-init lag channels: not built (T3 decides; see verdict)
   e) train_fine.py runs 1 epoch x 8 steps on CPU with every new flag (TRAIN_DEV=cpu) and writes student_last.pt

    python t234.py CLIP_DATA_DIR OUT.json
"""
from __future__ import annotations

import glob
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_fine as TF  # noqa: E402
from fine_student import FineStudent, NX, NY, RES, X0, acp_points  # noqa: E402


def load(d):
    E = []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f)
        E.append(dict(f=f, depth=z["depth"], cam=z["cam_T"].astype(np.float32), fine=z["fine"].astype(np.float32),
                      track=z["scan_track"].astype(np.float32), root=z["root"], prop=z["prop"].astype(np.float32),
                      st=TF.stair_frames(z["fine"], z["root"])))
    return E


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def t2(model, E):
    out = {}
    for mode in ("bilinear", "nearest"):
        errs = []
        for e in E:
            idx = np.nonzero(e["st"])[0]
            y = torch.from_numpy(e["fine"][idx]); yt = torch.from_numpy(e["track"][idx])
            g = model.g_track[None, None].expand(len(idx), 1, -1, 2)
            tr = F.grid_sample(y[:, None], g, mode=mode, align_corners=True)[:, 0, 0]
            band = TF.at_track(model, TF.edge_band(y, 1))
            errs.append((tr - yt)[band].numpy())
        v = np.concatenate(errs)
        out[mode] = dict(n=int(len(v)), p50_cm=round(100 * float(np.median(np.abs(v))), 2), p90_cm=round(100 * float(np.percentile(np.abs(v), 90)), 2),
                         bias_cm=round(100 * float(np.median(v)), 2), under_2cm_share=round(float((v < -0.02).mean()), 4))
    out["choice"] = "nearest" if out["nearest"]["p90_cm"] < out["bilinear"]["p90_cm"] - 0.2 else "bilinear"
    return out


def t3(model, E):
    _, tp = acp_points()
    tp = tp.numpy()
    H, W = E[0]["depth"].shape[1:]
    rays = model.rays.numpy()
    res = dict(n=0, seen05=0, seen10=0, unseen05_seen10=0)
    for e in E:
        T = len(e["depth"])
        cells = []
        for t in range(T):                                          # world cells with a depth return, per frame
            z = e["depth"][t].astype(np.float32).reshape(-1) / 1000.0
            ok = z > 0
            P = rays[ok] * (z[ok] / rays[ok, 0])[:, None]
            R, p = e["cam"][t, :9].reshape(3, 3), e["cam"][t, 9:]
            P = P @ R.T + p                                         # heading frame, relative to the root
            yaw = yaw_of(e["root"][t, 3:7]); c, s = np.cos(yaw), np.sin(yaw)
            wx = e["root"][t, 0] + c * P[:, 0] - s * P[:, 1]; wy = e["root"][t, 1] + s * P[:, 0] + c * P[:, 1]
            cells.append(set(zip(np.round(wx / RES).astype(int).tolist(), np.round(wy / RES).astype(int).tolist())))
        for t in np.nonzero(e["st"])[0]:
            if t < 25:
                continue
            yaw = yaw_of(e["root"][t, 3:7]); c, s = np.cos(yaw), np.sin(yaw)
            px = e["root"][t, 0] + c * tp[:, 0] - s * tp[:, 1]; py = e["root"][t, 1] + s * tp[:, 0] + c * tp[:, 1]
            keys = list(zip(np.round(px / RES).astype(int).tolist(), np.round(py / RES).astype(int).tolist()))
            s05 = set().union(*cells[t - 12:t + 1]); s10 = set().union(*cells[t - 25:t + 1])
            a = np.array([k in s05 for k in keys]); b = np.array([k in s10 for k in keys])
            res["n"] += len(keys); res["seen05"] += int(a.sum()); res["seen10"] += int(b.sum()); res["unseen05_seen10"] += int((~a & b).sum())
    n = max(1, res["n"])
    res.update(seen05_share=round(res["seen05"] / n, 4), seen10_share=round(res["seen10"] / n, 4),
               unseen05_seen10_share=round(res["unseen05_seen10"] / n, 4))
    res["add_lags"] = res["unseen05_seen10_share"] >= 0.20
    return res


def t4(model, E):
    R = {}
    ys = [torch.from_numpy(e["fine"][np.nonzero(e["st"])[0]]) for e in E]
    yts = [torch.from_numpy(e["track"][np.nonzero(e["st"])[0]]) for e in E]
    y = torch.cat(ys); yt = torch.cat(yts)
    g = torch.Generator().manual_seed(0)
    sharp = y + 0.005 * torch.randn(y.shape, generator=g)
    k = torch.ones(1, 1, 3, 1) / 3.0
    smeared = F.conv2d(F.pad(y[:, None], (0, 0, 1, 1), mode="replicate"), k)[:, 0]
    shifted = torch.cat((y[:, :1], y[:, :-1]), 1)                   # map content moved 1 cell to +x: edges read 2.5 cm further ahead
    def losses(m):
        tr = F.grid_sample(m[:, None], model.g_track[None, None].expand(len(m), 1, -1, 2), align_corners=True)[:, 0, 0]
        return dict(old=float(F.smooth_l1_loss(tr, yt, beta=0.01)), new=float(TF.track_loss(model, tr, yt, y, 8.0, 2.0)),
                    grad=float(TF.grad_loss(m, y)))
    Ls, Lm = losses(sharp), losses(smeared)
    R["a"] = dict(sharp=Ls, smeared=Lm, ratio_old=round(Lm["old"] / Ls["old"], 3), ratio_new=round(Lm["new"] / Ls["new"], 3),
                  ratio_grad=round(Lm["grad"] / max(Ls["grad"], 1e-9), 3))
    R["a"]["pass"] = Lm["new"] > Ls["new"] and R["a"]["ratio_new"] > R["a"]["ratio_old"] and Lm["grad"] > Ls["grad"]
    pos_shift = np.array(TF.edge_positions(shifted.numpy(), y.numpy())); pos_same = np.array(TF.edge_positions(y.numpy(), y.numpy()))
    R["b"] = dict(n=int(len(pos_shift)), shifted_p50_cm=round(100 * float(np.median(pos_shift)), 2), exact_p50_cm=round(100 * float(np.median(np.abs(pos_same))), 2))
    R["b"]["pass"] = len(pos_shift) > 20 and abs(R["b"]["shifted_p50_cm"] - 2.5) < 0.3 and R["b"]["exact_p50_cm"] < 0.3
    flat = torch.full((2, NX, NY), -0.65)
    gp = model.g_track[None, None].expand(2, 1, -1, 2)
    a_ = F.grid_sample(flat[:, None], gp, mode="nearest", align_corners=True); b_ = F.grid_sample(flat[:, None], gp, align_corners=True)
    m2 = FineStudent(model.prop_mean.shape[0]); m2.track_nearest = True
    sm = torch.jit.script(m2.eval())
    fine_t = y[:2]
    R["c"] = dict(flat_equal=bool(torch.allclose(a_, b_)), script_keeps_nearest=bool(sm.track_nearest),
                  scripted_nearest_matches=bool(torch.allclose(sm.sample(fine_t)[1], F.grid_sample(fine_t[:, None], model.g_track[None, None].expand(2, 1, -1, 2), mode="nearest", align_corners=True)[:, 0, 0])))
    R["c"]["pass"] = all(R["c"].values())
    return R


def t4e(clip_dir):
    with tempfile.TemporaryDirectory() as td:
        cmd = [sys.executable, str(HERE.parent / "train_fine.py"), "--data", clip_dir, clip_dir, "--out", td, "--epochs", "1", "--steps", "8",
               "--bs", "4", "--track-edge-w", "8", "--track-under", "2", "--grad-w", "0.5", "--track-sample", "nearest",
               "--stair-oversample", "3", "--select", "edge", "--delay-frames", "1,2,3", "--delay-p", "0.2,0.4,0.4", "--cam-dr", "1,1.5,1"]
        r = subprocess.run(cmd, env=dict(os.environ, TRAIN_DEV="cpu"), capture_output=True, text=True, timeout=1800)
        ok = r.returncode == 0 and os.path.exists(os.path.join(td, "student_last.pt"))
        nearest = None
        if ok:
            nearest = bool(torch.jit.load(os.path.join(td, "student_last.pt")).track_nearest)
        return dict(pass_=ok and nearest is True, rc=r.returncode, student_last_nearest=nearest,
                    tail=(r.stdout + r.stderr).strip().splitlines()[-4:])


def main():
    d, outp = sys.argv[1], sys.argv[2]
    E = load(d)
    model = FineStudent(E[0]["prop"].shape[1], *E[0]["depth"].shape[1:])
    R = dict(clips=[dict(f=os.path.basename(e["f"]), frames=len(e["depth"]), stair_frames=int(e["st"].sum())) for e in E])
    R["T2"] = t2(model, E)
    R["T3"] = t3(model, E)
    R["T4"] = t4(model, E)
    R["T4"]["d"] = "not built: T3 add_lags = %s" % R["T3"]["add_lags"]
    R["T4"]["e"] = t4e(d)
    R["verdict"] = dict(track_sample=R["T2"]["choice"], add_lags=R["T3"]["add_lags"],
                        t4_pass=bool(R["T4"]["a"]["pass"] and R["T4"]["b"]["pass"] and R["T4"]["c"]["pass"] and R["T4"]["e"]["pass_"]))
    pathlib.Path(outp).write_text(json.dumps(R, indent=1))
    print(json.dumps(R["verdict"]), "| T2", R["T2"], "| T3", {k: R["T3"][k] for k in ("seen05_share", "seen10_share", "unseen05_seen10_share")},
          "| T4a", R["T4"]["a"]["ratio_old"], R["T4"]["a"]["ratio_new"], R["T4"]["a"]["ratio_grad"], "| T4b", R["T4"]["b"], "| T4e", R["T4"]["e"])


if __name__ == "__main__":
    main()
