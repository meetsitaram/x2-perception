"""Train the fine-map depth student (fine_student.py) on the local GPU.

    systemd-run --user --scope -p MemoryMax=28G python3 models/acp_depth/train_fine.py --data DIR [DIR ...] --out RUN [--epochs 30]

Each sample: the camera frame t and the frames t-4, t-8, t-12 (clean sim depth, each given D435-like noise with train.d435,
then projected with its own camera pose), ACP's proprioception at t; labels: the true fine map at t (2.5 cm) and ACP's two
scans. Loss: L1 on the fine map, cells on raised / lowered terrain or at a height step (> 2 cm) weighted 1 + --edge-w, plus L1
on ACP's points read off the map. Validation (by episode) reports the fine map's error, the 4x4 / step cells' height error
and ACP's points' error.
Camera latency and mount error (2026-11-29; the in-loop twins are ACPD_CAM_DELAY_MS and ACPD_CAM_DR of eval/adapters/acp_depth.py):
  --delay-frames 1,2,3 --delay-p 0.2,0.4,0.4   per sample, every depth frame (the newest and the lagged ones) is taken k stored
      frames (40 ms each) earlier than the labels, the proprioception and cam_T: 40 / 80 / 120 ms, mean 88 ms. Episodes
      recorded with ACPD_CAM_DELAY_MS (delay_ms > 0 in the file) already pair old frames with current labels at 20 ms steps
      and get no further shift. The 5 % late frame is now one more stored frame of delay on that slot (it used to copy the
      neighbouring slot of the sample, which for a lagged slot was a NEWER frame under the wrong pose).
  --cam-dr 1,1.5,1   hidden mount error per sample (pos cm, roll / pitch / yaw deg, field of view deg), applied to episodes
      that were not recorded with ACPD_CAM_DR: the depth stays, the cam_T given to the student is moved the other way (the
      same thing as moving the rendered camera), and the image is resampled for the field of view (nearest pixel).
  --cam-window PITCH,ROLL,DP,DR   keep only episodes whose known mount offset (cam in the file) is within +-DP / +-DR deg of
      PITCH / ROLL (the old sets were recorded with a +-8 / +-4 deg known spread; user 2026-11-29: train narrow).
Stairs round (2026-12-06, docs/findings/STUDENT_STAIRS_PLAN_20261206.md section 3; all off by default = the loss as before):
  --track-edge-w 8   tracker points within 5 cm of a true height step > 3 cm weigh 1 + 8 (per point, the label's fine map decides)
  --track-under 2    and in that band an under-read (prediction below the truth: nose read too low, the toe trips) counts x2
  --grad-w 0.5       L1 on the fine map's finite differences vs the label's in the edge band (a riser stays a step, not a ramp)
  --track-sample nearest   tracker points read nearest-cell off the fine map (model.track_nearest, kept in the exported model)
  --stair-oversample 3     frames with a step up >= 5 cm ahead (pelvis up to 1.5 m before it) or on a flight drawn 3x as often
  --select edge      best.json / student.pt by the stair-val tracker edge-band p90 instead of terrain + track + |bias|
  TRACK_W=<w> (env, 2026-12-05 round C_f): whole tracker-scan loss weight (default 1.0)
Validation also prints the stair-val edge band (tracker points within 4 cm of a true step > 3 cm): |err| p50 / p90, bias (median,
+ = read high), edge position |shift| p50 / p90 on the fine map's rows under the tracker scan (cm).
Output: RUN/student.pt (TorchScript, CPU, ACPD_STUDENT_KIND=fine), RUN/best.json, RUN/log.jsonl.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fine_student import FineStudent, LAGS, NX, NY  # noqa: E402
from train import d435  # noqa: E402


CFG = dict(delay=((0,), (1.0,)), dr=(0.0, 0.0, 0.0), window=None, over=1.0)      # set in main()
TRACK_W = float(os.environ.get("TRACK_W", "1.0"))  # 2026-12-05: tracker-scan loss weight (default 1.0 = as before)
STEP_UP, FLIGHT_STEP, AHEAD_M = 0.05, 0.03, 1.5


def stair_frames(fine, root):
    """(T,) bool: a step up >= 5 cm along x in the label within the tracker's width (|y| <= 0.3 m) from x -0.2 m to the map's
    front, or the pelvis up to AHEAD_M of path before such a frame (root xy path length; 60 frames if no root)."""
    from fine_student import X0, RES
    f = np.asarray(fine, np.float32)
    i0 = int(round((-0.2 - X0) / RES)); j0, j1 = int(round(NY / 2 - 0.3 / RES)), int(round(NY / 2 + 0.3 / RES))
    d = f[:, i0 + 1:, j0:j1] - f[:, i0:-1, j0:j1]
    hit = (d > STEP_UP).any((1, 2))                     # x from -0.2 m: under the feet too (on a flight)
    out = hit.copy()
    if root is not None and len(root) == len(f):
        s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(root[:, :2], axis=0), axis=1))))
        for t in np.nonzero(hit)[0]:
            out[(s >= s[t] - AHEAD_M) & (np.arange(len(f)) <= t)] = True
    else:
        for t in np.nonzero(hit)[0]:
            out[max(0, t - 60):t + 1] = True
    return out


REMOTE = {}          # "acp2:/dir/x.npz" -> bytes (2026-12-07: round-2 student data lives on the shared filesystem, desktop disk full)


def fetch_remote(spec):
    """spec "acp2:/abs/dir": stream the dir's *.npz through ssh + tar into memory (read-only on the node); returns the names"""
    import io, subprocess, tarfile
    node, d = spec.split(":", 1)
    repo = pathlib.Path(__file__).resolve().parents[2]
    addr = subprocess.run(["bash", str(repo / "agentic/scripts/node_addr.sh"), node], capture_output=True, text=True).stdout.strip()
    key = subprocess.run(["bash", str(repo / "agentic/scripts/node_addr.sh"), node, "--key"], capture_output=True, text=True).stdout.strip()
    p = subprocess.Popen(["ssh", "-i", key, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", addr, "cd %s && ls | grep '[.]npz$' | tar -cf - -T -" % d],
                         stdout=subprocess.PIPE)
    names = []
    with tarfile.open(fileobj=p.stdout, mode="r|") as t:
        for m in t:
            if m.isfile() and m.name.endswith(".npz"):
                n = "%s/%s" % (spec, os.path.basename(m.name)); REMOTE[n] = t.extractfile(m).read(); names.append(n)
    if p.wait() != 0:
        raise SystemExit("remote data %s: ssh/tar exit %d" % (spec, p.returncode))
    print("  %s: %d episodes streamed (%.2f GB)" % (spec, len(names), sum(len(REMOTE[n]) for n in names) / 1e9), flush=True)
    return names


def load(files, max_gb):
    import io
    eps, total, skipped = [], 0, 0
    for f in files:
        z = np.load(io.BytesIO(REMOTE.pop(f))) if f in REMOTE else np.load(f)
        if "fine" not in z.files or len(z["depth"]) < 20:
            continue
        w = CFG["window"]
        if w is not None and (abs(float(z["cam"][0]) - w[0]) > w[2] or abs(float(z["cam"][1]) - w[1]) > w[3]):
            skipped += 1
            continue
        total += z["depth"].nbytes + z["fine"].nbytes
        if total > max_gb * 1e9:
            raise SystemExit("dataset over %.0f GB" % max_gb)
        st = stair_frames(z["fine"], z["root"] if "root" in z.files else None)
        eps.append(dict(st=st, depth=z["depth"], prop=z["prop"].astype(np.float32), cam=z["cam_T"].astype(np.float32),
                        fine=z["fine"], plan=z["scan_plan"].astype(np.float32), track=z["scan_track"].astype(np.float32),
                        delayed="delay_ms" in z.files and float(z["delay_ms"]) > 0,
                        dr="cam_dr" in z.files and bool(np.any(z["cam_dr"] != 0))))
    if skipped:
        print("  %d episodes outside the camera window left out" % skipped, flush=True)
    return eps, total


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])).astype(np.float32)


def hidden_dr(frames, cam, rng):
    """frames (L, H, W) uint16, cam (L, 12) true poses -> frames as a camera with another field of view saw them, and the
    poses the student is told (the nominal mount): R_told = R_true R_dr^T, p_told = p_true - R_true d (d in the camera frame)."""
    sp, sr, sf = CFG["dr"]
    d = (rng.uniform(-1, 1, 3) * sp * 0.01).astype(np.float32)
    Rd = _rpy(*np.radians(rng.uniform(-1, 1, 3) * sr))
    R = cam[:, :9].reshape(-1, 3, 3)
    cam = np.concatenate(((R @ Rd.T).reshape(-1, 9), cam[:, 9:] - R @ d), 1)
    if sf > 0:
        L, H, W = frames.shape
        from fine_student import HFOV, VFOV
        fh, fv = HFOV + rng.uniform(-1, 1) * sf, VFOV + rng.uniform(-1, 1) * sf
        ku = np.tan(np.radians(fh / 2)) / np.tan(np.radians(HFOV / 2))     # pixel u' of the real camera looks along nominal pixel u
        kv = np.tan(np.radians(fv / 2)) / np.tan(np.radians(VFOV / 2))
        u = np.floor((np.arange(W) + 0.5 - W / 2) * ku + W / 2).astype(int)
        v = np.floor((np.arange(H) + 0.5 - H / 2) * kv + H / 2).astype(int)
        frames = frames[:, np.clip(v, 0, H - 1)][:, :, np.clip(u, 0, W - 1)]
        frames = np.where(((v < 0) | (v >= H))[None, :, None] | ((u < 0) | (u >= W))[None, None, :], 0, frames)
    return frames, cam


def weights(eps, over):
    """episode draw probabilities (proportional to the mean frame weight: uniform when over = 1, as before) and per-episode frame
    probabilities (stair frames x over)"""
    fw = [np.where(e["st"], over, 1.0) for e in eps]
    pe = np.array([w.mean() for w in fw]); pe /= pe.sum()
    return pe, [w / w.sum() for w in fw]


def batch(eps, bs, rng, noise=True, stair_only=False):
    lags = (0,) + tuple(LAGS)
    D, C, P, Y, YP, YT = [], [], [], [], [], []
    over = CFG["over"]
    if stair_only:                                       # the stair val set: only frames flagged by stair_frames
        sel = [k for k, e in enumerate(eps) if e["st"].any()]
        picks = [(k, int(rng.choice(np.nonzero(eps[k]["st"])[0]))) for k in rng.choice(sel, bs)]
    elif over == 1.0:
        picks = [(int(i), None) for i in rng.integers(0, len(eps), bs)]
    else:
        if "_w" not in CFG or CFG["_w"][0] is not eps:
            CFG["_w"] = (eps,) + weights(eps, over)
        _, pe, pf = CFG["_w"]
        picks = [(int(i), int(rng.choice(len(pf[i]), p=pf[i]))) for i in rng.choice(len(eps), bs, p=pe)]
    for i, tp in picks:
        e = eps[i]
        t = int(rng.integers(0, len(e["depth"]))) if tp is None else tp
        ts = [max(t - l, 0) for l in lags]
        k = 0 if e["delayed"] else int(rng.choice(CFG["delay"][0], p=CFG["delay"][1]))
        late = (rng.random(len(ts)) < 0.05) if noise else np.zeros(len(ts), bool)     # a late frame: one more stored frame old
        frames, cam = e["depth"][[max(x - k - int(l), 0) for x, l in zip(ts, late)]], e["cam"][ts]
        if any(CFG["dr"]) and not e["dr"]:
            frames, cam = hidden_dr(frames, cam, rng)
        D.append(d435(frames, rng, repeat=False) if noise else frames.astype(np.float32) / 1000.0)
        C.append(cam)
        p = e["prop"][t]
        P.append(p + rng.normal(size=p.shape).astype(np.float32) * 0.01 if noise else p)
        Y.append(e["fine"][t].astype(np.float32)); YP.append(e["plan"][t]); YT.append(e["track"][t])
    f = lambda a: torch.from_numpy(np.stack(a))  # noqa: E731
    return f(D), f(C), f(P), f(Y), f(YP), f(YT)


def run(model, d, c, p):
    """d (B, 4, H, W), c (B, 4, 12), p (B, P) -> fine, plan, track (the lagged grids projected independently)."""
    B, L, H, W = d.shape
    g = model.project(d.reshape(B * L, 1, H, W), c.reshape(B * L, 12)).reshape(B, L * 4, NX, NY)
    fine = model.decode(g, p)
    plan, track = model.sample(fine)
    return fine, plan, track


def masks(y):
    floor = y.flatten(1).median(1).values[:, None, None]
    terr = (y - floor).abs() > 0.02
    dx = (y[:, 1:] - y[:, :-1]).abs() > 0.02
    dy = (y[:, :, 1:] - y[:, :, :-1]).abs() > 0.02
    edge = torch.zeros_like(terr)
    edge[:, 1:] |= dx; edge[:, :-1] |= dx; edge[:, :, 1:] |= dy; edge[:, :, :-1] |= dy
    return terr, edge, floor


def edge_band(y, cells):
    """(B, NX, NY) bool: within `cells` cells of a true height step > FLIGHT_STEP between neighbouring cells"""
    dx = (y[:, 1:] - y[:, :-1]).abs() > FLIGHT_STEP
    dy = (y[:, :, 1:] - y[:, :, :-1]).abs() > FLIGHT_STEP
    e = torch.zeros_like(y, dtype=torch.bool)
    e[:, 1:] |= dx; e[:, :-1] |= dx; e[:, :, 1:] |= dy; e[:, :, :-1] |= dy
    if cells > 0:
        e = F.max_pool2d(e.float()[:, None], 2 * cells + 1, 1, cells)[:, 0] > 0
    return e


def at_track(model, m):
    """a (B, NX, NY) mask read at the tracker's 63 points: True if any of the cells the point touches is set"""
    B = m.shape[0]
    return F.grid_sample(m.float()[:, None], model.g_track[None, None].expand(B, 1, -1, 2), align_corners=True)[:, 0, 0] > 0


def track_loss(model, track, yt, y, edge_w, under):
    l = F.smooth_l1_loss(track, yt, beta=0.01, reduction="none")
    if edge_w <= 0 and under == 1.0:
        return l.mean()
    band = at_track(model, edge_band(y, 2)).float()                       # 2 cells = 5 cm
    w = 1.0 + edge_w * band
    w = w * (1.0 + (under - 1.0) * band * (track < yt).float())
    return (l * w).mean()


def grad_loss(fine, y):
    band = edge_band(y, 2)
    gx = ((fine[:, 1:] - fine[:, :-1]) - (y[:, 1:] - y[:, :-1])).abs()
    gy = ((fine[:, :, 1:] - fine[:, :, :-1]) - (y[:, :, 1:] - y[:, :, :-1])).abs()
    bx = (band[:, 1:] | band[:, :-1]).float(); by = (band[:, :, 1:] | band[:, :, :-1]).float()
    return ((gx * bx).sum() + (gy * by).sum()) / (bx.sum() + by.sum()).clamp(min=1.0)


def edge_positions(fine, y):
    """edge position error (m) on the fine map's rows under the tracker scan (x -0.2..0.6, |y| <= 0.3): for every true step up
    > FLIGHT_STEP between cells i and i + 1 along x, where the prediction crosses the mid level within -3..+4 cells, minus i + 0.5
    (+ = the student puts the edge further ahead). numpy in, list out."""
    from fine_student import X0, RES
    i0, i1 = int(round((-0.2 - X0) / RES)), int(round((0.6 - X0) / RES))
    j0, j1 = int(round(NY / 2 - 0.3 / RES)), int(round(NY / 2 + 0.3 / RES))
    out = []
    for b in range(y.shape[0]):
        for j in range(j0, j1):
            col, pc = y[b, :, j], fine[b, :, j]
            for i in range(max(i0, 3), min(i1, NX - 5)):
                if col[i + 1] - col[i] > FLIGHT_STEP and abs(col[i + 2] - col[i + 1]) < 0.01 and abs(col[i] - col[i - 1]) < 0.01:
                    mid = 0.5 * (col[i] + col[i + 1])
                    seg = pc[i - 3:i + 5]
                    k = np.nonzero((seg[:-1] <= mid) & (seg[1:] > mid))[0]
                    if len(k):
                        k0 = k[np.argmin(np.abs(k - 3))]
                        a = (mid - seg[k0]) / max(seg[k0 + 1] - seg[k0], 1e-6)
                        out.append(((i - 3 + k0 + a) - (i + 0.5)) * RES)
                    else:
                        out.append(0.1 if seg.max() <= mid else -0.1)     # never crosses: counted as a 10 cm miss
    return out


def edge_stats(model, fine, track, yt, y):
    band = at_track(model, edge_band(y, 1))                                # within ~4 cm of a step
    err = (track - yt)[band].detach().cpu().numpy()
    pos = edge_positions(fine.detach().cpu().numpy(), y.detach().cpu().numpy())
    return err, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--edge-w", type=float, default=4.0)
    ap.add_argument("--max-gb", type=float, default=20.0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--delay-frames", default="0")
    ap.add_argument("--delay-p", default="1")
    ap.add_argument("--cam-dr", default="0,0,0")
    ap.add_argument("--cam-window", default=None)
    ap.add_argument("--track-edge-w", type=float, default=0.0)
    ap.add_argument("--track-under", type=float, default=1.0)
    ap.add_argument("--grad-w", type=float, default=0.0)
    ap.add_argument("--track-sample", default="bilinear", choices=("bilinear", "nearest"))
    ap.add_argument("--stair-oversample", type=float, default=1.0)
    ap.add_argument("--select", default="score", choices=("score", "edge"))
    a = ap.parse_args()
    fl = lambda s: tuple(float(v) for v in s.split(","))  # noqa: E731
    CFG.update(delay=(tuple(int(v) for v in a.delay_frames.split(",")), fl(a.delay_p)), dr=fl(a.cam_dr),
               window=fl(a.cam_window) if a.cam_window else None, over=a.stair_oversample)
    print("stairs round: track edge w %g under x%g grad w %g sample %s stair oversample %g select %s TRACK_W %g" % (
        a.track_edge_w, a.track_under, a.grad_w, a.track_sample, a.stair_oversample, a.select, TRACK_W), flush=True)
    print("delay frames %s p %s | hidden camera error %s | camera window %s" % (CFG["delay"][0], CFG["delay"][1], CFG["dr"], CFG["window"]), flush=True)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for d in a.data if ":" not in d for f in glob.glob(os.path.join(d, "*.npz")))
    files = sorted(files + [f for d in a.data if ":" in d for f in fetch_remote(d)])
    rng = np.random.default_rng(0)
    rng.shuffle(files)
    nv = max(1, len(files) // 10)
    t0 = time.time()
    tr, gb = load(files[nv:], a.max_gb)
    va, _ = load(files[:nv], a.max_gb)
    H, W = tr[0]["depth"].shape[1:]
    P = tr[0]["prop"].shape[1]
    print("train %d episodes (%d frames, %.1f GB), val %d; loaded in %.0f s" % (len(tr), sum(len(e["depth"]) for e in tr), gb / 1e9,
                                                                             len(va), time.time() - t0), flush=True)
    print("stair frames: train %d of %d, val %d of %d (val episodes with stairs %d)" % (
        sum(int(e["st"].sum()) for e in tr), sum(len(e["st"]) for e in tr), sum(int(e["st"].sum()) for e in va),
        sum(len(e["st"]) for e in va), sum(int(e["st"].any()) for e in va)), flush=True)
    dev = torch.device(os.environ.get("TRAIN_DEV", "cuda"))      # TRAIN_DEV=cpu: the CPU smoke test (kit_S/t234.py)
    model = FineStudent(P, H, W).to(dev)
    model.track_nearest = a.track_sample == "nearest"
    allp = np.concatenate([e["prop"] for e in tr])
    model.prop_mean.copy_(torch.from_numpy(allp.mean(0)))
    model.prop_std.copy_(torch.from_numpy(allp.std(0) + 1e-3))
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps, pct_start=max(0.05, 4.0 / (a.epochs * a.steps)))
    log = open(out / "log.jsonl", "a")
    best = 1e9
    for ep in range(1, a.epochs + 1):
        t1, tl = time.time(), []
        for _ in range(a.steps):
            d, c, p, y, yp, yt = (x.to(dev, non_blocking=True) for x in batch(tr, a.bs, rng))
            fine, plan, track = run(model, d, c, p)
            terr, edge, _ = masks(y)
            wgt = 1.0 + a.edge_w * (terr | edge).float()
            l_fine = (F.smooth_l1_loss(fine, y, beta=0.01, reduction="none") * wgt).sum() / wgt.sum()
            loss = l_fine + 0.5 * F.smooth_l1_loss(plan, yp, beta=0.01) + TRACK_W * track_loss(model, track, yt, y, a.track_edge_w, a.track_under)
            if a.grad_w > 0:
                loss = loss + a.grad_w * grad_loss(fine, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl.append(loss.item())
        # validation
        model.eval()
        vr = np.random.default_rng(1)
        s = dict(fine=[], terr=[], bump=[], plan=[], track=[])
        with torch.no_grad():
            for _ in range(20):
                d, c, p, y, yp, yt = (x.to(dev) for x in batch(va, 32, vr))
                fine, plan, track = run(model, d, c, p)
                terr, edge, floor = masks(y)
                err = (fine - y).abs()
                s["fine"].append(err.mean().item())
                if terr.any():
                    s["terr"].append(err[terr].mean().item())
                bumps = (y - floor) > 0.05                     # raised obstacles (4x4s, blocks, steps up): signed height error
                if bumps.any():
                    s["bump"].append((fine - y)[bumps].mean().item())
                s["plan"].append((plan - yp).abs().mean().item())
                s["track"].append((track - yt).abs().mean().item())
            ee, pp = [], []
            if any(e["st"].any() for e in va):
                vs = np.random.default_rng(2)
                for _ in range(10):
                    d, c, p, y, yp, yt = (x.to(dev) for x in batch(va, 32, vs, stair_only=True))
                    fine, plan, track = run(model, d, c, p)
                    e_, p_ = edge_stats(model, fine, track, yt, y)
                    ee.append(e_); pp += p_
        model.train()
        rec = {k: round(100 * float(np.mean(v)), 2) for k, v in s.items()}
        ee = np.concatenate(ee) if ee else np.array([np.nan]); pp = np.abs(np.array(pp)) if pp else np.array([np.nan])
        rec.update(edge_p50=round(100 * float(np.nanmedian(np.abs(ee))), 2), edge_p90=round(100 * float(np.nanpercentile(np.abs(ee), 90)), 2),
                   edge_bias=round(100 * float(np.nanmedian(ee)), 2), edge_n=int(np.isfinite(ee).sum()),
                   pos_p50=round(100 * float(np.nanmedian(pp)), 2), pos_p90=round(100 * float(np.nanpercentile(pp, 90)), 2), pos_n=int(np.isfinite(pp).sum()))
        rec.update(epoch=ep, loss=round(float(np.mean(tl)), 4), s=round(time.time() - t1))
        log.write(json.dumps(rec) + "\n"); log.flush()
        print("epoch %2d loss %.4f | val cm: fine %.2f terrain %.2f raised-obstacle bias %+.2f | ACP plan %.2f track %.2f (%.0f s)"
              % (ep, rec["loss"], rec["fine"], rec["terr"], rec["bump"], rec["plan"], rec["track"], rec["s"]), flush=True)
        print("   stair val edge band (cm): |err| p50 %.2f p90 %.2f bias %+.2f (n %d) | edge position |shift| p50 %.2f p90 %.2f (n %d)"
              % (rec["edge_p50"], rec["edge_p90"], rec["edge_bias"], rec["edge_n"], rec["pos_p50"], rec["pos_p90"], rec["pos_n"]), flush=True)
        yf = os.environ.get("YIELD_FILE")                  # 2026-12-07: the GPU is handed to another run: stop here with state saved
        if yf and os.path.exists(yf):
            torch.save(model.state_dict(), out / "last_state.pt")
            json.dump(dict(rec, yielded_after_epoch=ep, of=a.epochs), open(out / "YIELDED", "w"), indent=1)
            print("YIELD file %s found after epoch %d: last_state.pt saved, stopping" % (yf, ep), flush=True)
            sys.exit(0)
        score = rec["edge_p90"] if a.select == "edge" and np.isfinite(rec["edge_p90"]) else rec["terr"] + rec["track"] + abs(rec["bump"])
        if score < best:
            best = score
            torch.save(model.state_dict(), out / "best_state.pt")
            m = FineStudent(P, H, W)
            m.load_state_dict(model.state_dict()); m.track_nearest = model.track_nearest
            torch.jit.script(m.cpu().eval()).save(str(out / "student.pt"))
            json.dump(dict(best=rec, prop_dim=P, res=[W, H], kind="fine"), open(out / "best.json", "w"), indent=1)
    # the last epoch too (2026-11-29: fine_y2's "best" was epoch 3 of 300, picked by noise in a 244-episode validation score)
    torch.save(model.state_dict(), out / "last_state.pt")
    m = FineStudent(P, H, W)
    m.load_state_dict(model.state_dict()); m.track_nearest = model.track_nearest
    torch.jit.script(m.cpu().eval()).save(str(out / "student_last.pt"))
    json.dump(rec, open(out / "last.json", "w"), indent=1)
    print("DONE", json.load(open(out / "best.json"))["best"], flush=True)


if __name__ == "__main__":
    main()
