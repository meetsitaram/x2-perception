"""slab19SD reward table on replayed eval episodes (CPU). The eval monitor's step-down runs (eval/out/slab19D/stepdown/tools/stepdown.py:
block_down, garage_route, garage_pad, nist_route, nist_pad; all start on the top landing facing down) are replayed by forward kinematics
of their qpos (analyze.py), the flight is found on the eval course raster with the training code (stair_align.find_flights along the
robot's own path), and the training terms of acp/stair_descent.py are applied exactly as in training:
  landing support  at each eval landing (analyze.py: load < 10 N -> > 40 N) the 2nd contact step (touchdown + 1 control step), intent
                   down = after goal-on with the pelvis in the flight zone (stair_align ZONE_M / ZONE_LAT) and the flight not yet done;
  edge stall       stair_descent.Stall stepped every control step with the same intent.
Every landing also carries the eval's own raster support share (analyze.py, flattest loaded frame) so the table can say what the term
charges on eval-poor (< 75 %) and eval-clean landings.
    PY probe_SD.py --code SD_CODE --out OUT.json TAG=RUN_DIR [TAG=RUN_DIR ...]      (env: ACP_SD_* as training)"""
import argparse
import glob
import json
import math
import os
import pathlib
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--fams", default="block_down,garage_route,garage_pad,nist_route,nist_pad")
ap.add_argument("--max-jobs", type=int, default=0)
ap.add_argument("runs", nargs="+")
a = ap.parse_args()
os.environ.setdefault("ACP_STAIR_ALIGN", "1"); os.environ.setdefault("ACP_SD_SUP", "1"); os.environ.setdefault("ACP_SD_STALL", "1")
sys.path.insert(0, a.code)
REPO = pathlib.Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "eval/out/slab19D/stepdown/tools"))
import torch  # noqa: E402
import analyze as AN  # noqa: E402
from acp import stair_align as SA  # noqa: E402
from acp import stair_descent as SD  # noqa: E402

FID = AN.FID
MAXN = SA.MAXN


def poses(q):
    """(T, 2, 3) ankle origins, (T, 2, 3, 3) rotations (analyze's foot order)."""
    T = len(q)
    P = np.zeros((T, 2, 3)); R = np.zeros((T, 2, 3, 3))
    for i in range(T):
        AN.D.qpos[:] = q[i, :AN.M.nq]
        AN.mujoco.mj_kinematics(AN.M, AN.D)
        for f, b in enumerate(FID):
            P[i, f] = AN.D.xpos[b]; R[i, f] = AN.D.xmat[b].reshape(3, 3)
    return P, R


def make_sa(fl):
    NF = SA.NF
    s = type("SAt", (), {})()
    s.on = torch.zeros(1, NF, dtype=torch.bool); s.u = torch.zeros(1, NF, 2); s.c = torch.zeros(1, NF, 2)
    s.s0 = torch.zeros(1, NF); s.s1 = torch.zeros(1, NF); s.hw = torch.ones(1, NF)
    s.nos = torch.full((1, NF, MAXN), 1e9); s.tops = torch.zeros(1, NF, MAXN); s.sk = torch.zeros(1, dtype=torch.long)
    for k, f in enumerate(fl[:NF]):
        s.on[0, k] = True; s.u[0, k] = torch.tensor(f["u"]); s.c[0, k] = torch.tensor(f["c"])
        s.s0[0, k], s.s1[0, k], s.hw[0, k] = f["s0"], f["s1"], f["hw"]
        o = np.argsort(f["noses"])[:MAXN]
        s.nos[0, k, :len(o)] = torch.tensor([f["noses"][i] for i in o]); s.tops[0, k, :len(o)] = torch.tensor([f["tops"][i] for i in o])
    return s


def flights(app, q, i0):
    """stair_align.find_flights on the course raster along the robot's own path (from 0.5 m behind the start)."""
    p0 = q[i0, :2]; p1 = q[-1, :2]
    d = p1 - p0
    if np.linalg.norm(d) < 0.8:
        yaw = math.atan2(2 * (q[i0, 3] * q[i0, 6] + q[i0, 4] * q[i0, 5]), 1 - 2 * (q[i0, 5] ** 2 + q[i0, 6] ** 2))
        d = np.array([math.cos(yaw), math.sin(yaw)]) * 3.0
    d = d / np.linalg.norm(d)
    path = [q[i, :2] for i in range(i0, len(q), 25)] + [q[-1, :2]]          # the robot's own path (garage routes turn at the landing)
    pts = [list(p0 - 0.5 * d)] + [list(x) for x in path if np.linalg.norm(x - path[0]) > 0.05 or x is path[0]]
    if np.linalg.norm(p1 - p0) < 0.8:
        pts.append(list(p0 + 3.0 * d))

    def h(x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        return AN.H(app, np.stack([x.ravel(), y.ravel()], 1)).reshape(x.shape)
    return SA.find_flights(h, pts)


def job(jf, run):
    ev = AN.one(jf, run)                                  # the eval's own landings + stall numbers
    j = json.load(open(jf)); name = j["job"]
    tz = np.load(run / "traj" / (name + ".npz"))
    t, q = tz["t"], tz["qpos"]
    app = AN.app_of(j)
    t_on = j.get("t_on", AN.SD.T_ON)
    i0 = int(np.argmax(t >= t_on))
    fl = flights(app, q, i0)
    if not fl:
        return dict(job=name, family=j["family"], error="no flight")
    sa = make_sa(fl)
    P, R = poses(q)
    Pt = torch.tensor(P, dtype=torch.float32); Rt = torch.tensor(R, dtype=torch.float32)
    T = len(t)
    # intent down: after goal-on, pelvis in a flight zone (stair_align), the first flight not done (analyze: pelvis below start - drop + 8 cm)
    pxy = torch.tensor(q[:, :2], dtype=torch.float32)
    d = pxy[:, None, :] - sa.c[0][None]
    s_ = (d * sa.u[0][None]).sum(-1); l_ = d[..., 1] * sa.u[0][None, :, 0] - d[..., 0] * sa.u[0][None, :, 1]
    inz = sa.on[0][None] & (s_ >= sa.s0[0] - SA.ZONE_M) & (s_ <= sa.s1[0] + SA.ZONE_M) & (l_.abs() <= sa.hw[0] + SA.ZONE_LAT)
    kz = torch.where(inz, -l_.abs(), torch.full_like(l_, -1e9)).argmax(-1)
    t_fl = ev.get("t_flight")
    done_i = int(np.searchsorted(t, t_on + t_fl)) if t_fl is not None else T
    dn = inz.any(-1) & torch.tensor(t >= t_on) & (torch.arange(T) < done_i)
    # edge stall
    stl = SD.Stall(1, "cpu"); cid = torch.zeros(1, dtype=torch.long)
    st_c = np.zeros(T); st_t = np.zeros(T); edge = np.zeros(T, bool)
    for i in range(T):
        o = stl.step(sa, cid, Pt[i:i + 1], Rt[i:i + 1], pxy[i:i + 1], dn[i:i + 1], kz[i:i + 1])
        st_c[i] = float(o["sd_stall"][0]); st_t[i] = float(stl.t[0]); edge[i] = bool(o["dbg_sd_edge"][0] > 0)
    first_down = ev.get("t_first_down")
    i_fd = int(np.searchsorted(t, t_on + first_down)) if first_down is not None else T
    # landings: the eval's touchdowns, judged at the 2nd contact step
    lands = []
    for L in ev["landings"]:
        f = L["foot"]
        it = int(np.searchsorted(t, t_on + L["t"] - 1e-6))
        ij = min(T - 1, it + SD.LAG - 1)
        if not bool(dn[ij]):
            continue
        ov, sh, okj, top, _k, dep = SD.judge(sa, Pt[ij:ij + 1, f], Rt[ij:ij + 1, f], cid)
        if not bool(okj[0]):
            continue
        lands.append(dict(foot=f, t=L["t"], ov=round(float(ov[0]), 4), sh=round(float(sh[0]), 3), top=bool(top[0]), dep=round(float(dep[0]), 3),
                          ev_share=L["share"], ev_toe_over=L["toe_over"], slide=L["slide"]))
    return dict(job=name, family=j["family"], success=j.get("success"), fall=j.get("fall"), n_flights=len(fl),
                noses=[round(x, 3) for x in fl[0]["noses"]], t_first_down=first_down, stall_top_s=ev.get("stall_top_s"),
                ev_refusals=ev.get("refusals"), edge_s=round(float(edge.sum() * SD.DT), 2), edge_before_fd_s=round(float(edge[:i_fd].sum() * SD.DT), 2),
                t_max=round(float(st_t.max()), 2), stall_cost_s=round(float(st_c.sum() * SD.DT), 4), landings=lands,
                ev_landings=len(ev["landings"]))


out = {}
for tr in a.runs:
    tag, _, rd = tr.partition("=")
    rd = pathlib.Path(rd)
    res = []
    J = [jf for jf in sorted(glob.glob(str(rd / "jobs" / "*.json"))) if pathlib.Path(jf).stem.split("__")[0] in a.fams.split(",")]
    if a.max_jobs:
        J = J[:a.max_jobs]
    for jf in J:
        try:
            res.append(job(jf, rd))
        except Exception as e:  # noqa: BLE001
            res.append(dict(job=pathlib.Path(jf).stem, error=repr(e)[:300]))
    out[tag] = res
    print(tag, len(res), "jobs, errors", sum("error" in r for r in res), flush=True)
json.dump(out, open(a.out, "w"), default=float)
print("PROBE_SD_OK", a.out)
