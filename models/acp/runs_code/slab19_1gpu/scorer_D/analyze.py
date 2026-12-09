"""slab19 scorer, stage 2: per-swing quality metrics from the course trajectories (slab19 desktop scorer, 2026-12-05).

Replays every job's qpos (50 Hz, SUB x interpolated: positions linear, quaternion normalised lerp) in the same eval scene with
mj_fwdPosition, as eval/out/block_step_20261205/tools/face_contacts.py does, and measures per swing (stance from the recorded foot load,
harness thresholds ON 40 N / OFF 10 N):
  toe   = collision front of the toe sphere (ankle_roll_link (0.139, 0, -0.051), r 0.02): front = centre + 0.02 along the foot,
          bottom = centre z - 0.02
  heel  = collision rear of the sole (rear contact spheres (-0.065, +-0.025, -0.053), r 0.02): rear = centre - 0.02 along the foot,
          bottom = lowest of their centres - 0.02
  sole  = lowest point of all contact spheres (contype 1)
Step-up swing: lift-off on a level below a riser with the toe front in front of its face, and the toe front then enters the gate zone
or the foot lands higher. Toe rule: while 0 <= face - toe_front <= GATE and before touchdown, toe bottom >= top + CLEAR; a foot that
lifts off inside the zone is checked once it has moved 1 cm closer. Step-down swing (single geometry): lift-off on the top, the heel
rear then reaches the far edge - 0.03 m. Heel rule: while edge - 0.03 <= heel_rear <= edge + HEEL_PAST, heel bottom >= top + HCLEAR
(the same 1 cm exemption for a heel lifting off inside that zone).
Face / lip contacts: foot collision geom vs the block (solid_*) during an up swing, contact below top - 5 mm or |n_x| > 0.3
(face_contacts.py's test); a run of contacts < 30 ms apart = one contact; face if its lowest point is below top - 5 mm, else lip.

    PY analyze.py RUN_DIR OUT_PREFIX [--gate 0.10 --clear 0.10 --heel-past 0.10 --heel-clear 0.10 --workers 8]
    -> OUT_PREFIX.json (all numbers), OUT_PREFIX_swings.json, OUT_PREFIX_arcs.pkl (per-swing arcs for arcs.py)
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[4]
for k, v in dict(PA_ROBOT_DIR=str(pathlib.Path.home() / "Projects/gwbc-x2/gear_sonic/data/assets/robot_description"), X2_EXCLUDE_PAIRS="hip",
                 MUJOCO_GL="disable", SOLID_COURSE_CACHE=str(REPO / "eval/out/slab19/solid_cache"), CUDA_VISIBLE_DEVICES="",
                 OMP_NUM_THREADS="1").items():
    os.environ.setdefault(k, v)
sys.path[:0] = [str(REPO / "eval"), str(REPO / "eval/tools")]
import block_step_test as B  # noqa: E402

SUB = 10
ON, OFF = 40.0, 10.0
BUCKETS = [(0.0, 0.05, "<0.05"), (0.05, 0.15, "0.05-0.15"), (0.15, 0.30, "0.15-0.30"), (0.30, 0.45, "0.30-0.45"), (0.45, 99.0, ">0.45")]
P = dict(gate=0.10, clear=0.10, heel_past=0.10, heel_clear=0.10, heel_before=0.03)
_SCENES = {}


def scene(geom):
    if geom not in _SCENES:
        import mujoco
        import x2 as X
        x = X.build(B.course(geom, -2.0))
        m = x.model
        feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        fgeom = {g: i for i, b in enumerate(feet) for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])}
        c1 = [[g for g in fgeom if fgeom[g] == i and m.geom_contype[g] == 1] for i in range(2)]
        toe = [[g for g in c1[i] if abs(m.geom_pos[g][1]) < 1e-6 and m.geom_pos[g][0] > 0.13 and m.geom_pos[g][2] < -0.04][0] for i in range(2)]
        heel = [[g for g in c1[i] if abs(m.geom_pos[g][0] + 0.065) < 1e-4] for i in range(2)]
        block = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("solid_")}
        _SCENES[geom] = dict(m=m, d=mujoco.MjData(m), feet=feet, fgeom=fgeom, c1=c1, toe=toe, heel=heel, block=block)
    return _SCENES[geom]


def risers(geom):
    e = B.edges(geom)
    if geom == "single":
        return [(0.0, B.RISE)], e[-1]
    return [(e[k], (k + 1) * B.RISE) for k in range(3)], e[-1]


def replay(job_json, run):
    import mujoco
    r = json.load(open(job_json))
    S = scene(r["geometry"])
    m, d, feet = S["m"], S["d"], S["feet"]
    z = np.load(str(pathlib.Path(run) / "traj" / (r["job"] + ".npz")))
    t, Q, load = z["t"], z["qpos"].astype(float), z["load"].astype(float)
    nq = min(m.nq, Q.shape[1])
    k0 = max(int(np.searchsorted(t, B.T_ON)) - 1, 0)
    T, F = [], {i: collections.defaultdict(list) for i in range(2)}
    con = [[] for _ in range(2)]                                   # (time, nx, z) contact events foot vs block
    for k in range(k0, len(t) - 1):
        for s in range(SUB):
            a = s / SUB
            q = (1 - a) * Q[k, :nq] + a * Q[k + 1, :nq]
            q[3:7] /= np.linalg.norm(q[3:7])
            d.qpos[:nq] = q
            mujoco.mj_fwdPosition(m, d)
            tt = t[k] + a * (t[k + 1] - t[k])
            T.append(tt)
            for i in range(2):
                ax = d.xmat[feet[i]].reshape(3, 3)[:, 0]
                tc = d.geom_xpos[S["toe"][i]]
                hc = np.array([d.geom_xpos[g] for g in S["heel"][i]])
                lo = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in S["c1"][i])
                f = F[i]
                f["toe_x"].append(tc[0] + 0.02 * ax[0]); f["toe_z"].append(tc[2] - 0.02)
                f["heel_x"].append(float((hc[:, 0] - 0.02 * ax[0]).min())); f["heel_z"].append(float(hc[:, 2].min() - 0.02))
                f["low"].append(lo); f["ank"].append(d.xpos[feet[i]].copy())
            for c in d.contact[:d.ncon]:
                g1, g2 = c.geom1, c.geom2
                if g1 in S["block"] and g2 in S["fgeom"]:
                    fg = g2
                elif g2 in S["block"] and g1 in S["fgeom"]:
                    fg = g1
                else:
                    continue
                con[S["fgeom"][fg]].append((tt, float(c.frame[0]), float(c.pos[2]), float(c.pos[0])))
    T = np.array(T)
    for i in range(2):
        for key in F[i]:
            F[i][key] = np.array(F[i][key])
    return r, t, load, T, F, con


def swings_of(load_i, t):
    """(t_liftoff, t_touchdown or None) from the 50 Hz load, stance assumed at the start."""
    on, out, lo = True, [], None
    for k in range(len(t)):
        if t[k] < B.T_ON:
            on = load_i[k] > ON or (on and load_i[k] > OFF)
            continue
        if on and load_i[k] < OFF:
            on, lo = False, t[k]
        elif not on and load_i[k] > ON:
            on = True
            out.append((lo, t[k]))
            lo = None
    if lo is not None:
        out.append((lo, None))
    return out


def analyse_job(args):
    job_json, run, prm = args
    r, t, load, T, F, con = replay(job_json, run)
    R, xfar = risers(r["geometry"])
    single = r["geometry"] == "single"
    top_s = B.RISE
    sw_out, arcs = [], []
    n_up_seen = collections.Counter()
    allsw = []
    for i in range(2):
        for lo, td in swings_of(load[:, i], t):
            if lo is not None:                                       # foot already up after the settle window: no lift-off time, skip
                allsw.append((lo, td, i))
    allsw.sort(key=lambda x: (x[0], x[2]))                           # td may be None (swing open at the end): never compare it
    for lo, td, i in allsw:
        f = F[i]
        a = int(np.searchsorted(T, lo))
        b = int(np.searchsorted(T, td)) if td is not None else len(T) - 1
        b = min(b, len(T) - 1)
        if b <= a + 1:
            continue
        lvl = int(round(max(f["low"][a], 0.0) / B.RISE))                       # lift-off level (a foot rolling over an edge still counts)
        lvl_td = int(np.floor((max(f["low"][b], 0.0) + 0.03) / B.RISE))       # landing level: within 3 cm of a tread (face / lip touchdown is not up)
        tx, tz, hx, hz = f["toe_x"][a:b + 1], f["toe_z"][a:b + 1], f["heel_x"][a:b + 1], f["heel_z"][a:b + 1]
        ank = f["ank"]
        j0 = max(b - int(round(0.05 / (T[1] - T[0]))), a)
        v_td = float(np.linalg.norm(ank[b] - ank[j0]) / max(T[b] - T[j0], 1e-6)) if td is not None else None
        rec = None
        if lvl < len(R) and tx[0] < R[lvl][0]:
            face, top = R[lvl]
            dd = face - tx                                                       # toe front distance to the face (>0: in front)
            if (dd <= prm["gate"]).any() or lvl_td > lvl:
                d_lo = float(dd[0])
                zone = (dd >= 0) & (dd <= prm["gate"])
                if d_lo <= prm["gate"]:
                    zone &= dd <= d_lo - 0.01
                deficit = float(max((top + prm["clear"] - tz[zone]).max(), 0.0)) if zone.any() else 0.0
                at = {}
                for c_ in (0.10, 0.05, 0.0):
                    idx = np.nonzero(dd <= c_)[0]
                    at["%.2f" % c_] = round(float(tz[idx[0]] - top), 4) if len(idx) and d_lo > c_ else None
                cs = [e for e in con[i] if lo <= e[0] <= (td if td is not None else 1e9) and (e[2] < top - 0.005 or abs(e[1]) > 0.3)]
                runs = []
                for e in cs:
                    if runs and e[0] - runs[-1][-1][0] < 0.03:
                        runs[-1].append(e)
                    else:
                        runs.append([e])
                nface = sum(min(e[2] for e in rn) < top - 0.005 for rn in runs)
                n_up_seen[lvl] += 1
                rec = dict(kind="up", riser=lvl, lead=n_up_seen[lvl] == 1, foot=i, t_lo=round(lo - B.T_ON, 3), d_lo=round(d_lo, 4),
                           landed_up=bool(lvl_td > lvl), toe_fail=deficit > 0, toe_deficit=round(deficit, 4),
                           in_zone=bool(zone.any()), peak=round(float(tz.max() - top), 4), toe_at=at, face=int(nface), lip=int(len(runs) - nface),
                           v_td=None if v_td is None else round(v_td, 2),
                           heel_margin=round(float(hx[-1] - face), 4) if lvl_td > lvl else None)
                rec["lo_inside"] = bool(d_lo <= prm["gate"])      # lift-off already inside the toe zone (coordinator 2026-12-06: judged at the face line)
                arcs.append(dict(kind="up", start=r["start"], mode=r["set"], geom=r["geometry"], lead=rec["lead"], riser=lvl, x=(tx - face).astype(np.float32),
                                 z=(tz - top).astype(np.float32), cx=np.array([[e[3] - face, e[2] - top] for rn in runs for e in rn[:1]], np.float32).reshape(-1, 2)))
        elif single and lvl >= 1 and (hx >= xfar - prm["heel_before"]).any():
            top = top_s
            ee = hx - xfar
            e_lo = float(ee[0])
            zone = (ee >= -prm["heel_before"]) & (ee <= prm["heel_past"])
            if e_lo >= -prm["heel_before"]:
                zone &= ee >= e_lo + 0.01
            deficit = float(max((top + prm["heel_clear"] - hz[zone]).max(), 0.0)) if zone.any() else 0.0
            low = f["low"][a:b + 1]
            cs = [e for e in con[i] if lo + 0.05 <= e[0] <= (td if td is not None else 1e9) and abs(e[1]) > 0.3]
            rec = dict(kind="down", foot=i, t_lo=round(lo - B.T_ON, 3), d_lo=round(float(xfar - hx[0]), 4), heel_fail=deficit > 0,
                       heel_deficit=round(deficit, 4), in_zone=bool(zone.any()), peak=round(float(low.max() - top), 4), edge_contacts=int(len(cs) > 0),
                       v_td=None if v_td is None else round(v_td, 2), landed_down=bool(lvl_td == 0),
                       heel_margin=round(float(hx[-1] - xfar), 4) if lvl_td == 0 else None,
                       toe_margin=round(float(tx[-1] - xfar), 4) if lvl_td == 0 else None)   # landing: toe front past the far edge
            # top support before the step-down (slab19C, user 2026-12-06 "lips can be slippery and hazardous"): toe front past the far edge
            # during this foot's last stance on the top = median over the 0.2 s before its lift-off (a toe-off pivots on the toe)
            k0 = max(a - int(round(0.2 / (T[1] - T[0]))), 0)
            rec["top_toe_over"] = round(float(np.median(f["toe_x"][k0:a + 1]) - xfar), 4)
            n_dn = sum(1 for s_ in sw_out if s_["kind"] == "down")
            rec["lead"] = n_dn == 0
            arcs.append(dict(kind="down", start=r["start"], mode=r["set"], geom=r["geometry"], lead=rec["lead"], riser=0, x=ee.astype(np.float32),
                             z=(hz - top).astype(np.float32), cx=np.zeros((0, 2), np.float32)))
        if rec is not None:
            rec.update(job=r["job"], mode=r["set"], geom=r["geometry"], start=r["start"], seed=r["seed"])
            sw_out.append(rec)
    success = (not r["fall"]) and (r["t_down"] is not None if single else r["t_t3"] is not None)
    run_rec = dict(job=r["job"], mode=r["set"], geom=r["geometry"], start=r["start"], seed=r["seed"], fall=bool(r["fall"]), success=bool(success),
                   reason=r["reason"], clean_stats=r.get("clean_stats"))
    return run_rec, sw_out, arcs


def q(v, p):
    v = [a for a in v if a is not None]
    return float(np.percentile(v, p)) if v else None


def agg(sw, runs, prm):
    up = [s for s in sw if s["kind"] == "up"]
    dn = [s for s in sw if s["kind"] == "down"]
    upz = [s for s in up if s["in_zone"]]
    tf = [s for s in upz if s["toe_fail"]]
    dz = [s for s in dn if s["in_zone"]]
    hf = [s for s in dz if s["heel_fail"]]
    o = dict(n_up=len(up), n_up_checked=len(upz), toe_fail=len(tf), toe_fail_share=len(tf) / len(upz) if upz else None,
             toe_def_mean_cm=100 * float(np.mean([s["toe_deficit"] for s in tf])) if tf else 0.0,
             toe_def_p90_cm=100 * q([s["toe_deficit"] for s in tf], 90) if tf else 0.0,
             face_per_up=sum(s["face"] for s in up) / len(up) if up else None, lip_per_up=sum(s["lip"] for s in up) / len(up) if up else None,
             ups_with_contact=sum((s["face"] + s["lip"]) > 0 for s in up),
             up_peak_p50=q([s["peak"] for s in up], 50), up_peak_p90=q([s["peak"] for s in up], 90),
             up_peak_over15=sum(s["peak"] > 0.15 for s in up) / len(up) if up else None,
             up_vtd_p90=q([s["v_td"] for s in up if s["landed_up"]], 90),
             up_heel_margin_min=min([s["heel_margin"] for s in up if s["heel_margin"] is not None] or [None], key=lambda v: 9 if v is None else v),
             n_down=len(dn), n_down_checked=len(dz), heel_fail=len(hf), heel_fail_share=len(hf) / len(dz) if dz else None,
             heel_def_mean_cm=100 * float(np.mean([s["heel_deficit"] for s in hf])) if hf else 0.0,
             heel_def_p90_cm=100 * q([s["heel_deficit"] for s in hf], 90) if hf else 0.0,
             dn_peak_p50=q([s["peak"] for s in dn], 50), dn_peak_p90=q([s["peak"] for s in dn], 90),
             dn_peak_over15=sum(s["peak"] > 0.15 for s in dn) / len(dn) if dn else None,
             dn_vtd_p90=q([s["v_td"] for s in dn if s["landed_down"]], 90), dn_edge_contacts=sum(s["edge_contacts"] for s in dn),
             dn_heel_margin_min=min([s["heel_margin"] for s in dn if s["heel_margin"] is not None] or [None], key=lambda v: 9 if v is None else v))
    # step-down landing distance past the far edge (user 2026-12-06: "if they get too far from the slab, it can be a problem when we add
    # another step"): heel rear and toe front of every landing on the floor, p10 / p50 / p90 / max; share of toe > 0.25 m (a 25 cm tread)
    hl = [s["heel_margin"] for s in dn if s.get("heel_margin") is not None]; tl = [s["toe_margin"] for s in dn if s.get("toe_margin") is not None]
    for nm_, v_ in (("heel", hl), ("toe", tl)):
        for pc_ in (10, 50, 90):
            o["dn_land_%s_p%d" % (nm_, pc_)] = q(v_, pc_)
        o["dn_land_%s_max" % nm_] = max(v_) if v_ else None
    o["dn_land_toe_over25_share"] = sum(v > 0.25 for v in tl) / len(tl) if tl else None
    o["dn_land_n"] = len(tl)
    # step-ups whose lift-off is already inside the 10 cm toe zone (starts 0.02 / 0.05 m): the zone rule never evaluates them, so the toe
    # is judged at the face line instead: toe height over the top when the toe front reaches the face, fail = under top + clear
    li = [s["toe_at"]["0.00"] for s in up if s.get("lo_inside") and s.get("landed_up") and s["toe_at"].get("0.00") is not None]
    o["lo_in_n"] = len(li)
    o["lo_in_face_p10"], o["lo_in_face_p50"] = q(li, 10), q(li, 50)
    o["lo_in_fail"] = sum(v < prm["clear"] for v in li)
    tov = [s["top_toe_over"] for s in dn if s.get("top_toe_over") is not None]
    o["dn_top_toe_p50"], o["dn_top_toe_p90"] = q(tov, 50), q(tov, 90)
    o["dn_top_over_share"] = sum(v > 0 for v in tov) / len(tov) if tov else None
    o["dn_top_over5_share"] = sum(v > 0.05 for v in tov) / len(tov) if tov else None
    o["dn_top_n"] = len(tov)
    for c_ in ("0.10", "0.05", "0.00"):
        v = [s["toe_at"][c_] for s in up if s["toe_at"].get(c_) is not None]
        o["toe_at_%s_p10" % c_], o["toe_at_%s_p50" % c_], o["toe_at_%s_n" % c_] = q(v, 10), q(v, 50), len(v)
    if runs is not None:
        o.update(runs=len(runs), success=sum(r["success"] for r in runs), falls=sum(r["fall"] for r in runs))
    return o


def bucket(dlo):
    for a, b, n in BUCKETS:
        if a <= dlo < b:
            return n
    return BUCKETS[0][2] if dlo < 0 else BUCKETS[-1][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("prefix")
    ap.add_argument("--gate", type=float, default=0.10)
    ap.add_argument("--clear", type=float, default=0.10)
    ap.add_argument("--heel-past", type=float, default=0.10)
    ap.add_argument("--heel-clear", type=float, default=0.10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    prm = dict(P, gate=a.gate, clear=a.clear, heel_past=a.heel_past, heel_clear=a.heel_clear)
    files = sorted(glob.glob(os.path.join(a.run, "jobs", "*.json")))
    with Pool(a.workers, maxtasksperchild=8) as pool:
        res = pool.map(analyse_job, [(f, a.run, prm) for f in files])
    runs = [x[0] for x in res]
    sw = [s for x in res for s in x[1]]
    arcs = [c for x in res for c in x[2]]
    out = dict(params=prm, groups={})
    for md in sorted({r["mode"] for r in runs}):
        for g in sorted({r["geom"] for r in runs}):
            R_ = [r for r in runs if r["mode"] == md and r["geom"] == g]
            S_ = [s for s in sw if s["mode"] == md and s["geom"] == g]
            if not R_:
                continue
            G = dict(all=agg(S_, R_, prm), by_start={}, by_bucket_up={}, by_bucket_down={})
            for st in sorted({r["start"] for r in R_}, key=lambda s: float(s[1:])):
                G["by_start"][st] = agg([s for s in S_ if s["start"] == st], [r for r in R_ if r["start"] == st], prm)
            for _, _, bn in BUCKETS:
                G["by_bucket_up"][bn] = agg([s for s in S_ if s["kind"] == "up" and bucket(s["d_lo"]) == bn], None, prm)
                G["by_bucket_down"][bn] = agg([s for s in S_ if s["kind"] == "down" and bucket(s["d_lo"]) == bn], None, prm)
            cs = [r["clean_stats"] for r in R_ if r.get("clean_stats")]
            if cs:
                G["clean"] = dict(targets=sum(c["targets"] for c in cs), moved=sum(c["moved"] for c in cs), failed=sum(c["failed"] for c in cs),
                                  mean_shift_m=float(np.mean([c["mean_shift_m"] for c in cs])),
                                  mean_abs_dz=float(np.mean([c["mean_abs_dz_planner_vs_map"] for c in cs])))
            out["groups"]["%s/%s" % (md, g)] = G
    out["runs"] = runs
    json.dump(out, open(a.prefix + ".json", "w"), indent=1, default=float)
    json.dump(sw, open(a.prefix + "_swings.json", "w"), default=float)
    import pickle
    pickle.dump(arcs, open(a.prefix + "_arcs.pkl", "wb"))
    print("runs %d, swings %d (up %d, down %d)" % (len(runs), len(sw), sum(s["kind"] == "up" for s in sw), sum(s["kind"] == "down" for s in sw)))


if __name__ == "__main__":
    main()
