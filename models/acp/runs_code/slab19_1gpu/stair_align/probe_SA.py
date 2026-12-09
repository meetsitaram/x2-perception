"""slab19SA replay probe (CPU): pelvis yaw error to the flight axis and lateral offset from the flight centre line on the broad eval's
stair episodes (eval/out/slab19D/broad/<TAG>/fam/<mode>/traj: garage_up / garage_down, nist (NIST r3, its flight only), stairs_up /
stairs_down (block stairs)), and what ACP_STAIR_ALIGN would charge. Zone and costs as acp/stair_align.py (yaw error to the desired heading = axis + up to 10 deg back toward the centre line, 40 deg/m beyond 5 cm) (zone = within 1 m of the first /
last nose, |lat| <= hw + 0.5); "walk" = the driver's forward command > 0.3, |yaw command| < 0.35 and the direction to the current waypoint within 25 deg of the axis (route / pad stick; for the eval's
own route driver its yaw command is the operator-like correction). Geometry in the eval frames: garage = sim_D.garage_edges (lanes
y -0.7 / +0.7, half 0.55), NIST r3 = analyze_D N_FRONT (x 8.525-9.478, y 0.01-0.92), block stairs = x 0 / 0.25 / 0.53, 2.4 m wide.
    python probe_SA.py BROAD_DIR TAG [TAG ...] [--mode det] [--out JSON]"""
import argparse
import glob
import json
import math
import os

import numpy as np

DB, FULL, LAT_FULL, CLEAR, LAT_MIN, ZONE = math.radians(4), math.radians(15), 0.10, 0.30, 0.05, 1.0
K_DES, C0, DMAX = math.radians(40.0), 0.05, math.radians(10.0)   # desired heading: axis + back toward the centre line
W_YAW, W_LAT = 12.0, 12.0
N_FRONT = [8.525, 8.760, 8.995, 9.238, 9.478]


def flights(fam, job):
    if fam.startswith("garage"):
        lanes = {}
        for e in job["edges"]:
            lanes.setdefault(round(e["o"][1], 2), []).append(e)
        out = []
        for y, E in lanes.items():
            ux = E[0]["u"][0]
            s = [e["o"][0] * ux for e in E]
            out.append(dict(u=(ux, 0.0), c=(0.0, y), s0=min(s), s1=max(s), hw=E[0]["half"]))
        return out
    if fam == "nist":
        return [dict(u=(1.0, 0.0), c=(0.0, 0.465), s0=N_FRONT[0], s1=N_FRONT[-1], hw=0.455)]
    return [dict(u=(1.0, 0.0), c=(0.0, 0.0), s0=0.0, s1=0.53, hw=1.2)]


def yaw_of(q):
    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def episode(path, job, fam):
    z = np.load(path)
    q, cmd, t = z["qpos"], z["cmd"], z["t"]
    dt = float(np.median(np.diff(t)))
    p, psi = q[:, :2], yaw_of(q)
    best = None
    for f in flights(fam, job):
        u = np.array(f["u"]); n = np.array([-u[1], u[0]]); d = p - np.array(f["c"])
        s, l = d @ u, d @ n
        inz = (s >= f["s0"] - ZONE) & (s <= f["s1"] + ZONE) & (np.abs(l) <= f["hw"] + 0.5)
        th = math.atan2(u[1], u[0])
        ax = np.where(np.cos(psi - th) >= 0, th, th + np.pi)
        lt = np.where(np.cos(ax - th) >= 0, l, -l)
        dl = -np.sign(lt) * np.clip(K_DES * (np.abs(lt) - C0), 0, DMAX)
        e = wrap(psi - ax - dl)
        band = max(LAT_MIN, f["hw"] - CLEAR)
        r = dict(inz=inz, e=e, l=l, band=band)
        best = r if best is None else dict(inz=best["inz"] | inz, e=np.where(inz, e, best["e"]), l=np.where(inz, l, best["l"]),
                                           band=band)
    walk = (cmd[:, 0] > 0.3) & (np.abs(cmd[:, 2]) < 0.35)
    if job.get("waypoints"):                         # intent gate (as the env): direction to the current waypoint within 25 deg of the axis
        W = np.array(job["waypoints"]); wi = np.clip(z["wp"], 0, len(W) - 1)
        g = W[wi] - p; ti = np.arctan2(g[:, 1], g[:, 0])
        ax_i = np.zeros_like(ti); gi = np.zeros(len(ti), bool)
        for f in flights(fam, job):
            th = math.atan2(f["u"][1], f["u"][0]); a_ = np.where(np.cos(ti - th) >= 0, th, th + np.pi)
            gi |= np.abs(wrap(ti - a_)) <= math.radians(25)
        walk &= gi
    m = best["inz"] & walk
    ea, la = np.abs(best["e"][m]), np.abs(best["l"][m])
    cy = np.clip((ea - DB) / (FULL - DB), 0, 1); cl = np.clip((la - best["band"]) / LAT_FULL, 0, 1)
    turn = best["inz"] & (cmd[:, 0] > 0.3) & (np.abs(cmd[:, 2]) >= 0.1)
    return dict(n=int(m.sum()), dt=dt, e=ea, l=la, cy=cy, cl=cl, band=best["band"], turn_s=float(turn.sum() * dt),
                zone_s=float(best["inz"].sum() * dt), success=bool(job.get("success")))


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("broad"); ap.add_argument("tags", nargs="+"); ap.add_argument("--mode", default="det"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = {}
    print("| tag | family | eps | zone walk s / ep | yaw err p50 / p90 deg | > 4 / > 15 deg | lat p50 / p90 cm (band cm) | > band | "
          "yaw-correction cmd s / ep | cost / ep (yaw + lat, W 12 / 12) |\n|---|---|---|---|---|---|---|---|---|---|")
    for tag in a.tags:
        for fam in ("garage_up", "garage_down", "nist", "stairs_up", "stairs_down"):
            E = []
            for pth in sorted(glob.glob(os.path.join(a.broad, tag, "fam", a.mode, "traj", fam + "__[0-9][0-9][0-9].npz"))):
                job = json.load(open(pth.replace("/traj/", "/jobs/").replace(".npz", ".json")))
                E.append(episode(pth, job, fam))
            if not E:
                continue
            dt = E[0]["dt"]
            e = np.degrees(np.concatenate([x["e"] for x in E])); l = 100 * np.concatenate([x["l"] for x in E])
            cy = np.concatenate([x["cy"] for x in E]); cl = np.concatenate([x["cl"] for x in E])
            ne = len(E); zs = sum(x["n"] for x in E) * dt / ne
            cost = (W_YAW * cy.sum() + W_LAT * cl.sum()) * dt / ne
            r = dict(eps=ne, zone_walk_s=zs, e_p50=q(e, 50), e_p90=q(e, 90), e_gt4=float((e > 4).mean()) if len(e) else 0, e_gt15=float((e > 15).mean()) if len(e) else 0,
                     l_p50=q(l, 50), l_p90=q(l, 90), band_cm=100 * E[0]["band"], l_gtband=float((cl > 0).mean()) if len(cl) else 0,
                     turn_s=sum(x["turn_s"] for x in E) / ne, cost_yaw=W_YAW * cy.sum() * dt / ne, cost_lat=W_LAT * cl.sum() * dt / ne,
                     succ=sum(x["success"] for x in E))
            res["%s/%s" % (tag, fam)] = r
            print("| %s | %s | %d | %.1f | %.1f / %.1f | %.0f %% / %.0f %% | %.1f / %.1f (%.0f) | %.0f %% | %.1f | %.1f (%.1f + %.1f) |" % (
                tag, fam, ne, zs, r["e_p50"], r["e_p90"], 100 * r["e_gt4"], 100 * r["e_gt15"], r["l_p50"], r["l_p90"], r["band_cm"],
                100 * r["l_gtband"], r["turn_s"], cost, r["cost_yaw"], r["cost_lat"]))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print("PROBE_SA_OK")


if __name__ == "__main__":
    main()
