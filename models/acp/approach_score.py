"""Score deploy-sim 4x4 crossings with the training's approach terms (models/acp/code/acp/approach_terms.py; the SAME functions).

Input per run: <run>/approach_replay.npz (plot_approach.py: toe-front tip / heel (x, z), the feet's lowest sole point over the floor,
floor contact, face / top contacts with penetration), the sim recording for the pelvis, and, where the deploy black box exists
(<run>/bb), the planner's planned landings (planner_vs_feet.py alignment). Per 4x4 and per foot (lead = first toe past the far face)
it prints the summed RAW term values (unit weight): per-step terms integrated over time (value x seconds), event terms per crossing;
then, with weights W, the reward each foot collects and the beam total.
Recordings hold no contact forces: face_contact_any_phase uses the penetration depth as the force proxy (2 mm = the 200 N cap).

    python models/acp/approach_score.py <run dir> [<run dir> ...]      (SCENE_XML for runs with a black box; SLOPE handled in the replay)
"""
import glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "code")); sys.path.insert(0, os.path.join(HERE, "sim_drive_beams10_20261130"))
from acp import approach_terms as A  # noqa: E402

BEAMS = [1.0 + 1.5 * k for k in range(10)]
HW, TOP = 0.0445, 0.089
PEN_CAP = 0.002                      # m of penetration standing in for the 200 N force cap (no forces in the recordings)
W = json.loads(os.environ.get("APPROACH_W", "null") or "null") or {t: A.SIGN[t] * A.W_BASE[t] for t in A.SIGN}   # training weights at multiplier 1 (swing_brush included whatever ACP_SWING_BRUSH)


def face_ahead(x, after):
    """Distance from x to the first beam face ahead whose far face is beyond x; inf if none or x is over that beam."""
    d = np.full(np.shape(x), np.inf)
    for bx in BEAMS:
        fx = bx - HW
        m_ = (x < fx) & np.isinf(d)
        d[m_] = fx - x[m_]
        over = (x >= fx) & (x <= bx + HW) & np.isinf(d)
        d[over] = after[over] if np.ndim(after) else after
    return d


def planned(rd, t):
    """(policy-step times on the replay clock, (P, 2, 2) planned landing x, z per foot, (P, 2) valid) or None."""
    if not glob.glob(os.path.join(rd, "bb", "*")):
        return None
    import mujoco
    import plot_approach as PA
    import planner_vs_feet as PV
    xml = os.environ["SCENE_XML"]
    m = mujoco.MjModel.from_xml_path(xml)
    ts_, q, *_ = PA.load(rd)
    bb = PV.read_bb(rd); off = PV.align(m, ts_, q, bb); tp = bb["t"] - off
    ii = np.clip(np.searchsorted(ts_, tp), 0, len(ts_) - 1)
    px, pz = q[ii, 0], q[ii, 2]; w, x_, y_, z_ = q[ii, 3], q[ii, 4], q[ii, 5], q[ii, 6]
    yaw = np.arctan2(2 * (w * z_ + x_ * y_), 1 - 2 * (y_ * y_ + z_ * z_))
    tg = np.zeros((len(tp), 2, 2))
    for f in (0, 1):
        tg[:, f, 0] = px + np.cos(yaw) * bb["tg"][:, f, 0] - np.sin(yaw) * bb["tg"][:, f, 1]
        tg[:, f, 1] = pz + bb["tg"][:, f, 2]
    return tp, tg, bb["occ"][:, :2] > 0.5


def score(rd):
    z = np.load(os.path.join(rd, "approach_replay.npz"))
    t, tip, heel, low, floor = z["t"], z["tip"], z["heel"], z["low"], z["floor"].astype(bool)
    cons, kind = z["cons"], z["cons_kind"]
    n = len(t); dt = np.gradient(t)
    face_pen = np.zeros((n, 2)); on_top = np.zeros((n, 2), bool); beam_pen = np.zeros((n, 2)); touch = np.zeros((n, 2), bool)
    bxs = np.array(BEAMS)
    for c, k in zip(cons, kind):
        i, f = int(c[0]), int(c[1])
        bx = bxs[np.argmin(np.abs(bxs - c[2]))]
        touch[i, f] = True; beam_pen[i, f] = max(beam_pen[i, f], abs(float(c[4])))
        if k == "face" and c[2] < bx:              # NEAR face only (2026-11-30: as training's front-contact test; the far face is a brush)
            face_pen[i, f] = max(face_pen[i, f], abs(float(c[4])))
        elif k == "top":
            on_top[i, f] = True
    R = [np.load(f) for f in sorted(glob.glob(os.path.join(rd, "sim_record_*.npz")))]
    rt = np.concatenate([r["t"] for r in R]); rx = np.concatenate([r["qpos"][:, 0] for r in R]); o = np.argsort(rt); rt, rx = rt[o], rx[o]
    px = np.interp(t, rt, rx); sp = np.abs(np.gradient(px) / np.maximum(dt, 1e-4))
    sp = np.convolve(sp, np.ones(51) / 51, mode="same")                    # pelvis speed, smoothed over ~50 samples
    # per-step raw terms
    st = np.zeros((n, 2)); fc = np.zeros((n, 2))
    for f in (0, 1):
        d_toe = face_ahead(tip[:, f, 0], np.where(on_top[:, f] | ~floor[:, f], np.inf, 0.0))   # over a beam: on top = no face; on the floor = pressed at the face
        st[:, f] = A.stance_near_face(d_toe, floor[:, f] & ~on_top[:, f])
        fc[:, f] = A.face_contact_any_phase(face_pen[:, f] / PEN_CAP * A.F_CAP)
    pace = A.pace_near_obstacle(sp, face_ahead(px, np.inf))
    # swing_brush (A.swing_brush_step on the 2 ms replay): swing = from a floor lift-off until the foot is back on the floor or settled
    # on the top; settle on the top = top contact with the toe tip nearly still (|vx| <= V_SB, vz > -V_SB over 20 ms) - no forces in the
    # recordings, so "loaded" is not tested; force proxy: penetration, 1 mm = F_CAP_SB (100 N, same 100 N / mm as PEN_CAP)
    look = int(round(A.LOOK_S / np.median(dt)))
    k10 = max(1, int(round(0.02 / np.median(dt))))
    sb = np.zeros((n, 2)); sb_ev = np.zeros((n, 2), bool)
    for f in (0, 1):
        vx = (tip[:, f, 0] - np.roll(tip[:, f, 0], k10)) / (k10 * np.median(dt)); vx[:k10] = 0
        mz = 0.5 * (tip[:, f, 1] + heel[:, f, 1])                           # mid-foot height (the ankle in training)
        vz = (mz - np.roll(mz, k10)) / (k10 * np.median(dt)); vz[:k10] = 0
        ld = on_top[:, f] & (np.abs(vx) <= A.V_SB) & (vz > -A.VZ_SB) & ~floor[:, f]   # "loaded" proxy: on the top (not the floor), still
        run_ = np.zeros(n, int)
        for i in range(n):
            run_[i] = run_[i - 1] + 1 if (ld[i] and i) else int(ld[i])
        settle = run_ >= int(round(A.SETTLE_S / np.median(dt)))            # confirmed: SETTLE_S in a row
        hold_ = ld & ~settle
        insw = np.zeros(n, bool); s_ = False
        for i in range(1, n):
            if floor[i - 1, f] and not floor[i, f]:
                s_ = True                                   # lift-off from the floor
            if floor[i, f]:
                s_ = False                                  # back on the floor
            insw[i] = s_
            if settle[i]:
                s_ = False                                  # settled on the top: the swing ends after this sample
        cand = A.swing_brush_candidate(insw, touch[:, f], np.ones(n, bool), ld, face_pen[:, f])
        sb[:, f], sb_ev[:, f] = A.swing_brush_sequence(cand, settle & insw, A.swing_brush_value(beam_pen[:, f] / 0.001 * A.F_CAP_SB), look,
                                                       hold_ & insw)
    pl = planned(rd, t)
    rows = []
    for k, bx in enumerate(BEAMS):
        fx, rx_ = bx - HW, bx + HW
        sel = np.where((tip[:, :, 0].min(1) > fx - 1.0) & (heel[:, :, 0].max(1) < rx_ + 0.6))[0]
        if not len(sel):
            continue
        a, b = sel[0], sel[-1]
        cross = []
        for f in (0, 1):
            past = np.where(tip[a:b, f, 0] > rx_)[0]
            cross.append(a + past[0] if len(past) else None)
        if None in cross:
            continue
        lead = 0 if cross[0] <= cross[1] else 1
        r = dict(beam=k + 1)
        for f, nm in ((lead, "lead"), (1 - lead, "trail")):
            j = cross[f]; s0 = j
            while s0 > a and not floor[s0, f]:
                s0 -= 1
            d_lift = fx - tip[s0, f, 0]
            above = np.arange(s0, j + 1)
            above = above[(heel[above, f, 0] <= rx_) & (tip[above, f, 0] >= fx)]
            c_ = float(low[above, f].min() - TOP) if len(above) else 0.0
            raw = dict(stance_near_face=float((st[a:b, f] * dt[a:b]).sum()), face_contact_any_phase=float((fc[a:b, f] * dt[a:b]).sum()),
                       liftoff_distance=float(A.liftoff_distance(np.array(d_lift))), clearance=float(A.clearance(np.array(c_))),
                       swing_brush=float((sb[a:b, f] * dt[a:b]).sum()))
            r_sb_n = int(sb_ev[a:b, f].sum())
            if pl is not None:
                tp, tg, ok = pl
                ii = np.where((tp >= t[a]) & (tp <= t[b]))[0]
                dp = np.array([fx - tg[i, f, 0] if tg[i, f, 0] < fx else np.inf for i in ii])
                raw["planned_near_face"] = float((A.planned_near_face(dp, ok[ii, f]) * 0.02).sum()) if len(ii) else 0.0
            r[nm] = dict(raw=raw, d_lift_cm=round(100 * d_lift, 1), clear_cm=round(100 * c_, 1), brushes=r_sb_n)
        r["pace_near_obstacle"] = float((pace[a:b] * dt[a:b]).sum())
        r["total"] = sum(W[k_] * v for nm in ("lead", "trail") for k_, v in r[nm]["raw"].items()) + W["pace_near_obstacle"] * r["pace_near_obstacle"]
        rows.append(r)
    return rows


def main():
    out = {}
    for rd in sys.argv[1:]:
        rows = score(rd)
        out[rd] = rows
        print("\n==", rd)
        print("beam | foot | stance s | face s | planned s | liftoff | clearance | lift cm | clear cm | brush s (n) || pace s | weighted total")
        for r in rows:
            for nm in ("lead", "trail"):
                x = r[nm]; w_ = x["raw"]
                print("%4d | %-5s | %.3f | %.3f | %s | %.2f | %.2f | %5.1f | %5.1f | %.3f (%d) ||%s" % (r["beam"], nm, w_["stance_near_face"], w_["face_contact_any_phase"],
                      "%.3f" % w_["planned_near_face"] if "planned_near_face" in w_ else "  -  ", w_["liftoff_distance"], w_["clearance"], x["d_lift_cm"], x["clear_cm"],
                      w_["swing_brush"], x["brushes"],
                      (" %.3f | %+.2f" % (r["pace_near_obstacle"], r["total"])) if nm == "trail" else ""))
    json.dump(out, open(os.environ.get("APPROACH_OUT", "/dev/null"), "w"), indent=1)


if __name__ == "__main__":
    main()
