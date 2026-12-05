"""Unit tests of acp/next_terms.py on hand-made cases (numpy and torch).    python -m acp.next_terms_test"""
import math
import os
import sys

import numpy as np
import torch

from acp import next_terms as T


def check(name, got, want, tol=1e-4):
    ok = abs(float(got) - want) <= tol
    print("%-70s %s (got %.4f, want %.4f)" % (name, "PASS" if ok else "FAIL", float(got), want))
    return ok


def face(h, s, RISE=0.04, RISE_MAX=0.45):     # zones.Zones._face (copied semantics, torch)
    from acp.zones import Zones
    return Zones._face(h, s)


def stair_profile(s, edges, heights, h0):
    """Ground along a ray: h0 before the first edge, heights[i] past edges[i]."""
    h = torch.full_like(s, h0)
    for e, z in zip(edges, heights):
        h = torch.where(s >= e, torch.full_like(s, z), h)
    return h


def main():
    ok = True
    # ---- (1) foot parts from x2_ultra.xml sphere positions
    xs = np.array([-0.05, -0.065, -0.02, 0.07, 0.11, 0.139, 0.128])
    want = [1, 1, 1, -1, 0, 0, 0]
    ok &= check("foot_part: heel / rear / mid / toe spheres classified", float(all(int(T.foot_part(x)) == w for x, w in zip(xs, want))), 1.0)
    # face force: heel-only contact against the face (toe force 0, foot 150 N) -> nothing with toe_only, charged without
    ok &= check("face_force: heel-only contact, toe_only -> 0", T.face_force(np.array(True), np.array(150.0), np.array(0.0), True), 0.0)
    ok &= check("face_force: heel-only contact, old behaviour -> 150", T.face_force(np.array(True), np.array(150.0), np.array(0.0), False), 150.0)
    ok &= check("face_force: toe tip 120 N, toe_only -> 120", T.face_force(np.array(True), np.array(150.0), np.array(120.0), True), 120.0)
    ok &= check("face_force: toe tip 15 N (< 20 N) -> 0", T.face_force(np.array(True), np.array(150.0), np.array(15.0), True), 0.0)
    ok &= check("face_force: toe force but front not at a face -> 0", T.face_force(np.array(False), np.array(150.0), np.array(120.0), True), 0.0)

    # ---- (2) capped obstacle reward: sequence lift -> toe cross (+0.8) -> heel cross (+0.2, release)
    def run(seq):
        pend, hit, paid = np.float64(0), np.bool_(False), 0.0
        for add, th, rel, lf in seq:
            p, pend, hit = T.cap_step(pend, hit, np.float64(add), np.bool_(th), np.bool_(rel), np.bool_(lf))
            paid += float(p)
        return paid, float(pend)
    ok &= check("cap: clean crossing pays toe + heel parts once at the heel crossing",
                run([(0, 0, 0, 1), (0, 0, 0, 0), (0.8, 0, 0, 0), (0.2, 0, 1, 0), (0, 0, 1, 0)])[0], 1.0)
    ok &= check("cap: toe-tip contact before the crossing forfeits the reward", run([(0, 0, 0, 1), (0, 1, 0, 0), (0.8, 0, 0, 0), (0.2, 0, 1, 0)])[0], 0.0)
    ok &= check("cap: toe-tip contact after the toe crossing (far edge) forfeits", run([(0, 0, 0, 1), (0.8, 0, 0, 0), (0, 1, 0, 0), (0.2, 0, 1, 0)])[0], 0.0)
    ok &= check("cap: nothing paid before the foot is past (pending 0.8)", run([(0, 0, 0, 1), (0.8, 0, 0, 0)])[1], 0.8)
    ok &= check("cap: a new lift-off clears the old contact flag", run([(0, 1, 0, 1), (0, 0, 0, 1), (0.8, 0, 0, 0), (0.2, 0, 1, 0)])[0], 1.0)
    ok &= check("cap: high swing earns no more than the capped clearance (1.0 total)",
                run([(0, 0, 0, 1), (0.8, 0, 0, 0), (0.2, 0, 1, 0), (0, 0, 0, 0), (0, 0, 1, 0)])[0], 1.0)

    # ---- (3) turns
    ok &= check("heading_track: aligned, moving -> 1", T.heading_track(np.array(0.0), np.array(True)), 1.0)
    ok &= check("heading_track: aligned, NOT moving (standing / in place) -> 0", T.heading_track(np.array(0.0), np.array(False)), 0.0)
    ok &= check("heading_track: 0.35 rad off -> 1/e", T.heading_track(np.array(0.35), np.array(True)), math.exp(-1))
    # potential-based: a 90 deg turn in 50 steps earns 1.57 / dt * dt summed = 1.57 rad; turning back and forth earns 0
    dt = 0.02
    e = np.linspace(1.57, 0.0, 51)
    ok &= check("heading_progress: 90 deg turn integrates to 1.57 rad", sum(float(T.heading_progress(e[i], e[i + 1], True, dt)) * dt for i in range(50)), 1.57, 1e-3)
    e2 = np.concatenate((np.linspace(1.0, 0.8, 11), np.linspace(0.8, 1.0, 11)[1:]))
    ok &= check("heading_progress: wobble 1.0 -> 0.8 -> 1.0 integrates to 0", sum(float(T.heading_progress(e2[i], e2[i + 1], True, dt)) * dt for i in range(len(e2) - 1)), 0.0, 1e-6)
    ok &= check("heading_progress: invalid step (waypoint switch) -> 0", T.heading_progress(np.array(1.5), np.array(0.0), np.array(False), dt), 0.0)
    ok &= check("alt_progress: error shrank 0.8 -> 0.6 -> paid", float(T.alt_progress(0.6, 0.8)), 1.0)
    ok &= check("alt_progress: error unchanged 0.8 -> 0.79 (slow farming) -> not paid", float(T.alt_progress(0.79, 0.8)), 0.0)
    ok &= check("alt_progress: first turn lift-off (last = inf) -> paid", float(T.alt_progress(1.2, 9.0)), 1.0)
    ok &= check("wrap: 3.5 rad -> 3.5 - 2 pi", T.wrap(np.array(3.5)), 3.5 - 2 * math.pi)

    # ---- (4) stairs down: hand-made stair profiles (treads 28 cm, risers 15 cm), rays from the HEEL back point along the foot axis
    s = torch.arange(41).float() * 0.01
    # landed with the heel 2 cm from the riser behind; nosing 26 cm ahead of the heel
    back = stair_profile(s, [0.025], [0.15], 0.0)         # behind: the riser up to the tread above
    fwd = stair_profile(s, [0.265], [-0.15], 0.0)         # ahead: the nosing, drop to the next tread
    hg, sup = T.desc_geometry(back[None], fwd[None], s, 0.0, face)
    ok &= check("desc_geometry: heel gap 2 cm", hg[0], 0.02, 0.006)
    ok &= check("desc_geometry: rear-foot support 26 cm", sup[0], 0.26, 0.006)
    ok &= check("desc_land: heel 2 cm from the riser -> 1", T.desc_land(np.array(0.02)), 1.0)
    ok &= check("desc_land: heel 9 cm from the riser -> 1/e", T.desc_land(np.array(0.09)), math.exp(-1))
    ok &= check("desc_land: heel 15 cm out (near the edge) -> exp(-4)", T.desc_land(np.array(0.15)), math.exp(-4))
    ok &= check("desc_land: heel 3 cm over the riser line (on the nosing above) -> 0", T.desc_land(np.array(-0.03)), 0.0)
    ok &= check("desc_land: no riser found -> 0", T.desc_land(np.array(T.INFD)), 0.0)
    # landed far out: heel 15 cm from the riser, nosing 13 cm ahead of the heel (toe overhangs 9 cm)
    back2 = stair_profile(s, [0.155], [0.15], 0.0); fwd2 = stair_profile(s, [0.135], [-0.15], 0.0)
    hg2, sup2 = T.desc_geometry(back2[None], fwd2[None], s, 0.0, face)
    ok &= check("desc_geometry: far landing heel gap 15 cm", hg2[0], 0.15, 0.006)
    ok &= check("desc_geometry: far landing support 13 cm (toe overhangs)", sup2[0], 0.13, 0.006)
    # foot on the UPPER tread's nosing, heel 4 cm behind the edge, forefoot over the drop (the case the preflight caught)
    back3 = stair_profile(s, [0.245], [0.10], 0.0); fwd3 = stair_profile(s, [0.045], [-0.10], 0.0)
    hg3, sup3 = T.desc_geometry(back3[None], fwd3[None], s, 0.0, face)
    ok &= check("desc_geometry: heel 4 cm behind the nosing -> support 4 cm", sup3[0], 0.04, 0.006)
    ok &= check("desc_support: that landing is penalised 0.6", T.desc_support(sup3[0].numpy()), 0.6, 0.06)
    ok &= check("desc_land: and its heel gap (24 cm) earns ~0", T.desc_land(hg3[0].numpy()), math.exp(-((0.24 - 0.03) / 0.06) ** 2), 0.01)
    ok &= check("desc_support: 13 cm of rear foot on the tread -> no penalty (toe overhang free)", T.desc_support(np.array(0.13)), 0.0)
    ok &= check("desc_support: 5 cm -> 0.5", T.desc_support(np.array(0.05)), 0.5)
    ok &= check("desc_support: heel past the nosing (-2 cm) -> 1", T.desc_support(np.array(-0.02)), 1.0)
    ok &= check("desc_support: no nosing ahead (floor) -> 0", T.desc_support(np.array(T.INFD)), 0.0)
    ok &= check("is_descent: landed 15 cm lower", float(T.is_descent(-0.15, 0.0)), 1.0)
    ok &= check("is_descent: flat step (2 cm) -> no", float(T.is_descent(-0.02, 0.0)), 0.0)
    ok &= check("is_descent: step UP -> no", float(T.is_descent(0.15, 0.0)), 0.0)
    # nosing: heel point over the edge of the tread left (0.30), neighbourhood 0.30 / 0.15, heel at 0.31 -> at the nosing
    ok &= check("at_nosing: heel at the edge of the tread being left", float(T.at_nosing(0.30, 0.15, 0.30, 0.31)), 1.0)
    ok &= check("at_nosing: edge of the tread BELOW (ascending riser) -> no", float(T.at_nosing(0.45, 0.30, 0.30, 0.31)), 0.0)
    ok &= check("at_nosing: heel ON the lower tread tight to the riser (good landing) -> no", float(T.at_nosing(0.30, 0.15, 0.30, 0.155)), 0.0)
    ok &= check("at_nosing: heel 4 cm below the nosing top (riser top scrape) -> yes", float(T.at_nosing(0.30, 0.15, 0.30, 0.26)), 1.0)
    ok &= check("at_nosing: no edge (flat tread) -> no", float(T.at_nosing(0.30, 0.30, 0.30, 0.30)), 0.0)
    ok &= check("at_nosing: heel 10 cm above the nosing (clear) -> no", float(T.at_nosing(0.30, 0.15, 0.30, 0.40)), 0.0)
    ok &= check("desc_nosing: 60 N heel force at the nosing -> 0.6", T.desc_nosing(np.array(60.0), np.array(True)), 0.6)
    ok &= check("desc_nosing: 60 N heel force away from a nosing -> 0", T.desc_nosing(np.array(60.0), np.array(False)), 0.0)
    # torch path of the same functions
    ok &= check("torch: desc_land(0.09)", T.desc_land(torch.tensor(0.09)), math.exp(-1))
    ok &= check("torch: heading_track(0.35, moving)", T.heading_track(torch.tensor(0.35), torch.tensor(True)), math.exp(-1))
    p, _, _ = T.cap_step(torch.tensor([0.0]), torch.tensor([False]), torch.tensor([0.8]), torch.tensor([False]), torch.tensor([True]), torch.tensor([False]))
    ok &= check("torch: cap_step release", p[0], 0.8)
    ok &= check("torch: face_force toe only", T.face_force(torch.tensor(True), torch.tensor(150.0), torch.tensor(0.0), True), 0.0)

    # ---- weights / multipliers with ACP_DESCENT=1 (fresh interpreter state of approach_terms)
    os.environ["ACP_DESCENT"] = "1"
    import importlib
    from acp import approach_terms as A
    importlib.reload(A)
    W = A.ApproachWeights()
    w = W.weights(0.02)
    ok &= check("descent on: desc_land weight 8 per event at multiplier 1 (G = 8 / dt)", w["app_desc_land"] * 0.02, 8.0)
    ok &= check("descent on: desc_support -8 per event", w["app_desc_support"] * 0.02, -8.0)
    ok &= check("descent on: desc_nosing -80 / s", w["app_desc_nosing"], -80.0)
    W.update(dict(desc_far=0.8))
    ok &= check("descent on: far rate above target raises the landing multiplier", float(W.lam["desc_far"] > 1.0), 1.0)
    ok &= check("descent on: approach multipliers still start at lo 0.5", W.lam["stance_gap"], 0.5)
    os.environ["ACP_DESCENT"] = "0"
    importlib.reload(A)
    ok &= check("descent off: no desc terms", float(any(t.startswith("desc") for t in A.TERMS)), 0.0)
    # ---- (5) speed band (v_max 0.5 data cap)
    for vt, want in ((0.05, 0.0), (0.1, 0.0), (0.2, 0.5), (0.3, 1.0), (0.4, 1.0), (0.5, 1.0), (0.6, 0.5), (0.7, 0.0), (0.8, 0.0)):
        ok &= check("speed_band: straight walk at %.2f m/s" % vt, T.speed_band(np.array(vt), np.array(vt), 0.5), want)
    ok &= check("speed_band: torch matches numpy at 0.55", T.speed_band(torch.tensor(0.55), torch.tensor(0.55), torch.tensor(0.5)),
                float(T.speed_band(np.array(0.55), np.array(0.55), 0.5)))
    ok &= check("speed_band: 0.45 toward, 0.65 total (sideways) -> fade 0.156", T.speed_band(np.array(0.45), np.array(0.65), 0.5), 0.15625)
    vs = np.linspace(0, 1, 2001); b = T.speed_band(vs, vs, 0.5)
    ok &= check("speed_band: no cliff (max jump per 0.5 mm < 0.01)", float(np.abs(np.diff(b)).max() < 0.01), 1.0)
    ok &= check("speed_band: backward walk -> 0", T.speed_band(np.array(-0.4), np.array(0.4), 0.5), 0.0)
    # ---- (6) stable walk
    rl, pt = T.torso_roll_pitch(np.eye(3))
    ok &= check("torso_roll_pitch: upright -> roll 0", rl, 0.0); ok &= check("torso_roll_pitch: upright -> pitch 0", pt, 0.0)
    th = 0.1; Ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])   # pitched forward 0.1 rad
    ok &= check("torso_roll_pitch: 0.1 rad forward pitch", T.torso_roll_pitch(Ry)[1], 0.1)
    ok &= check("stable_walk: calm upright walk in band -> 1", T.stable_walk(0.0, 0.0, 0.0, 0.0, 1.0, np.array(True), p0=0.0), 1.0)
    ok &= check("stable_walk: every measure at its harvest threshold -> exp(-2)",
                T.stable_walk(T.S_ROLL, T.S_PITCH, T.S_RATE, T.S_LAT, 1.0, np.array(True), p0=0.0), math.exp(-2.0))
    ok &= check("stable_walk: not walking (station / disc) -> 0", T.stable_walk(0.0, 0.0, 0.0, 0.0, 1.0, np.array(False), p0=0.0), 0.0)
    ok &= check("stable_walk: standing (band 0) -> 0", T.stable_walk(0.0, 0.0, 0.0, 0.0, 0.0, np.array(True), p0=0.0), 0.0)
    ok &= check("stable_walk: pitch measured about P0", T.stable_walk(0.0, 0.05, 0.0, 0.0, 1.0, np.array(True), p0=0.05), 1.0)
    # ---- (7) goal stand cap
    ns, ni = torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long)
    final = torch.tensor([True, True, False]); stable = torch.tensor([True, False, True]); inside = torch.tensor([True, True, True])
    paid = torch.zeros(3)
    for _ in range(400):
        pay, ns, ni = T.stand_cap(ns, ni, final, stable, inside); paid += pay
    ok &= check("stand_cap: stable at the final goal pays exactly 2 s (100 steps)", paid[0], 100.0)
    ok &= check("stand_cap: wrong heading inside the final disc pays at most 6 s (300 steps)", paid[1], 300.0)
    ok &= check("stand_cap: intermediate station is never capped", paid[2], 400.0)
    ns, ni = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long); paid = 0.0
    for i in range(400):                                            # leaving and re-entering does not reset the count
        ins = torch.tensor([(i // 30) % 2 == 0])
        pay, ns, ni = T.stand_cap(ns, ni, torch.tensor([True]), torch.tensor([True]), ins); paid += float(pay) * float(ins)
    ok &= check("stand_cap: stepping out and back in does not reset (cumulative 100 stable steps)", paid, 100.0)
    # ---- (6b) stability multiplier
    ok &= check("stab_score: level still torso -> 1", T.stab_score(0.0, 0.0, 0.0, 0.0, p0=0.0), 1.0)
    ok &= check("stab_score: all at harvest limits -> exp(-2)", T.stab_score(T.S_ROLL, T.S_PITCH, T.S_RATE, T.S_LAT, p0=0.0), math.exp(-2.0))
    ok &= check("stab_mult: calm -> 1.0", T.stab_mult(T.stab_score(0.0, 0.0, 0.0, 0.0, p0=0.0)), 1.0)
    ok &= check("stab_mult: very unstable -> 0.5 floor", T.stab_mult(T.stab_score(1.0, 1.0, 10.0, 2.0, p0=0.0)), 0.5)
    ok &= check("stab_mult: torch, roll 6 deg only -> 0.5 + 0.5 exp(-0.5)", T.stab_mult(T.stab_score(torch.tensor(T.S_ROLL), torch.tensor(0.0),
                torch.tensor(0.0), torch.tensor(0.0), p0=0.0)), 0.5 + 0.5 * math.exp(-0.5))
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
