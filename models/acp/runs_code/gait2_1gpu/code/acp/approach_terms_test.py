"""Unit tests of acp/approach_terms.py on constructed states (numpy and torch).    python -m acp.approach_terms_test"""
import numpy as np
import torch

from acp import approach_terms as A


def check(name, got, want, tol=1e-6):
    ok = abs(float(got) - want) <= tol
    print("%-62s %s (got %.4f, want %.4f)" % (name, "PASS" if ok else "FAIL", float(got), want))
    return ok


def main():
    ok = True
    # foot pressed against the face (toe at the face line, on the floor) -> charged fully
    ok &= check("stance: toe at the face, on the floor", A.stance_near_face(np.array(0.0), np.array(True)), 1.0)
    ok &= check("stance: toe 2 cm past the face line (pressed in), on the floor", A.stance_near_face(np.array(-0.02), np.array(True)), 1.0)
    ok &= check("face contact: 150 N against the face", A.face_contact_any_phase(np.array(150.0)), 0.75)
    ok &= check("face contact: 400 N, capped", A.face_contact_any_phase(np.array(400.0)), 1.0)
    # foot standing on the top: no face ahead (inf) -> not charged
    ok &= check("stance: foot standing on the beam top (no face ahead)", A.stance_near_face(np.array(np.inf), np.array(True)), 0.0)
    # foot 30 cm back -> not charged
    ok &= check("stance: toe 30 cm before the face", A.stance_near_face(np.array(0.30), np.array(True)), 0.0)
    ok &= check("stance: toe 7.5 cm before the face", A.stance_near_face(np.array(0.075), np.array(True)), 0.25)
    ok &= check("stance: foot in the air 2 cm before the face", A.stance_near_face(np.array(0.02), np.array(False)), 0.0)
    # swing lifting from 25 cm with 5 cm clearance -> rewarded
    ok &= check("liftoff: crossing swing leaves the floor 25 cm before the face", A.liftoff_distance(np.array(0.25)), 1.0)
    ok &= check("clearance: 5 cm over the top", A.clearance(np.array(0.05)), 1.0)
    ok &= check("liftoff: leaves 3 cm before the face", A.liftoff_distance(np.array(0.03)), 0.0)
    ok &= check("liftoff: leaves 10 cm before the face", A.liftoff_distance(np.array(0.10)), 0.5)
    ok &= check("clearance: 1 cm over the top", A.clearance(np.array(0.01)), 0.2)
    ok &= check("planned landing 3 cm before the face", A.planned_near_face(np.array(0.03), np.array(True)), 0.64)
    # pace (2026-11-30 node restart/pace): nothing at or below 0.40 m/s, full at 0.60, only within 1 m before a face, weight 35 / s
    ok &= check("pace: 0.40 m/s, 0.5 m before the face", A.pace_near_obstacle(np.array(0.40), np.array(0.5)), 0.0)
    ok &= check("pace: 0.15 m/s (slow is fine, no minimum), 0.5 m before", A.pace_near_obstacle(np.array(0.15), np.array(0.5)), 0.0)
    ok &= check("pace: 0.45 m/s, 0.5 m before the face", A.pace_near_obstacle(np.array(0.45), np.array(0.5)), 0.25)
    ok &= check("pace: 0.50 m/s (the cap), 0.5 m before the face", A.pace_near_obstacle(np.array(0.50), np.array(0.5)), 0.5)
    ok &= check("pace: 0.60 m/s, 0.5 m before the face", A.pace_near_obstacle(np.array(0.60), np.array(0.5)), 1.0)
    ok &= check("pace: 0.81 m/s, 0.5 m before the face", A.pace_near_obstacle(np.array(0.81), np.array(0.5)), 1.0)
    ok &= check("pace: 0.81 m/s, 2 m before the face", A.pace_near_obstacle(np.array(0.81), np.array(2.0)), 0.0)
    ok &= check("pace: 0.60 m/s just past the face (d < 0)", A.pace_near_obstacle(np.array(0.60), np.array(-0.05)), 0.0)
    ok &= check("pace: torch path 0.55 m/s at 0.9 m", A.pace_near_obstacle(torch.tensor(0.55), torch.tensor(0.9)), 0.75)
    wp_ = A.ApproachWeights().weights(0.02)["app_pace_near_obstacle"]
    ok &= check("pace: signed weight -35 / s", wp_, -35.0)
    # 0.60 m/s through the 1 m zone (1.67 s): penalty ~ progress earned there (move2goal 40 / s x 0.884 paid share)
    ok &= check("pace: 0.60 m/s over 1 m costs ~ the progress (ratio)", 35.0 * 1.0 / 0.6 / (40 * 0.884 / 0.6), 0.99, tol=0.02)
    # lead / trail split (metrics): lead crosses alone; trail = other foot crossed 1..win steps ago; same step -> right is trail
    ct = torch.tensor([[True, False], [False, True], [True, True], [True, False]])
    so = torch.tensor([[99, 99], [99, 20], [0, 0], [60, 99]])       # steps since the OTHER foot crossed
    ld, tr = A.lead_trail(ct, so, 50)
    ok &= check("lead/trail: alone -> lead", float(ld[0, 0] and not tr[0, 0]), 1.0)
    ok &= check("lead/trail: other foot 20 steps ago -> trail", float(tr[1, 1] and not ld[1, 1]), 1.0)
    ok &= check("lead/trail: both in one step -> left lead, right trail", float(ld[2, 0] and tr[2, 1] and not tr[2, 0]), 1.0)
    ok &= check("lead/trail: other foot 60 steps ago (> 1 s) -> lead", float(ld[3, 0]), 1.0)
    ok &= check("lead/trail: no crossing -> neither", float(ld[0, 1] or tr[0, 1]), 0.0)
    ok &= check("lead/trail: numpy path agrees", float((A.lead_trail(ct.numpy(), so.numpy(), 50)[1] == tr.numpy()).all()), 1.0)
    # trail foot (2026-11-30): toe pressed 1 cm past the face line -> its own rays read inf; heel 21 cm back on the floor sees the face
    d_tr = A.toe_face_distance(np.array(np.inf), np.array(0.21), np.array(True))
    ok &= check("trail: toe-to-face from the heel fallback (-1 cm)", d_tr, -0.01)
    ok &= check("trail: stance at -1 cm on the floor charged fully", A.stance_near_face(d_tr, np.array(True)), 1.0)
    ok &= check("trail: lift-off at -1 cm earns no liftoff reward", A.liftoff_distance(d_tr), 0.0)
    ok &= check("trail: lift-off at -1 cm counts in the stance-gap rate (< 15 cm)", float(d_tr < 0.15), 1.0)
    ok &= check("top: foot on the beam top, heel overhanging (not on floor) -> 0",
                A.stance_near_face(A.toe_face_distance(np.array(np.inf), np.array(0.05), np.array(False)), np.array(True)), 0.0)
    ok &= check("lead: toe ray 7.5 cm, heel 29.5 cm -> toe distance kept", A.toe_face_distance(np.array(0.075), np.array(0.295), np.array(True)), 0.075)
    # symmetric: lead and trail feet of one step in one batch [lead 7.5 cm, trail pressed] -> 0.25 + 1.0
    dd = A.toe_face_distance(torch.tensor([0.075, float("inf")]), torch.tensor([0.295, 0.21]), torch.tensor([True, True]))
    ok &= check("torch: lead 7.5 cm + trail pressed, stance sum", A.stance_near_face(dd, torch.tensor([True, True])).sum(), 1.25)
    # stall / in-place stepping (2 s window)
    s_, i_ = A.stall_inplace(np.array(0.02), np.array(1), np.array(True), np.array(1.0), 0.2)
    ok &= check("stall: 2 cm progress, 1 touchdown, goal 1 m ahead -> stall", s_, 1.0); ok &= check("stall: ... not in-place", i_, 0.0)
    s_, i_ = A.stall_inplace(np.array(0.06), np.array(5), np.array(True), np.array(1.0), 0.2)
    ok &= check("in-place: 6 cm progress, 5 touchdowns -> in-place", i_, 1.0); ok &= check("in-place: ... not stall", s_, 0.0)
    s_, i_ = A.stall_inplace(np.array(0.20), np.array(4), np.array(True), np.array(1.0), 0.2)
    ok &= check("slow walk 0.1 m/s (0.2 m in 2 s): neither", s_ + i_, 0.0)
    s_, i_ = A.stall_inplace(np.array(0.0), np.array(0), np.array(True), np.array(0.35), 0.2)
    ok &= check("stall 15 cm outside the arrival radius: scaled 0.5", s_, 0.5)
    s_, i_ = A.stall_inplace(np.array(0.0), np.array(0), np.array(False), np.array(1.0), 0.2)
    ok &= check("not eligible (turning / at the station): 0", s_ + i_, 0.0)
    # multiplier bounds 0.5-2.0: a rate held at 0.40 drives lambda past 1.0
    W = A.ApproachWeights({"stance_gap": 1.0})
    for _ in range(200):
        W.update(dict(stance_gap=0.40, face_before_lift=0.05))
    ok &= check("lambda stance_gap above 1.0 at rate 0.40 (bounds 0.5-2.0)", float(W.lam["stance_gap"] > 1.0), 1.0)
    ok &= check("lambda stance_gap capped at 2.0", float(W.lam["stance_gap"] <= 2.0), 1.0)
    # torch path, batched
    t = A.stance_near_face(torch.tensor([0.0, np.inf, 0.30]), torch.tensor([True, True, True]))
    ok &= check("torch batch: [face, top, 30 cm back] sum", t.sum(), 1.0)
    # ---- swing_brush (2026-11-30): 5-step look-ahead (0.1 s at 50 Hz)
    def run(cand, settle, force):
        ch, rel = A.swing_brush_sequence(np.array(cand), np.array(settle), A.swing_brush_value(np.array(force, float)), 5)
        return ch.sum(), rel.sum()
    # heel brushes the far top edge for 3 steps at 80 N while the foot moves on, then lands on the floor behind (settles off the top)
    sw = [True] * 5; F = [80.0] * 3 + [0.0, 300.0]
    c_ = [A.swing_brush_candidate(np.bool_(s_), np.bool_(f_ > 5), np.bool_(i < 3), np.bool_(i == 4), np.float64(0.0)) for i, (s_, f_) in enumerate(zip(sw, F))]
    ch, ne = run(c_, [False] * 5, F)
    ok &= check("brush: heel on the far edge 3 steps at 80 N, foot moves on -> charged", ch, 2.4)
    ok &= check("brush: ... one brush episode", ne, 1)
    # planted step on the top: sole touches (2 steps, load rising), then loaded and still on the top -> free
    c2 = [True, True, False, False]; s2 = [False, False, True, False]
    ch, ne = run(c2, s2, [40.0, 90.0, 250.0, 300.0])
    ok &= check("step on the top: lands, takes weight, stops -> free", ch, 0.0); ok &= check("step on the top: no episode", ne, 0)
    # brush that lasts longer than 0.1 s: charged from step 5 on, every step
    ch, ne = run([True] * 8 + [False], [False] * 9, [200.0] * 8 + [0.0])
    ok &= check("brush 8 steps at the cap -> 8 charged", ch, 8.0); ok &= check("long brush: one episode", ne, 1)
    # heel scrapes the edge for 2 steps then the foot settles on the FLOOR behind the beam (settle, not on the top) -> charged
    ch, _ = run([True, True, False], [False, False, False], [100.0, 100.0, 300.0])
    ok &= check("scrape then land on the floor behind -> charged", ch, 2.0)
    # near-face swing strike: face_contact_any_phase charges it (150 N); swing_brush leaves the step out (no double charge)
    cn = A.swing_brush_candidate(np.bool_(True), np.bool_(True), np.bool_(True), np.bool_(False), np.float64(150.0))
    ok &= check("near-face swing strike: face_contact charges 0.75", A.face_contact_any_phase(np.array(150.0)), 0.75)
    ok &= check("near-face swing strike: not a swing_brush step (no double charge)", float(cn), 0.0)
    # the same strike below the face term's 20 N threshold (face_force 0) is a brush
    cw = A.swing_brush_candidate(np.bool_(True), np.bool_(True), np.bool_(True), np.bool_(False), np.float64(0.0))
    ok &= check("near-face swing touch under 20 N: a swing_brush step", float(cw), 1.0)
    # a foot standing (not in swing) on the floor next to the face: never a brush
    ok &= check("stance foot at the face: not a brush", float(A.swing_brush_candidate(np.bool_(False), np.bool_(True), np.bool_(True), np.bool_(False), np.float64(0.0))), 0.0)
    # torch path: two feet, one step: [brush outlasting the look-ahead (age 4 -> 5), settle on top with pending]
    chg, pend, age, rel = A.swing_brush_step(torch.tensor([3.0, 1.5]), torch.tensor([4.0, 2.0]), torch.tensor([True, False]),
                                             torch.tensor([False, True]), torch.tensor([0.5, 0.0]), 5)
    ok &= check("torch: brush at age 5 releases 3.5", chg[0], 3.5); ok &= check("torch: settle on top frees 1.5", chg[1] + pend[1], 0.0)
    # step on the top with the settle confirmation: sole touches (1 step), loaded + still 7 steps (hold, past the 5-step look-ahead),
    # confirmed at the 8th (0.16 s) -> free
    ch, ne = A.swing_brush_sequence(np.array([True] + [False] * 8), np.array([False] * 8 + [True]),
                                    np.array([0.6] + [1.0] * 8), 5, hold=np.array([False] + [True] * 7 + [False]))
    ok &= check("step on the top, held 7 steps then confirmed -> free", ch.sum(), 0.0)
    # trail heel catches the far edge (1 step), stops on it 4 steps (hold, not confirmed), slides on (1 step), lands behind -> all charged
    ch, ne = A.swing_brush_sequence(np.array([True, False, False, False, False, True, False]), np.array([False] * 7),
                                    np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0]), 5, hold=np.array([False, True, True, True, True, False, False]))
    ok &= check("heel catches the edge, stops 4 steps, slides on -> charged incl. the stop", ch.sum(), 5.5)
    if A.SB_ON:                                                       # ACP_SWING_BRUSH=1
        W2 = A.ApproachWeights()
        for _ in range(300):
            W2.update(dict(stance_gap=0.1, face_before_lift=0.05, swing_brush=0.95))
        ok &= check("lambda swing_brush rises to 2.0 at brush rate 0.95", W2.lam["swing_brush"], 2.0)
        ok &= check("switch on: swing_brush weighted (-200 / s at lambda 0.5 -> -100)", A.ApproachWeights().weights(0.02).get("app_swing_brush", 0.0), -100.0)
    else:                                                             # default: off (not a term, not a constraint; rate still logged)
        W2 = A.ApproachWeights()
        W2.update(dict(stance_gap=0.1, face_before_lift=0.05, swing_brush=0.95))
        ok &= check("switch off: no swing_brush weight", float("app_swing_brush" in W2.weights(0.02)), 0.0)
        ok &= check("switch off: no swing_brush multiplier", float("swing_brush" in W2.lam), 0.0)
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
