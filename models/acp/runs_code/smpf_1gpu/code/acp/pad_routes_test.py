"""CPU unit tests of the gamepad-style routes (acp/pad_routes.py, env.py / planner.py blocks between '# PAD>' and '# <PAD').
    python -m acp.pad_routes_test        (from models/acp/code; no simulator, no GPU)"""
import hashlib
import math
import os
import sys

import numpy as np
import torch

from acp import pad_routes as PR
from acp import next_terms as NT

OK = []
HERE = os.path.dirname(os.path.abspath(__file__))
# sha256 of env.py / planner.py / next_terms.py as they were before the pad blocks (2026-11-30 late). If someone changes these files
# outside the PAD blocks, recompute: the stripped file must still be the code that runs with ACP_PAD_ROUTES unset.
# 2026-12-01: env.py recomputed after the FT (finetune ramp) lines, which are no-ops without ACP_FT_RAMP (acp/ft_test.py).
# 2026-12-01 (restart package): env.py recomputed after _scan_inner's seen=True (a no-op without ACP_SEEN_FOOTMAX, acp/seen_footmax_test.py),
# planner.py after the Recorder slot fix (crash fix, acp/crash_fix_test.py).
BASE = {"env.py": "293bf427ace1e4959cbb9d1937ecd01bbe40a1f8b129760766d64466845e8f86",
        "planner.py": "8d309f3fcb7ba507f9e303ba19d6b8d371032c6fff79c9036bf850fd7ed45de6"}


def check(name, ok, info=""):
    OK.append(bool(ok))
    print("%-72s %s %s" % (name, "PASS" if ok else "FAIL", info))


def route(xy, station=None):
    W = len(xy)
    wp = torch.zeros(1, W, 5)
    wp[0, :, :2] = torch.tensor(xy, dtype=torch.float32)
    if station is not None:
        wp[0, :, 4] = torch.tensor(station, dtype=torch.float32)
    return wp, torch.tensor([W])


def poly_dist(q, pts):
    a, b = pts[:-1, :2], pts[1:, :2]
    ab = b - a
    t = (((q[None] - a) * ab).sum(-1) / (ab ** 2).sum(-1).clamp(min=1e-9)).clamp(0, 1)
    return (a + t[:, None] * ab - q[None]).norm(dim=-1).min()


def drive(wp, nwp, spawn, yaw0, v=0.4, steps=2500, phases=False, seed=0):
    """Kinematic robot: walks toward the observed pad goal (heading turns toward b at up to 1.5 rad/s, speed v along the heading
    when the goal says walk), stands in stop phases, turns at 0.6 rad/s in turn phases."""
    g = torch.Generator().manual_seed(seed)
    S = PR.PadState(1, "cpu", g, wp.shape[1])
    keep = (PR.P_STOP, PR.P_TURN)
    if not phases:
        PR.P_STOP, PR.P_TURN = 0.0, 0.0
    try:
        S.reset(torch.tensor([0]), torch.tensor([True]), wp, nwp, spawn, torch.tensor([yaw0]))
        S.mask[:] = True                                                   # force pad (the share draw is tested elsewhere)
        S._refresh(torch.tensor([0]), spawn)
        p, yaw = spawn.clone(), torch.tensor([yaw0])
        log = []
        for k in range(steps):
            S.update(p, yaw)
            if S.final[0]:
                log.append(dict(final=True, p=p[0, :2].clone()))
                break
            goal, a = S.obs_goal(p, yaw)
            ph = int(S.phase[0])
            log.append(dict(final=False, p=p[0, :2].clone(), carrot=S.carrot[0, :2].clone(), s=float(S.s[0]), L=float(S.L[0]),
                            phase=ph, goal=goal[0].clone(), yaw=float(yaw[0]), b=float(S.b[0])))
            if ph == PR.WALK:
                yaw = yaw + goal[0, 2].clamp(-1.5 * PR.DT, 1.5 * PR.DT)
                n = goal[0, :2].norm()
                p = p.clone(); p[0, 0] += v * PR.DT * n * math.cos(float(yaw[0])); p[0, 1] += v * PR.DT * n * math.sin(float(yaw[0]))
            elif ph == PR.TURN:
                yaw = yaw + 0.6 * PR.DT * math.copysign(1.0, float(S.b[0]))
        return S, log
    finally:
        PR.P_STOP, PR.P_TURN = keep


def strip(path):
    """the file without its PAD blocks and the POOL agent's '# POOL>' ... '# <POOL' blocks (planner pool redesign, 2026-11-30 late,
    off unless ACP_POOL_*): both off = the code before either change."""
    out, skip = [], False
    for l in open(path).read().split("\n"):
        t = l.strip()
        if t in ("# PAD>", "# POOL>"):
            skip = True; continue
        if t in ("# <PAD", "# <POOL"):
            skip = False; continue
        if not skip:
            out.append(l)
    return "\n".join(out)


def main():
    torch.set_default_dtype(torch.float32)
    # 1 goal ~1 m ahead on a curve (radius 3 m quarter circle, waypoints every ~0.5 m: 9.5 deg per vertex, no clamp)
    th = np.linspace(0, math.pi / 2, 10)[1:]
    xy = [(3 * math.sin(t), 3 - 3 * math.cos(t)) for t in th] + [(3.0, 3.0 + 1.5)]
    wp, nwp = route(xy)
    S, log = drive(wp, nwp, torch.zeros(1, 3), 0.0)
    walk = [r for r in log if not r["final"]]
    dist = np.array([float((r["carrot"] - r["p"]).norm()) for r in walk])
    on = max(float(poly_dist(r["carrot"], S.pts[0])) for r in walk)
    dev_ = max(float(poly_dist(r["p"], S.pts[0])) for r in walk)
    check("curve: target on the route polyline (max distance to it)", on < 1e-4, "%.2e m" % on)
    check("curve: target 0.75-1.25 m ahead while walking (straight-line distance)", dist.min() > 0.7 and dist.max() < 1.25,
          "min %.2f max %.2f m (L %.2f)" % (dist.min(), dist.max(), walk[0]["L"]))
    check("curve: robot stays near the route (pure-pursuit cut bounded)", dev_ < 0.2, "max %.3f m" % dev_)
    check("curve: the walk reaches the end state (success = route end)", log[-1]["final"], "%d steps" % len(log))
    g0 = walk[5]["goal"]
    check("curve: walk goal = PadGoal (|(gx, gy)| = 1, dpsi = bearing within 1 rad)", abs(float(g0[:2].norm()) - 1) < 1e-5 and abs(float(g0[2])) <= 1.0,
          "goal %s" % np.round(g0.numpy(), 3))
    # 1b tight bend (radius 1.5 m): the look-ahead shortens (>= 0.3 m) so the line to the target hugs the route
    th = np.linspace(0, math.pi / 2, 7)[1:]
    xy = [(1.5 * math.sin(t), 1.5 - 1.5 * math.cos(t)) for t in th] + [(1.5, 1.5 + 1.5)]
    wp, nwp = route(xy)
    S, log = drive(wp, nwp, torch.zeros(1, 3), 0.0)
    walk = [r for r in log if not r["final"]]
    dist = np.array([float((r["carrot"] - r["p"]).norm()) for r in walk])
    dev_ = max(float(poly_dist(r["p"], S.pts[0])) for r in walk)
    on = max(float(poly_dist(r["carrot"], S.pts[0])) for r in walk)
    check("tight bend: target on the route, 0.3-1.25 m ahead, robot within 0.2 m of the route", on < 1e-4 and dist.min() > 0.28 and dist.max() < 1.25 and dev_ < 0.2,
          "lead %.2f-%.2f m, max off-route %.3f m" % (dist.min(), dist.max(), dev_))
    # 2 sharp corner (90 deg at (2, 0)): the target stops at the vertex until 0.2 m before it
    wp, nwp = route([(1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (2.0, 3.0)])
    S, log = drive(wp, nwp, torch.zeros(1, 3), 0.0)
    walk = [r for r in log if not r["final"]]
    dev_ = max(float(poly_dist(r["p"], S.pts[0])) for r in walk)
    before = [r for r in walk if r["s"] < 2.0 - PR.RELEASE - 1e-3]
    on_leg = max(float(r["carrot"][1]) for r in before)
    check("corner: target never past the 90 deg vertex before the release point", on_leg < 1e-4, "max y %.4f" % on_leg)
    check("corner: robot cuts the corner by <= 0.25 m", dev_ < 0.25, "max %.3f m" % dev_)
    # 3 phases: stop and turn phases occur, at most MAX_PH per episode, time budget extended by their length
    nst, ntu, nmax, ext_ok = 0, 0, 0, True
    for sd in range(40):
        wp, nwp = route([(x, 0.0) for x in np.arange(1.0, 12.0, 1.0)])
        S, log = drive(wp, nwp, torch.zeros(1, 3), 0.0, phases=True, seed=sd)
        ph = [r["phase"] for r in log if not r["final"]]
        nst += int(any(p_ == PR.STOP for p_ in ph)); ntu += int(any(p_ == PR.TURN for p_ in ph)); nmax = max(nmax, int(S.nph[0]))
        ext_ok &= int(S.extra[0]) == sum(p_ != PR.WALK for p_ in ph)
    check("phases: stop and turn phases both occur over 40 episodes, <= 2 each", nst > 5 and ntu > 5 and nmax <= PR.MAX_PH,
          "stop in %d, turn in %d, max %d" % (nst, ntu, nmax))
    check("phases: route time extended by exactly the stop / turn steps", ext_ok)
    # turn phase observation = PadGoal with the stick turned: (0, 0, b), b constant while the robot turns
    tr = [r for r in log if not r["final"] and r["phase"] == PR.TURN]
    if not tr:
        for sd in range(40, 80):
            S, log = drive(wp, nwp, torch.zeros(1, 3), 0.0, phases=True, seed=sd)
            tr = [r for r in log if not r["final"] and r["phase"] == PR.TURN]
            if tr:
                break
    gs = torch.stack([r["goal"] for r in tr])
    check("turn phase: goal (0, 0, b) constant although the yaw changes (re-anchored)", float(gs[:, :2].abs().max()) == 0 and float(gs[:, 2].std()) < 1e-6
          and abs(tr[-1]["yaw"] - tr[0]["yaw"]) > 0.3, "b %.2f, yaw moved %.2f rad" % (float(gs[0, 2]), tr[-1]["yaw"] - tr[0]["yaw"]))
    st = [r for r in log if not r["final"] and r["phase"] == PR.STOP]
    if st:
        gs = torch.stack([r["goal"] for r in st])
        check("stop phase: goal (0, 0, held-heading error)", float(gs[:, :2].abs().max()) == 0 and float(gs[:, 2].abs().max()) < 1e-5)
    # 4 stop phase pays standing, not stepping (env.py move2goal 40 / standatgoal 20, stability multiplier, 2 s cap per stop)
    G = dict(m2g=40.0, sag=20.0)

    def per_s(d_foot, v_pelvis, inside=True, T=150):
        sc, tot, still = torch.zeros(1, dtype=torch.long), 0.0, torch.tensor([10 ** 6])
        for k in range(T):
            df = torch.tensor([d_foot(k)])
            still = torch.where(df == 0, still + 1, torch.zeros_like(still))    # env.py: both feet in contact -> +1, else 0
            g_xy = torch.tensor([1.0 if inside else 0.0])
            pay, sc = PR.stop_cap(sc, torch.tensor([True]), torch.tensor([True]), g_xy > 0.5, still)
            mult = NT.stab_mult(NT.stab_score(torch.zeros(1), torch.tensor([NT.P0]), torch.zeros(1), torch.tensor([v_pelvis])))
            g_v = NT.speed_band(torch.tensor([-0.3 if not inside else 0.0]), torch.tensor([0.3]), torch.tensor([0.5]))
            m2g, sag = PR.goal_terms_mirror(g_xy, g_v, torch.ones(1), torch.ones(1), df, torch.zeros(1), torch.zeros(1), torch.ones(1), pay, mult)
            tot += float(G["m2g"] * m2g + G["sag"] * sag) * PR.DT
        return tot / (T * PR.DT)
    stand = per_s(lambda k: 0.0, 0.0)
    step_ = per_s(lambda k: 0.5 if (k // 20) % 2 == 0 else 0.0, 0.10)     # stepping in place: a foot up half the time, pelvis sway 0.1 m/s
    away = per_s(lambda k: 0.5, 0.3, inside=False)
    check("stop phase: standing 40 /s, stepping in place <= 10 /s", abs(stand - 40) < 1e-3 and step_ <= 10.0, "stand %.1f /s, step %.1f /s" % (stand, step_))
    slow = per_s(lambda k: 0.5 if (k % 50) < 15 else 0.0, 0.05)            # slow shuffle: one 0.3 s lift every 1 s
    check("stop phase: a slow shuffle (a lift every 1 s) <= 10 /s", slow <= 10.0, "%.1f /s" % slow)
    check("stop phase: walking off the anchor pays nothing", away < 1e-6, "%.2f /s" % away)
    s2 = per_s(lambda k: 0.0, 0.0, T=100) * 2.0; s3 = per_s(lambda k: 0.0, 0.0, T=150) * 3.0
    check("stop phase: the stand reward stops after 2 s of stable stand", abs(s3 - s2) < 1e-6, "2 s %.1f, 3 s %.1f" % (s2, s3))
    # 5 turn-rate band: full on 0.4-0.8 rad/s, nothing for faster spinning, the wrong way or outside a turn phase
    rates = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 2.0, -0.6]
    band = [float(PR.turn_term(torch.tensor([r]), torch.tensor([0.7]), torch.tensor([True]))) for r in rates]
    print("    band at", rates, "->", np.round(band, 3))
    check("turn band: 1 on 0.4-0.8 rad/s", all(abs(band[i] - 1) < 1e-6 for i in (2, 3, 4)))
    check("turn band: 0 at 0, 1.2, 2.0 rad/s and turning the wrong way", all(band[i] == 0 for i in (0, 6, 7, 8)))
    check("turn band: partial at 0.2 and 1.0 rad/s", 0 < band[1] < 1 and 0 < band[5] < 1, "%.2f %.2f" % (band[1], band[5]))
    neg = float(PR.turn_term(torch.tensor([-0.6]), torch.tensor([-0.7]), torch.tensor([True])))
    off = float(PR.turn_term(torch.tensor([0.6]), torch.tensor([0.7]), torch.tensor([False])))
    check("turn band: right turns paid the same; nothing when the phase is not a turn", abs(neg - 1) < 1e-6 and off == 0)
    # reward-hacking table per second in a turn phase (move2goal at the anchor 40 x pay 1 in every case; band x 15)
    for name, r in (("stand still", 0.0), ("turn 0.6 rad/s", 0.6), ("spin 1.5 rad/s", 1.5)):
        b_ = PR.W_TURN * float(PR.turn_term(torch.tensor([r]), torch.tensor([0.7]), torch.tensor([True])))
        print("    turn phase, %-15s move2goal 40.0 + pad_turn %5.1f = %5.1f /s" % (name, b_, 40 + b_))
    # 6 replay cap: pad samples stay <= the cap share of the buffer
    from acp import planner as P
    hd = 8
    R = P.TileReplay(4000, hd, "cpu", torch.zeros(50, dtype=torch.long))
    rng = np.random.default_rng(0)
    for it in range(60):
        m = 4
        cnt = rng.integers(20, 80, m); e = torch.repeat_interleave(torch.arange(m), torch.tensor(cnt))
        n = int(cnt.sum())
        R.pad_next = torch.tensor([True, True, True, it % 3 == 0])
        R.push_episodes(torch.zeros(n, hd), torch.zeros(n, P.NP), torch.zeros(n, 3), torch.zeros(n, P.NB, 3), torch.zeros(n, P.NB, dtype=torch.bool),
                        torch.tensor(rng.integers(0, 50, m))[e], e, torch.tensor(rng.random(m)))
    share = R.pad_cnt / max(R.size, 1)
    real = sum(len(sl) for eid, (k, q, sl) in R.eps.items() if R.eps_pad.get(eid))
    check("replay: pad samples <= 25 % of the buffer (75 % of the offered episodes were pad)", share <= PR.REPLAY_CAP + 1e-9 and real == R.pad_cnt,
          "share %.3f, buffer %d, pad dropped %d" % (share, R.size, R.stats.get("pad_dropped", 0)))
    # 7 switch off = the old code: the files without their PAD blocks are byte-identical to the pre-change files; nothing is added
    for f, h in BASE.items():
        got = hashlib.sha256(strip(os.path.join(HERE, f)).encode()).hexdigest()
        check("off: %s without its PAD blocks == the file before the change" % f, got == h, got[:12])
    nt = open(os.path.join(HERE, "next_terms.py")).read()
    check("off: next_terms.py only appended (turn_rate_band)", nt.index("# ---------------------------------------------------------------- (11)") > nt.index("def arm_wall"))
    if os.environ.get("ACP_PAD_ROUTES", "0") != "1":
        try:
            from acp import env as E
            check("off: no pad weights in G, PR.ON False", PR.ON is False and not any(k.startswith(("pad_", "dbg_pad")) for k in E.G))
        except Exception as ex:                                            # env needs the simcheck tools (ACP_TOOLS_DIR)
            print("    (env import skipped: %s)" % ex)
    print("%d / %d passed" % (sum(OK), len(OK)))
    sys.exit(0 if all(OK) else 1)


if __name__ == "__main__":
    main()
