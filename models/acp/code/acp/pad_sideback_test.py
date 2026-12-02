"""CPU unit tests of the side-step / back-step phases of the gamepad-style routes (acp/pad_routes.py ACP_PAD_SIDEBACK=1, env.py PAD
blocks; user-approved 2026-11-30 late).
    python -m acp.pad_sideback_test        (from models/acp/code; no simulator, no GPU)"""
import ast
import math
import os

os.environ["ACP_PAD_ROUTES"] = "1"
os.environ["ACP_PAD_SIDEBACK"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from acp import pad_routes as PR  # noqa: E402

OK = []
HERE = os.path.dirname(os.path.abspath(__file__))
NODE = os.environ.get("ACP_DEPLOY_NODE") or os.path.normpath(os.path.join(HERE, "../../../../deploy/acp/acp_deploy/node.py"))   # node: staged copy (fresh_run.sh prepare)
W_M2G = 40.0                                    # env.G move2goal weight (per second at full pay)


def check(name, ok, info=""):
    OK.append(bool(ok))
    print("%-72s %s %s" % (name, "PASS" if ok else "FAIL", info))


def node_padgoal():
    """node.py's PadGoal class, compiled from its source (no ROS import)."""
    src = open(NODE).read()
    cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "PadGoal")
    ns = dict(math=math, np=np, WZ_MAX=1.0)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), NODE, "exec"), ns)
    return ns["PadGoal"]


def m2g_per_s(v_xy, yaw_rate, head_err, target_dir, mult=1.0):
    """move2goal per second in a side / back phase (env.py: g_xy = 0 since the target is L ~ 1 m away; standatgoal 0)."""
    v = torch.tensor([v_xy], dtype=torch.float32)
    u = torch.tensor([target_dir], dtype=torch.float32)
    v_to, speed = (v * u).sum(-1), v.norm(dim=-1)
    return float(W_M2G * PR.slow_term(v_to, speed, torch.tensor([head_err]), torch.tensor([yaw_rate]))[0] * mult)


def main():
    # 1. mapping: pad_goal == node.py PadGoal wherever PadGoal is defined (no vy, vx >= 0); side / back where it is not
    PG = node_padgoal()
    pg = PG()
    rng = np.random.default_rng(0)
    worst = 0.0
    hold = None
    for k in range(400):
        vx, wz, yaw = float(rng.choice([0.0, 0.02, 0.3])), float(rng.choice([0.0, 0.0, 0.03, 0.5, -0.8])), float(rng.uniform(-3, 3))
        a = pg(np.array([vx, 0.0, wz]), yaw)
        b, hold = PR.pad_goal(vx, 0.0, wz, yaw, hold)
        worst = max(worst, float(np.abs(np.asarray(b) - a).max()))
    check("pad_goal == node.py PadGoal for forward / turn / stand sticks (400 draws)", worst < 1e-9, "max diff %.1e" % worst)
    g, h = PR.pad_goal(0.0, 0.2, 0.0, 0.3, 0.1)
    check("lateral stick left -> (0, +1, held error), hold kept", np.allclose(g, (0, 1, -0.2)) and h == 0.1, str(g))
    g, _ = PR.pad_goal(0.0, -0.2, 0.0, 0.0, 0.0)
    check("lateral stick right -> (0, -1, 0)", np.allclose(g, (0, -1, 0)), str(g))
    g, _ = PR.pad_goal(-0.2, 0.0, 0.0, 0.0, 0.05)
    check("backward stick -> (-1, 0, held error)", np.allclose(g, (-1, 0, 0.05)), str(g))
    g, _ = PR.pad_goal(0.3, 0.2, 0.0, 0.0, 0.0)
    check("forward beats lateral (walk goal)", np.allclose(g, (1, 0, 0)), str(g))

    # 2. PadState: side / back observation == pad_goal, target along the held frame, not a station, heading = hold
    gen = torch.Generator().manual_seed(1)
    wp = torch.zeros(1, 2, 5); wp[0, 1, 0] = 20.0
    S = PR.PadState(1, "cpu", gen, 2)
    p = torch.tensor([[1.0, 0.0, 0.0]])
    S.reset(torch.tensor([0]), torch.tensor([True]), wp, torch.tensor([2]), p, torch.tensor([0.4]))
    S.mask[:] = True
    for ph, sd, exp_dir in ((PR.SIDE, 1.0, (-math.sin(0.4), math.cos(0.4))), (PR.SIDE, -1.0, (math.sin(0.4), -math.cos(0.4))),
                            (PR.BACK, 0.0, (-math.cos(0.4), -math.sin(0.4)))):
        S.phase[:], S.timer[:], S.sdir[:], S.hold[:], S.psi_t[:], S.t[:] = ph, 100, sd, 0.4, 0.4, 1
        S.anchor[:] = p
        S.update(p, torch.tensor([0.5]))                         # yaw drifted 0.1 rad from the held 0.4
        obs, act = S.obs_goal(p, torch.tensor([0.5]))
        ref, _ = PR.pad_goal(-0.2 if ph == PR.BACK else 0.0, 0.2 * sd, 0.0, 0.5, 0.4)
        d = (S.carrot[0, :2] - p[0, :2]); d = d / d.norm()
        wpt, a = S.waypoint(p)
        name = "side %+d" % sd if ph == PR.SIDE else "back"
        check("%s: obs == pad_goal (yaw 0.1 off the hold)" % name, torch.allclose(obs[0], torch.tensor(ref, dtype=torch.float32), atol=1e-6), str(obs[0].tolist()))
        check("%s: target along the held frame, L away, no station, heading = hold" % name,
              torch.allclose(d, torch.tensor(exp_dir, dtype=torch.float32), atol=1e-5) and float((S.carrot[0, :2] - p[0, :2]).norm()) > 0.7
              and float(wpt[0, 4]) == 0.0 and abs(float(wpt[0, 3]) - 0.4) < 1e-6 and bool(a[0]))

    # 3. reward table (per second, stability multiplier 1): what pays in side / back phases
    lat, bk = (0.0, 1.0), (-1.0, 0.0)                            # target directions (held heading = +x)
    rows = [("side: step sideways 0.20 m/s, heading held", m2g_per_s((0.0, 0.20), 0.0, 0.0, lat)),
            ("side: step sideways 0.15 m/s, heading held", m2g_per_s((0.0, 0.15), 0.0, 0.0, lat)),
            ("side: step sideways 0.30 m/s, heading held", m2g_per_s((0.0, 0.30), 0.0, 0.0, lat)),
            ("side: 0.40 m/s (fade)", m2g_per_s((0.0, 0.40), 0.0, 0.0, lat)),
            ("side: 0.50 m/s", m2g_per_s((0.0, 0.50), 0.0, 0.0, lat)),
            ("side: stand still", m2g_per_s((0.0, 0.0), 0.0, 0.0, lat)),
            ("side: step in place (0.02 m/s jitter)", m2g_per_s((0.01, 0.02), 0.0, 0.0, lat)),
            ("side: spin in place 1.5 rad/s", m2g_per_s((0.0, 0.0), 1.5, 0.5, lat)),
            ("side: turned 90 deg, walking 0.2 m/s toward the target", m2g_per_s((0.0, 0.20), 0.0, math.pi / 2, lat)),
            ("side: moving 0.2 m/s sideways while yawing 0.6 rad/s", m2g_per_s((0.0, 0.20), 0.6, 0.1, lat)),
            ("side: walk forward 0.2 m/s (wrong way)", m2g_per_s((0.20, 0.0), 0.0, 0.0, lat)),
            ("back: step backward 0.20 m/s, heading held", m2g_per_s((-0.20, 0.0), 0.0, 0.0, bk)),
            ("back: stand still", m2g_per_s((0.0, 0.0), 0.0, 0.0, bk)),
            ("back: turned 180 deg, walking 0.2 m/s toward the target", m2g_per_s((-0.20, 0.0), 0.0, math.pi, bk)),
            ("back: spin in place 1.5 rad/s", m2g_per_s((0.0, 0.0), 1.5, 0.3, bk))]
    for n_, r_ in rows:
        print("    %-62s %6.1f /s" % (n_, r_))
    R = dict(rows)
    check("side step at band speed with heading held pays full (40 /s)", R["side: step sideways 0.20 m/s, heading held"] > 39.9
          and R["side: step sideways 0.15 m/s, heading held"] > 39.9 and R["side: step sideways 0.30 m/s, heading held"] > 39.9)
    check("side: fades above ~0.40 m/s (half at 0.40, 0 at 0.50)", 15 < R["side: 0.40 m/s (fade)"] < 25 and R["side: 0.50 m/s"] == 0.0)
    check("back step at band speed with heading held pays full", R["back: step backward 0.20 m/s, heading held"] > 39.9)
    check("standing still / stepping in place earns 0 (side, back)", R["side: stand still"] == 0 and R["back: stand still"] == 0
          and R["side: step in place (0.02 m/s jitter)"] == 0)
    check("spinning or turning to face the target earns 0", max(R["side: spin in place 1.5 rad/s"], R["back: spin in place 1.5 rad/s"],
          R["side: turned 90 deg, walking 0.2 m/s toward the target"], R["back: turned 180 deg, walking 0.2 m/s toward the target"],
          R["side: moving 0.2 m/s sideways while yawing 0.6 rad/s"]) == 0.0)
    check("walking forward in a side phase earns 0", R["side: walk forward 0.2 m/s (wrong way)"] == 0.0)

    # 4. phase machine: shares of pad time (kinematic robot on a 6 m straight route: walks 0.4 m/s, steps 0.2 m/s in side / back)
    NE = 300
    g = torch.Generator().manual_seed(0)
    S = PR.PadState(NE, "cpu", g, 2)
    wp = torch.zeros(NE, 2, 5); wp[:, 1, 0] = 6.0
    p, yaw = torch.zeros(NE, 3), torch.zeros(NE)
    S.reset(torch.arange(NE), torch.ones(NE, dtype=torch.bool), wp, torch.full((NE,), 2), p, yaw)
    S.mask[:] = True
    T = {k: 0 for k in range(5)}
    nph = {k: 0 for k in range(5)}
    last = torch.full((NE,), -1)
    alive = torch.ones(NE, dtype=torch.bool)
    for k in range(6000):
        S.mask[:] = alive
        S.update(p, yaw)
        alive = alive & ~S.final
        if not bool(alive.any()):
            break
        ph = S.phase.clone()
        for q in range(5):
            T[q] += int(((ph == q) & alive).sum())
            nph[q] += int(((ph == q) & (last != q) & alive).sum()) if q else 0
        last = ph
        obs, _ = S.obs_goal(p, yaw)
        p = p.clone()
        wk, sb, tn = (ph == PR.WALK) & alive, ((ph == PR.SIDE) | (ph == PR.BACK)) & alive, (ph == PR.TURN) & alive
        yaw = torch.where(wk, yaw + obs[:, 2].clamp(-1.5 * PR.DT, 1.5 * PR.DT), yaw)
        yaw = torch.where(tn, yaw + 0.6 * PR.DT * torch.sign(S.b), yaw)
        p[:, 0] += torch.where(wk, 0.4 * PR.DT * torch.cos(yaw), torch.zeros_like(yaw))
        p[:, 1] += torch.where(wk, 0.4 * PR.DT * torch.sin(yaw), torch.zeros_like(yaw))
        d = S.carrot[:, :2] - p[:, :2]; d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        p[:, :2] += torch.where(sb.unsqueeze(-1), 0.2 * PR.DT * d, torch.zeros_like(d))
    tot = sum(T.values())
    sh = {n_: T[k] / tot for k, n_ in enumerate(("walk", "stop", "turn", "side", "back"))}
    print("    pad time shares (6 m route, ~15 s walking: a training goal route): " + ", ".join("%s %.2f" % kv for kv in sh.items()) + "; phases per episode: " +
          ", ".join("%s %.2f" % (n_, nph[k] / NE) for k, n_ in enumerate(("walk", "stop", "turn", "side", "back")) if k))
    check("side and back each ~15 % of pad time (10-20 %)", 0.10 <= sh["side"] <= 0.20 and 0.10 <= sh["back"] <= 0.20,
          "side %.3f back %.3f" % (sh["side"], sh["back"]))
    check("stop and turn phases still drawn (>= 4 % each)", sh["stop"] >= 0.04 and sh["turn"] >= 0.04)
    print("%d / %d passed" % (sum(OK), len(OK)))
    return all(OK)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
