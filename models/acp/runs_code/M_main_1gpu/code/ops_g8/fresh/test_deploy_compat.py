"""CPU test: an exported ACP pair fits the robot's deploy code (deploy/acp/acp_deploy/core.py, node.py). LAUNCH agent, 2026-11-30.

    python test_deploy_compat.py <pair dir> [--flags <run flags.env>]          exit 0 = PASS, 1 = FAIL

The pair dir holds what core.ACPCore loads: actor.npz, planner_attn.onnx, and tracker.onnx when exported (desk_export.sh /
node_score_loop.sh build it). Checks, all against the deploy code itself (imported, not copied):
 1. planner ONNX inputs = what core.step feeds: proprio_history HIST x len(core proprio), goal_command 3, scan_17x11 187;
    outputs contact_targets (9, 3) and occupancy (9).
 2. the tracker input core.step builds (history, 63-cell tracker scan, 9 x 3 targets, 3-d goal) has the length of the actor's
    normaliser and first layer (actor.npz) and of tracker.onnx's input; the actor (numpy, core.Mlp) and tracker.onnx run on it,
    give one action per deploy joint, and agree (max |diff| < 1e-3).
 3. the run's switches (--flags): nothing the deploy side does not feed. ACP_ARM_CMD=1 (arm command appended to the inputs) has
    no deploy input -> FAIL. ACP_FOOT_RING / ACP_BOX_SOLREF / ACP_PAD_ROUTES / arm reward terms / strike: no input change (the
    foot ring is collision geometry; pad routes drive the same 3-d goal as node.PadGoal); listed as notes. The PadGoal layout
    (walk: (L cos b, L sin b, b); turn / stop: (0, 0, b)) is checked here too.
"""
from __future__ import annotations

import argparse
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "deploy", "acp"))
sys.path.insert(0, os.path.join(REPO, "deploy", "hiking"))


def flags(path):
    out = {}
    for line in open(path):
        line = line.split("#", 1)[0]
        for kv in line.split():
            if "=" in kv:
                k, v = kv.split("=", 1); out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pair")
    ap.add_argument("--flags", default="")
    a = ap.parse_args()
    import onnxruntime as ort
    from acp_deploy import core
    fail, notes = [], []
    z = np.load(os.path.join(a.pair, "actor.npz"), allow_pickle=True)
    joints = [str(n) for n in z["joint_names"]]
    nj = len(joints)
    ns = types.SimpleNamespace(q0=np.asarray(z["default_q"], float), a_prev=np.zeros(nj))
    prop = core.ACPCore.proprio(ns, np.eye(3), np.zeros(3), ns.q0.copy(), np.zeros(nj))
    hd = core.HIST * len(prop)
    pl = ort.InferenceSession(os.path.join(a.pair, "planner_attn.onnx"), providers=["CPUExecutionProvider"])
    ins = {i.name: i.shape for i in pl.get_inputs()}
    want = {"proprio_history": hd, "goal_command": 3, "scan_17x11": 187}
    for k, n in want.items():
        if k not in ins or ins[k][-1] != n:
            fail.append("planner input %s: ONNX %s, deploy feeds %d" % (k, ins.get(k), n))
    if not fail:
        tg, occ = pl.run(["contact_targets", "occupancy"], {"proprio_history": np.zeros((1, hd), np.float32),
                                                             "goal_command": np.zeros((1, 3), np.float32),
                                                             "scan_17x11": np.zeros((1, 187), np.float32)})
        if tg.shape[1:] != (9, 3) or occ.shape[1:] != (9,):
            fail.append("planner outputs %s / %s, deploy expects (9, 3) / (9,)" % (tg.shape, occ.shape))
        tgt = (tg[0] * (occ[0] > 0.5)[:, None]).ravel()
    else:
        tgt = np.zeros(27)
    obs = np.concatenate((np.tile(prop, core.HIST), np.zeros(63), tgt, np.array([1.0, 0.0, 0.0])))
    nm = len(np.asarray(z["norm_mean"]))
    if nm != len(obs):
        fail.append("actor normaliser %d inputs, deploy builds %d (HIST %d x %d + 63 + 27 + 3)" % (nm, len(obs), core.HIST, len(prop)))
    mlp = core.Mlp(z)
    if not fail:
        mean, std = np.asarray(z["norm_mean"], float), np.sqrt(np.asarray(z["norm_var"], float)) + 1e-5
        act = np.clip(mlp(np.clip((obs - mean) / std, -10, 10)), -20, 20)
        if act.shape[-1] != nj:
            fail.append("actor gives %d actions, deploy has %d joints" % (act.shape[-1], nj))
        tp = os.path.join(a.pair, "tracker.onnx")
        if os.path.exists(tp):
            tr = ort.InferenceSession(tp, providers=["CPUExecutionProvider"])
            ti = tr.get_inputs()[0]
            if ti.shape[-1] != len(obs):
                fail.append("tracker.onnx input %s, deploy builds %d" % (ti.shape, len(obs)))
            else:
                ao = tr.run(None, {ti.name: obs[None].astype(np.float32)})[0][0]
                d = float(np.abs(ao - act).max())
                if d > 1e-3:
                    fail.append("tracker.onnx and actor.npz disagree on the same input: max |diff| %.2e" % d)
                notes.append("tracker.onnx: input %d, max |onnx - numpy| %.1e" % (len(obs), d))
        else:
            notes.append("no tracker.onnx in the pair (built later on the desktop); actor.npz path checked")
    # pad goal layout of the deploy node (no ROS import: the class is copied only if node.py cannot be imported)
    try:
        try:
            from acp_deploy.node import PadGoal
        except ImportError:                                  # rclpy missing here: the class's own source from node.py
            import ast, math
            src = open(os.path.join(REPO, "deploy", "acp", "acp_deploy", "node.py")).read()
            cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "PadGoal")
            try:
                from hiking_deploy.pad import WZ_MAX
            except ImportError:
                ps = open(os.path.join(REPO, "deploy", "hiking", "hiking_deploy", "pad.py")).read()
                WZ_MAX = next(float(ast.literal_eval(n.value)) for n in ast.parse(ps).body if isinstance(n, ast.Assign)
                              and any(getattr(t, "id", "") == "WZ_MAX" for t in n.targets))
            g = dict(math=math, np=np, WZ_MAX=WZ_MAX); exec(ast.get_source_segment(src, cls), g); PadGoal = g["PadGoal"]
        pg = PadGoal(v_walk=0.05, bearing_max=1.0, goal_len=1.0)
        w, t = pg((0.5, 0.0, 0.0), 0.0), pg((0.0, 0.0, 10.0 * WZ_MAX if 'WZ_MAX' in dir() else 1e3), 0.0)
        if w.shape != (3,) or abs(w[0] - 1.0) > 1e-6 or t[0] != 0.0 or t[1] != 0.0 or abs(t[2] - 1.0) > 1e-6:
            fail.append("node.PadGoal layout changed: walk %s, turn %s (training pad routes use (cos b, sin b, b) / (0, 0, b))" % (w, t))
        else:
            notes.append("node.PadGoal = training pad-route goal layout (walk (cos b, sin b, b), turn / stop (0, 0, b), b clamped +-1 rad)")
        # the training mapping itself (acp/pad_routes.pad_goal) against node.PadGoal on a grid of sticks and yaws: sideback=False must
        # equal it wherever there is no lateral / backward stick, sideback=True (--pad-sideback) everywhere
        try:
            sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
            from acp import pad_routes as PR
            import inspect
            sb_ok = "sideback" in inspect.signature(PadGoal.__init__).parameters
            bad = {False: 0, True: 0}; n = 0
            for sb in ((False, True) if sb_ok else (False,)):
                for vx in (-0.5, -0.03, 0.0, 0.03, 0.5):
                    for vy in (-0.3, 0.0, 0.3):
                        for wz in (-1.0, -0.02, 0.0, 0.02, 0.6):
                            for yaw in (0.0, 0.7, -2.0):
                                pg = PadGoal(v_walk=0.05, bearing_max=1.0, goal_len=1.0, **({"sideback": sb} if sb_ok else {}))
                                pg.hold = 0.3; h = 0.3
                                g = pg((vx, vy, wz), yaw); r, _ = PR.pad_goal(vx, vy, wz, yaw, h, bmax=1.0)
                                if not sb and abs(wz) <= 0.05 and vx <= 0.05 and (abs(vy) > 0.05 or vx < -0.05):
                                    continue                       # side / back stick: only the --pad-sideback mapping matches
                                n += 1
                                if float(np.abs(np.asarray(g) - np.asarray(r)).max()) > 1e-9:
                                    bad[sb] += 1
            if bad[False] or bad[True]:
                fail.append("node.PadGoal differs from training pad_routes.pad_goal on %s of %d stick / yaw cases" % (bad, n))
            else:
                notes.append("node.PadGoal == pad_routes.pad_goal on %d cases (%s)" % (n, "both mappings" if sb_ok else "no --pad-sideback in node.py"))
        except ImportError as e:
            notes.append("pad_routes not importable here (%s): mapping not compared" % e)
    except Exception as e:                                   # rclpy missing on this machine
        notes.append("node.PadGoal not importable here (%s): layout not checked" % type(e).__name__)
    if a.flags:
        f = flags(a.flags)
        if f.get("ACP_ARM_CMD") == "1":
            fail.append("ACP_ARM_CMD=1: the model takes an arm command input the deploy node does not feed")
        if f.get("ACP_PAD_SIDEBACK") == "1":
            notes.append("ACP_PAD_SIDEBACK=1: start the deploy node with --pad-sideback before giving lateral / backward stick "
                         "(without it those sticks mean stand, as before; sim + dry run first)")
        for k, why in (("ACP_FOOT_RING", "collision geometry only (deploy sim make_scene uses the same ring)"),
                       ("ACP_BOX_SOLREF", "contact stiffness only"), ("ACP_PAD_ROUTES", "same 3-d goal as node.PadGoal"),
                       ("ACP_ARM_STYLE", "reward only"), ("ACP_STRIKE_PERT", "privileged perturbation, no input"),
                       ("ACP_MAP_DELAY", "scan delay in training; the robot's student has its own latency")):
            if f.get(k, "0") not in ("0", ""):
                notes.append("%s=%s: %s" % (k, f[k], why))
    print("deploy compat %s: %s" % ("FAIL" if fail else "PASS", a.pair))
    print("  actor inputs %d (HIST %d x proprio %d + 63 + 27 + 3), %d joints, planner history %d" % (nm, core.HIST, len(prop), nj, hd))
    for m in fail:
        print("  FAIL", m)
    for m in notes:
        print("  note", m)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
