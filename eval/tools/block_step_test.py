"""Block-step pad test (2026-12-05, user: "Yes, build it"; docs/findings/ROBOT_LIVE_C39_20261205.md, sim section).

The concrete-block step of the 2026-12-05 robot test, as an eval course, driven through deploy node.py's exact PadGoal (class source
exec'd from the node) with the robot's turn settings (--bearing-max 1.0 --turn-expo 2.0 --turn-dead 0.12, goal-len 1.0), and the
deploy candidate release_hold.py (node.py --release-hold) for the "fix" variants.

Geometry (user's measurement 2026-12-05 ~7:50 pm PT: "step height 19, tread 25, 28, 25"): three steps of 0.19 m, treads 0.25 / 0.28 /
0.25 m (top 0.57 m from x 0.53; the top tread continues as a 1.0 m landing to x 1.78, then a drop), 1.18 m wide (three 0.394 m blocks side by side; width not measured).
geometry "single" (user, 2026-12-05 ~8:10 pm PT, "Reduced the difficulty level to just one step"): one 0.19 m step, a 1.0 m deep
flat top, 1.18 m wide; "hold" walks on over it and steps down the far edge (t_down). Riser 1 at x = 0, the robot faces +x on flat floor. geometry "solid": one solid box per tier (eval solid_prims physics). geometry
"cores": the front 0.194 m of every tier is hollow blocks on their side (3 cm shells and webs, two open cores per block facing the
robot), physics and depth both see the voids; the rest of the tier solid.

Scenario (one job = set x start x variant x seed):
  start   r0.2 / r0.4 / r0.7: at rest with the toes that far from riser 1; w2.0: toes 2.0 m out (a walking approach)
          the robot stands (stick centred) T_ON s, then the stick goes full forward (goal on)
  variant hold: stick held to the end | rel0.0 / rel0.4: released at / 0.4 s after the first foot is up (feet at different
          heights; added 2026-12-05 after the sim climbed too fast for rel1.2 to catch one foot up) | rel1.2 / rel2.0: stick released 1.2 / 2.0 s after the first foot is up (as on the robot
          2026-12-05) | rel1.2fix / rel2.0fix: the same with node.py --release-hold 0.08,0.03,3.0
  end     hold: 1.5 s after the first stance on the top tier, or the time limit; release: release + 5 s; time limit goal-on + 15 s
          (r*) / + 20 s (w2.0); a fall ends it (harness rules).
Metrics: t_step (goal-on -> first foot off the floor), t_up (goal-on -> first stance with the sole >= 0.12 m up), stall (t_up > 3 s or
never), tier2 / tier3 (a stance on the 0.38 / 0.57 m tread), both_up (both feet in stance >= 0.12 m at once), fall and its time after
the release, touchdown speed (foot speed over the 50 ms before stance onset), per-foot force peak (vertical load averaged over 50 ms / robot
weight, smoother than the robot's 50 Hz estimates; the raw per-physics-step peak beside it as f_peak_1ms, 2.5 ms in the eval), toe
distance at goal-on and the closest the toes came before t_up, release-hold events.

    PY eval/tools/block_step_test.py --sets T39,C39_39 --starts r0.4 --variants hold --seeds 1 --out DIR --workers 2
    BST_PHYS=bridge PY eval/tools/block_step_test.py ...   (the deploy bridge's 1 ms Euler integration; use its own --out)
    PY eval/tools/block_step_test.py --check-fk         (release_hold.py leg kinematics against MuJoCo)
    PY eval/tools/block_step_test.py --table DIR        (table.md from DIR/jobs/*.json)
"""
from __future__ import annotations

import argparse
import collections
import ast
import json
import math
import os
import pathlib
import resource
import sys
import time
from multiprocessing import Pool

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
HOME = pathlib.Path.home()
RC, ST = HOME / "acp_robot_candidates", HOME / "acp_students/C"
COMMON = dict(EVAL_REGRESSION="0", ACP_GOAL_R="0.2", ACP_LOOKAHEAD="0.3", X2_EXCLUDE_PAIRS="hip", OMP_NUM_THREADS="1",
              OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
              PA_ROBOT_DIR=str(HOME / "Projects/gwbc-x2/gear_sonic/data/assets/robot_description"), ACP_ARM_MODE="swing",
              ACPD_CAM_MOUNT="waist", ACPD_CAM_PITCH="-2.0", ACPD_CAM_ROLL="0.0", ACPD_CAM_SPREAD="2,1", ACPD_CAM_DR="1,1.5,1",
              ACP_TOOLS_DIR=str(REPO / "eval/out/ours_v2_build/frozen_tools"),
              SOLID_COURSE_CACHE=str(REPO / "eval/out/block_step_20261205/solid_cache"),
              MUJOCO_GL="disable", ACPD_RENDER="ray")
STU = dict(PROBE_ADAPTER="acp_depth:ACPDepth", ACPD_MODE="student", ACPD_DEPTH_NOISE="1", ACPD_CAM_DELAY_MS="60-120")   # robot mode
PAIR = {"39": RC / "M_main_039000", "36": RC / "M_main_036000", "325": RC / "gaitall_032500"}
STUDENT = {"C39": ST / "C39/student.pt", "Cor": ST / "C_or/student.pt", "Cd": ST / "C_d/student.pt", "ca": ST / "c_a/student.pt"}
ON_PAIR = {"C39": "39", "Cor": "36", "Cd": "36", "ca": "325"}     # the pair each student was trained against (pair.txt)


def set_env(name):
    """T39 / T36 / T325: the pair's teacher on perfect maps; <student>_<pair>: the student in robot mode with that pair's tracker."""
    if name.startswith("T"):
        return dict(PROBE_ADAPTER="acp:ACPHandover", ACP_HANDOVER_DIR=str(PAIR[name[1:]]))
    s, p = name.split("_")
    return dict(STU, ACPD_STUDENT=str(STUDENT[s]), ACP_HANDOVER_DIR=str(PAIR[p]))


def set_label(name):
    if name.startswith("T"):
        return "teacher %s (perfect maps)" % {"39": "39,000", "36": "36,000", "325": "32,500"}[name[1:]]
    s, p = name.split("_")
    return "%s + %s%s" % (s, {"39": "39,000", "36": "36,000", "325": "32,500"}[p], "" if ON_PAIR[s] == p else " (off-pair, diagnostic)")


# ---- the course -------------------------------------------------------------------------------------------------------
RISE, TREADS, WIDTH = 0.19, (0.25, 0.28, 0.25), 1.182
LANDING = 1.0                                # m of top platform behind the third tread (the real back was not described; no drop-off artefact)
BLOCK = dict(depth=0.194, len=0.394, shell=0.03)
RES, X0, X1, Y0, Y1 = 0.01, -3.5, 2.6, -1.5, 1.5


SINGLE_DEPTH = 1.0                           # geometry "single": one 0.19 m step, a 1.0 m deep flat top (user, 2026-12-05 ~8:10 pm PT)


def edges(geometry="solid"):
    if geometry == "single":
        return [0.0, SINGLE_DEPTH]
    xs = [0.0]
    for t in TREADS:
        xs.append(xs[-1] + t)
    xs[-1] += LANDING
    return xs                                    # risers at xs[0..2], back edge at xs[3] (top tread + landing)


def prims(geometry):
    xs, out, hw = edges(geometry), [], WIDTH / 2
    xe = xs[-1]
    if geometry == "single":
        return [dict(center=[xe / 2, 0.0, RISE / 2], half=[xe / 2, hw, RISE / 2], quat=[1, 0, 0, 0], label="block platform")]
    for k in range(3):
        z0, z1 = k * RISE, (k + 1) * RISE
        xa = xs[k]
        if geometry == "solid":
            out.append(dict(center=[(xa + xe) / 2, 0.0, (z0 + z1) / 2], half=[(xe - xa) / 2, hw, RISE / 2], quat=[1, 0, 0, 0], label="block tier %d" % (k + 1)))
            continue
        d, sh = BLOCK["depth"], BLOCK["shell"]
        xb = xa + d                              # hollow front block row xa..xb, solid behind xb..xe
        if xe - xb > 1e-4:
            out.append(dict(center=[(xb + xe) / 2, 0.0, (z0 + z1) / 2], half=[(xe - xb) / 2, hw, RISE / 2], quat=[1, 0, 0, 0], label="tier fill"))
        for zc in (z0 + sh / 2, z1 - sh / 2):    # bottom and top shells over the whole row
            out.append(dict(center=[xa + d / 2, 0.0, zc], half=[d / 2, hw, sh / 2], quat=[1, 0, 0, 0], label="block shell"))
        nb = int(round(WIDTH / BLOCK["len"]))
        for i in range(nb):                      # webs: both ends and the middle of every block
            yb = -hw + i * BLOCK["len"]
            for yc in (yb + sh / 2, yb + BLOCK["len"] / 2, yb + BLOCK["len"] - sh / 2):
                out.append(dict(center=[xa + d / 2, yc, (z0 + z1) / 2], half=[d / 2, sh / 2, RISE / 2 - sh], quat=[1, 0, 0, 0], label="block web"))
    return out


def course(geometry, spawn_x):
    import numpy as np
    import ladder as L
    nx, ny = int(round((X1 - X0) / RES)) + 1, int(round((Y1 - Y0) / RES)) + 1
    xs = X0 + RES * np.arange(nx)
    ys = Y0 + RES * np.arange(ny)
    g = np.zeros((nx, ny))
    e = edges(geometry)
    inside = np.abs(ys) < WIDTH / 2
    for k in range(len(e) - 1):
        g[np.ix_((xs > e[k]) & (xs < e[-1]), inside)] = (k + 1) * RISE
    wps = [L.wp(e[-2] + 0.3, 0.0, name="top"), L.wp(2.4, 0.0, name="beyond")]
    c = L.Course("block_step_%s" % geometry, g, float(xs[0]), float(ys[0]), RES, [], [spawn_x, 0.0, 0.0], wps, "block_step",
                 dict(beams=[], beam_lines=[], zones=[], tile="block_step", scan="walk raster (steps) + solids"))
    c.src_prims = prims(geometry)
    return c


# ---- deploy code, exactly as the node runs it -------------------------------------------------------------------------
def pad_goal_class():
    import numpy as np
    sys.path.insert(0, str(REPO / "deploy/hiking"))
    from hiking_deploy.pad import WZ_MAX
    src = open(REPO / "deploy/acp/acp_deploy/node.py").read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "PadGoal")
    ns = dict(math=math, np=np, WZ_MAX=WZ_MAX)
    exec(ast.get_source_segment(src, node), ns)
    return ns["PadGoal"], WZ_MAX


def release_hold_mod():
    import importlib.util
    spec = importlib.util.spec_from_file_location("release_hold", REPO / "deploy/acp/acp_deploy/release_hold.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Stop(Exception):
    pass


T_ON = float(os.environ.get("BST_T_ON", "1.5"))   # BST_GOAL=station sets 0 (no stand; eval monitor 2026-12-06)
DESC_GOAL_X, DESC_POST = -1.5, 3.0          # descent start ("d<m>"): pelvis goal x (1.5 m past the bottom riser), s run on after
UP_Z, T2_Z, T3_Z = 0.12, 0.31, 0.50          # sole bottom height for "on step 1", "on tier 2", "on tier 3"
WIN_S = 0.05                               # s: force and touchdown-speed window (20 eval physics steps of 2.5 ms)
LEGS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


def job_name(j):
    return "%s__%s__%s__%s__%d" % j


def work(job):
    sname, geometry, start, variant, seed = job
    name = job_name(job)
    out = pathlib.Path(os.environ["BST_OUT"])
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
    for k, v in {**COMMON, **set_env(sname)}.items():
        os.environ[k] = v
    os.environ.pop("APP_PAD", None)
    if os.environ.get("BST_MAPS") == "1":                    # the maps ACP was given + planned landings per step (render overlay)
        os.environ["ACPD_EXTRA"] = str(out / "maps" / name)
    sys.path.insert(0, str(REPO / "eval"))
    sys.path.insert(0, str(REPO / "deploy/hiking"))
    import numpy as np
    import mujoco
    import x2 as X
    import harness as Hn
    import route_v2
    from adapters.base import Command
    bridge = os.environ.get("BST_PHYS") == "bridge"         # the deploy bridge's integration (1 ms Euler, PD each 1 ms), as pad_replay
    if bridge:
        X.SIM_DT = 0.001
    PG, WZ_MAX = pad_goal_class()
    RH = release_hold_mod()
    d_toe = float(start[1:])
    single = geometry == "single"
    # descent start (2026-12-06, eval monitor, coordinator request): "d<m>" = at rest on the TOP of the course facing down (-x),
    # front toe <m> back from the top edge, stick forward until the pelvis is DESC_GOAL_X (1.5 m past the bottom riser), then
    # centred; ends DESC_POST s after both feet are on the floor past the bottom riser. Existing starts are unchanged.
    desc = start.startswith("d")
    post_down = float(os.environ.get("BST_POST_DOWN", "1.5"))     # single: s run on after the step-down (default unchanged)
    XFAR = edges(geometry)[-1]
    app = course(geometry, -2.0)
    adapter = Hn.load_adapter(os.environ["PROBE_ADAPTER"], None)
    names = X.joint_names_of(X.robot_dir() / "mjcf" / "x2_ultra.xml")
    x = X.build(app, adapter.plant(names))
    if bridge:
        x.model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    tr = Hn.Trial(x, app, adapter, x.model.body_mass.copy(), x.model.body_inertia.copy())
    m, d = tr.m, tr.d
    tr.reset(0, dict(Hn.NOMINAL, start_xy=0.0, start_yaw_deg=0.0))          # toe offset of the default pose
    toe_off = max(float(tr._sole_world(b)[:, 0].max()) for b in x.foot_ids) - float(d.qpos[0])
    app.spawn = [-d_toe - toe_off, 0.0, 0.0]
    if desc:
        e_ = edges(geometry)
        app.spawn = [e_[-2] + d_toe + toe_off, 0.0, 180.0]      # facing -x; front toe d_toe behind the top riser edge
    pg = PG(0.05, 1.0, turn_dead=0.12, goal_len=1.0)
    pg.expo = 2.0
    rh = RH.ReleaseHold(0.08, 0.03, 3.0) if variant.endswith("fix") else None
    rel = None if variant == "hold" else float(variant[3:6])
    t_lim = T_ON + (20.0 if start.startswith("w") else 15.0)
    cur = {"g": np.zeros(3)}
    STN = dict(e0=float(os.environ.get("BST_STATION_E0", "0.375"))) if os.environ.get("BST_GOAL") == "station" else None
    route_v2.PadDriver.goal = staticmethod(lambda carrot, p, yaw: cur["g"])
    Hn.STALL = 1e9
    tr._off_route = lambda px, py: 0.0
    tr._progress = lambda dt: None
    jq = {n: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in names}
    S = dict(t_step=None, t_up=None, t_both=None, t_t2=None, t_t3=None, t_down=None, t_rel=None, t_end=None, toe0=None, toe_min=None,
             td=[], fpk={}, fpk1={}, rh=[], foot_prev={}, stance={}, lift={}, goal=[])
    weight = None

    def sole_z(b):
        return float(tr._sole_world(b)[:, 2].min())

    orig_contacts = tr._contacts

    def contacts():
        nonlocal weight
        r = orig_contacts()
        t = float(d.time)
        if weight is None:
            weight = tr.weight
        for b in x.foot_ids:
            hist = S["foot_prev"].setdefault(b, collections.deque(maxlen=int(round(WIN_S / X.SIM_DT)) + 1))
            hist.append((d.xpos[b].copy(), tr.load[b]))
            v = (hist[-1][0] - hist[0][0]) / (X.SIM_DT * (len(hist) - 1)) if len(hist) > 1 else np.zeros(3)   # 50 ms mean velocity
            ld20 = float(np.mean([h[1] for h in hist]))                                                       # 50 ms mean load
            ld = tr.load[b]
            on = S["stance"].get(b, True)
            if t < T_ON:
                S["stance"][b] = ld > Hn.STANCE_ON or (on and ld > Hn.STANCE_OFF)
                continue
            S["fpk"][b] = max(S["fpk"].get(b, 0.0), ld20 / weight)
            S["fpk1"][b] = max(S["fpk1"].get(b, 0.0), ld / weight)
            if on and ld < Hn.STANCE_OFF:
                S["stance"][b] = False
                if S["t_step"] is None:
                    S["t_step"] = t - T_ON
            elif not on and ld > Hn.STANCE_ON:
                S["stance"][b] = True
                z = sole_z(b)
                S["td"].append(dict(t=round(t - T_ON, 3), foot=m.body(b).name[:5], z=round(z, 3), v=round(float(np.linalg.norm(v)), 2),
                                    vz=round(float(v[2]), 2)))
            if S["stance"][b] and ld > Hn.STANCE_ON:
                z = sole_z(b)
                if z > UP_Z and S["t_up"] is None:
                    S["t_up"] = t - T_ON
                if z > T2_Z and S["t_t2"] is None:
                    S["t_t2"] = t - T_ON
                if z > T3_Z and S["t_t3"] is None:
                    S["t_t3"] = t - T_ON
        if t >= T_ON and S["t_both"] is None and all(S["stance"].get(b) and sole_z(b) > UP_Z for b in x.foot_ids):
            S["t_both"] = t - T_ON
        if desc and S["t_down"] is None and t >= T_ON and all(
                S["stance"].get(b) and sole_z(b) < 0.05 and float(tr._sole_world(b)[:, 0].max()) < 0.0 for b in x.foot_ids):
            S["t_down"] = t - T_ON                       # descent: both feet on the floor past the bottom riser
        if single and not desc and S["t_both"] is not None and S["t_down"] is None and all(
                S["stance"].get(b) and sole_z(b) < 0.05 and float(tr._sole_world(b)[:, 0].min()) > XFAR for b in x.foot_ids):
            S["t_down"] = t - T_ON                       # both feet back on the floor past the far edge (stepped down)
        return r
    tr._contacts = contacts

    def command():
        t = float(d.time)
        pos, yaw = d.qpos[:3], X.yaw_of(d.qpos[3:7])
        toe = max(float(tr._sole_world(b)[:, 0].max()) for b in x.foot_ids)
        if t >= T_ON and S["toe0"] is None:
            S["toe0"] = -toe
        if t >= T_ON and S["t_up"] is None:
            S["toe_min"] = min(S["toe_min"] if S["toe_min"] is not None else 9.0, -toe)
        on = t >= T_ON
        if desc and pos[0] <= DESC_GOAL_X:
            on = False
        if on and rel is not None and S["t_up"] is not None and t - T_ON >= S["t_up"] + rel:
            on = False
            if S["t_rel"] is None:
                S["t_rel"] = t - T_ON
        if t - T_ON >= t_lim - T_ON or (S["t_rel"] is not None and t - T_ON >= S["t_rel"] + 5.0) or \
                (desc and S["t_down"] is not None and t - T_ON >= S["t_down"] + DESC_POST) or \
                (rel is None and not desc and not single and S["t_t3"] is not None and t - T_ON >= S["t_t3"] + 1.5) or \
                (rel is None and single and S["t_down"] is not None and t - T_ON >= S["t_down"] + post_down):
            S["t_end"] = t - T_ON
            raise Stop()
        stick = np.array([1.0 if on else 0.0, 0.0, 0.0])
        g = pg(stick, yaw)
        if STN is not None:            # BST_GOAL=station: training's slab route goal (unit vector to the waypoint, clamp 0.2 m, wp heading)
            if "yaw0" not in STN:
                STN["yaw0"] = yaw
                hx, hy = math.cos(yaw), math.sin(yaw)
                xs = XFAR - STN["e0"] - toe_off
                STN["wps"] = [np.array([xs, xs * hy / hx]), np.array([XFAR + 0.8, (XFAR + 0.8) * hy / hx])]
                STN["k"], STN["n_in"] = 0, 0
            w = STN["wps"][STN["k"]]
            gxy = w - pos[:2]
            dist = float(np.hypot(*gxy))
            if dist < 0.2:
                STN["n_in"] += 1
                if STN["n_in"] >= 50 and STN["k"] == 0:
                    STN["k"], STN["n_in"] = 1, 0
            else:
                STN["n_in"] = 0
            c_, s_ = math.cos(yaw), math.sin(yaw)
            hl = np.array([c_ * gxy[0] + s_ * gxy[1], -s_ * gxy[0] + c_ * gxy[1]]) / max(dist, 0.2)
            dps = (STN["yaw0"] - yaw + math.pi) % (2 * math.pi) - math.pi
            g = np.array([hl[0], hl[1], dps])
            stick = np.array([1.0, 0.0, 0.0])
        if rh is not None:
            qn = {n: float(d.qpos[jq[n]]) for n in names}
            R = d.xmat[tr.pelvis].reshape(3, 3)
            g = rh(g, t, R, qn, False)
        cur["g"] = g
        S["goal"].append((round(t, 3), float(g[0]), float(g[1]), float(g[2]), float(stick[0])))
        c_, s_ = math.cos(yaw), math.sin(yaw)
        tgt = pos[:2] + np.array([c_ * g[0] - s_ * g[1], s_ * g[0] + c_ * g[1]]) + 1e-3 * (len(S["goal"]) % 2)
        return Command(tgt, tr.ground(*tgt), None, False, np.array([stick[0], 0.0, 0.0]), float(np.hypot(g[0], g[1])),
                       float(g[2]), 0, 1, np.zeros((0, 2)), False, pad="walk")
    tr.command = command
    t0 = time.time()
    seed_eval = 7000 + seed
    try:
        r = tr.run(seed_eval, Hn.NOMINAL, t_lim + 1.0, record=True)
        reason = r.get("reason")
    except Stop:
        reason = "ended"
    if hasattr(adapter, "_flush_extra"):
        adapter._flush_extra()
    (out / "traj").mkdir(parents=True, exist_ok=True)
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    tr.save_traj(out / "traj" / (name + ".npz"))
    np.save(out / "traj" / (name + "_goal.npy"), np.array(S["goal"], np.float32))
    fall = reason is not None and reason.startswith("fall")
    t_fall = float(d.time) - T_ON if fall else None
    res = dict(job=name, set=sname, label=set_label(sname), geometry=geometry, start=start, variant=variant, seed=seed, reason=reason,
               fall=fall, t_fall=t_fall, fall_after_rel=(t_fall - S["t_rel"]) if fall and S["t_rel"] is not None else None,
               t_step=S["t_step"], t_up=S["t_up"], t_both=S["t_both"], t_t2=S["t_t2"], t_t3=S["t_t3"], t_down=S["t_down"], t_rel=S["t_rel"], t_end=S["t_end"],
               stall=S["t_up"] is None or S["t_up"] > 3.0, toe0=S["toe0"], toe_min=S["toe_min"],
               td_v_max=max([e["v"] for e in S["td"]] or [0.0]), td_up_v_max=max([e["v"] for e in S["td"] if e["z"] > UP_Z] or [0.0]),
               f_peak={m.body(b).name[:5]: round(v, 2) for b, v in S["fpk"].items()},
               f_peak_1ms={m.body(b).name[:5]: round(v, 2) for b, v in S["fpk1"].items()}, touchdowns=S["td"],
               rh_events=[[round(e[0] - T_ON, 3), e[1], round(e[2], 3)] for e in (rh.events if rh is not None else [])],
               x_end=round(float(d.qpos[0]), 3), sim_s=float(d.time), wall_s=round(time.time() - t0, 1))
    json.dump(res, open(out / "jobs" / (name + ".json"), "w"), default=float)
    return name, reason, res["wall_s"]


# ---- checks, table ----------------------------------------------------------------------------------------------------
def check_fk():
    import numpy as np
    import mujoco
    sys.path.insert(0, str(REPO / "eval"))
    os.environ.setdefault("PA_ROBOT_DIR", COMMON["PA_ROBOT_DIR"])
    import x2 as X
    RH = release_hold_mod()
    m = mujoco.MjModel.from_xml_path(str(X.robot_dir() / "mjcf" / "x2_ultra.xml"))
    dd = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        dd.qpos[:] = m.qpos0
        q = rng.normal(size=4); q /= np.linalg.norm(q); dd.qpos[3:7] = q
        qn = {}
        for s in ("left", "right"):
            for j in LEGS:
                n = "%s_%s_joint" % (s, j)
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
                lo, hi = m.jnt_range[jid]
                dd.qpos[m.jnt_qposadr[jid]] = qn[n] = float(rng.uniform(lo, hi))
        mujoco.mj_forward(m, dd)
        R = dd.xmat[m.body("pelvis").id].reshape(3, 3)
        dz_mj = dd.xpos[m.body("left_ankle_roll_link").id][2] - dd.xpos[m.body("right_ankle_roll_link").id][2]
        worst = max(worst, abs(RH.ankle_dz(R, qn) - dz_mj))
    print("release_hold FK vs MuJoCo, 200 random poses: max |dz error| = %.2e m" % worst)
    return worst < 1e-6


VORDER = ["hold", "rel0.0", "rel0.0fix", "rel0.4", "rel0.4fix", "rel1.2", "rel1.2fix", "rel2.0", "rel2.0fix"]


def table(outdir):
    import numpy as np
    rows = [json.load(open(p)) for p in sorted((pathlib.Path(outdir) / "jobs").glob("*.json"))]
    from collections import defaultdict
    grp = defaultdict(list)
    for r in rows:
        grp[(r["set"], r["geometry"], r["start"], r["variant"])].append(r)
    order = ["T39", "T36", "T325", "C39_39", "Cor_36", "Cor_39", "C39_36", "Cd_36", "Cd_39", "ca_325"]

    def med(v):
        v = [a for a in v if a is not None]
        return "%.1f" % np.median(v) if v else "-"

    def rng_(v):
        v = [a for a in v if a is not None]
        return ("%.1f-%.1f" % (min(v), max(v))) if v else "never"
    L = ["| set | geom | start | variant | n | first foot up s (median, range) | stall >3 s | step 1 (both feet) | tier 2 | top | falls "
         "(after release) | stepped down (far edge) | touchdown up max m/s | per-foot force peak (x weight) | toe at goal-on / closest before up m |", "|" + "---|" * 15]
    keys = sorted(grp, key=lambda k: (["single", "solid", "cores"].index(k[1]) if k[1] in ("single", "solid", "cores") else 9, order.index(k[0]) if k[0] in order else 99, k[2], VORDER.index(k[3]) if k[3] in VORDER else 99))
    for k in keys:
        g = grp[k]
        n = len(g)
        ups = [r["t_up"] for r in g]
        fr = [r for r in g if r["fall"]]
        fa = [r["fall_after_rel"] for r in fr if r["fall_after_rel"] is not None]
        L.append("| %s | %s | %s | %s | %d | %s (%s) | %d | %d | %d | %d | %d%s | %d | %s | %s | %s / %s |" % (
            set_label(k[0]), k[1], k[2], k[3], n, med(ups), rng_(ups), sum(r["stall"] for r in g), sum(r["t_both"] is not None for r in g),
            sum(r["t_t2"] is not None for r in g), sum(r["t_t3"] is not None for r in g), len(fr),
            (" (%s s)" % ",".join("%.1f" % a for a in fa)) if fa else "", sum(r.get("t_down") is not None for r in g), med([r["td_up_v_max"] or None for r in g]),
            med([max(r["f_peak"].values()) if r["f_peak"] else None for r in g]), med([r["toe0"] for r in g]), med([r["toe_min"] for r in g])))
    txt = "\n".join(L)
    open(pathlib.Path(outdir) / "table.md", "w").write(txt + "\n")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="T39")
    ap.add_argument("--geometry", default="solid")
    ap.add_argument("--starts", default="r0.2,r0.4,r0.7,w2.0")
    ap.add_argument("--variants", default="hold,rel1.2,rel2.0,rel1.2fix,rel2.0fix")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=str(REPO / "eval/out/block_step_20261205/main"))
    ap.add_argument("--check-fk", action="store_true")
    ap.add_argument("--table", default=None)
    a = ap.parse_args()
    if a.check_fk:
        sys.exit(0 if check_fk() else 1)
    if a.table:
        return table(a.table)
    os.environ["BST_OUT"] = a.out
    jobs = [(s, g, st, v, k) for s in a.sets.split(",") for g in a.geometry.split(",") for st in a.starts.split(",")
            for v in a.variants.split(",") for k in range(a.seeds)]
    jobs = [j for j in jobs if not (pathlib.Path(a.out) / "jobs" / (job_name(j) + ".json")).exists()]
    print("%d jobs" % len(jobs), flush=True)
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for n, why, w in pool.imap(work, jobs):
            print("%-70s %-40s %6.0f s" % (n, str(why)[:40], w), flush=True)


if __name__ == "__main__":
    main()
