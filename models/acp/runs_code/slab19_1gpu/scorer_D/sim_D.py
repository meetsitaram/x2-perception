"""slab19D broad eval, stage 1: episodes of the new families for one pair (2026-12-06).

Family (a), the single 19 cm slab, is broad.py unchanged (copied here). This runs the others, each with a fixed table of episode
parameters (same episodes for every checkpoint and mode), planner + foothold_clean + tracker (course.py "clean"), CPU:

  stairs_up    block stairs (3 x 0.19 m, treads 0.25 / 0.28 / 0.25 m, 1.0 m landing; block_step_test "solid" geometry, 2.4 m wide),
               toe d 0.02-0.95 m before riser 1, yaw +-20 deg, heading line through the face centre; deploy PadGoal stick held
               forward from goal-on (1.5 s stand, stick centred, before it); ends 1.0 s after both feet stand on the top tier.
  stairs_down  the same stairs, at rest on the top landing facing down (-x), front toe d 0.02-0.90 m behind the top edge, yaw +-15
               deg; stick forward until the pelvis is 1.5 m past the bottom riser (block_step_test "d<m>"), then centred; ends 3 s
               after both feet are on the floor past the bottom riser.
  log1 / log2  one 4x4 (89 x 89 mm, 2.4 m long) on the floor / two parallel 4x4s with a GAP_M clear gap; toe d 0.10-1.00 m before
               the first face, yaw +-30 deg; stick forward; ends 1.5 s after both feet stand on the floor past the last 4x4.
  garage_up / garage_down   the captured garage staircase (eval/out/captured_stairs_20261205/plan.json, tile garage_stairs_real_size_wall:
               two flights of 9 x 0.18 m with a 1.62 m landing), the eval's own waypoint route (route driver; the eval pad
               driver fell in every trial for every model on 2026-12-05, eval/out/pad_replay_20261205), the plan's up / down start
               variants in turn, NOMINAL protocol (seeded 3 cm / 3 deg jitter), 1.5 s prestand (stand command) first.
  nist         the NIST apparatus, official route (docs/EVAL.md; data pulled read-only from the shared filesystem to
               $HOME/acp_local/apparatus_D/nist), RANDOM protocol (the headline), 1.5 s prestand, 180 s limit.
Modes: det = mean action; noisy = mean + exp(log_std) * N(0, 1) per policy step from goal-on (broad.py's rule).
Outputs (OUT/jobs/<job>.json, OUT/traj/<job>.npz (+ _goal.npy for stick families), OUT/plan/<job>.npz): read by analyze_D.py.

    PY sim_D.py --family stairs_up --pair DIR --std-ckpt PT --mode det|noisy --out DIR [--episodes N --workers 8]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import resource
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import course as C  # noqa: E402  (sets sys.path, imports block_step_test as B)

B, REPO = C.B, C.REPO
HOME = pathlib.Path.home()
RISE, TREADS, LANDING, WIDTH = 0.19, (0.25, 0.28, 0.25), 1.0, 2.4
LOG, GAP_M = 0.089, 0.30
T_ON = B.T_ON                                     # 1.5 s stand with the stick centred, then goal-on
CAP = REPO / "eval/out/captured_stairs_20261205"
GARAGE = dict(garage_up=["cap_garage_up", "cap_garage_up_ym45", "cap_garage_up_y90_b30"],
              garage_down=["cap_garage_down", "cap_garage_down_y30", "cap_garage_down_r12_ym20"])
FAM = dict(stairs_up=dict(kind="block", geom="stairs", sg=1, d=(0.02, 0.95), yaw=(-20.0, 20.0), n=40, seed=91000),
           stairs_down=dict(kind="block", geom="stairs", sg=-1, d=(0.02, 0.90), yaw=(-15.0, 15.0), n=40, seed=92000),
           log1=dict(kind="block", geom="log1", sg=1, d=(0.10, 1.00), yaw=(-30.0, 30.0), n=20, seed=93000),
           log2=dict(kind="block", geom="log2", sg=1, d=(0.10, 1.00), yaw=(-30.0, 30.0), n=20, seed=94000),
           garage_up=dict(kind="route", n=20, seed=95000), garage_down=dict(kind="route", n=20, seed=96000),
           nist=dict(kind="route", n=50, seed=97000))
T_LIM = 15.0                                      # s after goal-on (block families, as block_step_test's r* starts)
_STD = None


# ---- geometry ----------------------------------------------------------------------------------------------------------
def boxes(geom):
    """(x0, x1, z0, z1) solids, 2.4 m wide, centred on y = 0."""
    if geom == "stairs":
        xs = [0.0, TREADS[0], TREADS[0] + TREADS[1]]
        xe = sum(TREADS) + LANDING
        return [(xs[k], xe, k * RISE, (k + 1) * RISE) for k in range(3)]
    out = [(0.0, LOG, 0.0, LOG)]
    if geom == "log2":
        out.append((LOG + GAP_M, 2 * LOG + GAP_M, 0.0, LOG))
    return out


def edges(geom):
    """Edges for the analysis: o (point on the edge line), u (unit, low side -> high side), half (band half-length), z_lo, z_hi."""
    hw = WIDTH / 2
    if geom == "stairs":
        xs = [0.0, TREADS[0], TREADS[0] + TREADS[1]]
        E = [dict(o=[xs[k], 0.0], u=[1.0, 0.0], half=hw, z_lo=k * RISE, z_hi=(k + 1) * RISE, name="riser %d" % (k + 1)) for k in range(3)]
        return E + [dict(o=[sum(TREADS) + LANDING, 0.0], u=[-1.0, 0.0], half=hw, z_lo=0.0, z_hi=3 * RISE, name="back")]
    E = []
    for j, (x0, x1, _, z1) in enumerate(boxes(geom)):
        E += [dict(o=[x0, 0.0], u=[1.0, 0.0], half=hw, z_lo=0.0, z_hi=z1, name="log %d face" % (j + 1), log=j),
              dict(o=[x1, 0.0], u=[-1.0, 0.0], half=hw, z_lo=0.0, z_hi=z1, name="log %d back" % (j + 1), log=j)]
    return E


def logs(geom):
    return [dict(c=[(x0 + x1) / 2, 0.0], u=[1.0, 0.0], w=x1 - x0, top=z1) for (x0, x1, _, z1) in boxes(geom)] if geom.startswith("log") else []


def course(geom, spawn):
    import ladder as L
    res, X0, X1, Y0, Y1 = 0.01, -3.5, 3.0, -1.5, 1.5
    nx, ny = int(round((X1 - X0) / res)) + 1, int(round((Y1 - Y0) / res)) + 1
    xs, ys = X0 + res * np.arange(nx), Y0 + res * np.arange(ny)
    g = np.zeros((nx, ny))
    inside = np.abs(ys) < WIDTH / 2
    for (x0, x1, _, z1) in boxes(geom):
        ix = (xs > x0) & (xs < x1)
        g[np.ix_(ix, inside)] = np.maximum(g[np.ix_(ix, inside)], z1)
    wps = [L.wp(2.6, 0.0, name="beyond")]
    c = L.Course("slab19D_%s" % geom, g, float(xs[0]), float(ys[0]), res, [], list(spawn), wps, "block_step",
                 dict(beams=[], beam_lines=[], zones=[], tile="block_step", scan="walk raster (steps) + solids"))
    c.src_prims = [dict(center=[(x0 + x1) / 2, 0.0, (z0 + z1) / 2], half=[(x1 - x0) / 2, WIDTH / 2, (z1 - z0) / 2], quat=[1, 0, 0, 0],
                        label="slab19D %s %d" % (geom, k)) for k, (x0, x1, z0, z1) in enumerate(boxes(geom))]
    return c


def garage_course(tag):
    import ladder as L
    plan = json.load(open(CAP / "plan.json"))
    c = next(c for c in plan["courses"] if c[3].get("tag") == tag)
    return L.tile(tag, c[0], c[1], c[2], override=c[3])


def garage_edges(co):
    """Risers of the two flights from the course raster along the lanes y = -0.7 (climbs +x) and y = +0.7 (climbs -x)."""
    out = []
    xs = np.arange(-3.0, 3.0, 0.005)
    for y, s in ((-0.7, 1.0), (0.7, -1.0)):
        h = np.array([float(co.height(x, y)) for x in xs])
        for i in np.nonzero(np.abs(np.diff(h)) > 0.05)[0]:
            dz = h[i + 1] - h[i]
            if abs(dz) > 0.30:                     # the drop off the landing's end / walls: not a stair edge
                continue
            u = 1.0 if dz > 0 else -1.0
            out.append(dict(o=[float(xs[i] + 0.0025), y], u=[u, 0.0], half=0.55, z_lo=float(min(h[i], h[i + 1])),
                            z_hi=float(max(h[i], h[i + 1])), name="%s riser %.2f" % ("lower" if y < 0 else "upper", xs[i])))
    return out


def nist_app():
    """NIST with slope-following riser tops (as ours_s is ours + slope tops, eval/apparatus.py SLOPE_FIXED): the plain "nist" build is
    refused by the harness's solid gate (10.5 % of sloped cells > 2 cm off the raster, 2026-12-06); no "nist_s" name exists yet."""
    # 2026-12-06 (coordinator): the canonical NIST apparatus is nist_r3 = eval course ours_v4 (eval/nist_canonical.py); "nist" is refused.
    from apparatus import Apparatus
    return Apparatus("ours_v4")


def sample(fam, k):
    F = FAM[fam]
    u = np.random.default_rng(F["seed"]).uniform(size=(1024, 2))[k]
    if F["kind"] != "block":
        return dict()
    d = F["d"][0] + u[0] * (F["d"][1] - F["d"][0])
    yaw = F["yaw"][0] + u[1] * (F["yaw"][1] - F["yaw"][0])
    return dict(d=round(float(d), 3), yaw=round(float(yaw), 2))


# ---- the pair's adapter with plan logging and action noise (broad.py's patch, without its reset placement) ---------------
def wrap_adapter(noisy, k):
    import harness as Hn
    load0 = Hn.load_adapter

    def load(name, checkpoint=None):
        a = load0(name, checkpoint)
        a._plan_t, a._plan, a._now = [], [], 0.0
        act0 = a.act

        def act(view, cmd):
            a._now = float(view.d.time)
            out = act0(view, cmd)
            a._plan_t.append(float(view.d.time))
            a._plan.append([list(map(float, e)) for e in a.plan_log[-1]] if a.plan_log else [[0, 0, 0, 0]] * 2)
            return out
        a.act = act
        if noisy:
            f = a.actor
            rng = np.random.default_rng(31000 + k)

            def actor(x):
                y = f(x)
                return y + _STD * rng.standard_normal(_STD.shape) if a._now >= T_ON else y
            a.actor = actor
        Hn._slab19D_last = a
        return a
    Hn.load_adapter = load


def common_env():
    fh = os.environ.get("BROAD_FH", "clean")             # raw = planner targets straight to the tracker (as on the robot), default clean
    assert fh in ("clean", "raw"), "BROAD_FH must be clean or raw"
    for k_, v in {**B.COMMON, **B.set_env(fh)}.items():
        os.environ[k_] = v
    os.environ.pop("APP_PAD", None)


# ---- one stick episode on a block course ---------------------------------------------------------------------------------
def work_block(fam, k, mode):
    F, P = FAM[fam], sample(fam, k)
    common_env()
    import mujoco
    import x2 as X
    import harness as Hn
    import route_v2
    from adapters.base import Command
    wrap_adapter(mode == "noisy", k)
    PG, _ = B.pad_goal_class()
    geom, sg = F["geom"], F["sg"]
    app = course(geom, [-2.0, 0.0, 0.0])
    adapter = Hn.load_adapter(os.environ["PROBE_ADAPTER"], None)
    names = X.joint_names_of(X.robot_dir() / "mjcf" / "x2_ultra.xml")
    x = X.build(app, adapter.plant(names))
    tr = Hn.Trial(x, app, adapter, x.model.body_mass.copy(), x.model.body_inertia.copy())
    m, d = tr.m, tr.d
    NOM0 = dict(Hn.NOMINAL, start_xy=0.0, start_yaw_deg=0.0)
    yaw_h = P["yaw"] + (0.0 if sg > 0 else 180.0)
    bx = boxes(geom)
    if sg > 0:
        x_face, z_sp = bx[0][0], 0.0
    else:
        x_face, z_sp = bx[-1][0], bx[-1][3]       # descent: the top tier's front edge
    app.spawn = [x_face - 2.0 * sg if sg > 0 else x_face + 0.6, 0.0, yaw_h]
    tr.reset(0, NOM0)
    sole_x = [float(v) for b in x.foot_ids for v in tr._sole_world(b)[:, 0]]
    off = (max(sole_x) - float(d.qpos[0])) if sg > 0 else (float(d.qpos[0]) - min(sole_x))
    px = x_face - P["d"] - off if sg > 0 else x_face + P["d"] + off
    app.spawn = [px, (px - x_face) * math.tan(math.radians(P["yaw"])), yaw_h]
    pg = PG(0.05, 1.0, turn_dead=0.12, goal_len=1.0)
    pg.expo = 2.0
    cur = {"g": np.zeros(3)}
    route_v2.PadDriver.goal = staticmethod(lambda carrot, p, yaw: cur["g"])
    Hn.STALL = 1e9
    tr._off_route = lambda px_, py_: 0.0
    tr._progress = lambda dt: None
    S = dict(t_goal=None, t_first=None, t_end=None, toe0=None, stance={}, goal=[], released=None)
    x_last_back = max(b_[1] for b_ in bx)

    def sole(b):
        return tr._sole_world(b)

    def at_goal():
        for b in x.foot_ids:
            if not S["stance"].get(b):
                return False
            s = sole(b)
            z = float(s[:, 2].min())
            if fam == "stairs_up" and not z > 3 * RISE - 0.07:
                return False
            if fam == "stairs_down" and not (z < 0.05 and float(s[:, 0].max()) < 0.0):
                return False
            if geom.startswith("log") and not (z < 0.03 and float(s[:, 0].min()) > x_last_back):
                return False
        return True

    orig_contacts = tr._contacts

    def contacts():
        r = orig_contacts()
        t = float(d.time)
        for b in x.foot_ids:
            ld, on = tr.load[b], S["stance"].get(b, True)
            S["stance"][b] = ld > Hn.STANCE_ON or (on and ld > Hn.STANCE_OFF)
        if t >= T_ON and S["t_goal"] is None and at_goal():
            S["t_goal"] = t - T_ON
        return r
    tr._contacts = contacts
    post = 1.0 if fam == "stairs_up" else (3.0 if fam == "stairs_down" else 1.5)

    def command():
        t = float(d.time)
        pos, yaw = d.qpos[:3], X.yaw_of(d.qpos[3:7])
        if t >= T_ON and S["toe0"] is None:
            sx = [float(v) for b in x.foot_ids for v in sole(b)[:, 0]]
            S["toe0"] = (x_face - max(sx)) if sg > 0 else (min(sx) - x_face)
        on = t >= T_ON
        if fam == "stairs_down" and pos[0] <= B.DESC_GOAL_X:
            on = False
            if S["released"] is None:
                S["released"] = t - T_ON
        if t - T_ON >= T_LIM or (S["t_goal"] is not None and t - T_ON >= S["t_goal"] + post):
            S["t_end"] = t - T_ON
            raise B.Stop()
        stick = np.array([1.0 if on else 0.0, 0.0, 0.0])
        g = pg(stick, yaw)
        cur["g"] = g
        S["goal"].append((round(t, 3), float(g[0]), float(g[1]), float(g[2]), float(stick[0])))
        c_, s_ = math.cos(yaw), math.sin(yaw)
        tgt = pos[:2] + np.array([c_ * g[0] - s_ * g[1], s_ * g[0] + c_ * g[1]]) + 1e-3 * (len(S["goal"]) % 2)
        return Command(tgt, tr.ground(*tgt), None, False, np.array([stick[0], 0.0, 0.0]), float(np.hypot(g[0], g[1])),
                       float(g[2]), 0, 1, np.zeros((0, 2)), False, pad="walk")
    tr.command = command
    t0 = time.time()
    try:
        r = tr.run(7000 + k, NOM0, T_LIM + T_ON + 1.0, record=True)
        reason = r.get("reason")
    except B.Stop:
        reason = "ended"
    fall = reason is not None and str(reason).startswith("fall")
    goal_dir = [float(sg), 0.0]
    return tr, dict(geom=geom, d_start=P["d"], yaw_deg=P["yaw"], reason=reason, fall=fall, t_goal=S["t_goal"], t_end=S["t_end"],
                    success=bool(S["t_goal"] is not None and not fall), toe0=S["toe0"], released=S["released"], edges=edges(geom),
                    logs=logs(geom), goal_dir=goal_dir, t_on=T_ON, x_end=round(float(d.qpos[0]), 3), sim_s=float(d.time),
                    wall_s=round(time.time() - t0, 1)), S["goal"]


# ---- one route trial (garage / NIST) ------------------------------------------------------------------------------------
def work_route(fam, k, mode):
    common_env()
    if fam == "nist":
        # ours_v4 (NIST r3) passes the strict slope gate (3 / 12,164 cells); no PA_APPARATUS_DIR / warn override any more
        pass
        # (old note) the slope gate (riser tops within 2 cm of the raster on sloped cells, 1 % allowed) fails on NIST even with slope tops
        # (228 / 12,178 cells = 1.9 %, max 2.5 cm, 2026-12-06): warn for this family only; the result is recorded in the job json
        # and the report marks NIST provisional. The solid-obstacle gate itself stays strict.
    else:
        os.environ["PA_TERRAIN_DIR"] = str(HOME / "Projects/terrain-park/terrains/extended_v5_train")
    import x2 as X
    import harness as Hn
    wrap_adapter(mode == "noisy", k)
    if fam == "nist":
        app, tag, E = nist_app(), "nist", []
        proto, secs = Hn.RANDOM, Hn.TIME_LIMIT
    else:
        tags = GARAGE[fam]
        tag = tags[k % len(tags)]
        app = garage_course(tag)
        E = garage_edges(app)
        proto, secs = Hn.NOMINAL, Hn.TIME_LIMIT
    adapter = Hn.load_adapter(os.environ["PROBE_ADAPTER"], None)
    names = X.joint_names_of(X.robot_dir() / "mjcf" / "x2_ultra.xml")
    x = X.build(app, adapter.plant(names))
    tr = Hn.Trial(x, app, adapter, x.model.body_mass.copy(), x.model.body_inertia.copy())
    t0 = time.time()
    r = tr.run(FAM[fam]["seed"] + k, proto, secs, record=True, prestand=T_ON)
    reason = r.get("reason")
    fall = reason is not None and str(reason).startswith("fall")
    ok = bool(r.get("headline_success", reason == "success"))
    wps = [[float(w["x"]), float(w["y"])] for w in app.waypoints]
    return tr, dict(geom=tag, reason=reason, fall=fall, success=ok, strict_success=bool(r.get("strict_success")),
                    t_goal=(float(r["time"]) - T_ON) if ok else None, waypoints_reached=r.get("waypoints"), of=r.get("of"),
                    edges=E, logs=[], waypoints=wps, t_on=T_ON, slope_gate=getattr(app, "slope_gate", None), sim_s=float(tr.d.time), wall_s=round(time.time() - t0, 1)), None


def job_name(fam, k):
    return "%s__%03d" % (fam, k)


def work(job):
    fam, k = job
    mode = os.environ["BROAD_MODE"]
    resource.setrlimit(resource.RLIMIT_AS, (10 << 30, 10 << 30))
    out = pathlib.Path(os.environ["BST_OUT"])
    name = job_name(fam, k)
    fn = work_block if FAM[fam]["kind"] == "block" else work_route
    try:
        tr, res, goal = fn(fam, k, mode)
    except Exception as e:                                 # never let a worker's exception class hang the pool
        import traceback
        (out / "errors").mkdir(parents=True, exist_ok=True)
        open(out / "errors" / (name + ".txt"), "w").write(traceback.format_exc())
        return name, "ERROR %s" % str(e)[:200], 0.0
    import harness as Hn
    a = Hn._slab19D_last
    for sub in ("traj", "jobs", "plan"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    tr.save_traj(out / "traj" / (name + ".npz"))
    if goal is not None:
        np.save(out / "traj" / (name + "_goal.npy"), np.array(goal, np.float32))
    np.savez_compressed(out / "plan" / (name + ".npz"), t=np.array(a._plan_t, np.float32), p=np.array(a._plan, np.float32))
    res.update(job=name, family=fam, k=k, seed=k, mode=mode, pair=os.environ.get("ACP_HANDOVER_DIR"),
               std_mean=float(_STD.mean()) if mode == "noisy" else 0.0, clean_stats=getattr(a, "clean_stats", None))
    json.dump(res, open(out / "jobs" / (name + ".json"), "w"), default=float)
    return name, res["reason"], res["wall_s"]


def prebuild(fam):
    """build each course's solids once (cache), before workers race on it"""
    for k_, v in B.COMMON.items():
        os.environ.setdefault(k_, v)
    import x2 as X
    if FAM[fam]["kind"] == "block":
        X.build(course(FAM[fam]["geom"], [-2.0, 0.0, 0.0]))
    elif fam == "nist":
        pass  # ours_v4 (NIST r3): no PA_APPARATUS_DIR override
        X.build(nist_app())
    else:
        os.environ["PA_TERRAIN_DIR"] = str(HOME / "Projects/terrain-park/terrains/extended_v5_train")
        for tag in GARAGE[fam]:
            X.build(garage_course(tag))
    return fam


def main():
    global _STD
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, help="comma list of: " + ",".join(FAM))
    ap.add_argument("--pair", required=True)
    ap.add_argument("--std-ckpt", default=None)
    ap.add_argument("--mode", choices=("det", "noisy"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=0, help="per family; 0 = the family's default count")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default=str(C.REPO / "eval/out/slab19/solid_cache"))
    a = ap.parse_args()
    if a.mode == "noisy":
        import torch
        c = torch.load(a.std_ckpt, map_location="cpu", weights_only=False)
        _STD = c["model"]["log_std"].float().exp().numpy().astype(np.float64)
        z = np.load(pathlib.Path(a.pair) / "actor.npz", allow_pickle=True)
        assert np.allclose(c["model"]["actor.0.weight"].numpy(), z["actor_w0"]), "std checkpoint is not this pair's tracker"
        print("action std mean %.4f" % _STD.mean(), flush=True)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.cache).mkdir(parents=True, exist_ok=True)
    os.environ["BST_OUT"] = str(out)
    os.environ["BROAD_MODE"] = a.mode
    os.environ.pop("BST_MAPS", None)
    os.environ.pop("BST_PHYS", None)
    C.setup(pathlib.Path(a.pair).resolve(), a.cache)
    fams = [f for f in a.family.split(",") if f]
    jobs = [(f, k) for f in fams for k in range(a.episodes or FAM[f]["n"])]
    jobs = [j for j in jobs if not (out / "jobs" / (job_name(*j) + ".json")).exists()]
    jobs.sort(key=lambda j: (FAM[j[0]]["kind"] == "block", j[1]))      # long route trials first (better packing)
    print("%d jobs" % len(jobs), flush=True)
    with Pool(1) as pool:
        pool.map(prebuild, sorted({j[0] for j in jobs}))
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for n, why, w in pool.imap_unordered(work, jobs):
            print("%-30s %-40s %6.0f s" % (n, str(why)[:40], w), flush=True)


if __name__ == "__main__":
    main()
