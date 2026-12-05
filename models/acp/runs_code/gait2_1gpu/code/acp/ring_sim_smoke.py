"""fix31r simulator smoke (CPU MuJoCo Warp, 64 envs, real env.step with the tracker + planner of CKPT; never the GPU), run flags from
the environment (flags_fix31_ring.env):  CUDA_VISIBLE_DEVICES= python -m acp.ring_sim_smoke CFG CKPT [STEPS]
Checks: the compiled model has the padded ring (20 spheres r 0.02 on the outline) and the realism contact check passes; the strike
perturbation is absent (PERT_ON False, no hold ever set); the robots stand and walk (share of envs that fell / were reset, path
length, crossings); every ring contact (horizontal ring force > 0) is within 2.5 cm of an obstacle box (props + tile_walls, exact
sphere-box distance from the ring sphere centres: <= r + 0.5 cm) and there is no ring contact with no box within 5 cm (flat ground);
OFF terms have G weight 0 or are absent (stance_near_face, planned_near_face, liftoff_distance, step_over, top_edge, swing_clear).
Reports the ring-contact force distribution (light vs hard touch) and its face_contact_any_phase cost per 0.1 s at the current
multiplier and at 2, and the reward-hacking table: approach + strike reward per second for goal envs that stayed (< 0.2 m) vs moved.
"ALL PASS" or "FAILED n"; one line "SUMMARY {json}"."""
from __future__ import annotations

import json
import os
import sys

import mujoco
import torch


def quat_mat(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).view(*q.shape[:-1], 3, 3)


def box_dist(c, B):
    """c (n, S, 3) sphere centres, B (n, K, 10) boxes (centre, half, quat wxyz; parked boxes far below) -> (n, S) min distance."""
    R = quat_mat(B[..., 6:10])                                    # (n, K, 3, 3) box -> world
    d = c[:, :, None, :] - B[:, None, :, :3]                       # (n, S, K, 3)
    loc = torch.einsum("nkji,nskj->nski", R, d)                    # R^T d
    e = (loc.abs() - B[:, None, :, 3:6]).clamp(min=0.0)
    return e.norm(dim=-1).amin(-1)


def main():
    cfg, ckpt = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    from acp import pq3_alt_sim_smoke as S
    from acp import pq3 as PQ3
    from acp import zones as Z
    from acp import approach_terms as AT
    from gear_sonic.supermimic.assets import ring_geometry
    import warp as wp
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)

    env, ac = S.build(cfg, ckpt)
    PQ3.set_it(10 ** 7)
    m = env.data.x2.model if hasattr(env.data.x2, "model") else env.data.x2.mj_model
    r, ring = ring_geometry()
    gids = []
    for side in ("left", "right"):
        for i, (lab, x, y, z) in enumerate(ring):
            gids.append(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_ring_{lab}_{i}"))
    sizes = [float(m.geom_size[g][0]) for g in gids if g >= 0]
    check("model: 20 ring spheres of r 0.020 (padded)", len(sizes) == 20 and all(abs(s - 0.02) < 1e-9 for s in sizes), sizes[:3])
    from acp.realism_gate import _sr
    try:
        _sr().check_contact_model(m, label="ring smoke model")
        check("realism contact check of the training model (padded ring expected)", True)
    except Exception as e:                                         # noqa: BLE001
        check("realism contact check of the training model (padded ring expected)", False, str(e)[:300])
    check("strike perturbation off (zones.PERT_ON False, release off)", not Z.PERT_ON and not Z.PERT_RELEASE)
    check("ACP_RING_FACE_ALL on (env.ring_all)", bool(getattr(env, "ring_all", False)))
    z = env.zones
    N = env.qpos.shape[0]
    DT = 0.02
    G = env.app_w.weights(DT) if getattr(env, "app_w", None) is not None else {}
    for t in ("stance_near_face", "planned_near_face", "liftoff_distance"):
        check(f"OFF: {t} G weight 0", abs(G.get("app_" + t, 0.0)) < 1e-12, G.get("app_" + t))
    for t in ("step_over", "top_edge", "swing_clear"):
        check(f"OFF: {t} not a term", "app_" + t not in G and t not in AT.TERMS, sorted(G)[:12])
    print("G weights (per s; events / dt):", {k: round(v, 2) for k, v in G.items()}, flush=True)
    gid_t = torch.tensor(gids)
    p0 = env.state()[0][:, :2].clone(); pprev = p0.clone(); path = torch.zeros(N); resets = torch.zeros(N)
    jprev = torch.zeros(N, dtype=torch.bool); n_skip = 0; sl_dbg = []
    n_ring = 0; n_ring_far = 0; n_ring_flat = 0; forces = []; hold_max = 0.0
    rew = torch.zeros(N)
    fams = list(env.data.goal_families); sl_down = 0.0; sl_up = 0.0
    i_down = fams.index("stairs_down") if "stairs_down" in fams else -1; i_up = fams.index("stairs_up") if "stairs_up" in fams else -1
    face_far = []
    n_true = 0; bad_true = 0; bad_none = 0; n_light = 0; n_pen_miss = 0; n_goal_hit = 0
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            a = ac.actor(ac.an(ao))
            env.step(a)
            ao, co = env.observe()
            pn = env.state()[0][:, :2]
            jump = (pn - pprev).norm(dim=-1) > 0.5
            resets += jump.float()
            recent = jump | jprev; jprev = jump.clone()           # a reset this or the last step: world layout and contacts may disagree
            path += torch.where(jump, torch.zeros_like(path), (pn - pprev).norm(dim=-1)); pprev = pn.clone()
            if getattr(z, "hold", None) is not None:
                hold_max = max(hold_max, float(z.hold.max()))
            Fr = env.F_ring_xy.cpu()                                   # (N, 2) horizontal ring force
            raw = z.app_raw or {}
            for k, v in raw.items():
                rew += G.get("app_" + k, 0.0) * v.float().cpu() * DT
            if "stair_land" in raw:
                slv = raw["stair_land"].float().cpu(); gf = env.g_fam.cpu(); gmk = env.goal_env.cpu()
                sl_down += float(slv[gmk & (gf == i_down)].sum()); sl_up += float(slv[gmk & (gf == i_up)].sum())
                for e_ in (gmk & (gf == i_down) & (slv > 0)).nonzero().flatten().tolist():   # debug: which landing paid on a down route
                    gi_ = env.goal_env.nonzero().flatten().tolist(); k_ = gi_.index(e_)
                    gx_ = wp.to_torch(env.dd.geom_xpos).cpu()[e_, gid_t].view(2, 10, 3).mean(1)
                    lx_ = z.sl_lxy[e_].cpu() if getattr(z, 'sl_lxy', None) is not None else None
                    sl_dbg.append(dict(t=t, env=e_, recent=bool(recent[e_]), pad=bool(env.pad.mask[e_]) if getattr(env, 'pad', None) is not None else None, u=[round(float(x), 3) for x in z.pq_u[k_].cpu()],
                                       foot_xyz=[[round(float(x), 3) for x in f_] for f_ in gx_], lift_xy=None if lx_ is None else [[round(float(x), 3) for x in f_] for f_ in lx_],
                                       wp=[round(float(x), 3) for x in env.data.goal_wp[env.motion.clip_id[env.f[e_]], env.g_wp[e_].clamp(max=env.data.goal_wp.shape[1] - 1)][:3]], g_wp=int(env.g_wp[e_]), clip=str(env.motion.names[int(env.motion.clip_id[env.f[e_]])]) if hasattr(env.motion, 'names') else int(env.motion.clip_id[env.f[e_]]), lift_h=[round(float(x), 3) for x in z.d_lift_h[e_]], path=round(float(path[e_]), 2)))
            if z.strike_pen is not None:
                rew += -z.S / DT * z.strike_pen.float().cpu() * DT
            hit = (Fr > 0) & ~recent.unsqueeze(-1)
            n_skip += int(((Fr > 0) & recent.unsqueeze(-1)).sum())
            if hit.any():
                ei, fi = hit.nonzero(as_tuple=True)
                gx = wp.to_torch(env.dd.geom_xpos).cpu()[:, gid_t].view(N, 2, 10, 3)
                clip = env.motion.clip_id[env.f].cpu()
                B = torch.cat((env.data.terrain.world_boxes(clip.to(env.data.terrain.boxes.device)).cpu(), env.data.goal_walls[clip.to(env.data.goal_walls.device)].cpu()), 1)
                dmin = box_dist(gx[ei, fi], B[ei]).amin(-1)            # nearest box to any ring sphere centre of that foot
                n_ring += len(ei)
                n_ring_far += int((dmin > r + 0.005).sum())
                n_ring_flat += int((dmin > 0.05).sum())
                if (dmin > r + 0.005).any():
                    face_far.append(round(float(dmin.max()), 4))
                forces.append(Fr[ei, fi])
                # fix31m split: dmin = distance of the TRUE foot outline (the padded centres sit on it) to the nearest box. A true
                # contact (env.F_true_xy > 0) needs dmin <= 0.3 cm; dmin >= 0.4 cm must give none (padded touch only, metric clean)
                Ft = env.F_true_xy.cpu()[ei, fi]
                n_true += int((Ft > 0).sum()); bad_true += int(((Ft > 0) & (dmin > 0.003)).sum()); bad_none += int(((dmin >= 0.004) & (Ft > 0)).sum())
                n_light += int(((dmin >= 0.004) & (Fr[ei, fi] > 20.0)).sum())
                fc = raw.get("face_contact_any_phase")
                if fc is not None:                                     # reward fires on the padded touch (goal envs, > 20 N)
                    gk = env.goal_env.cpu()[ei] & (Fr[ei, fi] > 20.0)
                    n_goal_hit += int(gk.sum()); n_pen_miss += int((gk & (fc.float().cpu()[ei] <= 0)).sum())
    T = steps * DT
    f = torch.cat(forces) if forces else torch.zeros(0)
    lam = float(env.app_w.lam.get("face_before_lift", 1.0)) if getattr(env, "app_w", None) is not None else 1.0
    W = AT.W_BASE["face_contact_any_phase"]
    def cost(F, lam_):
        return round(W * lam_ * min(F / AT.F_CAP, 1.0) * (F > 20.0) * 0.1, 2)
    if len(f):
        qs = {k: round(float(torch.quantile(f, k)), 1) for k in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}
        print(f"ring contacts (foot-steps with horizontal ring force > 0): {len(f)}; force quantiles N {qs}; share > 20 N "
              f"{float((f > 20).float().mean()):.3f}", flush=True)
    else:
        qs = {}
    tab = {F_: (cost(F_, lam), cost(F_, 2.0)) for F_ in (10, 30, 60, 100, 200, 400)}
    print(f"face_contact_any_phase cost of 0.1 s at force F (lambda now {lam:.2f}, lambda 2): {tab}", flush=True)
    check("ring contacts happen in the smoke (near faces)", n_ring > 0, n_ring)
    check("every ring contact within r + 0.5 cm of an obstacle box", n_ring_far == 0, (n_ring_far, face_far[:5]))
    check("no ring contact with no obstacle within 5 cm (flat ground)", n_ring_flat == 0, n_ring_flat)
    check("perturbation absent: no strike hold ever set", hold_max == 0.0, hold_max)
    print(f"padded vs true contacts: padded foot-steps {n_ring}, true (outline at the face) {n_true}; padded > 20 N with the outline "
          f">= 4 mm away (reward fires, metric clean) {n_light}", flush=True)
    check("true-contact split: every true contact has the outline within 3 mm of a box", bad_true == 0, bad_true)
    check("true-contact split: outline >= 4 mm away -> no true contact", bad_none == 0, bad_none)
    check("padded touches without a true contact exist (reward-only touches)", n_light > 0, n_light)
    check("face_contact_any_phase fires on every padded touch > 20 N of a goal env", n_pen_miss == 0, (n_pen_miss, n_goal_hit))
    mc = [float(x) for x in z.m_counts] if getattr(z, "m_counts", None) is not None else [0, 0, 0]
    rp = [float(x) for x in z.ring_pad_stats] if getattr(z, "ring_pad_stats", None) is not None else [0] * 6
    print(f"toe on face before lift-off per crossing: padded (grade / lambda) {mc[1]:.0f}, true (metric) {mc[0]:.0f} of {mc[2]:.0f} crossings; "
          f"strikes / grazes / trips padded {rp[:3]} true {rp[3:]}", flush=True)
    check("padded events >= true events (strikes + grazes, toe on face)", rp[0] + rp[1] >= rp[3] + rp[4] and mc[1] >= mc[0], (rp, mc))
    gm = env.goal_env.cpu()
    fell = float((resets > 0).float().mean())
    c = [float(x) for x in z.app_counts]
    print(f"walk: path mean {float(path.mean()):.2f} m in {T:.0f} s (goal envs {float(path[gm].mean()):.2f}); envs reset at least once "
          f"{fell:.3f}; crossings {c[0]:.0f}", flush=True)
    check("robots walk: mean path > 0.3 x T x 0.3 m/s", float(path.mean()) > 0.3 * T * 0.3, round(float(path.mean()), 2))
    check("crossings happen", c[0] > 0, c[0])
    print(f"stair_land paid: stairs_up goal envs {sl_up:.2f}, stairs_down goal envs {sl_down:.2f}; down-route pays: {sl_dbg}", flush=True)
    print(f"ring contacts skipped in the reset step or the step after: {n_skip}", flush=True)
    if os.environ.get("ACP_FIX_STAIR_LAND_FWD", "0") == "1":
        # a stairs_down route may climb back to a waypoint on the stairs (the "_mt" multi-target routes, e.g. goal_stairs_down_L0_s9_mt:
        # waypoint 1 at z 0.245 mid-stairs): a pay is a violation only when the current waypoint is not above the tread the foot left
        from acp import next_terms as NT_
        viol = [d_ for d_ in sl_dbg if not (d_["wp"][2] > min(d_["lift_h"]) + NT_.DROP) or d_["pad"]]
        check("stair_land forward + target-above rule: no stairs_down pay without a higher target waypoint (pad envs never)", not viol, viol[:2])
    hack = {}
    for lab, sel in (("moved", gm & (path > 0.5)), ("stayed", gm & (path < 0.2))):
        n_ = int(sel.sum())
        hack[lab] = (n_, round(float(rew[sel].sum()) / max(n_, 1) / T, 3))
    print("approach + strike reward / s for goal envs (n, value):", hack, flush=True)
    print("SUMMARY " + json.dumps(dict(ckpt=os.path.basename(ckpt), steps=steps, ring_contacts=n_ring, far=n_ring_far, flat=n_ring_flat,
                                       force_q=qs, cost_01s=tab, lam_face=lam, path=round(float(path.mean()), 2), reset_share=fell,
                                       crossings=c[0], hack=hack)), flush=True)
    print("ALL PASS" if not fails else f"FAILED {len(fails)}: {fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
