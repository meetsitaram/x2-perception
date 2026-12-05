"""Turn-gate sim smoke (2026-12-03; CPU MuJoCo Warp, never the GPU), run flags from the environment (flags_gaitall_tg.env):
    CUDA_VISIBLE_DEVICES= ACP_GOAL_FAM_W=flat_turns:10 python -m acp.turn_gate_sim_smoke CFG CKPT [STEPS] [ENVS]
Rolls the checkpoint's policy and counts, at turn stations (non-final station waypoints of goal envs): advances, the heading error at
each advance, time-outs (env.tg_tmo_last), and goal episodes ended. Passes when turn stations still complete (advances > 0), every
advance with the gate on is within ACP_TURN_GATE_DEG (+0.5 deg), episodes still end and restart, rewards finite.
Prints "ALL PASS" or "FAILED n" and "SUMMARY {json}"."""
from __future__ import annotations

import json
import math
import sys

import torch


def yaw(q):
    w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    cfg, ckpt = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    envs = int(sys.argv[4]) if len(sys.argv) > 4 else 96
    from acp import pq3_alt_sim_smoke as S
    from acp import pq3 as PQ3
    from acp import turn_gate as TG
    env, ac = S.build(cfg, ckpt, N=envs)
    PQ3.set_it(10 ** 7)
    d = env.data; K = d.goal_wp.shape[1]
    adv, errs, tmo, ends, nonfin, tst_steps, wp_moves = 0, [], 0, 0, 0, 0, 0
    with torch.no_grad():
        ao, co = env.observe()
        for t in range(steps):
            gm = env.goal_env
            cid = env.motion.clip_id[env.f]
            wp0 = env.g_wp.clone()
            last = wp0 >= d.goal_n[cid] - 1
            wpt = d.goal_wp[cid, wp0.clamp(max=K - 1)]
            tst = gm & (wpt[:, 4] > 0.5) & ~last
            if getattr(env, "pad", None) is not None:
                tst = tst & ~env.pad.active()
            tst_steps += int(tst.sum())
            out = env.step(ac.actor(ac.an(ao)))
            r = out[0] if isinstance(out, tuple) else None
            if r is not None and not bool(torch.isfinite(r).all()):
                nonfin += 1
            ao, co = env.observe()
            psi = yaw(env.qpos.float())
            moved = gm & (env.g_wp == wp0 + 1)
            wp_moves += int(moved.sum())
            a = moved & tst
            adv += int(a.sum())
            if bool(a.any()):
                e = (torch.remainder(wpt[:, 3] - psi + math.pi, 2 * math.pi) - math.pi).abs()[a]
                errs += [math.degrees(float(x)) for x in e.cpu()]
            tm = getattr(env, "tg_tmo_last", None)
            if tm is not None:
                tmo += int(tm.sum()); env.tg_tmo_last = None
            ends += int((gm & (env.g_wp < wp0)).sum()) + int((gm & (env.ep_step == 0)).sum() if hasattr(env, "ep_step") else 0)
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
        if not ok:
            fails.append(name)
    lim = math.degrees(TG.RAD) + 0.5
    errs.sort()
    check("turn stations visited", tst_steps > 0, tst_steps)
    check("turn stations still complete (advances > 0)", adv > 0, adv)
    check("waypoints still advance", wp_moves > adv, wp_moves)
    if TG.ON:
        check("every turn-station advance within the gate", all(e < lim for e in errs), errs[-3:] if errs else [])
    check("goal episodes end and restart", ends > 0, ends)
    check("rewards finite", nonfin == 0, nonfin)
    print("ALL PASS" if not fails else "FAILED %d" % len(fails))
    print("SUMMARY " + json.dumps(dict(gate=TG.ON, steps=steps, envs=envs, goal_envs=int(env.goal_env.sum()), turn_station_steps=tst_steps,
                                       turn_advances=adv, waypoint_advances=wp_moves, timeouts=tmo, episode_restarts=ends,
                                       err_at_advance_deg=dict(n=len(errs), p50=round(errs[len(errs) // 2], 1) if errs else None,
                                                               max=round(errs[-1], 1) if errs else None))))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
