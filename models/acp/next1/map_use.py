"""Map-use check (2026-11-30 late, next-run plan item 6; the real-robot replay found that erasing the 4x4 moved the planned landings only
1-2 cm): from a deploy-sim black box (acp_deploy.node --blackbox; policy.csv with the planner inputs prop0-98, plan0-186 = the 17 x 11
scan, goal_x/y/dpsi), re-run the pair's planner ONNX on every logged step whose scan holds an obstacle (cells > 5 cm over the
scan's floor median in the 5 x 5 block ahead of the robot, rows 6-10 / cols 3-7 as docs/findings/real_20261130_s4x4/cf.py), once
with the logged scan and once with the obstacle ERASED (every cell set to the floor). Reports, over those steps, the change of the
two feet's planned landings (planner outputs contact_targets 9 x 3 and occupancy 9; targets snap to the 0.1 m cells): share of steps
where a foot's occupancy flips (a planned step appears / disappears), and over feet planned in both runs the mean / p90 |dxy| and
|dz| (cm); moved_5cm_share = steps with a flip or a foot moved > 5 cm.
A planner that uses the map moves its landings when the obstacle disappears.

    python3 map_use.py BLACKBOX_RUN_DIR PAIR_DIR [OUT.json]
"""
import glob
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd


def main():
    bb, pair = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else None
    runs = sorted(glob.glob(os.path.join(bb, "run_*"))) or [bb]
    pc = pd.concat([pd.read_csv(os.path.join(r, "policy.csv"), on_bad_lines="skip") for r in runs if os.path.exists(os.path.join(r, "policy.csv"))])
    pc = pc[~pc.goal_x.isna()].reset_index(drop=True)
    col = lambda p, n: pc[["%s%d" % (p, i) for i in range(n)]].values.astype(np.float32)   # noqa: E731
    prop, scan, g = col("prop", 99), col("plan", 187), pc[["goal_x", "goal_y", "goal_dpsi"]].values.astype(np.float32)
    n = len(pc)
    H = np.stack([prop[np.clip(np.arange(i - 4, i + 1), 0, n - 1)].ravel() for i in range(n)])
    S = scan.reshape(-1, 17, 11)
    fl = np.median(S[:, 6:11, 3:8], axis=(1, 2))
    obst = ((S - fl[:, None, None]) > 0.05).any(axis=(1, 2))
    idx = np.where(obst)[0][::2]                                        # every second step (25 Hz policy: 0.04 s apart)
    pl = ort.InferenceSession(os.path.join(pair, "planner_attn.onnx"), providers=["CPUExecutionProvider"])
    names = [i.name for i in pl.get_inputs()]

    def run(sc):
        o = []
        for j, i in enumerate(idx):
            feed = {"proprio_history": H[i:i + 1], "goal_command": g[i:i + 1], "scan_17x11": sc[j:j + 1]}
            r_ = pl.run(None, {k: v for k, v in feed.items() if k in names})
            o.append(np.concatenate((np.asarray(r_[0][0]).reshape(-1, 3), np.asarray(r_[1][0]).reshape(-1, 1)), -1))
        return np.array(o)
    if len(idx) == 0:
        res = dict(steps=0)
    else:
        A = run(scan[idx])
        E = run(np.repeat(fl[idx, None], 187, axis=1).astype(np.float32))
        oa, oe = A[:, :2, 3] > 0.5, E[:, :2, 3] > 0.5
        both = oa & oe
        dxy = np.linalg.norm(A[:, :2, :2] - E[:, :2, :2], axis=-1) * 100
        dz = np.abs(A[:, :2, 2] - E[:, :2, 2]) * 100
        flip = (oa != oe).any(-1)
        mv = flip | ((both & ((dxy > 5) | (dz > 5))).any(-1))
        q = lambda x: (round(float(x[both].mean()), 2), round(float(np.percentile(x[both], 90)), 2)) if both.any() else (None, None)   # noqa: E731
        (dxm, dxp), (dzm, dzp) = q(dxy), q(dz)
        res = dict(steps=int(len(idx)), occ_flip_share=round(float(flip.mean()), 3), dxy_mean_cm=dxm, dxy_p90_cm=dxp, dz_mean_cm=dzm,
                   dz_p90_cm=dzp, moved_5cm_share=round(float(mv.mean()), 3))
    print(json.dumps(res))
    if out:
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
