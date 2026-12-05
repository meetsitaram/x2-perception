"""Recover pose-only trails from a gamepad-sim session that ran without the recorder: pose.csv (pelvis x y z yaw, 20 Hz) and
deploy.log (node transitions and the 1 Hz 'STATE cmd vx vy wz' lines, both timestamped). pad.log has no timestamps, so the
command record of a recovered trail is the node's 1 Hz cmd line.

    python trail_recover.py <session dir> [--since HH:MM]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trail_lib as L  # noqa: E402

LN = re.compile(r"\[(\d+\.\d+)\] \[\w+\]: (.*)$")
CMD = re.compile(r"^(\w+) cmd ([-+]?\d+\.\d+) ([-+]?\d+\.\d+) ([-+]?\d+\.\d+)")
STATES = ["?", "INIT", "DAMP", "SAFE", "ASSIST", "STAND", "WALK"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--since")
    a = ap.parse_args()
    S = Path(a.session)
    P = np.array([list(map(float, l.split(","))) for l in open(S / "pose.csv").read().split("\n")[1:] if l.count(",") == 5])
    ev, cmds = [], []
    for ln in open(S / "deploy.log", errors="replace"):
        m = LN.search(ln)
        if not m:
            continue
        t, txt = float(m.group(1)), m.group(2)
        if " -> " in txt:
            ev.append((t, txt))
        c = CMD.match(txt)
        if c:
            cmds.append((t, STATES.index(c.group(1)) if c.group(1) in STATES else 0, *map(float, c.group(2, 3, 4))))
    cmds = np.array(cmds)
    starts = [t for t, x in ev if x.startswith("ASSIST -> STAND")]
    ends = [t for t, x in ev if "-> INIT (reset)" in x]
    floor, ts = L.Floor(), L.tiles()
    import json
    live = [json.load(open(f)) for f in L.TRAILS.glob("*.json")]
    live = [(m["start"], m["end"]) for m in live if m.get("source") == "live"]
    for t0 in starts:
        t1 = min([e for e in ends if e > t0], default=P[-1, 0])
        open_ = bool(t1 == P[-1, 0])
        tid = L.trail_id(t0)
        if a.since and L.pacific(t0).strftime("%H:%M") < a.since:
            continue
        if any(s0 - 2 <= t0 <= e0 or t0 - 2 <= s0 <= t1 for s0, e0 in live):
            print(tid, "covered by a live (full-state) trail, skipped")
            continue
        sel = (P[:, 0] >= t0) & (P[:, 0] < t1)
        if sel.sum() < 10:
            continue
        p = P[sel]
        t = p[:, 0]
        # cut the sample right after the bridge's reset (sim time back to 0)
        root = np.concatenate([p[:, 2:5], L.yaw_quat(p[:, 5])], 1)
        ci = np.clip(np.searchsorted(cmds[:, 0], t) - 1, 0, len(cmds) - 1)
        arr = dict(t=t, sim_t=p[:, 1], root=root, jnames=np.array([], str), q=np.zeros((len(t), 0), np.float32),
                   dq=np.zeros((len(t), 0), np.float32), imu=np.full((len(t), 7), np.nan, np.float32),
                   state=cmds[ci, 1].astype(np.int8), state_names=np.array(STATES), cmd=cmds[ci, 2:5].astype(np.float32),
                   pad_t=np.zeros(0), pad=np.zeros((0, 9), np.float32), depth_t=np.zeros(0), depth=np.zeros((0, 45, 80), np.float16),
                   events=np.array(["%.3f %s" % e for e in ev if t0 - 1 <= e[0] <= t1 + 1]))
        meta = L.analyse(t, root, events=ev, floor=floor, ts=ts, quat_real=False)
        meta.update(source="recovered", open=open_, pose_only=True, samples=len(t), session=str(S),
                    events=["%s %s" % (L.pacific(e[0]).strftime("%H:%M:%S"), e[1]) for e in ev if t0 - 1 <= e[0] <= t1 + 1])
        L.save(tid, arr, meta)
        print(tid, "%.0f s" % meta["duration"], " > ".join(meta["families"]), "FELL %s" % meta.get("fall_why") if meta["fell"] else "")
    print("\n".join(L.write_index()[2:]))


if __name__ == "__main__":
    main()
