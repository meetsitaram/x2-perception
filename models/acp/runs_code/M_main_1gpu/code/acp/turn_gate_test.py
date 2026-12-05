"""Unit tests of the turn gate (acp/turn_gate.py) and of the env's advance rule as patched (replica of env.py's lines, CPU, no sim).
python -m acp.turn_gate_test  -> prints OK turn_gate_test"""
import math
import os

os.environ["ACP_TURN_GATE"] = "1"
import importlib

import torch

from acp import turn_gate as TG
importlib.reload(TG)

STATION_STEPS, GOAL_R3 = 50, 0.2


def run(err_deg, steps, station=True, last=False, inside=True, tmax_s=8.0, gate=True, out_after=None):
    """Simulate one env standing in a waypoint's disc with a constant heading error; returns (advanced at step, timed out at step)."""
    gm = torch.tensor([True]); st = torch.tensor([station]); la = torch.tensor([last]); ins0 = torch.tensor([inside])
    g_stand = torch.zeros(1, dtype=torch.long); g_tst = torch.zeros(1, dtype=torch.long)
    target, psi = torch.tensor([0.5]), torch.tensor([0.5 - math.radians(err_deg)])
    for k in range(steps):
        ins = ins0.clone() if out_after is None or k < out_after else torch.tensor([False])
        tst = TG.turn_station(gm, st, la) if gate else torch.zeros_like(gm)
        hok = TG.heading_ok(target, psi)
        tmo = torch.zeros_like(gm)
        if gate:
            g_tst, tmo = TG.timer(g_tst, gm, tst, ins, int(round(tmax_s * STATION_STEPS)))
            ins = TG.hold_inside(ins, tst, hok)
        g_stand = torch.where(gm & ins, g_stand + 1, torch.zeros_like(g_stand))
        held = g_stand >= STATION_STEPS
        if la.item():
            if bool((gm & held).item()):
                return ("reached", k + 1)
            continue
        nxt = gm & ~la & ins & (~st | held)
        if bool(nxt.item()):
            return ("advanced", k + 1)
        if bool((tmo & ~nxt).item()):
            return ("timeout", k + 1)
    return ("none", steps)


def main():
    assert run(10, 1000) == ("advanced", 50), run(10, 1000)              # pass at 10 deg: 1 s hold
    assert run(30, 399)[0] == "none", run(30, 399)                       # hold at 30 deg: no advance
    assert run(30, 1000) == ("timeout", 400), run(30, 1000)              # time-out after 8 s in the disc
    assert run(30, 1000, gate=False) == ("advanced", 50)                 # the old rule: advances at 30 deg (the bug)
    assert run(-14, 1000) == ("advanced", 50) and run(-16, 399)[0] == "none"   # gate +-15 deg both sides
    assert run(90, 1000, station=False) == ("advanced", 1)               # pass-through: unchanged (entering the disc)
    assert run(90, 1000, station=True, last=True) == ("reached", 50)     # final waypoint: unchanged, no heading, no time-out
    assert run(30, 1000, inside=False) == ("none", 1000)                 # never in the disc: no hold, no time-out
    assert run(30, 1000, out_after=10) == ("timeout", 400)               # entered then stepped out: the clock keeps running
    # pay gate: 0 at a turn station outside the gate, 1 inside it and everywhere else
    gm = torch.tensor([True] * 4); st = torch.tensor([True, True, False, True]); la = torch.tensor([False, False, False, True])
    tst = TG.turn_station(gm, st, la); hok = torch.tensor([False, True, False, False])
    assert TG.pay_gate(tst, hok).tolist() == [0.0, 1.0, 1.0, 1.0]
    # gamepad phases keep their own rule
    assert TG.turn_station(gm, st, la, torch.tensor([True, False, False, False])).tolist() == [False, True, False, False]
    # wrap: 349 deg target vs 5 deg heading = 16 deg apart (outside), 355 vs 5 = 10 (inside)
    assert not bool(TG.heading_ok(torch.tensor([math.radians(349)]), torch.tensor([math.radians(5.0)])).item())
    assert bool(TG.heading_ok(torch.tensor([math.radians(355)]), torch.tensor([math.radians(5.0)])).item())
    print("OK turn_gate_test")


if __name__ == "__main__":
    main()
