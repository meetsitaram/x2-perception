"""Turn gate for goal stations (2026-12-03, user: "Stalling bugs needs to be fixed to see further progress").

Bug (docs/findings/C_TURNS_STANDING_33000.md): a training station advanced after 1 s inside the 0.2 m disc with no heading check, so
standing still for 1 s advanced an in-place turn station and the policy never learned to finish the turn; the eval (eval/harness.py
_progress, heading_tol_deg 20) counts a turn station only when faced, and a robot that never faces it stalls (a failure).

With ACP_TURN_GATE=1 (default off), at a turn station (a non-final station waypoint with its target heading, not a gamepad phase):
  1. the 1 s station hold counts only while inside the disc AND within ACP_TURN_GATE_DEG (default 15, eval 20) of the heading;
  2. the at-station pay (move2goal's in-disc part and standatgoal) is paid only while within the gate;
  3. after ACP_TURN_GATE_TMAX s (default 8) since first entering the disc of the same station without advancing, the episode ends as a failure
     (termination, no success, not counted as a fall), as the eval ends a trial that never faces the station as "stalled".
Pass-through waypoints and the final waypoint are unchanged.
"""
from __future__ import annotations

import math
import os

import torch

ON = os.environ.get("ACP_TURN_GATE", "0") == "1"
RAD = math.radians(float(os.environ.get("ACP_TURN_GATE_DEG", "15")))
TMAX_S = float(os.environ.get("ACP_TURN_GATE_TMAX", "8"))


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def turn_station(gm, station, last, pad_active=None):
    """Goal envs whose current waypoint is a non-final station (has a target heading); gamepad phases keep their own rules."""
    t = gm & station & ~last
    if pad_active is not None:
        t = t & ~pad_active
    return t


def heading_ok(target, psi, rad=RAD):
    return wrap(target - psi).abs() < rad


def pay_gate(tst, hok):
    """Multiplier (0 / 1) of the at-station pay: 0 at a turn station while the heading is outside the gate, else 1."""
    return (~tst | hok).float()


def hold_inside(inside, tst, hok):
    """'inside' as the station hold sees it: at a turn station also faced."""
    return inside & (~tst | hok)


def timer(g_tst, gm, tst, inside, tmax_steps):
    """Steps since the robot first entered the disc of the current turn station (it keeps counting outside the disc, so stepping out
    and back in does not reset it; reset on advance / episode reset by the env). Returns (g_tst, time-out mask)."""
    g = torch.where(gm & tst & (inside | (g_tst > 0)), g_tst + 1, g_tst)
    return g, gm & tst & (g >= tmax_steps)
