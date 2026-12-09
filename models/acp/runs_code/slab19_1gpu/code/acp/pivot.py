"""slab19WP (2026-12-07): pivot foot for turns in place. Kit README "slab19WP".

User (2026-12-07): "encourage the foot that has most visibility from depth cam view ... in place turn left - encourage left foot to stay in
place and turn the right foot as it can see more. Similar for right turn". Correction the same morning: "The foot that stays in place can
still make small steps so it doesn't skate as it won't do good in real world".

So, while the robot is commanded to turn in place (env.py's TURN_LOOK `turning`: goal env inside the station disc with a heading error
over TURN_ON, or a pad turn phase), with the turn side from the commanded yaw (heading error sign; pad: sign of its commanded yaw b):
  pivot_land   (event, W_LAND per landing) the turn-side (inner) foot may lift and re-place in small steps, but each of its landings is
               charged by its sole centre's distance from where that foot stood when the turn began (the anchor):
               clamp((d - D0) / (D1 - D0), 0, 1), D0 6 cm, D1 16 cm. Lift-off itself is free. The outer foot is not charged for landings:
               it makes the big steps.
  pivot_skate  (per second, W_SKATE per foot) either foot loaded (in contact this step and the last) while its sole twists or slides:
               edge speed = sole-centre speed + LEVER x |yaw rate| (LEVER 8 cm, a sole twisting about its centre),
               cost clamp((edge - S0) / S1, 0, 1), S0 3 cm/s, S1 10 cm/s. No reward for rotating on a loaded sole.
  pivot_on / pivot_lift_in / pivot_lift_out (weight 0): logs (share of goal steps in a judged turn, lift-offs of the inner / outer foot).
Scope: goal envs of FAMS (default: the wedge families, wedge_turn, turn180, flat_turns), or any family with the inner foot inside a NIST
wedge window (ACP_WEDGE_WIN, as wedge19). A turn bout starts when `turning` becomes true and ends when it is false (anchor cleared).
Measured on D 36,000's NIST r3 eval turns (wedges_D/pivot_probe.py): see the kit README.
All flags off (ACP_PIVOT unset) = no tensors, no terms: slab19W's behaviour.
"""
import os

import torch

_e = lambda k, d: float(os.environ.get(k, "") or d)   # noqa: E731
ON = os.environ.get("ACP_PIVOT", "0") == "1"
W_LAND = _e("ACP_PIVOT_W", 0.0)                  # per inner-foot landing at full cost
W_SKATE = _e("ACP_PIVOT_W_SKATE", 0.0)           # per second per foot at full cost
D0, D1 = _e("ACP_PIVOT_D0", 0.06), _e("ACP_PIVOT_D1", 0.16)
S0, S1, LEVER = _e("ACP_PIVOT_S0", 0.03), _e("ACP_PIVOT_S1", 0.10), 0.08
DT = 0.02
FAMS = [x for x in os.environ.get("ACP_PIVOT_FAMS", "ext_wedge_field,ext_rs_wedges,ext_wedges,wedge_turn,turn180,flat_turns").split(",") if x]
SOLE_C = (0.038, 0.0, -0.073)                    # sole centre in the ankle_roll frame (fh_log: (TOE_X + HEEL_X) / 2, SOLE_Z)


def _boxes(k):
    v = os.environ.get(k, "")
    return [tuple(float(a) for a in b.split(",")) for b in v.split(";") if b.strip()]


WIN = _boxes("ACP_WEDGE_WIN")


def terms():
    """{term: G weight}; pivot_land is an event term (env.py divides it by DT so one event costs W_LAND)."""
    return dict(pivot_land=-W_LAND, pivot_skate=-W_SKATE, pivot_on=0.0, pivot_lift_in=0.0, pivot_lift_out=0.0)


EVENT_TERMS = ("pivot_land",)


def inner_side(err, pad_turn=None, pad_b=None):
    """0 = left foot inner (left turn: heading error > 0, i.e. commanded yaw counter-clockwise), 1 = right."""
    side = torch.where(err > 0, 0, 1)
    if pad_turn is not None:
        side = torch.where(pad_turn & (pad_b != 0), torch.where(pad_b > 0, 0, 1), side)
    return side


def land_cost(d):
    return ((d - D0) / (D1 - D0)).clamp(0.0, 1.0)


def skate_cost(v_xy, yaw_rate):
    return ((v_xy + LEVER * yaw_rate.abs() - S0) / S1).clamp(0.0, 1.0)


def _yaw(R):
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])


def _inbox(x, y, boxes):
    m = torch.zeros_like(x, dtype=torch.bool)
    for (x0, x1, y0, y1) in boxes:
        m = m | ((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    return m


class PivotQ:
    def __init__(self, N, dev, families):
        self.dev = dev
        self.sc = torch.tensor(SOLE_C, device=dev)
        self.fam_ok = torch.tensor([f in FAMS for f in families] or [False], device=dev)
        self.anchor = torch.zeros(N, 2, device=dev)      # inner foot sole centre at the turn start
        self.side = torch.zeros(N, dtype=torch.long, device=dev)
        self.on = torch.zeros(N, dtype=torch.bool, device=dev)
        self.prev_c = torch.zeros(N, 2, 2, device=dev)   # sole centre xy last step
        self.prev_y = torch.zeros(N, 2, device=dev)
        self.pv = torch.zeros(N, dtype=torch.bool, device=dev)

    def reset(self, ids):
        self.on[ids] = False
        self.pv[ids] = False

    def step(self, tg, turning, side_now, fam, P9, Rb9, contact, c_prev):
        """turning (N,) bool; side_now (N,) 0/1; fam (N,) goal family index; P9 (N, >=2, 3) / Rb9 (N, >=2, 3, 3) ankle_roll frames (left,
        right); contact, c_prev (N, 2) bool. Writes tg[pivot_*]."""
        P, R = P9[:, :2], Rb9[:, :2]
        C = P + torch.einsum("nfij,j->nfi", R, self.sc)                   # (N, 2, 3) sole centres
        yw = _yaw(R)                                                        # (N, 2)
        start = turning & ~self.on
        self.side = torch.where(start, side_now, self.side)
        ar = torch.arange(len(turning), device=self.dev)
        ci = C[ar, self.side, :2]                                           # inner sole centre now
        self.anchor = torch.where(start.unsqueeze(-1), ci, self.anchor)
        scope = self.fam_ok[fam.clamp(0, len(self.fam_ok) - 1)] & (fam >= 0)
        if WIN:
            scope = scope | _inbox(ci[:, 0], ci[:, 1], WIN)
        act = turning & scope
        # landings of the inner foot
        td = contact & ~c_prev
        td_in = td[ar, self.side]
        d = (ci - self.anchor).norm(dim=-1)
        tg["pivot_land"] = land_cost(d) * (td_in & act).float()
        # skate: loaded now and last step, both feet
        ok = act & self.pv & self.on
        v = (C[..., :2] - self.prev_c).norm(dim=-1) / DT
        wz = torch.remainder(yw - self.prev_y + torch.pi, 2 * torch.pi) - torch.pi
        loaded = contact & c_prev
        tg["pivot_skate"] = (skate_cost(v, wz / DT) * loaded.float()).sum(-1) * ok.float()
        lift = ~contact & c_prev
        tg["pivot_on"] = act.float()
        tg["pivot_lift_in"] = (lift[ar, self.side] & act).float()
        tg["pivot_lift_out"] = (lift[ar, 1 - self.side] & act).float()
        self.on = turning
        self.prev_c = C[..., :2].detach()
        self.prev_y = yw.detach()
        self.pv = torch.ones_like(self.pv)
