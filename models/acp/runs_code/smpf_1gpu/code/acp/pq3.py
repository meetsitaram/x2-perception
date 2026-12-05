"""pqv3 (2026-12-01, user GO 23:18 UTC): per-foothold outcome weights for the planner, stance band, swing clearance over obstacle tops,
bump multiplier, metrics. Every switch defaults off; all off = code_pqv2 behaviour.

  ACP_PQ3_FHW=1        (1) per-foothold outcome weight in the planner loss (planner.label_weights via Recorder.flush): a crossing of a
                       4x4 / log / block face (zones toe crossing, graded at the landing touchdown) or a settled stair landing is BAD or
                       CLEAN; the footholds it grades get W_BAD / W_GOOD on their planner targets (x the existing EV_W near-event factor):
                       the crossing foot's own pre-crossing foothold (its last touchdown before the lift-off: the stance before the
                       obstacle), its landing, and the other foot's last touchdown before the landing (stance during the swing).
                       BAD crossing = strike / graze / trip in that swing, face contact in stance before the lift-off (toe on the face),
                       toe or heel clearance over the top < CLEAR_BAD, swing brush, landing on the top, or a giant step at the landing
                       (feet apart along the walking direction > GIANT_M). Stairs DOWN bad = sole support on the landing tread < SUP_DOWN
                       (0.75; user 2026-12-01: an edge landing is unsafe on the real robot even when sim does not punish it), heel tip
                       within 3 cm of the nosing or past it, or a nosing contact in that swing; UP bad = sole support on the tread < 80 % (heel tip more than 20 % of the foot off the back edge) or a strike
                       / graze / trip in that swing. NOT toe distance to the next riser (X2 foot 0.22 m vs treads 0.24-0.25 m).
  ACP_PQ3_BAND=1       (2) walk score v2 stance fault = toe-to-face at lift-off < BAND_M (5 cm; was < 15 cm). The far side is the giant-step
                       rule (pool.step_lengths, ACP_PQ_GIANT_M; flags_pqv3 sets 0.55 m, see GIANT_M below).
  ACP_PQ3_CLEAR=1      (3) tracker reward "swing_clear" (approach-term event, weight CLEAR_W per crossing): the sole's clearance over the
                       face top at the toe crossing, min(clearance / 0.04, 1), 0 at <= 0; latched once per swing and PAID only at a
                       landing past the face line that is not on the top (a toe waved over the edge and brought back earns nothing;
                       standing, stepping in place and high steps on flat ground never cross a face). Ramped 0 -> 1 over CLEAR_RAMP its
                       from ACP_PQ3_IT0.
  ACP_PQ3_BUMP=<x>     (4) multiplier on face_contact_any_phase and strike penalty weights (default 1.0 = off; user: "keep it off").
  metrics (5) are logged whenever ACP_PQ3_FHW=1 or ACP_PQ3_LOG=1: planner weight by planned toe-gap bin, grade shares, clearance and
                       step length per crossing, stairs up unsafe (fixed rule).
"""
from __future__ import annotations

import os

import torch

FHW = os.environ.get("ACP_PQ3_FHW", "0") == "1"
BAND = os.environ.get("ACP_PQ3_BAND", "0") == "1"
CLEAR = os.environ.get("ACP_PQ3_CLEAR", "0") == "1"
BUMP = float(os.environ.get("ACP_PQ3_BUMP", "1.0"))
LOG = FHW or os.environ.get("ACP_PQ3_LOG", "0") == "1"
EV_ON = FHW or LOG or CLEAR                     # zones computes the per-crossing grades
W_BAD = float(os.environ.get("ACP_PQ3_W_BAD", "0.1"))
W_GOOD = float(os.environ.get("ACP_PQ3_W_GOOD", "2.0"))
# smpf r2 (2026-12-02, user): "stance" = only toe on the face before lift-off, strike / graze / trip in the swing and the giant step give a
# crossing W_BAD; clearance < CLEAR_BAD, swing brush and landing on the top are graded BAD with grade code 3 (weight W_GOOD, logged as bad).
# "all" (default) = every BAD clause gives W_BAD (pqv3 behaviour; code 3 never occurs). Stairs always W_BAD when bad.
W0_CLAUSES = os.environ.get("ACP_PQ3_W0_CLAUSES", "all")
STANCE_W0 = W0_CLAUSES == "stance"
# smpf r4 (2026-12-02, user yes): reference / harvest walks graded too (env.zones_ref, grades only; acp/env.py POOL block)
REF_MARKS = os.environ.get("ACP_PQ3_REF_MARKS", "0") == "1"
# smpf r4 (user: "the previous step landing at that spot needs to be improved as well"): lift-off toe-to-face < BAND_M -> BAD, weight 0
CLOSE_W0 = os.environ.get("ACP_PQ3_CLOSE_W0", "0") == "1"
SRC_NAMES = ("goal", "harvest", "ref")                   # source of a recorded walk (Recorder.src_tbl: 0 goal, 1 harvest, 2 other)
ARCH = [0.0, 0.0]                                       # archive planner samples: occupied targets at weight 0, occupied targets
BAND_M = float(os.environ.get("ACP_PQ3_BAND_M", "0.05"))
CLEAR_BAD = float(os.environ.get("ACP_PQ3_CLEAR_BAD", "0.03"))
# giant step at a crossing landing: feet apart along the walking direction. A clean crossing of a 9 cm beam with the toe 7 cm before the
# face and the heel landing 5 cm past it already has the ankles ~0.43 m apart (ankle 0.07 m in front of the heel, foot 0.22 m), so the
# v2 limit 0.40 m flags normal crossings; 0.55 m = a stance 15-20 cm back (the top of the "fine" band), 0.92 X2 leg lengths (hip-ankle 0.60)
GIANT_M = float(os.environ.get("ACP_PQ3_GIANT_M", "0.55"))
CLEAR_W = float(os.environ.get("ACP_PQ3_CLEAR_W", "10.0"))
CLEAR_FULL = float(os.environ.get("ACP_PQ3_CLEAR_FULL", "0.04"))
CLEAR_RAMP = float(os.environ.get("ACP_PQ3_CLEAR_RAMP", "250"))
IT0 = int(os.environ.get("ACP_PQ3_IT0", "0"))
UP_SUPPORT = float(os.environ.get("ACP_PQ3_UP_SUPPORT", "0.8"))
SUP_DOWN = float(os.environ.get("ACP_PQ3_SUP_DOWN", "0.75"))     # stairs down: sole support on the landing tread below this = bad
BINS = (0.0, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20)          # planned toe gap bins (m): 0-2, 2-4, 4-7, 7-10, 10-15, 15-20, 20+ cm
BIN_NAMES = ("0_2", "2_4", "4_7", "7_10", "10_15", "15_20", "20p")
KIND_NAMES = ("cross", "down", "up", "riser")          # riser = a toe crossing of a stair riser (graded by strikes / trips)
EV_W = 0.25                                     # = pool.EV_W (target near a contact event)
R_CLEAR = 1.0                                   # ramp factor of swing_clear, set by train.py every iteration (set_it)


def close_latch(prev, rs, ct, df_lift):
    """smpf r4 (ACP_PQ3_CLOSE_W0): per-swing latch, reset at the lift-off (rs): set once the toe crosses a face (ct) in a swing whose
    lift-off toe-to-face (df_lift, zones.df_lift_a) was under BAND_M. All (n, 2) tensors; returns the new latch."""
    return (prev & ~rs) | (ct & (df_lift < BAND_M))


def set_it(it):
    global R_CLEAR
    R_CLEAR = 1.0 if CLEAR_RAMP <= 0 else min(1.0, max(0.0, (it - IT0) / CLEAR_RAMP))
    return R_CLEAR


def clear_value(margin):
    """(..) sole clearance over the face top (m) -> [0, 1]: 0 at <= 0, full at >= CLEAR_FULL."""
    return (margin / CLEAR_FULL).clamp(0.0, 1.0)


def gap_bin(g):
    """planned toe gap (m) -> bin index 0..6 (negative gaps go to bin 0)."""
    b = torch.zeros_like(g, dtype=torch.long)
    for k, lo in enumerate(BINS[1:], 1):
        b = torch.where(g >= lo, torch.full_like(b, k), b)
    return b


def onset_weights(c, valid, ev, gap, kind, every=2):
    """Per-onset outcome weights from per-step grade events.
    c (T, N, NB) bool contacts (feet = bodies 0, 1), valid (T, N); ev (T, N, 2) int8 grade event of foot f at recorder step t (0 none,
    1 bad, 2 clean, 3 bad but weight kept (ACP_PQ3_W0_CLAUSES=stance); the touchdown it grades is seen as the contact onset at t + 1), gap (T, N, 2) planned toe gap of that crossing's
    pre-crossing foothold (m, inf = none), kind (T, N, 2) int8 (0 crossing, 1 stair down, 2 stair up).
    Returns ow (T, N, NB) (1 where nothing graded; the smallest weight wins when two events grade one onset) and a list of per-event
    tuples for the metrics: (pre-crossing onset index (or -1), env, foot, grade, gap, kind)."""
    from acp.planner import MIN_SEG, NB
    T, N = valid.shape
    dev = c.device
    cf = (c & valid.unsqueeze(-1)).float()
    cs = torch.cat((torch.zeros(1, N, NB, device=dev), cf.cumsum(0)), 0)
    run = torch.zeros(T, N, NB, device=dev)
    run[: T - MIN_SEG + 1] = cs[MIN_SEG:] - cs[: T - MIN_SEG + 1]
    onset = torch.zeros(T, N, NB, dtype=torch.bool, device=dev)
    onset[1:] = c[1:] & ~c[:-1] & (run[1:] >= MIN_SEG) & valid[1:].unsqueeze(-1)
    tt = torch.arange(T, device=dev).view(T, 1, 1)
    last = torch.where(onset[..., :2], tt, torch.full_like(tt, -1).expand(T, N, 2)).cummax(0).values      # last onset <= t
    excl = torch.cat((torch.full((1, N, 2), -1, dtype=torch.long, device=dev), last[:-1]), 0)              # last onset < t
    ow = torch.full((T, N, NB), float("inf"), device=dev)
    t_, e_, f_ = ((ev > 0) & valid.unsqueeze(-1)).nonzero(as_tuple=True)
    out = None
    if len(t_):
        g_ = ev[t_, e_, f_].long()
        w_ = torch.where(g_ == 1, torch.full(g_.shape, W_BAD, device=dev), torch.full(g_.shape, W_GOOD, device=dev))
        te = (t_ + 1).clamp(max=T - 1)
        land = last[te, e_, f_]                                     # the graded touchdown (landing)
        pre = torch.where(land >= 0, excl[land.clamp(min=0), e_, f_], torch.full_like(land, -1))   # its previous foothold
        oth = last[te, e_, 1 - f_]                                  # the other foot's last touchdown (stance during the swing)
        kd = kind[t_, e_, f_].long()
        flat = ow.view(-1)
        for idx, ff in ((land, f_), (pre, f_), (oth, 1 - f_)):
            ok = idx >= 0
            lin = (idx.clamp(min=0) * N + e_) * NB + ff
            flat.scatter_reduce_(0, lin[ok], w_[ok], reduce="amin")
        pre_x = torch.where(kd == 0, pre, land)                     # crossings: the stance before the obstacle; stairs: the landing
        g_ = torch.where(g_ == 3, torch.ones_like(g_), g_)              # metrics: code 3 counts as BAD (weight already W_GOOD above)
        out = (pre_x, e_, f_, g_, gap[t_, e_, f_].float(), kd)
    ow = torch.where(torch.isinf(ow), torch.ones_like(ow), ow)
    return ow, onset, out


class Log:
    """Per-rank sums since process start (as pool/*): planner weight by planned toe-gap bin for the crossings' pre-crossing footholds,
    grade counts by kind, clearance and step length at crossings (recent values for p10 / p50)."""

    def __init__(self):
        self.s = {}
        self.clear, self.step = [], []

    def add(self, k, v):
        self.s[k] = self.s.get(k, 0.0) + float(v)

    def events(self, out, ow, onset_ev):
        if out is None:
            return
        pre, e, f, g, gap, kd = out
        for k, nm in enumerate(KIND_NAMES):
            m = kd == k
            self.add(f"n_{nm}", m.sum()); self.add(f"bad_{nm}", (m & (g == 1)).sum())
        m = (kd == 0) & (pre >= 0) & torch.isfinite(gap)
        if bool(m.any()):
            p_, e_, f_ = pre[m], e[m], f[m]
            w = ow[p_, e_, f_] * torch.where(onset_ev[p_, e_], EV_W, 1.0)      # the weight label_weights gives that target
            b = gap_bin(gap[m])
            for k, nm in enumerate(BIN_NAMES):
                mk = b == k
                self.add(f"bin_n_{nm}", mk.sum()); self.add(f"bin_w_{nm}", (w * mk).sum()); self.add(f"bin_bad_{nm}", ((g[m] == 1) & mk).sum())
                self.add(f"bin_w0_{nm}", ((w == 0) & mk).sum())             # smpf r2: crossings whose stance target gets weight 0

    def values(self, clear, step):
        self.clear = (self.clear + clear.tolist())[-20000:]
        self.step = (self.step + step.tolist())[-20000:]

    def rows(self):
        r = {}
        for nm in KIND_NAMES:
            n = self.s.get(f"n_{nm}", 0.0)
            if n > 0:
                r[f"pq3/{nm}_graded"] = int(n); r[f"pq3/{nm}_bad_share"] = round(self.s.get(f"bad_{nm}", 0.0) / n, 4)
        for nm in BIN_NAMES:
            n = self.s.get(f"bin_n_{nm}", 0.0)
            if n > 0:
                r[f"pq3/w_bin_{nm}"] = round(self.s[f"bin_w_{nm}"] / n, 4)
                r[f"pq3/n_bin_{nm}"] = int(n)
                r[f"pq3/bad_bin_{nm}"] = round(self.s[f"bin_bad_{nm}"] / n, 4)
                r[f"pq3/w0_bin_{nm}"] = round(self.s.get(f"bin_w0_{nm}", 0.0) / n, 4)
        for nm in SRC_NAMES:                                # smpf r4: per source
            n_ = self.s.get(f"tgt_n_{nm}", 0.0)
            if n_ > 0:
                r[f"pq3/tgt_n_{nm}"] = int(n_); r[f"pq3/tgt_w0_share_{nm}"] = round(self.s.get(f"tgt_w0_{nm}", 0.0) / n_, 4)
        if ARCH[1] > 0:
            r["pq3/tgt_n_archive"] = int(ARCH[1]); r["pq3/tgt_w0_share_archive"] = round(ARCH[0] / ARCH[1], 4)
        n = self.s.get("tgt_n", 0.0)                       # smpf (2026-12-02): share of occupied planner targets at weight 0
        if n > 0:
            r["pq3/tgt_n"] = int(n); r["pq3/tgt_w0_share"] = round(self.s.get("tgt_w0", 0.0) / n, 4)
        if self.clear:
            q = torch.tensor(self.clear).quantile(torch.tensor([0.1, 0.5]))
            r["pq3/clear_p10"], r["pq3/clear_p50"] = round(float(q[0]), 4), round(float(q[1]), 4)
        if self.step:
            q = torch.tensor(self.step).quantile(torch.tensor([0.5, 0.9]))
            r["pq3/cross_step_p50"], r["pq3/cross_step_p90"] = round(float(q[0]), 4), round(float(q[1]), 4)
        return r


def down_unsafe(heel, foot_len, nose=None):
    """Stairs DOWN landing grade (user 2026-12-01): heel = heel tip to the nosing along the walking direction (m, positive = behind it),
    foot_len = sole length along that direction; support on the tread = clamp(heel / foot_len, 0, 1). Bad if support < SUP_DOWN, or the heel
    tip is within 3 cm of the nosing (or past it), or nose (bool, a nosing contact in that swing) is set."""
    sup = (heel / foot_len).clamp(0.0, 1.0)
    bad = (sup < SUP_DOWN) | (heel < 0.03)
    return bad if nose is None else bad | nose
