"""Phase 2 (slab19P2, 2026-12-07): the planner trains again, on the tracker's rule-passing landings; the foothold cleanup stays between
planner and tracker and is measured (user, 2026-12-06):
  "unfreeze and train planner first";
  "keep the cleaner in the middle so tracker does better walks and then those clean contact steps taken by the tracker go back to the
   planner and planner uses those good steps in its next planning. so slowly the role of cleaner should diminish";
  "start at 100% cleaned and let those good steps be handed over to the planner. the very next plan it will use these good steps";
  metric: "how close the planner proposed contact points are to the cleaned ones we send downstream - this curve should slowly go down".

Everything is behind ACP_P2=1; unset, nothing here runs and the code is the slab19E code (flags-off hash parity).

1. Labels (ACP_P2_LABEL, default 1 with ACP_P2): the planner's hindsight targets are the tracker's executed footholds (Eq. 2, as before);
   a FOOT landing that breaks a rule gets planner-target weight 0 (dropped, not down-weighted: the occupancy BCE still sees the contact,
   the affordance cross-entropy does not learn the spot). Graded once per landing, LS_SETTLE (5) control steps after the touchdown, in
   slab19.SlabQ (privileged terrain truth, never an input):
     ts       top support < ACP_SLAB_TOPSUP_HI (0.75) on a raised top / tread (overhang excluded on open risers: ACP_SLAB_OPEN_FAMS),
              families ACP_SLAB_TOPSUP_FAMS + ACP_SLAB_OPEN_FAMS (not the 4x4s: an 8.9 cm top cannot hold 75 % of the sole)
     nose     toe tip past the next tread's nose (nose_past > ACP_P2_NOSE_TOL, default 0.0 m) on ACP_SLAB_OPEN_FAMS
     heel     step-down landing (below the lift-off level, an edge found at lift-off) with the heel rear not past the edge line
              (< ACP_P2_HEEL_TOL, default 0.0 m)
     contact  a face / lip contact of that foot in that swing (zones strike / graze, training size, lift-off to the grade)
   "Unsafe" landings and bad crossings keep their existing weight-0 rule (pq3: ACP_PQ3_FHW=1, ACP_PQ3_W_BAD=0); the two are combined by
   the minimum. The recorder keeps the grade per foot and step; Recorder.flush maps each bad grade to the contact onset it judges (the last
   onset of that foot at most SETTLE_MAX steps before) and zeroes that target's weight (p2_onset_w).
2. Metric (every iteration, per goal family and per group): distance (xy, cm) between the planner's foot target and the cleaned target
   sent to the tracker (p50 / p90 over every control step of the cleanup envs), share moved, share where the cleanup found nothing.
3. Fade (ACP_P2_FADE, default 0 = log only): a family whose p90 stays below ACP_P2_FADE_P90 (0.02 m) for ACP_P2_FADE_N (200) iterations
   in a row lowers its cleaned share by ACP_P2_FADE_STEP (0.1), the rest going to the raw planner. With the fade off the readiness count
   is logged and the share stays 1.0.
"""
from __future__ import annotations

import os

import torch

ON = os.environ.get("ACP_P2", "0") == "1"
LABEL = ON and os.environ.get("ACP_P2_LABEL", "1") == "1"
NOSE_TOL = float(os.environ.get("ACP_P2_NOSE_TOL", "") or 0.0)
HEEL_TOL = float(os.environ.get("ACP_P2_HEEL_TOL", "") or 0.0)
SETTLE_MAX = 8                                   # control steps: a grade judges the foot's last contact onset at most this far back
FADE = ON and os.environ.get("ACP_P2_FADE", "0") == "1"
FADE_P90 = float(os.environ.get("ACP_P2_FADE_P90", "") or 0.02)
FADE_N = int(os.environ.get("ACP_P2_FADE_N", "") or 200)
FADE_STEP = float(os.environ.get("ACP_P2_FADE_STEP", "") or 0.1)
DBIN, NBIN = 0.005, 61                           # distance histogram: 0.5 cm bins to 30 cm, the last bin = 30 cm or more
REASONS = ("ts", "nose", "heel", "contact") + (("over",) if (os.environ.get("ACP_STAIR_ALIGN", "0") == "1" and
                                                            os.environ.get("ACP_STAIR_OVER", "0") == "1") else ())   # slab19SA
REASONS = REASONS + (("dsup",) if (os.environ.get("ACP_SD_SUP", "0") == "1" and os.environ.get("ACP_SD_LABEL", "1") == "1") else ())   # slab19SD
COLS = ("n", "moved", "failed", "graded", "bad") + tuple("bad_" + r for r in REASONS)
H0 = len(COLS)
WIDTH = H0 + NBIN
CI = {k: i for i, k in enumerate(COLS)}
GROUPS = {"slab": ("slab19",), "block_stairs": ("slab19_stairs", "slab19_stairs_down"), "garage": ("garage_up", "garage_down"),
          "nist_stairs": ("nist_stairs",), "4x4": ("ext_single_beams", "ext_beam_fields")}


def new_acc(F, dev):
    return torch.zeros(max(F, 1), WIDTH, device=dev)


def add_dist(acc, fam, d, moved, failed):
    """acc (F, WIDTH); fam (n,) goal family index (>= 0); d (n,) m; moved / failed (n,) bool."""
    if len(fam) == 0:
        return
    one = torch.ones_like(d)
    acc[:, CI["n"]].index_add_(0, fam, one)
    acc[:, CI["moved"]].index_add_(0, fam, moved.float())
    acc[:, CI["failed"]].index_add_(0, fam, failed.float())
    b = (d / DBIN).floor().long().clamp(0, NBIN - 1) + H0
    acc.index_put_((fam, b), one, accumulate=True)


def add_grades(acc, fam, bad, why):
    """fam (k,), bad (k,) bool, why (k, len(REASONS)) bool."""
    if len(fam) == 0:
        return
    acc[:, CI["graded"]].index_add_(0, fam, torch.ones_like(bad, dtype=torch.float))
    acc[:, CI["bad"]].index_add_(0, fam, bad.float())
    for j, r in enumerate(REASONS):
        acc[:, CI["bad_" + r]].index_add_(0, fam, why[:, j].float())


def _q(h, q):
    """Quantile (m) from a histogram row (bin upper edge)."""
    n = float(h.sum())
    if n <= 0:
        return None
    c = torch.cumsum(h, 0) / n
    i = int((c >= q).nonzero()[0, 0]) if bool((c >= q).any()) else len(h) - 1
    return round((i + 1) * DBIN, 4)


def metrics(acc, fams, rec=None, fade=None):
    """acc (F, WIDTH), summed over the ranks. Returns {name: value} for metrics.jsonl: p2/<family|group|all>/{dist_p50, dist_p90 (m),
    moved, failed (shares), n, graded, bad_share, bad_<reason>_share}; rec (3,) recorder sums (grades in pushed walks, bad, bad matched
    to a planner target); fade: the Fade object (readiness / shares)."""
    out = {}
    rows = {f: acc[i:i + 1] for i, f in enumerate(fams) if i < acc.shape[0]}
    for g, fl in GROUPS.items():
        idx = [i for i, f in enumerate(fams) if f in fl and i < acc.shape[0]]
        if idx:
            rows["grp_" + g] = acc[idx]
    rows["all"] = acc
    for name, r in rows.items():
        s = r.sum(0)
        n, gr = float(s[CI["n"]]), float(s[CI["graded"]])
        if n <= 0 and gr <= 0:
            continue
        k = "p2/" + name + "/"
        if n > 0:
            out[k + "dist_p50"], out[k + "dist_p90"] = _q(s[H0:], 0.5), _q(s[H0:], 0.9)
            out[k + "moved"], out[k + "failed"], out[k + "n"] = round(float(s[CI["moved"]]) / n, 4), round(float(s[CI["failed"]]) / n, 4), int(n)
        if gr > 0:
            out[k + "graded"] = int(gr); out[k + "bad_share"] = round(float(s[CI["bad"]]) / gr, 4)
            for r_ in REASONS:
                out[k + "bad_" + r_ + "_share"] = round(float(s[CI["bad_" + r_]]) / gr, 4)
    if rec is not None:
        g_, b_, m_ = (float(x) for x in rec)
        out["p2/rec/graded"], out["p2/rec/bad"], out["p2/rec/bad_matched"] = int(g_), int(b_), int(m_)
    if fade is not None:
        out.update(fade.log(fams))
    return out


class Fade:
    """Per-family cleaned share (1.0 at the start) and readiness count (iterations in a row with p90 < FADE_P90). update() is called with
    the rank-summed acc, so every rank holds the same shares. With FADE off the shares never change (log only)."""

    def __init__(self, F, dev):
        self.share = torch.ones(max(F, 1), device=dev)
        self.ready = torch.zeros(max(F, 1), dtype=torch.long, device=dev)

    def update(self, acc):
        n = acc[:, CI["n"]]
        h = acc[:, H0:]
        c = torch.cumsum(h, 1) / n.clamp(min=1.0)[:, None]
        p90 = ((c < 0.9).sum(1) + 1).float() * DBIN
        ok = (n > 0) & (p90 < FADE_P90)
        self.ready = torch.where(ok, self.ready + 1, torch.zeros_like(self.ready))
        if FADE:
            step = self.ready >= FADE_N
            self.share = torch.where(step, (self.share - FADE_STEP).clamp(min=0.0), self.share)
            self.ready = torch.where(step, torch.zeros_like(self.ready), self.ready)

    def log(self, fams):
        r = {}
        for i, f in enumerate(fams):
            if i < len(self.share) and (self.share[i] < 1.0 or self.ready[i] > 0):
                r["p2/" + f + "/clean_share"] = round(float(self.share[i]), 3); r["p2/" + f + "/fade_ready_its"] = int(self.ready[i])
        r["p2/fade_on"] = int(FADE)
        return r


def p2_onset_w(c, valid, ev, every=2):
    """c (T, N, NB) bool contacts, valid (T, N), ev (T, N, 2) int8 grade of foot f at recorder step t (0 none, 1 bad, 2 clean; the
    landing it judges is the foot's last contact onset at or before t + 1, at most SETTLE_MAX steps back - same onset rule as
    planner.label_core). Returns ow (T, N, NB) float (0 at the onsets of bad landings, else 1) and (graded, bad, bad matched) counts."""
    from acp.planner import MIN_SEG, NB
    T, N = valid.shape
    dev = c.device
    ow = torch.ones(T, N, NB, device=dev)
    ev = ev * valid.unsqueeze(-1).to(ev.dtype)
    cnt = torch.stack((((ev > 0)).sum(), (ev == 1).sum(), torch.zeros((), dtype=torch.long, device=dev))).float()
    if not bool((ev == 1).any()):
        return ow, cnt
    cf = (c & valid.unsqueeze(-1)).float()
    cs = torch.cat((torch.zeros(1, N, NB, device=dev), cf.cumsum(0)), 0)
    run = torch.zeros(T, N, NB, device=dev)
    run[: T - MIN_SEG + 1] = cs[MIN_SEG:] - cs[: T - MIN_SEG + 1]
    onset = torch.zeros(T, N, NB, dtype=torch.bool, device=dev)
    onset[1:] = c[1:] & ~c[:-1] & (run[1:] >= MIN_SEG) & valid[1:].unsqueeze(-1)
    tt = torch.arange(T, device=dev).view(T, 1, 1)
    last = torch.where(onset[..., :2], tt, torch.full_like(tt, -1).expand(T, N, 2)).cummax(0).values
    t_, e_, f_ = (ev == 1).nonzero(as_tuple=True)
    te = (t_ + 1).clamp(max=T - 1)
    land = last[te, e_, f_]
    ok = (land >= 0) & (te - land <= SETTLE_MAX)
    if bool(ok.any()):
        ow[land[ok], e_[ok], f_[ok]] = 0.0
    cnt[2] = ok.sum().float()
    return ow, cnt
