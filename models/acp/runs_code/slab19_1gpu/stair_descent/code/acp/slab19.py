"""19 cm slab test (2026-12-05; docs/findings/SLAB_19CM_INVESTIGATION_20261205.md). Tracker-side quality terms and logs.

User, 2026-12-05: "right now style of walking is of least important.. remove the anchor, let the model lose.. we need those clean
contact points for the slab"; "learning just by a motion success is terrible.. we need quality metrics on top of it"; "the arc learning
is purely on the tracker side - for the same contact points that the planner gives, tracker has to learn to make a better and cleaner
step"; final rule (~10:30 pm PT): "we dont care what arc it does, but the toe has to be at a height above the step even before arriving
at the step".

Everything here is privileged geometry (zones.py rays over the terrain truth); nothing is observed by the actor, the planner or a
student. All default OFF: with ACP_SLAB unset the env, the reward and the metrics are unchanged (acp/slab19_test.py checks it).

Reward terms (goal environments, every family; G weights in reward units, see env.py):
  slab_gate   THE swing rule. While a swing foot's toe (collision front: zones' toe points minus FRONT_X when the blunt toe cap is
              on) is within GATE_D (0.10 m) in front of a rising face (rise >= GATE_RISE, 0.08 m) and not yet over its top, the toe
              must be at least top + GATE_H (0.10 m). Per step and foot: deficit = max(0, top + GATE_H - z_toe) / GATE_H (1 at a
              10 cm deficit), summed over the feet; G = -ACP_SLAB_W_GATE (per second at a 10 cm deficit). Planted feet are exempt.
  slab_face   face / lip contact events of a swing foot (zones.py strike + graze onsets, padded training ring and toe cap, one per
              onset, 5 steps refractory); event term, cost ACP_SLAB_W_FACE reward units per event.
  slab_sup    landing support (share of the sole grid over its ground, fh_log.support_share) under 0.75 (+1 more under 0.50), at
              touchdowns after a face crossing; cost ACP_SLAB_W_SUP per count. Weight 0 = logged only.
  slab_tdv    touchdown speed over 0.5 m/s stepping up / 0.8 m/s stepping down (m/s of excess); cost ACP_SLAB_W_TDV per m/s.
              Weight 0 = logged only.
  slab_restep re-steps (a foot put down again on the level it left, within 15 cm of a face, < 10 cm forward), step-backs (down a level
              with a face within 30 cm ahead) and trips (zones.py); cost ACP_SLAB_W_RESTEP per event. Weight 0 = logged only.
Logs per goal family and "all" (train.py "slab/*"): crossings, gate swings, gate deficit per crossing (cm, mean, p90, share with any
deficit), true-size face / lip hits per crossing, toe margin over the top at the face line (p10 / p50 cm), landing support (mean,
< 75 %, < 50 %), touchdown speed up / down (mean, share over the limit), re-steps, step-backs, trips, successes and clean successes
(no true face / lip hit, no landing under 75 %, no re-step / step-back) - the clean-walk label, logged only while the planner is frozen.
"""
from __future__ import annotations

import os

import torch
from acp import stair_align as _SA   # noqa: E402  slab19SA (ACP_STAIR_OVER; off = no effect)
from acp import stair_descent as _SD   # noqa: E402  slab19SD (ACP_SD_SUP; off = no effect)

from acp import phase2 as P2      # slab19P2 (ACP_P2): label grades, cleanup distance, fade (acp/phase2.py)

ON = os.environ.get("ACP_SLAB", "0") == "1"
W_GATE = float(os.environ.get("ACP_SLAB_W_GATE", "0"))
W_FACE = float(os.environ.get("ACP_SLAB_W_FACE", "0"))
W_SUP = float(os.environ.get("ACP_SLAB_W_SUP", "0"))
W_TDV = float(os.environ.get("ACP_SLAB_W_TDV", "0"))
W_RESTEP = float(os.environ.get("ACP_SLAB_W_RESTEP", "0"))
W_GIANT = float(os.environ.get("ACP_SLAB_W_GIANT", "0"))
GIANT_M = float(os.environ.get("ACP_SLAB_GIANT_M", "0.55"))      # feet apart along the walking direction at a touchdown (pq3.py GIANT_M)
GATE_FAIL = os.environ.get("ACP_SLAB_GATE_FAIL", "0") == "1"     # a gate miss ends the episode as a failure (like a fall)
GATE_TOL = float(os.environ.get("ACP_SLAB_GATE_TOL", "0.005"))   # m of deficit tolerated before a miss (raster / contact noise)
# r2 (coordinator 2026-12-06): a gate miss that ends the episode costs FAIL_COST reward units per second of episode left (more than the
# stall / in-place 50 / s + regularisers that refusing could pay for that time), so a miss never beats refusing, stalling or slowing.
FAIL_COST = float(os.environ.get("ACP_SLAB_FAIL_COST", "0"))
# r2 gate curriculum (arm A): the height that ENDS the episode starts low and rises STEP whenever the miss share over the last WIN
# iterations is under SHARE (never falls); the deficit cost always uses the full GATE_H / GATE_DN_H target. Stage persisted in
# <run>/slab_gate_stage.json (SlabCurr in train.py's metrics step).
CURR = os.environ.get("ACP_SLAB_GATE_CURR", "0") == "1"
CURR_UP0 = float(os.environ.get("ACP_SLAB_GATE_CURR_UP0", "0.02"))
CURR_DN0 = float(os.environ.get("ACP_SLAB_GATE_CURR_DN0", "0.0"))
CURR_STEP = float(os.environ.get("ACP_SLAB_GATE_CURR_STEP", "0.02"))
CURR_SHARE = float(os.environ.get("ACP_SLAB_GATE_CURR_SHARE", "0.30"))
CURR_WIN = int(os.environ.get("ACP_SLAB_GATE_CURR_WIN", "100"))
STAGE = [0]                                                      # current curriculum stage (module state; set by SlabCurr)
# slab19C (user 2026-12-06, "Yes, both"): top_support. Every control step a goal-env foot is in stance on a raised top (privileged
# geometry: a slab / block top under the sole, ground at least TS_RISE lower within TS_RING of the foot), cost when the share of the
# sole's area over the top (2-D: sole grid points whose ground is at the foot's standing level, pitch-invariant so a toe-off is not
# charged) is under TS_HI, linear to full cost at TS_LO and below: c = clip((TS_HI - share) / (TS_HI - TS_LO), 0, 1), summed over the
# feet; G = -ACP_SLAB_W_TOPSUP per second at full cost. ACP_SLAB_TOPSUP=1 turns on the term and its logs (slab/top_support_*);
# unset = unchanged. Families: ACP_SLAB_TOPSUP_FAMS (default slab19, slab19_stairs).
TOPSUP = os.environ.get("ACP_SLAB_TOPSUP", "0") == "1"
W_TOPSUP = float(os.environ.get("ACP_SLAB_W_TOPSUP", "0"))
TS_HI, TS_LO = float(os.environ.get("ACP_SLAB_TOPSUP_HI", "0.75")), float(os.environ.get("ACP_SLAB_TOPSUP_LO", "0.50"))
TS_FAMS = [x for x in os.environ.get("ACP_SLAB_TOPSUP_FAMS", "slab19,slab19_stairs").split(",") if x]
TS_RISE, TS_RING, TS_DROP = 0.08, 0.60, 0.025
NS = 21                                                          # top-support share histogram 0..1 (0.05 bins, 1.0 in the last)


# slab19E (2026-12-07; user: "we have to penalize any steps that end up under the nose"; "toe tucks under the next tread -- never do
# that"). ACP_SLAB_E=1 (needs ACP_SLAB_D=1); unset = the slab19D code. On OPEN-RISER families (ACP_SLAB_OPEN_FAMS) the height the reward
# reads under the next tread's nose is that tread's top (8-30 cm above the sole = "overhead"), which the 75 % rule counted as support.
#  (1) top_support(cut=...): a sole point whose ground is overhead, or that has overhead ground within NOSE_BACK ahead along the foot,
#      is NOT support (the usable tread ends NOSE_BACK behind the next nose).
#  (2) slab_nose, once per landing (LS_SETTLE steps after the touchdown, OPEN_FAMS): toe tip (TOE_X of the training foot box) past
#      (next nose - NOSE_BACK), full cost at NOSE_FULL past the nose; the nose = the first overhead point along the foot's toe lines.
E_ON = os.environ.get("ACP_SLAB_E", "0") == "1"
OPEN_FAMS = [x for x in os.environ.get("ACP_SLAB_OPEN_FAMS", "nist_stairs,nist_curved,ext_app_nist").split(",") if x]
NOSE_BACK = float(os.environ.get("ACP_SLAB_NOSE_BACK", "") or 0.02)
NOSE_FULL = float(os.environ.get("ACP_SLAB_NOSE_FULL", "") or 0.03)
NOSE_RISE = float(os.environ.get("ACP_SLAB_NOSE_RISE", "") or 0.08)
NOSE_HMAX = float(os.environ.get("ACP_SLAB_NOSE_HMAX", "") or 0.30)
W_NOSE = float(os.environ.get("ACP_SLAB_W_NOSE", "") or 0.0)
NOSE_AHEAD, NOSE_DS = 0.10, 0.005                                # m: toe-line scan from the heel to TOE_X + NOSE_AHEAD, step
NNP = 21                                                         # toe-past-nose histogram: -10 .. +10 cm, 1 cm bins
# slab19E 4x4 fix (user 2026-12-07 "Yes, add to E"; FINDINGS "4x4 toe scrape cause"): the toe gate only charges after the toe moves ADV
# closer than its lift-off point inside the zone, so a step-over swing that lifts with the toe at the face (median 2.6 cm) paid ~0.
# slab_faceline: once per swing (sw_up / sw_ov), when the toe front reaches the face line of a LOW face (rise < GATE_LOWRISE), or passes
# over it between two steps, cost max(0, top + FL_H - toe) / 0.10, whatever the lift-off distance. Faces >= GATE_LOWRISE (slab) unchanged.
W_FACELINE = float(os.environ.get("ACP_SLAB_W_FACELINE", "") or 0.0)
FL_H = float(os.environ.get("ACP_SLAB_FL_H", "") or 0.06)
FL_PASS = 0.06                                                   # m: last low-face distance under which an INF next step = passed over


def _overhead(h, zf):
    return (h >= zf + NOSE_RISE) & (h <= zf + NOSE_HMAX)


def nose_past(P, R, clip, height_fn):
    """P (n, 3), R (n, 3, 3) ankle poses. Returns (past (n,) m: toe tip minus the first overhead point along the foot (max over 3 toe
    lines; > 0 = the toe is under the next tread), has (n,) bool: an overhead point lies between the heel and TOE_X + NOSE_AHEAD)."""
    from acp import fh_log as FH
    dev = P.device
    xs = torch.arange(FH.HEEL_X, FH.TOE_X + NOSE_AHEAD + 1e-6, NOSE_DS, device=dev)
    ys = torch.tensor([-FH.HALF_Y, 0.0, FH.HALF_Y], device=dev)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")                               # (X, 3)
    g = torch.stack((gx.flatten(), gy.flatten(), torch.full((gx.numel(),), FH.SOLE_Z, device=dev)), -1)
    W = P[:, None, :] + torch.einsum("nij,kj->nki", R, g)
    h = height_fn(W[..., 0], W[..., 1], clip).view(-1, len(xs), 3)
    zf = W[..., 2].view(-1, len(xs), 3)[:, xs <= FH.TOE_X + 1e-6].flatten(1).amin(-1)[:, None, None]
    ov = _overhead(h, zf)                                                        # (n, X, 3)
    j = torch.where(ov, torch.arange(len(xs), device=dev)[None, :, None], torch.full_like(ov, len(xs), dtype=torch.long)).amin(1)
    has_l = j < len(xs)
    past_l = torch.where(has_l, FH.TOE_X - xs[j.clamp(max=len(xs) - 1)], torch.full_like(j, -1.0, dtype=torch.float))
    return past_l.amax(-1), has_l.any(-1)


def nose_cost(past, has):
    return ((past + NOSE_BACK) / (NOSE_FULL + NOSE_BACK)).clamp(0.0, 1.0) * has.float()


def top_support(P, R, clip, height_fn, grid, ring=TS_RING, rise=TS_RISE, centre=False, cut=None):
    """P (n, 3) ankle_roll origins, R (n, 3, 3); grid ts_grid(). Returns (share (n,), on_top (n,) bool): share of the sole grid
    points (xy) whose ground is within TS_DROP below the foot's standing level (its lowest sole point) or higher; on_top: the foot
    stands on ground (some point supported) and some ground within ring (sole grid + 8 points at ring around the sole centre) lies at
    least TS_RISE below that level. cut (n,) bool (slab19E, open risers): points under / within NOSE_BACK of overhead ground are not
    support."""
    W = P[:, None, :] + torch.einsum("nij,kj->nki", R, grid)
    h = height_fn(W[..., 0], W[..., 1], clip)                                   # (n, K)
    zf = W[..., 2].amin(-1, keepdim=True)
    sup = h >= zf - TS_DROP
    if cut is not None and bool(cut.any()):
        fa_ = R[:, :2, 0]; fa_ = fa_ / fa_.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ha = height_fn(W[..., 0] + NOSE_BACK * fa_[:, 0:1], W[..., 1] + NOSE_BACK * fa_[:, 1:2], clip)
        sup = sup & ~(cut[:, None] & (_overhead(h, zf) | _overhead(ha, zf)))
    share = sup.float().mean(-1)
    c = W[..., :2].mean(1)                                                      # (n, 2) sole centre
    fa = R[:, :2, 0]; fa = fa / fa.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    fl = torch.stack((-fa[:, 1], fa[:, 0]), -1)
    dirs = [fa, -fa, fl, -fl, fa + fl, fa - fl, -fa + fl, -fa - fl]
    rp = torch.stack([c + ring * d / d.norm(dim=-1, keepdim=True) for d in dirs], 1)   # (n, 8, 2)
    hr = height_fn(rp[..., 0], rp[..., 1], clip)
    low = torch.minimum(h.amin(-1), hr.amin(-1))
    on_top = sup.any(-1) & (low <= zf[:, 0] - rise)
    if centre:                                                                  # slab19D: supported sole centre vs sole centre (foot frame)
        g2 = grid[:, :2] - grid[:, :2].mean(0, keepdim=True)
        w = sup.float()
        off = (w[..., None] * g2[None]).sum(1) / w.sum(-1, keepdim=True).clamp(min=1.0)
        return share, on_top, off.norm(dim=-1)
    return share, on_top


def ts_grid(dev="cpu", nx=23, ny=6):
    """The top-support sole grid: fh_log's training foot box at 1 cm along the foot (23 x 6; fh_log's 9 x 6 grid steps 2.75 cm, which read
    a true half overhang as share 0.56 in the CPU probe)."""
    from acp import fh_log as FH
    xs = torch.linspace(FH.HEEL_X, FH.TOE_X, nx); ys = torch.linspace(-FH.HALF_Y, FH.HALF_Y, ny)
    gx, gy = torch.meshgrid(xs, ys, indexing="ij")
    return torch.stack((gx.flatten(), gy.flatten(), torch.full((nx * ny,), FH.SOLE_Z)), -1).to(dev)


def top_support_cost(share):
    return ((TS_HI - share) / (TS_HI - TS_LO)).clamp(0.0, 1.0)


def fail_h():
    """(toe, heel) height over the top below which a miss ends the episode: the full target unless ACP_SLAB_GATE_CURR."""
    if not CURR:
        return GATE_H, GATE_DN_H
    return min(GATE_H, CURR_UP0 + CURR_STEP * STAGE[0]), min(GATE_DN_H, CURR_DN0 + CURR_STEP * STAGE[0])


class SlabCurr:
    """train.py: update(acc of one iteration summed over envs) -> advance the stage when the miss share of the last WIN iterations
    (toe + heel gate swings) is under SHARE; never falls; the window restarts after each advance."""
    def __init__(self, run):
        import json
        self.path = os.path.join(run, "slab_gate_stage.json")
        self.hist = []
        if os.path.exists(self.path):
            STAGE[0] = int(json.load(open(self.path)).get("stage", 0))

    def update(self, acc, it):
        import json
        a = acc.detach().float().sum(0).cpu()
        self.hist.append((float(a[C["gate_fail_swings"]]), float(a[C["gate_swings"]]), float(a[C["dn_fail_swings"]]), float(a[C["dn_swings"]])))
        self.hist = self.hist[-CURR_WIN:]
        tot = [sum(h[i] for h in self.hist) for i in range(4)]
        s_up = tot[0] / tot[1] if tot[1] > 0 else 0.0
        s_dn = tot[2] / tot[3] if tot[3] > 0 else 0.0
        n = tot[1] + tot[3]
        share = max(s_up, s_dn)                                    # toe AND heel miss shares must both be under SHARE
        up, dn = fail_h()
        if CURR and len(self.hist) >= CURR_WIN and n > 0 and share < CURR_SHARE and (up < GATE_H or dn < GATE_DN_H):
            STAGE[0] += 1; self.hist = []
            json.dump(dict(stage=STAGE[0], it=it, share=share), open(self.path, "w"))
            print(f"[slab19] gate stage -> {STAGE[0]} at iteration {it} (miss share {share:.3f} over {CURR_WIN} its): fail below top + "
                  f"{100 * fail_h()[0]:.0f} cm (toe) / {100 * fail_h()[1]:.0f} cm (heel)", flush=True)
        up, dn = fail_h()
        return {"slab/gate_stage": STAGE[0], "slab/gate_fail_h_toe_cm": round(100 * up, 1), "slab/gate_fail_h_heel_cm": round(100 * dn, 1),
                "slab/gate_miss_share_window": round(share, 4) if n > 0 else None,
                "slab/gate_miss_share_window_toe": round(s_up, 4), "slab/gate_miss_share_window_heel": round(s_dn, 4)}


# r2b: the toe gate applies only to STEP-UP swings and the heel gate only to STEP-DOWN swings: the foot's planned landing (env.plan_w,
# marked) is more than GATE_RISE above (below) the sole at lift-off at some point of the swing. Without it (default) a floor step that
# lands within 10 cm of a face counts as a toe-gate swing (the first r2 smokes: 62-72 % "misses", most of them floor placements).
PLANNED = os.environ.get("ACP_SLAB_GATE_PLANNED", "0") == "1"
ADV = 0.01                                                       # m: toe moved this much closer to the face since lift-off -> rule active
JIT = os.environ.get("ACP_SLAB_JITTER", "")                      # "along,across" m: per-episode planner-target jitter on slab tiles
JIT_FAMS = [x for x in os.environ.get("ACP_SLAB_JITTER_FAMS", "slab19").split(",") if x]
# foothold source per slab episode (drawn at reset; other envs: the planner): "raw:p,script:p,clean:p" (shares, normalised).
#   raw     the frozen planner's targets (+ ACP_SLAB_JITTER)       script  the tile's scripted footholds (tools/build_slab19.py)
#   clean   the planner's targets through acp/foothold_clean.py (map heights only; default share 0, on hold 2026-12-05)
# Unset: every episode raw (= the planner, unchanged).
_MIX = dict((k, float(v)) for k, v in (x.split(":") for x in os.environ.get("ACP_SLAB_FH_MIX", "").split(",") if x))
MIX = torch.tensor([_MIX.get("raw", 1.0 if not _MIX else 0.0), _MIX.get("script", 0.0), _MIX.get("clean", 0.0)])
MIX_ON = bool(_MIX) and float(MIX[1:].sum()) > 0
SRC_RAW, SRC_SCRIPT, SRC_CLEAN = 0, 1, 2
FOOT_PT = (0.038, 0.0, -0.073)                                   # data.POINT for the feet (the planner's target point)
BUCKETS = (0.05, 0.15, 0.30, 0.45)                               # stance toe-to-face at lift-off: <0.05 / 0.05-0.15 / 0.15-0.30 / 0.30-0.45 / >0.45
GATE_D = float(os.environ.get("ACP_SLAB_GATE_D", "0.10"))
GATE_H = float(os.environ.get("ACP_SLAB_GATE_H", "0.10"))
GATE_RISE = float(os.environ.get("ACP_SLAB_GATE_RISE", "0.08"))
TOE_CAP = os.environ.get("ACP_TOE_CAP", "0") == "1"
DN_ON = os.environ.get("ACP_SLAB_GATE_DOWN", "0") == "1"       # the step-down mirror (heel) of the toe gate
GATE_DN_D = float(os.environ.get("ACP_SLAB_GATE_DN_D", "0.10"))   # m past the edge the heel must stay up
GATE_DN_H = float(os.environ.get("ACP_SLAB_GATE_DN_H", "0.10"))
DN_PRE = 0.03                                                     # m before the edge line the heel zone starts (one step of travel)
DN_RAY = torch.arange(0.0, 0.62, 0.02)                            # heel -> edge search at lift-off, along the walk, 0-0.60 m
FRONT_X = 0.02 if (TOE_CAP or os.environ.get("ACP_RING_PAD", "0") == "1") else 0.0   # collision front 2 cm ahead of x 0.148
V_UP, V_DN, LVL = 0.5, 0.8, 0.08
INF = 9.0
COLS = ("crossings", "face_true", "lip_true", "face_pad", "gate_swings", "gate_def_sum", "gate_def_any", "margin_sum",
        "touchdowns", "landings", "land_sup_sum", "land_sup75", "land_sup50", "td_up", "td_up_v", "td_up_over", "td_dn", "td_dn_v",
        "td_dn_over", "resteps", "stepbacks", "trips", "episodes", "successes", "clean_successes", "gate_fail_swings", "gate_fail_eps",
        "giants", "jitter_applied", "jitter_refused", "script_td", "script_td_near", "src_raw", "src_script", "src_clean", "dn_swings", "dn_def_sum", "dn_def_any", "dn_fail_swings") + tuple("gate_sw_b%d" % i for i in range(5)) + tuple("gate_fail_b%d" % i for i in range(5)) \
    + tuple("dn_sw_b%d" % i for i in range(5)) + tuple("dn_fail_b%d" % i for i in range(5))
C = {k: i for i, k in enumerate(COLS)}
NG, NM = 31, 41                     # histograms: gate deficit 0-30 cm (1 cm); margin -10..+30 cm (1 cm)
NH, H0 = 51, -20                    # toe height over the top at 10 / 5 / 0 cm before the face: -20..+30 cm (1 cm)
PROBE_D = (0.10, 0.05, 0.0)
CEIL = float(os.environ.get("ACP_SLAB_CEIL", "") or os.environ.get("ACP_OVERLIFT_M", "") or 0.15)   # log: swing peak ceiling over the top
NP, P0 = 41, 0                      # swing peak over the top 0..40 cm (1 cm), step-ups (toe) and step-downs (lowest sole point)
P_OFF = len(COLS) + NG + NM + NG + 3 * NH         # swing-peak histograms (up, down)
NL = 81                                           # step-down landing past the far edge 0..80 cm (1 cm): heel rear, toe front
L_OFF = P_OFF + 2 * NP
TS_OFF = L_OFF + 2 * NL                           # top-support share histogram (stance steps on a raised top)
WIDTH = TS_OFF + NS                               # + step-down heel deficit hist + toe-height probes + swing peaks + landings + top support

# ---- slab19D (2026-12-06; user: "narrow down the universe of motions"; kit README "slab19D"). ACP_SLAB_D=1 turns on the switches
# below (each with its own weight / flag); unset = every line above unchanged (flags-off parity).
D_ON = os.environ.get("ACP_SLAB_D", "0") == "1"
_e = lambda k, d: float(os.environ.get(k, "") or d)   # noqa: E731
GATE_H_LOW = _e("ACP_SLAB_GATE_H_LOW", GATE_H)        # toe gate height over LOW faces (rise < GATE_LOWRISE: 4x4s): top + 6 cm (README)
GATE_LOWRISE = _e("ACP_SLAB_GATE_LOWRISE", 0.12)
GATE_OVER = os.environ.get("ACP_SLAB_GATE_OVER", "0") == "1"   # with PLANNED: a swing whose planned landing is past the face counts too
OVER_M = 0.05                                          # m: planned target (sole centre) this far past the toe-to-face distance
CENTRE = os.environ.get("ACP_SLAB_CENTRE", "0") == "1"           # centred-foot rule on 4x4 tops (user 2026-12-06)
W_CENTRE = _e("ACP_SLAB_W_CENTRE", 0.0)
CENTRE_OMAX = _e("ACP_SLAB_CENTRE_OMAX", 0.08)        # m: offset of the supported sole's centre from the sole centre at full cost
CENTRE_DEAD = _e("ACP_SLAB_CENTRE_DEAD", 0.02)        # m: offsets up to this are free (1 cm sole grid x 4 cm raster: a centred foot reads ~1.8 cm)
CENTRE_RISE = 0.06                                     # m: ground this much lower within the ring = the foot is on a raised top
CENTRE_FAMS = [x for x in os.environ.get("ACP_SLAB_CENTRE_FAMS", "ext_single_beams,ext_beam_fields").split(",") if x]
W_LANDSUP = _e("ACP_SLAB_W_LANDSUP", 0.0)             # per landing on a raised top / tread (TS_FAMS), cost top_support_cost(share)
LS_SETTLE = 5                                          # control steps in contact after the touchdown before the landing is judged
W_DFAR = _e("ACP_SLAB_W_DFAR", 0.0)                   # per step-down landing (zones._descent, DESC_FAMS): heel gap 10 -> 30 cm
DFAR_G0, DFAR_G1 = _e("ACP_SLAB_DFAR_G0", 0.10), _e("ACP_SLAB_DFAR_G1", 0.30)
W_ZMOVE = _e("ACP_SLAB_W_ZMOVE", 0.0)                 # per second: moving while the goal is zero (pad stop / route station disc)
W_ZLIFT = _e("ACP_SLAB_W_ZLIFT", 0.0)                 # per foot lift-off while the goal is zero
ZG_GRACE = int(_e("ACP_SLAB_ZG_GRACE", 25))           # control steps (0.5 s) into a zero goal before these count
W_AWAY = _e("ACP_SLAB_W_AWAY", 0.0)                   # per touchdown that moved the foot > AWAY_M back along the goal direction
AWAY_M = 0.05
W_LEAN = _e("ACP_SLAB_W_LEAN", 0.0)                   # per second: torso_link pitch backward beyond LEAN0, full at LEAN1
W_WALL = _e("ACP_SLAB_W_WALL", 0.0)                   # per second and body (2 feet, pelvis): 1 with a wall cell within 5 cm, 0 beyond
WALL_H, WALL_R = _e("ACP_SLAB_WALL_H", 0.45), _e("ACP_SLAB_WALL_R", 0.25)   # WALL_R + one 4 cm cell; wall = cell > WALL_H over the sole
LEAN0, LEAN1 = _e("ACP_SLAB_LEAN0_DEG", 5.0) * 0.017453292519943295, _e("ACP_SLAB_LEAN1_DEG", 15.0) * 0.017453292519943295
DCOLS = ("d_goal_steps", "d_zg_steps", "d_zg_act", "d_zmove", "d_zlift", "d_td", "d_away", "d_lean5", "d_lean_cost", "d_centre_steps",
         "d_centre_cost", "d_ls_n", "d_ls75", "d_ls50", "d_dfar_n", "d_dfar_cost", "d_zg_eps", "d_wall", "d_wall_steps")
DC = {k: i for i, k in enumerate(DCOLS)}
NCO, NLS, NDF = 16, NS, 51                             # histograms: centre offset 0-15 cm; landing share; descent heel gap 0-50 cm
D_OFF = WIDTH
CO_OFF = D_OFF + len(DCOLS); LS_OFF = CO_OFF + NCO; DF_OFF = LS_OFF + NLS
if D_ON:
    WIDTH = DF_OFF + NDF
ECOLS = ("e_land_n", "e_nose_n", "e_past0", "e_past_m2", "e_cost", "e_ts_cut") + tuple("e_fl_n%d" % k for k in range(5)) + tuple("e_fl_c%d" % k for k in range(5))   # slab19E: landings on OPEN_FAMS, ... with a nose ahead,
EC = {k: i for i, k in enumerate(ECOLS)}                                          # toe past the nose, past nose - 2 cm, cost sum, cut rows
E_OFF = WIDTH; NP_OFF = E_OFF + len(ECOLS)
if E_ON:
    assert D_ON, "ACP_SLAB_E=1 needs ACP_SLAB_D=1"
    WIDTH = NP_OFF + NNP


def terms():
    """{goal term: G weight (reward units per second for a per-step term; event terms are divided by DT in env.py)}"""
    t = dict(slab_gate=-W_GATE, slab_face=-W_FACE, slab_sup=-W_SUP, slab_tdv=-W_TDV, slab_restep=-W_RESTEP, slab_giant=-W_GIANT)
    if FAIL_COST > 0:
        t["slab_gatefail"] = -FAIL_COST
    if TOPSUP:
        t["slab_topsup"] = -W_TOPSUP
    if D_ON:
        t.update(slab_centre=-W_CENTRE, slab_landsup=-W_LANDSUP, slab_dfar=-W_DFAR, slab_zmove=-W_ZMOVE, slab_zlift=-W_ZLIFT,
                 slab_away=-W_AWAY, slab_lean=-W_LEAN, slab_wall=-W_WALL)
    if E_ON:
        t["slab_nose"] = -W_NOSE
        t["slab_faceline"] = -W_FACELINE
    if _SA.OVER_ON:                                                       # slab19SA: landing overhang on closed-riser flights
        t["slab_over"] = -_SA.OVER_W
        t["dbg_over_n"] = 0.0; t["dbg_over_gt2"] = 0.0; t["dbg_over_cm"] = 0.0
    t.update(_SD.slab_terms())                                            # slab19SD: descent landing support (empty when off)
    return t


EVENT_TERMS = ("slab_face", "slab_sup", "slab_tdv", "slab_restep", "slab_giant", "slab_gatefail") + \
    (("slab_landsup", "slab_dfar", "slab_zlift", "slab_away") if D_ON else ()) + (("slab_nose", "slab_faceline") if E_ON else ()) + \
    (("slab_over",) if _SA.OVER_ON else ()) + (_SD.SUP_TERMS if _SD.SUP else ())


class SlabQ:
    def __init__(self, N, dev, height_fn):
        from acp import fh_log as FH
        self.N, self.dev, self.height_fn = N, dev, height_fn
        self.grid = FH.sole_grid(dev)
        z2 = lambda v: torch.full((N, 2), v, device=dev)   # noqa: E731
        self.in_gate = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.gate_max = z2(0.0)
        self.vprev = z2(0.0)
        self.z_lift = z2(0.0)
        self.td_z = z2(INF); self.td_dft = z2(INF); self.td_x = torch.zeros(N, 2, 2, device=dev)
        self.ep_bad = torch.zeros(N, device=dev)
        self.d_stance = z2(INF); self.d_lift = z2(INF); self.sw_fail = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.gate_fail = torch.zeros(N, dtype=torch.bool, device=dev)          # this step: a gate miss (env ends the episode if GATE_FAIL)
        self.jit = torch.zeros(N, 2, 2, device=dev)                            # per-episode planner-target offsets (body x, y) per foot
        self.jit_fam = None
        self.dn_edge = torch.zeros(N, 2, 2, device=dev); self.dn_u = torch.zeros(N, 2, 2, device=dev)   # edge point, direction at lift-off
        self.dn_top = z2(-INF); self.dn_has = torch.zeros(N, 2, dtype=torch.bool, device=dev); self.dn_a0 = z2(-INF)
        self.dn_in = torch.zeros(N, 2, dtype=torch.bool, device=dev); self.dn_max = z2(0.0); self.dn_fail = torch.zeros_like(self.dn_in)
        self.dn_dlift = z2(INF)
        self.dprev = z2(INF)                                                    # toe-front distance to the face, last step
        self.sw_up = torch.zeros(N, 2, dtype=torch.bool, device=dev); self.sw_dn = torch.zeros_like(self.sw_up)   # PLANNED: swing kind
        self.pk_up = z2(-INF); self.top_up = z2(-INF); self.pk_dn = z2(-INF)      # swing peaks (toe / lowest sole) and the up top
        self.src = torch.zeros(N, dtype=torch.long, device=dev)               # foothold source per env (SRC_*)
        self.cur = torch.zeros(N, 2, dtype=torch.long, device=dev)            # scripted: current foothold index per foot
        self.fh_w = None
        self.src_fam = None
        self.ptw = None                                                         # foot target points (world), last step
        self.z = None                                   # this step's zones stash (zones_hook)
        if D_ON:                                                                # slab19D state
            self.sw_ov = torch.zeros(N, 2, dtype=torch.bool, device=dev)
            self.ls_cnt = torch.zeros(N, 2, dtype=torch.long, device=dev)
            self.zg_n = torch.zeros(N, dtype=torch.long, device=dev)
            self.lift_xy = torch.zeros(N, 2, 2, device=dev); self.lift_ok = torch.zeros(N, 2, dtype=torch.bool, device=dev)
            self.zg_seen = torch.zeros(N, dtype=torch.bool, device=dev)
            self.grp = torch.zeros(N, dtype=torch.long, device=dev)       # 0 route, 1 pad, 2 pad with a start stop (env sets it)
        if E_ON:                                                                # slab19E face-line event state
            self.fl_d = z2(INF); self.fl_top = z2(-INF); self.fl_done = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        if P2.ON:                                                               # slab19P2: landing grade per foot (0 none, 1 bad, 2 clean)
            self.p2_ev = torch.zeros(N, 2, dtype=torch.int8, device=dev)
            self.p2_sw = torch.zeros(N, 2, dtype=torch.bool, device=dev)      # face / lip contact in this swing (lift-off to grade)
            self.p2_dnh = z2(INF)                                               # step-down landing: heel rear past the edge line (m)
            self.p2acc = None; self.p2fade = None

    def reset(self, ids):
        self.in_gate[ids] = False; self.gate_max[ids] = 0.0; self.vprev[ids] = 0.0; self.z_lift[ids] = 0.0
        self.td_z[ids] = INF; self.td_dft[ids] = INF; self.ep_bad[ids] = 0.0
        self.d_stance[ids] = INF; self.d_lift[ids] = INF; self.sw_fail[ids] = False; self.dprev[ids] = INF
        self.pk_up[ids] = -INF; self.top_up[ids] = -INF; self.pk_dn[ids] = -INF
        self.sw_up[ids] = False; self.sw_dn[ids] = False
        self.dn_has[ids] = False; self.dn_in[ids] = False; self.dn_max[ids] = 0.0; self.dn_fail[ids] = False
        if D_ON:
            self.sw_ov[ids] = False; self.ls_cnt[ids] = 0; self.zg_n[ids] = 0; self.lift_ok[ids] = False; self.zg_seen[ids] = False
        if E_ON:
            self.fl_d[ids] = INF; self.fl_top[ids] = -INF; self.fl_done[ids] = False
        if P2.ON:
            self.p2_sw[ids] = False; self.p2_dnh[ids] = INF; self.p2_ev[ids] = 0
        if self.fh_w is not None and len(ids) > 0:                             # scripted footholds: start at each foot's first
            cl = self.clip_of(ids)
            self.cur[ids] = self.fh_first[cl]
        if JIT and len(ids) > 0:
            a, c = (float(x) for x in JIT.split(","))
            r = torch.rand(len(ids), 2, 2, device=self.dev) * 2 - 1
            self.jit[ids] = r * torch.tensor([a, c], device=self.dev)

    def _down(self, s, gi, n, fg, acc, out, contact, lift, clip):
        """Step-down heel gate. At a lift-off, a ray from the heel (collision rear, REAR_X behind the heel point) along the walk finds
        the first drop of more than GATE_RISE below the ground under the heel (the edge; its top = that ground). Until the next touchdown
        the heel must be at least top + GATE_DN_H while it is between DN_PRE before the edge line and GATE_DN_D past it (along the
        lift-off direction). A foot that lifts with its heel already inside is exempt until it has moved ADV further. Deficit cost in
        slab_gate (the same term and weight as the toe), a miss (deficit > GATE_TOL) is a gate failure."""
        dev = self.dev
        wp = s["wp"]                                                   # (n, 2, 4, 3) toe-L, toe-R, heel-C, toe-C at sole level
        u = s["u"]                                                     # (n, 2)
        heel = wp[:, :, 2, :] - FRONT_X * torch.cat((u, torch.zeros(n, 1, device=dev)), -1)[:, None, :]   # collision rear
        if bool(lift.any()):
            e_, f_ = lift.nonzero(as_tuple=True)
            h_xy, ue = heel[e_, f_, :2], u[e_]
            r = DN_RAY.to(dev)
            px = h_xy[:, None, 0] + r[None] * ue[:, None, 0]; py = h_xy[:, None, 1] + r[None] * ue[:, None, 1]
            h = self.height_fn(px, py, clip[gi[e_]])                   # (k, R)
            drop = h < (h[:, :1] - GATE_RISE)
            has = drop.any(-1)
            se = r[drop.float().argmax(-1)]
            ge = gi[e_]
            self.dn_has[ge, f_] = has
            self.dn_top[ge, f_] = h[:, 0]
            self.dn_edge[ge, f_] = h_xy + se[:, None] * ue
            self.dn_u[ge, f_] = ue
            self.dn_a0[ge, f_] = -se
            self.dn_dlift[ge, f_] = torch.where(has, se - (0.148 + 0.072 + 2 * FRONT_X), torch.full_like(se, INF))  # toe to edge
        a = ((heel[..., :2] - self.dn_edge[gi]) * self.dn_u[gi]).sum(-1)              # heel along the walk, from the edge line
        a0 = self.dn_a0[gi]
        inside = (a >= -DN_PRE) & (a <= GATE_DN_D)
        zone = self.dn_has[gi] & ~contact & inside & ((a0 < -DN_PRE) | (a >= a0 + ADV))
        if PLANNED:
            zone = zone & self.sw_dn[gi]
        dfc = torch.where(zone, (self.dn_top[gi] + GATE_DN_H - heel[..., 2]).clamp(min=0.0), torch.zeros_like(a))
        out["slab_gate"][gi] += (dfc / GATE_DN_H).sum(-1)
        miss = zone & (dfc - (GATE_DN_H - fail_h()[1]) > GATE_TOL)          # r2: the curriculum height ends the episode
        self.dn_fail[gi] = self.dn_fail[gi] | miss
        self.gate_fail[gi] = self.gate_fail[gi] | miss.any(-1)
        ig = self.dn_in[gi]
        gmx = torch.where(zone, torch.maximum(torch.where(ig, self.dn_max[gi], torch.zeros_like(dfc)), dfc), self.dn_max[gi])
        ended = (ig & ~zone) | (zone & miss.any(-1, keepdim=True) & torch.full_like(zone, GATE_FAIL))
        if bool(ended.any()):
            e_, f_ = ended.nonzero(as_tuple=True)
            d_ = gmx[e_, f_]; fl = self.dn_fail[gi][e_, f_].float()
            acc[:, C["dn_swings"]].index_add_(0, fg[e_], torch.ones_like(d_)); acc[:, C["dn_def_sum"]].index_add_(0, fg[e_], d_)
            acc[:, C["dn_def_any"]].index_add_(0, fg[e_], (d_ > GATE_TOL).float()); acc[:, C["dn_fail_swings"]].index_add_(0, fg[e_], fl)
            bk = torch.bucketize(self.dn_dlift[gi][e_, f_], torch.tensor(BUCKETS, device=dev))
            acc.index_put_((fg[e_], C["dn_sw_b0"] + bk), torch.ones_like(d_), accumulate=True)
            acc.index_put_((fg[e_], C["dn_fail_b0"] + bk), fl, accumulate=True)
            b = (d_ * 100).long().clamp(0, NG - 1) + len(COLS) + NG + NM
            acc.index_put_((fg[e_], b), torch.ones_like(d_), accumulate=True)
        self.dn_max[gi] = torch.where(zone, gmx, torch.zeros_like(gmx)); self.dn_in[gi] = zone
        self.dn_fail[gi] = self.dn_fail[gi] & zone
        # step-down landing distance past the far edge (log only; user 2026-12-06: "if they get too far from the slab, it can be a problem
        # when we add another step"): heel rear and toe front along the lift-off direction, at a touchdown below the lift-off level
        tl = s["touch"] & self.dn_has[gi] & ((s["zc"] - self.z_lift[gi]) < -LVL)
        if bool(tl.any()):
            e_, f_ = tl.nonzero(as_tuple=True)
            hh = a[e_, f_]; tt = hh + (0.148 + 0.072 + 2 * FRONT_X)
            if P2.ON:                                                  # slab19P2: heel rear vs the edge line at this step-down landing
                self.p2_dnh[gi[e_], f_] = hh
            for j_, v_ in enumerate((hh, tt)):
                b = (v_ * 100).long().clamp(0, NL - 1) + L_OFF + j_ * NL
                acc.index_put_((fg[e_], b), torch.ones_like(v_), accumulate=True)
        self.dn_has[gi] = self.dn_has[gi] & ~(s["touch"])                               # one step-down per swing

    def setup(self, env):
        """Scripted footholds (tile info "footholds") as per-clip tensors; the per-env source draw. Called once by env.py."""
        self.env = env
        d = env.data
        if P2.ON:                                                               # slab19P2: per-family sums, fade state (same on every rank)
            self.p2acc = P2.new_acc(len(d.goal_families), self.dev); self.p2fade = P2.Fade(len(d.goal_families), self.dev)
        self.ts_fam = torch.tensor([f in TS_FAMS for f in list(d.goal_families)] or [False], device=self.dev)
        gt = d.cfg.get("_goal_tiles") or {}
        fams = list(d.goal_families)
        self.src_fam = torch.tensor([f in JIT_FAMS for f in fams], device=self.dev)
        names = list(env.motion.names)
        si = len(d.cfg["sets"]) - 1
        idx = {n: i for i, n in enumerate(names)}
        rows = [(idx[f"s{si}/{t['name']}"], t["info"]["footholds"]) for t in gt.get("tiles", [])
                if (t.get("info") or {}).get("footholds") and f"s{si}/{t['name']}" in idx]
        if not rows:
            return
        K = max(len(r) for _, r in rows)
        Cn = len(names)
        self.fh_w = torch.zeros(Cn, K + 1, 3, device=self.dev); self.fh_n = torch.zeros(Cn, dtype=torch.long, device=self.dev)
        self.fh_next = torch.full((Cn, K + 1), K, dtype=torch.long, device=self.dev)     # next index of the same foot (K = none)
        self.fh_first = torch.full((Cn, 2), K, dtype=torch.long, device=self.dev)
        self.fh_foot = torch.full((Cn, K + 1), -1, dtype=torch.long, device=self.dev)
        for c, fh in rows:
            a = torch.tensor(fh, dtype=torch.float32)
            self.fh_w[c, :len(fh)] = a[:, :3].to(self.dev); self.fh_n[c] = len(fh)
            ft = [int(x[3]) for x in fh]
            self.fh_foot[c, :len(fh)] = torch.tensor(ft, device=self.dev)
            for i, f in enumerate(ft):
                nx = next((j for j in range(i + 1, len(ft)) if ft[j] == f), K)
                self.fh_next[c, i] = nx
                if self.fh_first[c, f] == K:
                    self.fh_first[c, f] = i
        self.K = K

    def _open(self, fam_idx):
        """slab19E: (n,) bool, the family index (0..F-1) is an open-riser family (OPEN_FAMS)."""
        if getattr(self, "o_fam", None) is None:
            fams_ = list(self.env.data.goal_families)
            self.o_fam = torch.tensor([f in OPEN_FAMS for f in fams_] or [False], device=self.dev)
        return self.o_fam[fam_idx.clamp(0, len(self.o_fam) - 1)] & (fam_idx >= 0)

    def clip_of(self, ids):
        return self.env.motion.clip_id[self.env.f[ids]]

    def draw_source(self, ids, gm, fam):
        """At reset (after the goal tile is chosen): the foothold source of each env (slab families only; else raw)."""
        if not MIX_ON or len(ids) == 0:
            return
        r = torch.multinomial(MIX.to(self.dev).clamp(min=0) + 1e-12, len(ids), replacement=True)
        slab = gm[ids] & self.src_fam[fam[ids].clamp(min=0)]
        self.src[ids] = torch.where(slab, r, torch.zeros_like(r))
        if self.fh_w is not None:
            self.cur[ids] = self.fh_first[self.clip_of(ids)]
        no_fh = slab & (self.src[ids] == SRC_SCRIPT) & ((self.fh_n[self.clip_of(ids)] == 0) if self.fh_w is not None else torch.ones_like(slab))
        fb = SRC_CLEAN if os.environ.get("ACP_SLAB_FH_NOFH", "") == "clean" else SRC_RAW     # slab19D: no scripted footholds -> cleanup
        self.src[ids] = torch.where(no_fh, torch.full_like(r, fb), self.src[ids])
        if P2.FADE and self.p2fade is not None:                                # slab19P2 fade: cleaned share per family (ACP_P2_FADE)
            sh_ = self.p2fade.share[fam[ids].clamp(min=0, max=len(self.p2fade.share) - 1)]
            to_raw = slab & (self.src[ids] == SRC_CLEAN) & (torch.rand(len(ids), device=self.dev) >= sh_)
            self.src[ids] = torch.where(to_raw, torch.full_like(r, SRC_RAW), self.src[ids])

    def override(self, ptgt, pm, p, H, gm, clip, u):
        """After the planner's decode: scripted and cleaned sources replace the foot targets (same frame: body-yaw, relative to the
        root; same timing: every control step, like the planner). Bodies 2-8 keep the planner's output. Returns (ptgt, pm)."""
        if not MIX_ON:
            return ptgt, pm
        ptgt, pm = ptgt.clone(), pm.clone()
        sc = gm & (self.src == SRC_SCRIPT)
        if self.fh_w is not None and bool(sc.any()):
            e = sc.nonzero().squeeze(-1)
            cur = self.cur[e]                                                     # (n, 2)
            c = clip[e]
            w = self.fh_w[c[:, None], cur]                                        # (n, 2, 3)
            valid = cur < self.fh_n[c][:, None]
            rel = torch.einsum("nji,nfj->nfi", H[e], w - p[e, None, :])           # world -> body yaw frame (H^T)
            ptgt[e, :2] = torch.where(valid[..., None], rel, torch.zeros_like(rel))
            pm[e, :2] = valid
        cl = gm & (self.src == SRC_CLEAN) & pm[:, :2].any(-1)
        if bool(cl.any()) and self.ptw is not None:
            from acp import foothold_clean as FC
            e = cl.nonzero().squeeze(-1)
            c = clip[e]
            T = self.env.terrain
            for f in (0, 1):
                ef = e[pm[e, f]]
                if len(ef) == 0:
                    continue
                w = p[ef] + torch.einsum("nij,nj->ni", H[ef], ptgt[ef, f])
                cf = self.env.motion.clip_id[self.env.f[ef]]
                hfn = lambda wx, wy, cf=cf: T.height(wx, wy, cf, seen=True)   # noqa: E731   the map the planner reads
                cw, mv, fl = FC.clean(w, self.ptw[ef, 1 - f, :2], u[ef], hfn)
                if P2.ON and self.p2acc is not None:                          # slab19P2: planner target vs cleaned target (xy)
                    fm_ = self.env.g_fam[ef]; ok_ = fm_ >= 0
                    P2.add_dist(self.p2acc, fm_[ok_], (cw[ok_, :2] - w[ok_, :2]).norm(dim=-1), mv[ok_], fl[ok_])
                ptgt[ef, f] = torch.einsum("nji,nj->ni", H[ef], cw - p[ef])
                self.clean_n = getattr(self, "clean_n", torch.zeros(3, device=self.dev)) + torch.stack(
                    (torch.tensor(float(len(ef)), device=self.dev), mv.float().sum(), fl.float().sum()))
        return ptgt, pm

    def jitter(self, ptgt, pm, p, H, gm, fam, fams, clip):
        """slab19 (ACP_SLAB_JITTER): the planner's foot targets (body yaw frame, (N, 9, 3)) moved by this episode's offset on the
        listed families' goal envs, kept only where the whole sole footprint (+-0.11 x +-0.065 m around the target, robot yaw) stays on
        the target's level (every point within 2 cm of the ground at the original target). Returns ptgt (a new tensor)."""
        if self.jit_fam is None:
            self.jit_fam = torch.tensor([f in JIT_FAMS for f in fams], device=self.dev)
        sel = gm & self.jit_fam[fam.clamp(min=0)] & (fam >= 0)
        if not bool(sel.any()):
            return ptgt
        e = sel.nonzero().squeeze(-1)
        out = ptgt.clone()
        new = ptgt[e, :2, :2] + self.jit[e]
        Hs = H[e]
        w_old = p[e, None, :2] + torch.einsum("nij,nfj->nfi", Hs[:, :2, :2], ptgt[e, :2, :2])
        w_new = p[e, None, :2] + torch.einsum("nij,nfj->nfi", Hs[:, :2, :2], new)
        gx = torch.tensor([-0.11, 0.0, 0.11], device=self.dev); gy = torch.tensor([-0.065, 0.0, 0.065], device=self.dev)
        off = torch.stack(torch.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)                       # (9, 2) body frame
        offw = torch.einsum("nij,kj->nki", Hs[:, :2, :2], off)                                            # (n, 9, 2)
        pts = w_new[:, :, None, :] + offw[:, None, :, :]                                                  # (n, 2, 9, 2)
        n = len(e)
        h_new = self.height_fn(pts[..., 0].reshape(n, 18), pts[..., 1].reshape(n, 18), clip[e]).view(n, 2, 9)
        h_old = self.height_fn(w_old[..., 0], w_old[..., 1], clip[e])                                    # (n, 2)
        ok = ((h_new - h_old[..., None]).abs() < 0.02).all(-1) & pm[e, :2]
        out[e, :2, :2] = torch.where(ok.unsqueeze(-1), new, ptgt[e, :2, :2])
        self.jit_n = (int(ok.sum()), int((pm[e, :2] & ~ok).sum()))
        return out

    def step(self, gm, fam, F, clip, P9, R9, vel, rem_s=None):
        """After zones.step, before the goal reward sum. Returns {term: (N,)}; this step's metric sums wait in self.acc for end()."""
        N, dev = self.N, self.dev
        out = {k: torch.zeros(N, device=dev) for k in terms()}
        G3 = 3 if D_ON else 1                                              # slab19D: rows per group (route / pad / pad start-stop)
        acc = torch.zeros(F * G3, WIDTH, device=dev)
        self.F_ = F
        s, self.z = self.z, None
        spd = vel[:, :2].norm(dim=-1)
        self.gate_fail.zero_()
        if P2.ON:
            self.p2_ev.zero_()
        if s is not None and len(s["gi"]) > 0:
            gi = s["gi"]; n = len(gi); fg = fam[gi]; fgL = fg
            if D_ON:
                fg = fg + F * self.grp[gi]                                 # accumulation rows by group; lookups use fgL
            contact, touch, lift = s["contact"], s["touch"], s["lift"]
            # ---- gate (the one swing rule): while the toe is within GATE_D in front of a rising face (rise >= GATE_RISE) and not over
            # its top, it must be at least top + GATE_H. Active for a foot in the air that entered the zone from outside, or that has
            # moved ADV closer to the face since its lift-off (a foot lifting from inside the zone may first rise in place).
            toe_z = torch.minimum(s["zs"][..., :2].amin(-1), s["zc"])
            df_s, top_s, h0_s = s["df_s"], s["top_s"], s["h0_s"]
            dft_pts = torch.cat((df_s[..., :2], s["df_c"].unsqueeze(-1)), -1)                     # (n, 2, 3) toe-L, toe-R, toe-C
            top_pts = torch.cat((top_s[..., :2], s["top_c"].unsqueeze(-1)), -1)
            h0_pts = torch.cat((h0_s[..., :2], s["h0_c"].unsqueeze(-1)), -1)
            rise_ok = (dft_pts < INF) & ((top_pts - h0_pts) >= GATE_RISE)
            dfront = torch.where(rise_ok, dft_pts - FRONT_X, torch.full_like(dft_pts, INF))
            dmin = dfront.amin(-1)
            self.d_stance[gi] = torch.where(contact, dmin, self.d_stance[gi])
            self.d_lift[gi] = torch.where(lift, self.d_stance[gi], self.d_lift[gi])
            near = dfront <= GATE_D
            top = torch.where(near, top_pts, torch.full_like(top_pts, -INF)).amax(-1)            # the face the toe is at
            if D_ON and GATE_H_LOW != GATE_H:                              # slab19D: low faces (4x4s) need top + GATE_H_LOW
                hpt = torch.where((top_pts - h0_pts) < GATE_LOWRISE, torch.full_like(top_pts, GATE_H_LOW), torch.full_like(top_pts, GATE_H))
                need = torch.where(near, top_pts + hpt, torch.full_like(top_pts, -INF)).amax(-1)
            else:
                need = top + GATE_H
            dref = torch.minimum(self.d_lift[gi], torch.full_like(dmin, GATE_D))
            zone = near.any(-1) & ~contact & ((self.d_lift[gi] > GATE_D) | (dmin <= dref - ADV))
            if PLANNED:                                                    # r2b: step-up / step-down swings by the planned landing
                pw_, pm_ = getattr(self.env, "plan_w", None), getattr(self.env, "plan_m", None)
                if pw_ is not None:
                    dz_ = pw_[gi, :2, 2] - torch.where(lift, s["zc"], self.z_lift[gi])
                    ok_ = pm_[gi, :2] & ~contact
                    self.sw_up[gi] = torch.where(lift, False, self.sw_up[gi]) | (ok_ & (dz_ > GATE_RISE))
                    self.sw_dn[gi] = torch.where(lift, False, self.sw_dn[gi]) | (ok_ & (dz_ < -GATE_RISE))
                    if D_ON and GATE_OVER:                                 # slab19D: step-over swings (planned landing past the face)
                        a_ = ((pw_[gi, :2, :2] - s["wp"][:, :, 3, :2]) * s["u"][:, None, :]).sum(-1)
                        self.sw_ov[gi] = torch.where(lift, False, self.sw_ov[gi]) | (ok_ & (dmin < 0.5) & (a_ > dmin + OVER_M))
                if D_ON and GATE_OVER:
                    zone = zone & (self.sw_up[gi] | self.sw_ov[gi])
                else:
                    zone = zone & self.sw_up[gi]
            dfc = torch.where(zone, (need - toe_z).clamp(min=0.0), torch.zeros_like(toe_z))
            out["slab_gate"][gi] = (dfc / GATE_H).sum(-1)
            if E_ON and PLANNED and W_FACELINE > 0:                        # ---- slab19E: low-face face-line event (4x4s); off at weight 0
                lowf = rise_ok & ((top_pts - h0_pts) < GATE_LOWRISE)
                dl_ = torch.where(lowf, dfront, torch.full_like(dfront, INF)).amin(-1)                 # (n, 2) toe front to a low face
                tl_ = torch.where(lowf & (dfront <= GATE_D), top_pts, torch.full_like(top_pts, -INF)).amax(-1)
                kind_ = self.sw_up[gi] | (self.sw_ov[gi] if GATE_OVER else torch.zeros_like(contact))
                done_ = torch.where(lift | contact, torch.zeros_like(contact), self.fl_done[gi])
                at_ = dl_ <= 0.0
                passed = (dl_ >= INF) & (self.fl_d[gi] <= FL_PASS) & (self.fl_top[gi] > -INF)
                ev = ~contact & ~done_ & kind_ & (at_ | passed)
                topx = torch.where(at_, tl_, self.fl_top[gi])
                c_ = torch.where(ev, (topx + FL_H - toe_z).clamp(min=0.0) / 0.10, torch.zeros_like(toe_z))
                out["slab_faceline"][gi] = c_.sum(-1)
                self.fl_done[gi] = done_ | ev
                air = ~contact & ~lift
                self.fl_d[gi] = torch.where(air & (dl_ < INF), dl_, torch.where(air, self.fl_d[gi], torch.full_like(dl_, INF)))
                self.fl_top[gi] = torch.where(air & (tl_ > -INF), tl_, torch.where(air, self.fl_top[gi], torch.full_like(tl_, -INF)))
                if bool(ev.any()):
                    e_, f_ = ev.nonzero(as_tuple=True)
                    bk = torch.bucketize(self.d_lift[gi][e_, f_], torch.tensor(BUCKETS, device=dev))
                    acc.index_put_((fg[e_], E_OFF + EC["e_fl_n0"] + bk), torch.ones_like(bk, dtype=torch.float), accumulate=True)
                    acc.index_put_((fg[e_], E_OFF + EC["e_fl_c0"] + bk), c_[e_, f_], accumulate=True)
            miss = zone & (dfc - (GATE_H - fail_h()[0]) > GATE_TOL)          # r2: the curriculum height ends the episode
            self.sw_fail[gi] = self.sw_fail[gi] | miss
            self.gate_fail[gi] = miss.any(-1)
            ig = self.in_gate[gi]
            gmx = torch.where(zone, torch.maximum(torch.where(ig, self.gate_max[gi], torch.zeros_like(dfc)), dfc), self.gate_max[gi])
            ended = (ig & ~zone) | (zone & miss.any(-1, keepdim=True) & torch.full_like(zone, GATE_FAIL))   # zone left, or the episode ends
            if bool(ended.any()):
                e_, f_ = ended.nonzero(as_tuple=True)
                d_ = gmx[e_, f_]
                fl = self.sw_fail[gi][e_, f_].float()
                acc[:, C["gate_swings"]].index_add_(0, fg[e_], torch.ones_like(d_))
                acc[:, C["gate_def_sum"]].index_add_(0, fg[e_], d_)
                acc[:, C["gate_def_any"]].index_add_(0, fg[e_], (d_ > GATE_TOL).float())
                acc[:, C["gate_fail_swings"]].index_add_(0, fg[e_], fl)
                bk = torch.bucketize(self.d_lift[gi][e_, f_], torch.tensor(BUCKETS, device=dev))
                acc.index_put_((fg[e_], C["gate_sw_b0"] + bk), torch.ones_like(d_), accumulate=True)
                acc.index_put_((fg[e_], C["gate_fail_b0"] + bk), fl, accumulate=True)
                b = (d_ * 100).long().clamp(0, NG - 1) + len(COLS)
                acc.index_put_((fg[e_], b), torch.ones_like(d_), accumulate=True)
            self.gate_max[gi] = torch.where(zone, gmx, torch.zeros_like(gmx)); self.in_gate[gi] = zone
            # toe height over the top when the toe front first comes within 10 / 5 / 0 cm of a face in the air (log only)
            dp = self.dprev[gi]
            topn = torch.where(rise_ok, top_pts, torch.full_like(top_pts, -INF)).amax(-1)
            for j, dd in enumerate(PROBE_D):
                hit = ~contact & (dmin <= dd) & (dp > dd) & (dp < INF) & (topn > -INF)
                if bool(hit.any()):
                    e_, f_ = hit.nonzero(as_tuple=True)
                    hh = (toe_z - topn)[e_, f_]
                    b = ((hh * 100).round().long() - H0).clamp(0, NH - 1) + len(COLS) + NG + NM + NG + j * NH
                    acc.index_put_((fg[e_], b), torch.ones_like(hh), accumulate=True)
            self.dprev[gi] = torch.where(contact, torch.full_like(dmin, INF), dmin)
            # swing peaks over the top: step-up = toe over the face top latched while a rise >= GATE_RISE is seen within 0.30 m ahead;
            # step-down = lowest sole point over the top the foot lifted from (dn_top, when a drop was found); emitted at touchdown
            seen = ~contact & (topn > -INF)
            self.top_up[gi] = torch.where(lift, torch.full_like(dmin, -INF), torch.where(seen, torch.maximum(self.top_up[gi], topn), self.top_up[gi]))
            self.pk_up[gi] = torch.where(lift, toe_z, torch.where(~contact, torch.maximum(self.pk_up[gi], toe_z), self.pk_up[gi]))
            low = torch.minimum(s["zs"].amin(-1), s["zc"])
            self.pk_dn[gi] = torch.where(lift, low, torch.where(~contact, torch.maximum(self.pk_dn[gi], low), self.pk_dn[gi]))
            if bool(touch.any()):
                e_, f_ = touch.nonzero(as_tuple=True)
                tu = self.top_up[gi][e_, f_]
                okk = tu > -INF
                if bool(okk.any()):
                    hh = (self.pk_up[gi][e_, f_] - tu)[okk]
                    b = (hh * 100).long().clamp(0, NP - 1) + P_OFF
                    acc.index_put_((fg[e_][okk], b), torch.ones_like(hh), accumulate=True)
                if DN_ON:
                    okd = self.dn_has[gi][e_, f_]
                    if bool(okd.any()):
                        hh = (self.pk_dn[gi][e_, f_] - self.dn_top[gi][e_, f_])[okd]
                        b = (hh * 100).long().clamp(0, NP - 1) + P_OFF + NP
                        acc.index_put_((fg[e_][okd], b), torch.ones_like(hh), accumulate=True)
            self.sw_fail[gi] = self.sw_fail[gi] & zone
            if P2.ON:                                                      # slab19P2: a new swing starts at the lift-off
                self.p2_dnh[gi] = torch.where(lift, torch.full_like(self.p2_dnh[gi], INF), self.p2_dnh[gi])
            if DN_ON:                                                      # ---- step-down mirror: the heel
                self._down(s, gi, n, fg, acc, out, contact, lift, clip)
            if GATE_FAIL:
                acc[:, C["gate_fail_eps"]].index_add_(0, fg, self.gate_fail[gi].float())
            if TOPSUP:                                                     # ---- top support (slab19C): stance on a raised top
                tsf = getattr(self, "ts_fam", None)
                fok = tsf[fgL.clamp(max=len(tsf) - 1)] if tsf is not None else torch.ones_like(fg, dtype=torch.bool)
                st = contact & fok[:, None]
                if bool(st.any()):
                    e_, f_ = st.nonzero(as_tuple=True)
                    ge = gi[e_]
                    if getattr(self, "ts_g", None) is None:
                        self.ts_g = ts_grid(dev)
                    cut_ = self._open(fgL)[e_] if E_ON else None
                    sh, ot = top_support(P9[ge, f_], R9[ge, f_], clip[ge], self.height_fn, self.ts_g, cut=cut_)
                    if bool(ot.any()):
                        cst = top_support_cost(sh) * ot
                        out["slab_topsup"].index_add_(0, ge, cst)
                        b = (sh * (NS - 1)).floor().long().clamp(0, NS - 1) + TS_OFF
                        acc.index_put_((fg[e_][ot], b[ot]), torch.ones_like(sh[ot]), accumulate=True)
            if D_ON:
                self._d_step(s, gi, fg, acc, out, contact, P9, R9, clip)
            # ---- face / lip events (training size, rewarded) and true size (logged)
            fp = (s["strike"] | s["graze"]).float()
            if P2.ON:                                                      # slab19P2: face / lip contact of this swing (reset at lift-off)
                self.p2_sw[gi] = torch.where(lift, fp > 0, self.p2_sw[gi] | (fp > 0))
            out["slab_face"][gi] = fp.sum(-1)
            acc[:, C["face_pad"]].index_add_(0, fg, fp.sum(-1))
            acc[:, C["face_true"]].index_add_(0, fg, s["strikeT"].float().sum(-1))
            acc[:, C["lip_true"]].index_add_(0, fg, s["grazeT"].float().sum(-1))
            # ---- crossings over rises >= GATE_RISE (toe crossing of zones.py) and margin at the face line
            cr = s["cross"] & ((s["at"] - s["ab"]) >= GATE_RISE)
            if bool(cr.any()):
                e_, f_ = cr.nonzero(as_tuple=True)
                mg = s["margin"][e_, f_]
                acc[:, C["crossings"]].index_add_(0, fg[e_], torch.ones_like(mg))
                acc[:, C["margin_sum"]].index_add_(0, fg[e_], mg)
                b = ((mg + 0.10) * 100).long().clamp(0, NM - 1) + len(COLS) + NG
                acc.index_put_((fg[e_], b), torch.ones_like(mg), accumulate=True)
            # ---- touchdowns: speed (pre-impact), support after a crossing, re-steps / step-backs
            zc = s["zc"]
            self.z_lift[gi] = torch.where(lift, zc, self.z_lift[gi])
            bad_ep = torch.zeros(n, device=dev) + (s["strikeT"] | s["grazeT"]).float().sum(-1)
            rest = torch.zeros(n, device=dev)
            if bool(touch.any()):
                e_, f_ = touch.nonzero(as_tuple=True)
                ge = gi[e_]
                v_td = torch.maximum(self.vprev[ge, f_], spd[ge, f_])
                dz = zc[e_, f_] - self.z_lift[ge, f_]
                up, dn = dz > LVL, dz < -LVL
                acc[:, C["touchdowns"]].index_add_(0, fg[e_], torch.ones_like(dz))
                sep = ((P9[ge, f_, :2] - P9[ge, 1 - f_, :2]) * s["u"][e_]).sum(-1).abs()           # feet apart along the walk (pq3 giant)
                gt_ = (sep > GIANT_M).float()
                acc[:, C["giants"]].index_add_(0, fg[e_], gt_)
                out["slab_giant"].index_add_(0, ge, gt_)
                for nm_, m_, lim in (("td_up", up, V_UP), ("td_dn", dn, V_DN)):
                    acc[:, C[nm_]].index_add_(0, fg[e_], m_.float()); acc[:, C[nm_ + "_v"]].index_add_(0, fg[e_], v_td * m_)
                    acc[:, C[nm_ + "_over"]].index_add_(0, fg[e_], (m_ & (v_td > lim)).float())
                exc = torch.where(up, (v_td - V_UP).clamp(min=0), torch.where(dn, (v_td - V_DN).clamp(min=0), torch.zeros_like(v_td)))
                out["slab_tdv"].index_add_(0, ge, exc)
                land = s["land"][e_, f_]
                if bool(land.any()):
                    from acp import fh_log as FH
                    sup = FH.support_share(P9[ge, f_], R9[ge, f_], clip[ge], self.height_fn, self.grid)
                    s75, s50 = (sup < 0.75) & land, (sup < 0.5) & land
                    acc[:, C["landings"]].index_add_(0, fg[e_], land.float()); acc[:, C["land_sup_sum"]].index_add_(0, fg[e_], sup * land)
                    acc[:, C["land_sup75"]].index_add_(0, fg[e_], s75.float()); acc[:, C["land_sup50"]].index_add_(0, fg[e_], s50.float())
                    out["slab_sup"].index_add_(0, ge, s75.float() + s50.float())
                    bad_ep.index_add_(0, e_, s75.float())
                # re-step: same level as the last touchdown, that one within 15 cm of a face, < 10 cm forward; step-back: down a level
                # with a face within 30 cm ahead now
                u = s["u"][e_]
                xy = P9[ge, f_, :2]
                prog = ((xy - self.td_x[ge, f_]) * u).sum(-1)
                dzl = zc[e_, f_] - self.td_z[ge, f_]
                dft_now = s["dft"][e_, f_]
                rs = (dzl.abs() < 0.03) & (self.td_dft[ge, f_] - FRONT_X < 0.15) & (prog < 0.10)
                sb = (dzl < -0.05) & (self.td_z[ge, f_] < INF) & (dft_now - FRONT_X < 0.30)
                acc[:, C["resteps"]].index_add_(0, fg[e_], rs.float()); acc[:, C["stepbacks"]].index_add_(0, fg[e_], sb.float())
                rest.index_add_(0, e_, rs.float() + sb.float())
                self.td_z[ge, f_] = zc[e_, f_]; self.td_dft[ge, f_] = dft_now; self.td_x[ge, f_] = xy
            tr = s["trip"].float()
            acc[:, C["trips"]].index_add_(0, fg, tr)
            out["slab_restep"][gi] = rest + tr
            self.ep_bad[gi] += bad_ep + rest
        if FAIL_COST > 0 and GATE_FAIL and rem_s is not None:            # r2: one-off cost of a miss = FAIL_COST x seconds left
            out["slab_gatefail"] = self.gate_fail.float() * (rem_s + 1.0)
        self.vprev = spd
        self.ptw = P9 + torch.einsum("nfij,j->nfi", R9, torch.tensor(FOOT_PT, device=dev))       # foot target points, world
        if MIX_ON and self.fh_w is not None and s is not None and len(s["gi"]) > 0 and bool(s["touch"].any()):
            gi = s["gi"]
            e_, f_ = s["touch"].nonzero(as_tuple=True)
            ge = gi[e_]
            scr = self.src[ge] == SRC_SCRIPT
            c = clip[ge]
            cur = self.cur[ge, f_]
            tw = self.fh_w[c, cur]
            near = (self.ptw[ge, f_, :2] - tw[:, :2]).norm(dim=-1) < 0.15
            passed = ((self.ptw[ge, f_, :2] - tw[:, :2]) * s["u"][e_]).sum(-1) > -0.05
            adv = scr & (cur < self.fh_n[c]) & (near | passed)
            self.cur[ge, f_] = torch.where(adv, self.fh_next[c, cur], cur)
            if bool(scr.any()):
                acc[0, C["script_td"]] += float(scr.sum()); acc[0, C["script_td_near"]] += float((scr & near).sum())
        jn = getattr(self, "jit_n", None)
        if jn is not None:
            acc[0, C["jitter_applied"]] += jn[0]; acc[0, C["jitter_refused"]] += jn[1]; self.jit_n = None
        self.acc = acc
        return out

    def _d_step(self, s, gi, fg, acc, out, contact, P9, R9, clip):
        """slab19D, inside step(): centred-foot cost on 4x4 tops, landing support on tops / treads, far step-down landings."""
        dev = self.dev
        if getattr(self, "ts_g", None) is None:
            self.ts_g = ts_grid(dev)
        if getattr(self, "c_fam", None) is None:
            fams_ = list(self.env.data.goal_families)
            self.c_fam = torch.tensor([f in CENTRE_FAMS for f in fams_] or [False], device=dev)
            self.l_fam = torch.tensor([f in TS_FAMS for f in fams_] or [False], device=dev)
        fgc = (fg % self.F_).clamp(min=0, max=len(self.c_fam) - 1)
        if CENTRE:                                                         # ---- centred foot on 4x4 tops
            st = contact & self.c_fam[fgc][:, None]
            if bool(st.any()):
                e_, f_ = st.nonzero(as_tuple=True); ge = gi[e_]
                sh, ot, off = top_support(P9[ge, f_], R9[ge, f_], clip[ge], self.height_fn, self.ts_g, rise=CENTRE_RISE, centre=True)
                cst = torch.where(sh > 0, ((off - CENTRE_DEAD) / (CENTRE_OMAX - CENTRE_DEAD)).clamp(0.0, 1.0), torch.ones_like(off)) * ot
                out["slab_centre"].index_add_(0, ge, cst)
                acc[:, D_OFF + DC["d_centre_steps"]].index_add_(0, fg[e_], ot.float())
                acc[:, D_OFF + DC["d_centre_cost"]].index_add_(0, fg[e_], cst)
                if bool(ot.any()):
                    b = (off[ot] * 100).long().clamp(0, NCO - 1) + CO_OFF
                    acc.index_put_((fg[e_][ot], b), torch.ones_like(off[ot]), accumulate=True)
        # ---- landing support: SETTLE steps after a touchdown, a foot on a raised top / tread of a TS family
        cnt = torch.where(s["touch"], torch.ones_like(self.ls_cnt[gi]), torch.where(contact & (self.ls_cnt[gi] > 0), self.ls_cnt[gi] + 1, torch.zeros_like(self.ls_cnt[gi])))
        self.ls_cnt[gi] = cnt.clamp(max=1000)
        jl = (cnt == LS_SETTLE) & self.l_fam[fgc][:, None]
        if bool(jl.any()):
            e_, f_ = jl.nonzero(as_tuple=True); ge = gi[e_]
            cut_ = self._open(fgc)[e_] if E_ON else None
            sh, ot = top_support(P9[ge, f_], R9[ge, f_], clip[ge], self.height_fn, self.ts_g, cut=cut_)
            cst = top_support_cost(sh) * ot
            out["slab_landsup"].index_add_(0, ge, cst)
            if E_ON:
                acc[:, E_OFF + EC["e_ts_cut"]].index_add_(0, fg[e_], cut_.float())
            okk = ot
            if bool(okk.any()):
                acc[:, D_OFF + DC["d_ls_n"]].index_add_(0, fg[e_][okk], torch.ones_like(sh[okk]))
                acc[:, D_OFF + DC["d_ls75"]].index_add_(0, fg[e_][okk], (sh[okk] < TS_HI).float())
                acc[:, D_OFF + DC["d_ls50"]].index_add_(0, fg[e_][okk], (sh[okk] < TS_LO).float())
                b = (sh[okk] * (NS - 1)).floor().long().clamp(0, NS - 1) + LS_OFF
                acc.index_put_((fg[e_][okk], b), torch.ones_like(sh[okk]), accumulate=True)
        if E_ON:                                                           # ---- slab19E: toe under the next tread's nose, per landing
            jn = (cnt == LS_SETTLE) & self._open(fgc)[:, None]
            if bool(jn.any()):
                e_, f_ = jn.nonzero(as_tuple=True); ge = gi[e_]
                past, has = nose_past(P9[ge, f_], R9[ge, f_], clip[ge], self.height_fn)
                cst = nose_cost(past, has)
                out["slab_nose"].index_add_(0, ge, cst)
                acc[:, E_OFF + EC["e_land_n"]].index_add_(0, fg[e_], torch.ones_like(cst))
                acc[:, E_OFF + EC["e_nose_n"]].index_add_(0, fg[e_], has.float())
                acc[:, E_OFF + EC["e_past0"]].index_add_(0, fg[e_], (has & (past > 0)).float())
                acc[:, E_OFF + EC["e_past_m2"]].index_add_(0, fg[e_], (has & (past > -NOSE_BACK)).float())
                acc[:, E_OFF + EC["e_cost"]].index_add_(0, fg[e_], cst)
                if bool(has.any()):
                    b = (past[has] * 100 + 10.5).floor().long().clamp(0, NNP - 1) + NP_OFF
                    acc.index_put_((fg[e_][has], b), torch.ones_like(past[has]), accumulate=True)
        if _SA.OVER_ON and getattr(self.env, "sa", None) is not None:      # ---- slab19SA: landing overhang on closed-riser flights
            if getattr(self, "o_fam", None) is None:
                self.o_fam = torch.tensor([f in _SA.OVER_FAMS for f in list(self.env.data.goal_families)] or [False], device=dev)
            if getattr(self, "o_lat", None) is None:
                self.o_lat = torch.full((self.N, 2), -1.0, device=dev)
            self.o_lat[gi] = torch.where(cnt == 1, torch.full_like(self.o_lat[gi], -1.0), self.o_lat[gi])
            jo = (cnt == 2) & self.o_fam[fgc][:, None]                     # the 2nd contact step: a rolling foot leaves the tread before 5
            if bool(jo.any()):
                e_, f_ = jo.nonzero(as_tuple=True); ge = gi[e_]
                ov, okj = self.env.sa.overhang(P9[ge, f_], R9[ge, f_], clip[ge])
                self.o_lat[ge, f_] = torch.where(okj, ov, torch.full_like(ov, -1.0))
                cst = _SA.over_cost(ov) * okj.float()
                out["slab_over"].index_add_(0, ge, cst)
                out["dbg_over_n"].index_add_(0, ge, okj.float())
                out["dbg_over_gt2"].index_add_(0, ge, (okj & (ov > _SA.OVER0)).float())
                out["dbg_over_cm"].index_add_(0, ge, torch.where(okj, 100 * ov.clamp(min=0.0), torch.zeros_like(ov)))
        if _SD.SUP and getattr(self.env, "sa", None) is not None:          # ---- slab19SD: descent landing support (acp/stair_descent.py)
            if getattr(self, "sd_bad", None) is None:
                self.sd_bad = torch.zeros(self.N, 2, dtype=torch.bool, device=dev)
            self.sd_bad[gi] = torch.where(cnt == 1, torch.zeros_like(self.sd_bad[gi]), self.sd_bad[gi])
            jd = (cnt == _SD.LAG) & self.env.sd_dn[gi][:, None]
            if bool(jd.any()):
                e_, f_ = jd.nonzero(as_tuple=True); ge = gi[e_]
                ov, sh, okj, _top, _k, dep = _SD.judge(self.env.sa, P9[ge, f_], R9[ge, f_], clip[ge])
                okf = okj.float(); co = _SD.over_cost(ov, dep)
                out["sd_over"].index_add_(0, ge, co * okf)
                out["sd_share"].index_add_(0, ge, _SD.share_cost(sh) * okf)
                out["dbg_sd_n"].index_add_(0, ge, okf)
                out["dbg_sd_over_cm"].index_add_(0, ge, 100 * ov.clamp(min=0.0) * okf)
                out["dbg_sd_gt0"].index_add_(0, ge, (okj & (ov > 0)).float())
                out["dbg_sd_lt75"].index_add_(0, ge, (okj & (sh < _SD.SH_HI)).float())
                self.sd_bad[ge, f_] = okj & ((co >= _SD.LABEL_C) | (sh < _SD.SH_HI))
                if _SD.DEBUG:                                              # smoke diagnostics only (ACP_SD_DEBUG=1)
                    self.sd_rec = getattr(self, "sd_rec", []) + [torch.stack((ge.float(), f_.float(), fgc[e_].float(), ov, sh, dep, _top.float(),
                                                                             okj.float(), self.env.sd_moved[ge].float()), -1)]
        if P2.ON:                                                          # ---- slab19P2: grade every settled landing (planner labels)
            self._p2_grade(cnt, gi, fgc, P9, R9, clip)
        # ---- far step-down landings (zones._descent stash: settled descent landings, heel gap to the riser behind)
        zn = getattr(self.env, "zones", None)
        st_ = getattr(zn, "d_stash", None) if zn is not None else None
        if st_ is not None:
            zn.d_stash = None
            gz, dsc, hg = st_
            ok = dsc & (hg < 8.0)
            if bool(ok.any()):
                c_ = torch.where(ok, ((hg - DFAR_G0) / (DFAR_G1 - DFAR_G0)).clamp(0.0, 1.0), torch.zeros_like(hg))
                out["slab_dfar"].index_add_(0, gz, c_.sum(-1))
                e_, f_ = ok.nonzero(as_tuple=True)
                fz = self.env.g_fam[gz[e_]].clamp(min=0) + self.F_ * self.grp[gz[e_]]
                acc[:, D_OFF + DC["d_dfar_n"]].index_add_(0, fz, torch.ones_like(c_[e_, f_]))
                acc[:, D_OFF + DC["d_dfar_cost"]].index_add_(0, fz, c_[e_, f_])
                b = (hg[e_, f_].clamp(min=0) * 100).long().clamp(0, NDF - 1) + DF_OFF
                acc.index_put_((fz, b), torch.ones_like(c_[e_, f_]), accumulate=True)

    def _p2_grade(self, cnt, gi, fgc, P9, R9, clip):
        """slab19P2: at LS_SETTLE steps after a touchdown on a cleanup family (JIT_FAMS), the landing is bad if: top support < TS_HI on
        a raised top (TOPSUP / OPEN families, overhang cut on open risers), the toe is past the next nose (open risers), a step-down heel
        is not past the edge, or the foot hit a face / lip in that swing. Sets p2_ev (1 bad / 2 clean) and the per-family counts."""
        dev = self.dev
        if getattr(self, "p2_fam", None) is None:
            fams_ = list(self.env.data.goal_families)
            self.p2_fam = torch.tensor([f in JIT_FAMS for f in fams_] or [False], device=dev)
            self.p2_tsf = torch.tensor([(f in TS_FAMS) or (f in OPEN_FAMS) for f in fams_] or [False], device=dev)
        jg = (cnt == LS_SETTLE) & self.p2_fam[fgc][:, None]
        if not bool(jg.any()):
            return
        e_, f_ = jg.nonzero(as_tuple=True); ge = gi[e_]; fm = fgc[e_]
        k = len(e_)
        why = torch.zeros(k, len(P2.REASONS), dtype=torch.bool, device=dev)
        opn = self._open(fm) if E_ON else torch.zeros(k, dtype=torch.bool, device=dev)
        tsf = self.p2_tsf[fm]
        if bool(tsf.any()):
            if getattr(self, "ts_g", None) is None:
                self.ts_g = ts_grid(dev)
            sh, ot = top_support(P9[ge, f_], R9[ge, f_], clip[ge], self.height_fn, self.ts_g, cut=opn)
            why[:, 0] = tsf & ot & (sh < TS_HI)
        if bool(opn.any()):
            past, has = nose_past(P9[ge, f_], R9[ge, f_], clip[ge], self.height_fn)
            why[:, 1] = opn & has & (past > P2.NOSE_TOL)
        why[:, 2] = self.p2_dnh[ge, f_] < P2.HEEL_TOL
        if _SA.OVER_ON and getattr(self.env, "sa", None) is not None:      # slab19SA: overhanging landing on a closed-riser flight
            if getattr(self, "o_fam", None) is None:
                self.o_fam = torch.tensor([f in _SA.OVER_FAMS for f in list(self.env.data.goal_families)] or [False], device=dev)
            ol_ = self.o_lat[ge, f_] if getattr(self, "o_lat", None) is not None else torch.full((k,), -1.0, device=dev)
            why[:, P2.REASONS.index("over")] = self.o_fam[fm] & (ol_ > _SA.OVER0)   # judged at this landing's 2nd contact step
        if _SD.LABEL and getattr(self, "sd_bad", None) is not None:        # slab19SD: a descent landing without the margin (2nd contact step)
            why[:, P2.REASONS.index("dsup")] = self.sd_bad[ge, f_]
        why[:, 3] = self.p2_sw[ge, f_]
        bad = why.any(-1)
        self.p2_ev[ge, f_] = torch.where(bad, 1, 2).to(torch.int8)
        if self.p2acc is not None:
            P2.add_grades(self.p2acc, fm, bad, why)

    def step_d(self, gm, fam, F, zg, anc, p, v, u, exempt, pitch, cnow, cprev, fxy, Fz=None, Fxy=None, P9=None, clip=None):
        """slab19D, env hook after step(): zero-goal motion, steps away from the goal, backward lean. Returns {term: (N,)}."""
        N, dev = self.N, self.dev
        out = {k: torch.zeros(N, device=dev) for k in ("slab_zmove", "slab_zlift", "slab_away", "slab_lean", "slab_wall")}
        wall_c = torch.zeros(N, device=dev)
        if W_WALL > 0 and P9 is not None and bool(gm.any()):              # walls: PROXIMITY in the map the policy reads (user: "train
            gi = gm.nonzero().squeeze(-1)                                  # only on what the student can see"; contacts above the camera
            n = len(gi)                                                    # are not charged). Feet + pelvis, cells > WALL_H over the sole /
            ctr = torch.cat((P9[gi, :, :2], p[gi, None, :2]), 1)           # the ground under the pelvis within WALL_R (+ one 4 cm cell)
            ref = torch.cat((P9[gi, :, 2] - 0.073, self.height_fn(p[gi, 0:1], p[gi, 1:2], clip[gi])), 1)       # (n, 3)
            ang = torch.arange(8, device=dev).float() * 0.7853981633974483
            rad = torch.arange(0.05, WALL_R + 0.041, 0.04, device=dev)
            dx = (rad[:, None] * torch.cos(ang)[None]).flatten(); dy = (rad[:, None] * torch.sin(ang)[None]).flatten()
            px = (ctr[..., 0:1] + dx).reshape(n, -1); py = (ctr[..., 1:2] + dy).reshape(n, -1)
            hh = self.height_fn(px, py, clip[gi]).reshape(n, 3, len(rad), 8)
            tall = (hh > (ref[..., None, None] + WALL_H)).any(-1)                                            # (n, 3, R)
            rmin = torch.where(tall, rad[None, None], torch.full_like(rad[None, None].expand_as(tall), 9.0)).amin(-1)
            c_ = ((WALL_R + 0.04 - rmin) / (WALL_R + 0.04 - 0.05)).clamp(0.0, 1.0)
            wall_c[gi] = c_.sum(-1)
            out["slab_wall"] = wall_c
        acc = getattr(self, "acc", None)
        zg = zg & gm
        self.zg_n = torch.where(zg, self.zg_n + 1, torch.zeros_like(self.zg_n))
        act = zg & (self.zg_n > ZG_GRACE)
        spd = v[:, :2].norm(dim=-1)
        drift = (p[:, :2] - anc).norm(dim=-1)
        mv = torch.maximum(((spd - 0.05) / 0.15).clamp(0.0, 1.0), ((drift - 0.05) / 0.15).clamp(0.0, 1.0))
        out["slab_zmove"] = act.float() * mv
        lift = cprev & ~cnow
        td = ~cprev & cnow
        zl = (act[:, None] & lift).float().sum(-1)
        out["slab_zlift"] = zl
        disp = ((fxy - self.lift_xy) * u[:, None, :]).sum(-1)
        away = td & self.lift_ok & gm[:, None] & ~exempt[:, None] & ~zg[:, None] & (disp < -AWAY_M)
        out["slab_away"] = torch.where(away, (-disp / 0.10).clamp(0.0, 1.0), torch.zeros_like(disp)).sum(-1)
        self.lift_xy = torch.where(lift[..., None], fxy, self.lift_xy)
        self.lift_ok = (self.lift_ok | lift) & ~td
        lc = ((-pitch - LEAN0) / (LEAN1 - LEAN0)).clamp(0.0, 1.0) * gm.float()
        out["slab_lean"] = lc
        self.zg_seen = self.zg_seen | act
        if acc is not None and acc.shape[0] == 3 * F and bool(gm.any()):
            fe = fam[gm].clamp(min=0) + F * self.grp[gm]
            for k_, v_ in (("d_goal_steps", torch.ones_like(spd)), ("d_zg_steps", zg.float()), ("d_zg_act", act.float()),
                           ("d_zmove", out["slab_zmove"]), ("d_zlift", zl), ("d_td", (td & ~exempt[:, None]).float().sum(-1)),
                           ("d_away", away.float().sum(-1)), ("d_lean5", (pitch < -LEAN0).float()), ("d_lean_cost", lc),
                           ("d_wall", wall_c), ("d_wall_steps", (wall_c > 0).float())):
                acc[:, D_OFF + DC[k_]].index_add_(0, fe, v_[gm])
        return out

    def end(self, gm, done, finished, fam, F):
        """After the episode outcome is known (env.step, with the goal-family stats). Returns the (F, WIDTH) sums of this step."""
        acc = getattr(self, "acc", None)
        G3 = 3 if D_ON else 1
        if acc is None or acc.shape[0] != F * G3:
            acc = torch.zeros(F * G3, WIDTH, device=self.dev)
        self.acc = None
        # ---- episodes: success and clean success (the clean-walk label; logged only while the planner is frozen)
        dg = done & gm
        if bool(dg.any()):
            fe = fam[dg] + (F * self.grp[dg] if D_ON else 0)
            acc[:, C["episodes"]].index_add_(0, fe, torch.ones_like(fe, dtype=torch.float))
            acc[:, C["successes"]].index_add_(0, fe, finished[dg].float())
            acc[:, C["clean_successes"]].index_add_(0, fe, (finished[dg] & (self.ep_bad[dg] == 0)).float())
            if D_ON:
                acc[:, D_OFF + DC["d_zg_eps"]].index_add_(0, fe, self.zg_seen[dg].float())
            sr = self.src[dg]
            for k_, v_ in (("src_raw", SRC_RAW), ("src_script", SRC_SCRIPT), ("src_clean", SRC_CLEAN)):
                acc[0, C[k_]] += float((sr == v_).sum())
        if D_ON:                                                           # slab19D: pad / start-stop groups (train.py "slabpad/*")
            a3 = acc.view(3, F, -1)
            g = torch.stack((a3[1].sum(0), a3[2].sum(0)))
            self.grp_acc = g if getattr(self, "grp_acc", None) is None else self.grp_acc + g
            return a3.sum(0)
        return acc

    def clean(self):
        return self.ep_bad == 0


def zones_hook(zn, gi, N, d):
    """zones.step stash (goal envs gi): the per-foot geometry this module reads after zones.step."""
    env = zn.env
    sq = getattr(env, "slq", None)
    if sq is not None:
        d["gi"] = gi
        sq.z = d


def _q(h, q, lo):
    n = float(h.sum())
    if n <= 0:
        return float("nan")
    return (float((torch.cumsum(h, 0) < q * n).sum()) + lo + 0.5)          # bin centre, cm


def metrics(acc, fams, prefix="slab/"):
    out = {}
    rows = [(f, acc[i]) for i, f in enumerate(fams)] + [("all", acc.sum(0))]
    for f, a in rows:
        a = a.detach().float().cpu()
        g = lambda k: float(a[C[k]])   # noqa: E731
        sfx = "/" + f
        if g("episodes") > 0:
            out[prefix + "success" + sfx] = round(g("successes") / g("episodes"), 4)
            out[prefix + "clean_success" + sfx] = round(g("clean_successes") / g("episodes"), 4)
        if g("crossings") > 0:
            n = g("crossings")
            out[prefix + "crossings" + sfx] = int(n)
            out[prefix + "face_hits_per_crossing" + sfx] = round((g("face_true") + g("lip_true")) / n, 4)
            out[prefix + "face_per_crossing" + sfx] = round(g("face_true") / n, 4)
            out[prefix + "lip_per_crossing" + sfx] = round(g("lip_true") / n, 4)
            out[prefix + "face_pad_per_crossing" + sfx] = round(g("face_pad") / n, 4)
            hm = a[len(COLS) + NG:len(COLS) + NG + NM]
            out[prefix + "toe_margin_p10_cm" + sfx] = round(_q(hm, 0.1, -10), 1)
            out[prefix + "toe_margin_p50_cm" + sfx] = round(_q(hm, 0.5, -10), 1)
            out[prefix + "restep_per_crossing" + sfx] = round((g("resteps") + g("stepbacks")) / n, 4)
            out[prefix + "trip_per_crossing" + sfx] = round(g("trips") / n, 4)
        if g("gate_swings") > 0:
            n = g("gate_swings")
            out[prefix + "gate_swings" + sfx] = int(n)
            out[prefix + "gate_deficit_mean_cm" + sfx] = round(100 * g("gate_def_sum") / n, 2)
            out[prefix + "gate_deficit_p90_cm" + sfx] = round(_q(a[len(COLS):len(COLS) + NG], 0.9, 0), 1)
            out[prefix + "gate_deficit_share" + sfx] = round(g("gate_def_any") / n, 4)
            out[prefix + "gate_fail_share" + sfx] = round(g("gate_fail_swings") / n, 4)
            for i, nm in enumerate(("lt05", "05_15", "15_30", "30_45", "gt45")):
                if g("gate_sw_b%d" % i) > 0:
                    out[prefix + "gate_fail_share_lift%s" % nm + sfx] = round(g("gate_fail_b%d" % i) / g("gate_sw_b%d" % i), 4)
                    out[prefix + "gate_swings_lift%s" % nm + sfx] = int(g("gate_sw_b%d" % i))
        for j, nm in enumerate(("10cm", "05cm", "face")):
            hh = a[len(COLS) + NG + NM + NG + j * NH:len(COLS) + NG + NM + NG + (j + 1) * NH]
            if float(hh.sum()) > 0:
                out[prefix + "toe_over_top_at_%s_p10_cm" % nm + sfx] = round(_q(hh, 0.1, H0) - 0.5, 1)
                out[prefix + "toe_over_top_at_%s_p50_cm" % nm + sfx] = round(_q(hh, 0.5, H0) - 0.5, 1)
                out[prefix + "toe_over_top_at_%s_n" % nm + sfx] = int(hh.sum())
        for nm, a0 in (("up_toe", P_OFF), ("down_sole", P_OFF + NP)):
            hh = a[a0:a0 + NP]
            if float(hh.sum()) > 0:
                out[prefix + "peak_%s_p50_cm" % nm + sfx] = round(_q(hh, 0.5, P0), 1)
                out[prefix + "peak_%s_p90_cm" % nm + sfx] = round(_q(hh, 0.9, P0), 1)
                out[prefix + "peak_%s_over_ceiling_share" % nm + sfx] = round(float(hh[int(round(CEIL * 100)):].sum() / hh.sum()), 4)
        for j_, nm in enumerate(("heel", "toe")):
            hh = a[L_OFF + j_ * NL:L_OFF + (j_ + 1) * NL]
            if float(hh.sum()) > 0:
                for pc_ in (10, 50, 90):
                    out[prefix + "down_land_%s_p%d_cm" % (nm, pc_) + sfx] = round(_q(hh, pc_ / 100, 0) - 0.5, 1)
                out[prefix + "down_land_%s_max_cm" % nm + sfx] = float(int(torch.nonzero(hh).max()))
                if nm == "toe":
                    out[prefix + "down_land_toe_over25_share" + sfx] = round(float(hh[26:].sum() / hh.sum()), 4)
                    out[prefix + "down_land_n" + sfx] = int(hh.sum())
        if g("dn_swings") > 0:
            n = g("dn_swings")
            out[prefix + "down_gate_swings" + sfx] = int(n)
            out[prefix + "down_gate_deficit_mean_cm" + sfx] = round(100 * g("dn_def_sum") / n, 2)
            out[prefix + "down_gate_deficit_p90_cm" + sfx] = round(_q(a[len(COLS) + NG + NM:len(COLS) + NG + NM + NG], 0.9, 0), 1)
            out[prefix + "down_gate_deficit_share" + sfx] = round(g("dn_def_any") / n, 4)
            out[prefix + "down_gate_fail_share" + sfx] = round(g("dn_fail_swings") / n, 4)
            for i, nm in enumerate(("lt05", "05_15", "15_30", "30_45", "gt45")):
                if g("dn_sw_b%d" % i) > 0:
                    out[prefix + "down_gate_fail_share_lift%s" % nm + sfx] = round(g("dn_fail_b%d" % i) / g("dn_sw_b%d" % i), 4)
        if TOPSUP:
            hh = a[TS_OFF:TS_OFF + NS]
            if float(hh.sum()) > 0:
                out[prefix + "top_support_share_p10" + sfx] = round((_q(hh, 0.1, 0) - 0.5) / (NS - 1), 3)
                out[prefix + "top_support_share_p50" + sfx] = round((_q(hh, 0.5, 0) - 0.5) / (NS - 1), 3)
                k75 = int(round(TS_HI * (NS - 1)))
                out[prefix + "top_support_lt75_share" + sfx] = round(float(hh[:k75].sum() / hh.sum()), 4)
                out[prefix + "top_support_lt50_share" + sfx] = round(float(hh[:int(round(TS_LO * (NS - 1)))].sum() / hh.sum()), 4)
                out[prefix + "top_support_stance_steps" + sfx] = int(hh.sum())
        if D_ON:                                                           # slab19D logs
            dg_ = lambda k: float(a[D_OFF + DC[k]])   # noqa: E731
            if dg_("d_goal_steps") > 0:
                n_ = dg_("d_goal_steps")
                out[prefix + "d_lean_back5_share" + sfx] = round(dg_("d_lean5") / n_, 4)
                out[prefix + "d_lean_cost_mean" + sfx] = round(dg_("d_lean_cost") / n_, 4)
                out[prefix + "d_zero_goal_share" + sfx] = round(dg_("d_zg_steps") / n_, 4)
                out[prefix + "d_wall_contact_share" + sfx] = round(dg_("d_wall_steps") / n_, 5)
            if dg_("d_zg_act") > 0:
                out[prefix + "d_zero_goal_move_mean" + sfx] = round(dg_("d_zmove") / dg_("d_zg_act"), 4)
                out[prefix + "d_zero_goal_lifts_per_s" + sfx] = round(dg_("d_zlift") / (dg_("d_zg_act") * 0.02), 4)
            if dg_("d_td") > 0:
                out[prefix + "d_away_per_100_td" + sfx] = round(100 * dg_("d_away") / dg_("d_td"), 3)
            if g("episodes") > 0:
                out[prefix + "d_zero_goal_episode_share" + sfx] = round(dg_("d_zg_eps") / g("episodes"), 4)
            if dg_("d_centre_steps") > 0:
                hh = a[CO_OFF:CO_OFF + NCO]
                out[prefix + "centre_offset_p50_cm" + sfx] = round(_q(hh, 0.5, 0) - 0.5, 1)
                out[prefix + "centre_offset_p90_cm" + sfx] = round(_q(hh, 0.9, 0) - 0.5, 1)
                out[prefix + "centre_cost_mean" + sfx] = round(dg_("d_centre_cost") / dg_("d_centre_steps"), 4)
            if dg_("d_ls_n") > 0:
                n_ = dg_("d_ls_n")
                out[prefix + "land_top_n" + sfx] = int(n_)
                out[prefix + "land_top_lt75_share" + sfx] = round(dg_("d_ls75") / n_, 4)
                out[prefix + "land_top_lt50_share" + sfx] = round(dg_("d_ls50") / n_, 4)
                out[prefix + "land_top_share_p10" + sfx] = round((_q(a[LS_OFF:LS_OFF + NLS], 0.1, 0) - 0.5) / (NS - 1), 3)
            if dg_("d_dfar_n") > 0:
                hh = a[DF_OFF:DF_OFF + NDF]
                out[prefix + "desc_heel_gap_p50_cm" + sfx] = round(_q(hh, 0.5, 0) - 0.5, 1)
                out[prefix + "desc_heel_gap_p90_cm" + sfx] = round(_q(hh, 0.9, 0) - 0.5, 1)
                out[prefix + "desc_far_cost_mean" + sfx] = round(dg_("d_dfar_cost") / dg_("d_dfar_n"), 4)
                out[prefix + "desc_landings" + sfx] = int(dg_("d_dfar_n"))
        if E_ON:                                                           # slab19E logs (open-riser families)
            eg = lambda k: float(a[E_OFF + EC[k]])   # noqa: E731
            if eg("e_land_n") > 0:
                n_ = eg("e_land_n")
                out[prefix + "nose_landings" + sfx] = int(n_)
                out[prefix + "nose_ahead_share" + sfx] = round(eg("e_nose_n") / n_, 4)
                out[prefix + "toe_past_nose_per_landing" + sfx] = round(eg("e_past0") / n_, 4)
                out[prefix + "toe_past_nose_m2_per_landing" + sfx] = round(eg("e_past_m2") / n_, 4)
                out[prefix + "nose_cost_mean" + sfx] = round(eg("e_cost") / n_, 4)
            for k_ in range(5):
                if eg("e_fl_n%d" % k_) > 0:
                    out[prefix + "faceline_events_b%d" % k_ + sfx] = int(eg("e_fl_n%d" % k_))
                    out[prefix + "faceline_cost_mean_b%d" % k_ + sfx] = round(eg("e_fl_c%d" % k_) / eg("e_fl_n%d" % k_), 4)
            if eg("e_nose_n") > 0:
                hh = a[NP_OFF:NP_OFF + NNP]
                out[prefix + "toe_minus_nose_p50_cm" + sfx] = round(_q(hh, 0.5, -10) - 0.5, 1)
                out[prefix + "toe_minus_nose_p90_cm" + sfx] = round(_q(hh, 0.9, -10) - 0.5, 1)
        if g("episodes") > 0 and GATE_FAIL:
            out[prefix + "gate_fail_episode_share" + sfx] = round(g("gate_fail_eps") / g("episodes"), 4)
        if g("landings") > 0:
            n = g("landings")
            out[prefix + "land_support_mean" + sfx] = round(g("land_sup_sum") / n, 4)
            out[prefix + "land_sup_lt75" + sfx] = round(g("land_sup75") / n, 4)
            out[prefix + "land_sup_lt50" + sfx] = round(g("land_sup50") / n, 4)
        for k, lim in (("td_up", V_UP), ("td_dn", V_DN)):
            if g(k) > 0:
                out[prefix + k + "_speed_mean" + sfx] = round(g(k + "_v") / g(k), 3)
                out[prefix + k + "_over_%g" % lim + sfx] = round(g(k + "_over") / g(k), 4)
        if g("touchdowns") > 0:
            out[prefix + "resteps" + sfx] = int(g("resteps")); out[prefix + "stepbacks" + sfx] = int(g("stepbacks"))
            out[prefix + "giants_per100_touchdowns" + sfx] = round(100 * g("giants") / g("touchdowns"), 3)
        if f == "all" and g("script_td") > 0:
            out[prefix + "script_touchdown_within15cm"] = round(g("script_td_near") / g("script_td"), 4)
        if f == "all" and g("src_raw") + g("src_script") + g("src_clean") > 0:
            n_ = g("src_raw") + g("src_script") + g("src_clean")
            out[prefix + "source_share_script"] = round(g("src_script") / n_, 4); out[prefix + "source_share_clean"] = round(g("src_clean") / n_, 4)
        if f == "all" and g("jitter_applied") + g("jitter_refused") > 0:
            out[prefix + "jitter_applied_share"] = round(g("jitter_applied") / (g("jitter_applied") + g("jitter_refused")), 4)
    return out
