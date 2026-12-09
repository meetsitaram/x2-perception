"""slab19W (2026-12-07): wedge face clearance in the foot's own direction of travel. Kit README "slab19W".

Why (wedge_arcs.py on slab19D 36,000, NIST r3 eval, 150 trials + M_main 35,500): 36 of 49 failures happen while the route driver
commands an in-place turn on the wedge field; in the 3 s before a failure the feet hit wedge faces 3x as often as in successful turns
(back faces 1.50 vs 0.44 per s, side faces 0.21 vs 0.04). The training's face rays (zones.py) look along the walk direction u only, so
a foot stepping sideways or rotating in a turn never sees a side or back face; the wedges' 2.4 cm lip is under zones.RISE.

Rule (user: "avoid bumping into the sharp faces of the wedges"; coordinator draft rules 1 + 2, one rule here): every control step, for
a foot in the air on a wedge tile, each point of its sole outline (24 points of the training foot box) looks ahead along ITS OWN
displacement since the last step (so rotation counts) over 0-10 cm of the height map. A face = a rise of more than JUMP between two
2.5 cm samples (steeper than ~20 deg: the 15 deg wedge panels are not faces). Needed height of that point = face top + H_HI when the
face rises >= HI_RISE (12 cm), else top + H_LO (6 cm, the 4x4-style low-face rule); faces under MIN_RISE (1.8 cm) or over MAX_RISE
(walls) are ignored. Cost = max over the points of the deficit / 0.10 (0..1), per foot; term wedge_face = -W_FACE per second.
A foot that does not move (or moves < V_MIN) is not judged: standing still pays nothing here (the stall / in-place terms price that).
Active: goal envs of PURE_FAMS outside the NIST tile box, or any goal env with the point inside a NIST wedge window (ext_app_nist /
nist_curved share the tile with the NIST stairs, whose rules stay slab19D / E's).
All flags off (ACP_WEDGE unset) = no tensors, no terms, no columns: the E code's behaviour.
"""
import os

import torch

_e = lambda k, d: float(os.environ.get(k, "") or d)   # noqa: E731
ON = os.environ.get("ACP_WEDGE", "0") == "1"
W_FACE = _e("ACP_WEDGE_W_FACE", 0.0)
H_HI, H_LO, HI_RISE = _e("ACP_WEDGE_H_HI", 0.10), _e("ACP_WEDGE_H_LO", 0.06), _e("ACP_WEDGE_HI_RISE", 0.12)
JUMP, MIN_RISE, MAX_RISE = _e("ACP_WEDGE_JUMP", 0.009), _e("ACP_WEDGE_MIN_RISE", 0.018), _e("ACP_WEDGE_MAX_RISE", 0.30)
V_MIN, DT = _e("ACP_WEDGE_V_MIN", 0.05), 0.02
PURE_FAMS = [x for x in os.environ.get("ACP_WEDGE_FAMS", "ext_wedge_field,ext_rs_wedges,ext_wedges,wedge_turn").split(",") if x]


def _boxes(k):
    v = os.environ.get(k, "")
    return [tuple(float(a) for a in b.split(",")) for b in v.split(";") if b.strip()]


NIST_BOX = _boxes("ACP_WEDGE_NIST_BOX")    # "x0,x1,y0,y1": the NIST apparatus tile (training frame)
NIST_WIN = _boxes("ACP_WEDGE_WIN")         # "x0,x1,y0,y1;...": NIST wedge field windows (training frame)
S = torch.tensor([0.0, 0.025, 0.05, 0.075, 0.10])
COLS = ("w_steps", "w_face_steps", "w_cost_sum", "w_def_steps", "w_hi_steps")


def outline(dev):
    from acp import fh_log as FH
    xs = torch.linspace(FH.HEEL_X, FH.TOE_X, 8)
    ys = torch.linspace(-FH.HALF_Y, FH.HALF_Y, 6)[1:-1]
    p = [(x, -FH.HALF_Y) for x in xs] + [(x, FH.HALF_Y) for x in xs] + [(FH.HEEL_X, y) for y in ys] + [(FH.TOE_X, y) for y in ys]
    return torch.tensor([(float(x), float(y), FH.SOLE_Z) for x, y in p], device=dev)          # (24, 3)


def _inbox(x, y, boxes):
    m = torch.zeros_like(x, dtype=torch.bool)
    for (x0, x1, y0, y1) in boxes:
        m = m | ((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    return m


def face_cost(W, Wp, clip, height_fn, move_ok):
    """W, Wp (n, K, 3) outline points now / last step (world); move_ok (n,) bool. Returns cost (n,) 0..1, face (n,) bool, hi (n,) bool,
    point mask (n, K) of points that saw a face."""
    n, K, _ = W.shape
    dev = W.device
    s = S.to(dev)
    d = W[..., :2] - Wp[..., :2]
    L = d.norm(dim=-1, keepdim=True)
    mv = (L[..., 0] > V_MIN * DT) & move_ok[:, None]
    u = d / L.clamp(min=1e-6)
    X = W[..., 0:1] + u[..., 0:1] * s
    Y = W[..., 1:2] + u[..., 1:2] * s
    H = height_fn(X.reshape(n, -1), Y.reshape(n, -1), clip).view(n, K, len(s))
    j = H[..., 1:] - H[..., :-1]
    isf = j > JUMP
    has = isf.any(-1)
    k = isf.float().argmax(-1)                                                   # first face between samples k and k+1
    base = H.gather(-1, k.unsqueeze(-1)).squeeze(-1)
    idx = torch.arange(len(s), device=dev)
    top = torch.where((idx > k.unsqueeze(-1)) & (idx <= k.unsqueeze(-1) + 2), H, torch.full_like(H, -9.0)).amax(-1)   # top: <= 5 cm past the face
    rise = top - base
    face = mv & has & (rise >= MIN_RISE) & (rise <= MAX_RISE)
    hi = rise >= HI_RISE
    need = top + torch.where(hi, torch.full_like(top, H_HI), torch.full_like(top, H_LO))
    c = ((need - W[..., 2]) / 0.10).clamp(0.0, 1.0) * face.float()
    return c.amax(-1), face.any(-1), (face & hi).any(-1), face


class WedgeQ:
    def __init__(self, N, dev):
        self.dev = dev
        self.pts = outline(dev)
        self.prev = torch.zeros(N, 2, len(self.pts), 3, device=dev)
        self.pv = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.pure = None

    def reset(self, ids):
        self.pv[ids] = False

    def step(self, sq, s, gi, famL, fg, clip, P9, R9, acc, out, off):
        """sq: the SlabQ (env, height_fn); s: zones stash; gi goal envs; famL (n,) family index; fg (n,) acc rows; off: acc column offset."""
        if self.pure is None:
            fams = list(sq.env.data.goal_families)
            self.pure = torch.tensor([f in PURE_FAMS for f in fams] or [False], device=self.dev)
        n = len(gi)
        contact = s["contact"]
        R = R9[gi]
        P = P9[gi]
        W = P[:, :, None, :] + torch.einsum("nfij,kj->nfki", R, self.pts)                 # (n, 2, K, 3)
        pure = self.pure[famL.clamp(0, len(self.pure) - 1)] & (famL >= 0)
        cx, cy = P[:, :, 0], P[:, :, 1]
        in_nist = _inbox(cx, cy, NIST_BOX) if NIST_BOX else torch.zeros_like(contact)
        in_win = _inbox(cx, cy, NIST_WIN) if NIST_WIN else torch.zeros_like(contact)
        act = ((pure[:, None] & ~in_nist) | in_win) & ~contact & self.pv[gi]           # (n, 2)
        cost = torch.zeros(n, 2, device=self.dev)
        if bool(act.any()):
            e_, f_ = act.nonzero(as_tuple=True)
            c, face, hi, _ = face_cost(W[e_, f_], self.prev[gi][e_, f_], clip[gi][e_], sq.height_fn, torch.ones_like(e_, dtype=torch.bool))
            cost[e_, f_] = c
            r = fg[e_]
            acc[:, off + 0].index_add_(0, r, torch.ones_like(c))
            acc[:, off + 1].index_add_(0, r, face.float())
            acc[:, off + 2].index_add_(0, r, c)
            acc[:, off + 3].index_add_(0, r, (c > 0).float())
            acc[:, off + 4].index_add_(0, r, (face & hi).float())
        out["wedge_face"][gi] = cost.sum(-1)
        self.prev[gi] = W.detach()
        self.pv[gi] = True


def metrics(a, off, prefix, sfx):
    o = {}
    g = lambda k: float(a[off + COLS.index(k)])   # noqa: E731
    if g("w_steps") > 0:
        o[prefix + "wedge_swing_steps" + sfx] = int(g("w_steps"))
        o[prefix + "wedge_face_share" + sfx] = round(g("w_face_steps") / g("w_steps"), 4)
        o[prefix + "wedge_def_share" + sfx] = round(g("w_def_steps") / g("w_steps"), 4)
        o[prefix + "wedge_cost_per_step" + sfx] = round(g("w_cost_sum") / g("w_steps"), 5)
        o[prefix + "wedge_hi_face_share" + sfx] = round(g("w_hi_steps") / g("w_steps"), 4)
        if g("w_face_steps") > 0:
            o[prefix + "wedge_cost_per_face_step" + sfx] = round(g("w_cost_sum") / g("w_face_steps"), 4)
    return o
