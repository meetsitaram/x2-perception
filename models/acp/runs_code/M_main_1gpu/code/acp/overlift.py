# metrics_v2 applied (patch_metrics_v2.py): metric keys in summary()
"""fix31ol: overlift penalty (2026-12-03; user: "add the mild overlift penalty - add it and restart. but how do you find the 10cm height
above obstacle? can it be applicable to all obstacles?"; coordinator, on "the overall swing or a specific part of the step?": the swing
peak, once per swing, paid at touchdown). Design: docs/HANDOFF_20261203_fix31.md section 4. Default off: ACP_OVERLIFT=1 turns it on.

Per goal env, per foot, per swing (lift-off -> next touchdown, the zones.py lift / contact latches):
  h(t)   = lowest point of the TRUE sole (zones.pts 4 sole points + zones.line 5 centre-line points at SOLE_Z; never the padded ring)
           minus the reference surface ref(t)
  ref(t) = the highest of (a) the lift-off foothold (highest terrain under the sole at the lift-off step), (b) the terrain under the
           sole now, (c) a lookahead of LOOK (0.25 m) along the swing from the sole's toe corners / toe centre / heel centre.
           Terrain = zones._height: privileged height field (bilinear) + solid prop boxes (the highest top; stacked beams read the upper
           one). Swing direction: to the planner's landing target of that foot (env.plan_w, when valid and >= 3 cm away; the lookahead is
           then capped at the distance to it, so on stairs up the tread AFTER the landing tread is never the reference); else the foot's
           horizontal velocity (>= 0.1 m/s; backward swings look backward); else the direction of travel u. (d) a look-back of up
           to LOOK from the same sole points toward the lift-off point (capped at the distance to it): the obstacle just crossed stays
           the reference while the foot comes down past its far edge (without it a normal 15 cm beam crossing reads 15 cm over the
           floor as the heel clears the far edge).
           Over a 4x4: its top (seen 0.25 m ahead on the approach, under the foot over it); stairs up: the next tread already on approach
           (the rise is free); stairs down: the tread being left; flat ground: the floor; wedges / blocks / piles: their highest point
           near the path.
  peak   = max over the swing of h(t);  excess = peak - M (M = ACP_OVERLIFT_M, 0.10 m)
  cost   = W x f(excess) at the touchdown, f = Huber (quadratic up to 5 cm, then linear), f(0.10) = 1: smooth, zero at 0.
           W = ACP_OVERLIFT_W (3.0): 5 / 10 / 15 / 20 cm excess cost 1.0 / 3.0 / 5.0 / 7.0 (one light padded face touch ~2.6;
           a hard one 17.6; stall 50 / s).
Registered as the EVENT term "overlift" of acp/approach_terms.py (sign -1, weight W) when ACP_OVERLIFT=1 and W > 0; with W = 0 only the
metric runs. Metrics (true sole): ol_stats per goal family = graded swings, overlift swings (peak > M), excess sum over them, cost sum,
flat swings (no surface change seen), flat overlift swings -> train.py "overlift/*"."""
import os

import torch

ON = os.environ.get("ACP_OVERLIFT", "0") == "1"
W = float(os.environ.get("ACP_OVERLIFT_W", "") or 3.0)
M = float(os.environ.get("ACP_OVERLIFT_M", "") or 0.10)
LOOK = float(os.environ.get("ACP_OVERLIFT_LOOK", "") or 0.25)
DELTA = 0.05          # Huber knee (m)
REF_E = 0.10          # 10 cm of excess = cost 1 (x W)
NS = 11               # lookahead samples per ray incl. the origin (2.5 cm apart at 0.25 m: a 4 cm L0 beam is never skipped)
VMIN = 0.10           # m/s: below this the foot's velocity gives no direction
TMIN = 0.03           # m: a planned landing closer than this gives no direction
FLAT = 0.02           # m: a swing that saw no surface more than 2 cm above / below its lift-off level is a flat swing (metric)
NEG = -1e9
DT = 0.02
CROSS_DZ = 0.02      # metrics_v2: a crossing = the sole passed over terrain > 2 cm higher than both lift-off and landing surfaces
LEVEL_DZ = 0.05      # metrics_v2: a surface change > 5 cm (strict_clean DROP): stair / level swing
PK_EDGES = (0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30)   # metrics_v2: swing-peak histogram edges (m)
NB = len(PK_EDGES) + 1
N_STATS = 10 + 2 * NB   # metrics_v2: 0 graded, 1 over, 2 excess sum (0 under M), 3 cost sum (raw, x W in G), 4 flat, 5 flat & over,
                        # 6 crossings, 7 crossings over, 8 eval-graded (crossing or level change), 9 eval-graded over, 10.. peak histogram
                        # of all graded swings, 10 + NB.. peak histogram of the crossings


def cost(e):
    """Huber-shaped cost of the excess e (m): 0 for e <= 0, e^2 / (2 DELTA) up to DELTA, then linear; f(0.10) = 1."""
    e = e.clamp(min=0.0)
    h = torch.where(e < DELTA, e * e / (2 * DELTA), e - DELTA / 2)
    return h / (REF_E - DELTA / 2)


def look_dir(fxy, vxy, txy, tok, u):
    """Lookahead direction and length per foot. fxy, vxy, txy (n, 2, 2); tok (n, 2) bool; u (n, 2). -> d (n, 2, 2) unit, L (n, 2)."""
    dt_ = txy - fxy
    lt = dt_.norm(dim=-1)
    use_t = tok & (lt > TMIN)
    vn = vxy.norm(dim=-1)
    dv = vxy / vn.clamp(min=1e-6)[..., None]
    du = u[:, None, :].expand_as(fxy)
    d = torch.where(use_t[..., None], dt_ / lt.clamp(min=1e-6)[..., None], torch.where((vn > VMIN)[..., None], dv, du))
    L = torch.where(use_t, lt.clamp(max=LOOK), torch.full_like(lt, LOOK))
    return d, L


def under_foot(hfun, sole):
    """Highest terrain under the sole points. sole (n, 2, K, 3); hfun(x (n, M), y (n, M)) -> (n, M). -> (n, 2)."""
    n, f, k, _ = sole.shape
    return hfun(sole[..., 0].reshape(n, -1), sole[..., 1].reshape(n, -1)).view(n, f, k).amax(-1)


def lookahead(hfun, origins, d, L):
    """Highest terrain on rays from the origins (n, 2, R, 2) along d (n, 2, 2) over (0, L] (n, 2). -> (n, 2)."""
    n, f, r, _ = origins.shape
    s = torch.linspace(0.0, 1.0, NS, device=origins.device)[1:]
    st = L[..., None] * s                                                     # (n, 2, S)
    px = origins[..., 0, None] + d[..., 0, None, None] * st[:, :, None, :]    # (n, 2, R, S)
    py = origins[..., 1, None] + d[..., 1, None, None] * st[:, :, None, :]
    return hfun(px.reshape(n, -1), py.reshape(n, -1)).view(n, f, -1).amax(-1)


def zones_step(z, gi, n, N, F, fam, clip, P, wp_, lw, u, contact, lift, fr):
    """One control step for the goal envs gi (inside Zones.step). wp_ (n, 2, 4, 3) sole points, lw (n, 2, 5, 3) sole centre line,
    u (n, 2) direction of travel, contact / lift (n, 2), fr (n, 1) fresh. Returns the cost units per goal env (n,) paid this step
    (sum over the feet; x W in the G weight). Keeps the last graded swings in z.ol_last for tests."""
    dev = z.dev
    if getattr(z, "ol_pk", None) is None or z.ol_pk.shape[0] != N:
        z.ol_pk = torch.full((N, 2), NEG, device=dev); z.ol_zl = torch.zeros(N, 2, device=dev)
        z.ol_sw = torch.zeros(N, 2, dtype=torch.bool, device=dev); z.ol_pxy = torch.zeros(N, 2, 2, device=dev)
        z.ol_rs = torch.zeros(N, 2, device=dev); z.ol_new = torch.ones(N, dtype=torch.bool, device=dev)
        z.ol_lxy = torch.zeros(N, 2, 2, device=dev)
    if getattr(z, "ol_um", None) is None or z.ol_um.shape[0] != N:   # metrics_v2: highest terrain under the sole in this swing
        z.ol_um = torch.full((N, 2), NEG, device=dev)
    if getattr(z, "ol_stats", None) is None or z.ol_stats.shape[0] != F:
        z.ol_stats = torch.zeros(F, N_STATS, device=dev)
    frb = fr.reshape(n, -1)[:, :1]                                            # (n, 1)
    fxy = P[gi, :2, :2]
    new = z.ol_new[gi][:, None] | frb
    vxy = torch.where(new[..., None], torch.zeros_like(fxy), (fxy - z.ol_pxy[gi]) / DT)
    z.ol_pxy[gi] = fxy
    z.ol_new[gi] = False
    pw = getattr(z.env, "plan_w", None); pm = getattr(z.env, "plan_m", None)
    if pw is not None and pm is not None:
        txy, tok = pw[gi, :2, :2], pm[gi, :2]
    else:
        txy, tok = fxy, torch.zeros(n, 2, dtype=torch.bool, device=dev)
    d, L = look_dir(fxy, vxy, txy, tok, u)
    hfun = lambda x, y: z._height(x, y, clip)                                 # noqa: E731
    sole = torch.cat((wp_, lw), 2)                                            # (n, 2, 9, 3) true sole
    under = under_foot(hfun, sole)
    look = lookahead(hfun, wp_[..., :2], d, L)
    lift_ok = lift & ~frb
    zl = torch.where(lift_ok, under, z.ol_zl[gi])
    lxy = torch.where(lift_ok[..., None], fxy, z.ol_lxy[gi])
    z.ol_lxy[gi] = lxy
    db_ = lxy - fxy
    lb_ = db_.norm(dim=-1)
    back = lookahead(hfun, wp_[..., :2], db_ / lb_.clamp(min=1e-6)[..., None], lb_.clamp(max=LOOK))
    ref = torch.maximum(torch.maximum(zl, under), torch.maximum(look, back))
    h = sole[..., 2].amin(-1) - ref
    sw = z.ol_sw[gi] | lift_ok
    pk = torch.where(lift_ok, torch.full_like(h, NEG), z.ol_pk[gi])
    rs = torch.where(lift_ok, torch.zeros_like(h), z.ol_rs[gi])
    air = sw & ~contact
    pk = torch.where(air, torch.maximum(pk, h), pk)
    rs = torch.where(air, torch.maximum(rs, (ref - zl).abs()), rs)
    um = torch.where(lift_ok, torch.full_like(h, NEG), z.ol_um[gi])          # metrics_v2 (metric only)
    um = torch.where(air, torch.maximum(um, under), um)
    td = sw & contact
    graded = td & (pk > NEG / 2)
    c = torch.where(graded, cost(pk - M), torch.zeros_like(h))
    ol = graded & (pk > M)
    flat = graded & (rs < FLAT) & ((under - zl).abs() < FLAT)
    z.ol_sw[gi] = sw & ~td
    z.ol_pk[gi] = torch.where(td, torch.full_like(pk, NEG), pk)
    z.ol_zl[gi] = zl
    z.ol_rs[gi] = rs
    z.ol_um[gi] = torch.where(td, torch.full_like(um, NEG), um)   # metrics_v2
    ex = torch.where(ol, pk - M, torch.zeros_like(h))
    cross = graded & ((um - torch.maximum(zl, under)) > CROSS_DZ)              # metrics_v2: crossing swings (eval definition)
    evg = cross | (graded & ((under - zl).abs() > LEVEL_DZ))
    bi = torch.bucketize(pk.clamp(min=-1.0), torch.tensor(PK_EDGES, device=dev))
    oh = torch.nn.functional.one_hot(bi, NB).float()
    z.ol_stats.index_add_(0, fam[gi], torch.cat((torch.stack((graded.float().sum(-1), ol.float().sum(-1), ex.sum(-1), c.sum(-1),
                                                   flat.float().sum(-1), (flat & ol).float().sum(-1), cross.float().sum(-1),
                                                   (cross & ol).float().sum(-1), evg.float().sum(-1), (evg & ol).float().sum(-1)), -1),
                                                   (oh * graded[..., None]).sum(1), (oh * cross[..., None]).sum(1)), -1))
    z.ol_last = dict(gi=gi, graded=graded, cross=cross, evalgraded=evg, peak=torch.where(graded, pk, torch.full_like(pk, NEG)),   # metrics_v2: cross / evalgraded
                     cost=c, flat=flat, rise=rs)
    return c.sum(-1)


def reset(z, ids):
    if getattr(z, "ol_sw", None) is not None:
        z.ol_sw[ids] = False; z.ol_pk[ids] = NEG; z.ol_new[ids] = True; z.ol_rs[ids] = 0.0
    if getattr(z, "ol_um", None) is not None:   # metrics_v2
        z.ol_um[ids] = NEG


def hist_q(h, qs, edges=PK_EDGES, lo=-0.02, hi=0.40):
    """metrics_v2: quantiles from a histogram h (NB,) with inner edges; linear inside a bin; outer bins span [lo, e0] and [e_last, hi]."""
    e = [lo] + list(edges) + [hi]
    n = float(sum(h))
    out = []
    for q in qs:
        if n <= 0:
            out.append(None); continue
        t, c = q * n, 0.0
        for i, x in enumerate(h):
            x = float(x)
            if c + x >= t and x > 0:
                out.append(round(e[i] + (e[i + 1] - e[i]) * (t - c) / x, 4)); break
            c += x
        else:
            out.append(round(e[-1], 4))
    return out


def summary(v, families, w=None):
    """metrics_v2: training log keys from ol_stats v (F, N_STATS) summed over the log window. Every share / mean names its set."""
    w = (W if ON and W > 0 else 0.0) if w is None else w
    t = [float(x) for x in v.sum(0)]
    r = lambda a, b: round(a / b, 4) if b > 0 else 0.0                       # noqa: E731
    if t[0] <= 0:
        return {}
    ha, hc = t[10:10 + NB], t[10 + NB:10 + 2 * NB]
    out = {"overlift/swings_all": int(t[0]), "overlift/share_all": r(t[1], t[0]),
           "overlift/swings_cross": int(t[6]), "overlift/share_cross": r(t[7], t[6]),
           "overlift/swings_evalgraded": int(t[8]), "overlift/share_evalgraded": r(t[9], t[8]),
           "overlift/excess_per_swing_all_m": r(t[2], t[0]), "overlift/excess_over_only_m": r(t[2], t[1]),
           "overlift/cost_per_swing_raw": r(t[3], t[0]), "overlift/cost_per_swing_weighted": round(w * t[3] / t[0], 4),
           "overlift/share_flat_swings": r(t[5], t[4])}
    for lab, h in (("", ha), ("cross_", hc)):
        n = sum(h)
        for q, x in zip((50, 90, 99), hist_q(h, (0.5, 0.9, 0.99))):
            out[f"overlift/peak_{lab}p{q}_m"] = x
        for cm, e in ((10, 0.10), (15, 0.15), (20, 0.20)):
            k = PK_EDGES.index(e) + 1
            out[f"overlift/share_{lab or 'all_'}over_{cm}cm"] = r(sum(h[k:]), n)
    for i, f in enumerate(families):
        if i < v.shape[0] and float(v[i, 0]) > 0:
            a = [float(x) for x in v[i]]
            out["overlift/swings_all_" + f] = int(a[0]); out["overlift/share_all_" + f] = r(a[1], a[0])
            out["overlift/share_cross_" + f] = r(a[7], a[6])
            out["overlift/excess_per_swing_all_" + f] = r(a[2], a[0]); out["overlift/excess_over_only_" + f] = r(a[2], a[1])
    return out
