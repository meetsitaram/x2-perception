"""Approach-side buffer zones (user, 2026-11-29): privileged terrain truth used ONLY in the goal-environment reward and in metrics.

User: "we need to slowly introduce penalty buffer zone on the approaching side of obstacles in incremental manner ... the robot decided
to not move at all [last time] ... it did hurt stair climbs - so we have to not be aggressive and have a evaluation metric";
"these buffer zones are privileged data that only available in training and evaluation criteria but never go into the model run";
"smaller buffer zones initially and gradually increase the buffer area". Nothing here is read by an actor, planner or student input.

Zone (user, 2026-11-29, shape: "use a gaussian kind of area for the buffer zone - higher penalty near the edges, and lower as the
feet swing is far away from the core"). For each foot, rays are cast along the direction of travel u (to the current waypoint; the heading at a station) from sole-level
points of the foot's collision box (toe corners, toe centre, heel centre). A FACE is the first rise of more than RISE (and less than
RISE_MAX) over the ground under the point within the ray; its distance d_f, its top = highest ground within 6 cm past the face. A point
pays a Gaussian field around the face's approach-side edge (the core: the face from the ground up to its top):
    field = exp(-(d_f / SX_eff)^2 - (dz / SZ)^2),  dz = max(0, z - top)  (a point below the top is "at" the face vertically).
Descents and the far side never qualify (no rise ahead). SX_eff = min(SX, spare / 2), spare = (tread - FOOT_L) / 2 the room left on
each side of a centred foot on the tread it stands on (`tread` = from the face back to the previous step): a stair tread keeps a legal
foothold that pays at most exp(-4) = 0.02 (user: the earlier attempt "did hurt stair climbs"). On open ground spare is large: SX.
Penalty (a goal reward term, weight W <= 0, per foot, in [0, 1]) ONLY for a foot in swing (user, 2026-11-29: "this penalty only should be
for the swing - but shouldn't penalize stepping on the 4x4 - which is very important and good in most situations"): max over its points
of the field. A planted foot is never penalised. Over the top the field vanishes: a point above a surface with no rise ahead has no
face (0); once the foot's toe is over the top (landing on it), its heel / mid points count only if they are below the top by more than
1 cm (they would hit the edge), not when they overhang at or above the top as a normal landing on a 4x4 or a tread does.
Stages grow the widths SX, SZ; W stays modest.
Metrics are plain geometry, independent of the stage: toe-to-face distance at touchdown and at lift-off, sole height over the top
when the toe / heel crosses the face line, strikes, and the share of crossing swings that came within 5 / 10 / 15 cm of the edge
(closest sqrt(d_f^2 + dz^2) over the swing).
"""
from __future__ import annotations

import json
import math
import os

import torch

ON = os.environ.get("ACP_ZONE", "0") == "1"
# stages "SX:SZ:W,..." (m, m, reward weight); stage 0 = no zone (identical to the run without it). Widths grow, the weight stays modest.
STAGES = [tuple(float(v) for v in s.split(":")) for s in os.environ.get(
    "ACP_ZONE_STAGES", "0:0:0,0.02:0.01:-2,0.03:0.015:-2,0.04:0.02:-2,0.05:0.025:-2,0.06:0.03:-2,0.08:0.04:-2").split(",") if s]
START = int(os.environ.get("ACP_ZONE_STAGE", "0"))           # stage at the first start (later starts resume from zone_state.json)
AUTO = os.environ.get("ACP_ZONE_AUTO", "1") == "1"           # advance / hold / step back by the guards
STAGE_IT = int(os.environ.get("ACP_ZONE_STAGE_IT", "400"))   # minimum iterations in a stage before it is judged
WIN = int(os.environ.get("ACP_ZONE_WIN", "150"))             # iterations averaged for a guard reading
TOL_SUCC = float(os.environ.get("ACP_ZONE_TOL_SUCC", "0.02"))      # goal success may fall at most this much (absolute) per stage
TOL_STAIR = float(os.environ.get("ACP_ZONE_TOL_STAIR", "0.03"))    # stairs families' success (episode-weighted)
TOL_LVL = float(os.environ.get("ACP_ZONE_TOL_LVL", "0.3"))         # stairs families' mean curriculum level
TOL_STILL = float(os.environ.get("ACP_ZONE_TOL_STILL", "0.01"))    # share of goal steps standing still away from a station
CUM = 1.5                                                          # against the stage-0 baseline the tolerances are 1.5 x

RISE, RISE_MAX = 0.04, 0.45
DS, N_LONG, N_SHORT = 0.02, 21, 16          # long ray 0-0.40 m (toe centre: metrics), short rays 0-0.30 m (toe corners, heel)
BACK_DS, N_BACK = 0.04, 15                  # behind the toe 0.04-0.60 m: the tread length
FOOT_L = 0.22                               # foot collision box length (heel -0.072 to toe 0.148 in the ankle frame)
TOE_X, HEEL_X, HALF_Y, SOLE_Z = 0.148, -0.072, 0.065, -0.073
NEAR = (0.05, 0.10, 0.15)                   # metric: crossing swings that came this close to the edge
NB = 40                                     # histogram bins: toe-to-face 0-0.40 m by 1 cm; margin -0.10-0.30 m by 1 cm
COLS = ("goal_steps", "still_steps", "cross_toe", "near05", "near10", "near15", "margin_toe_sum", "cross_heel", "margin_heel_sum", "strikes",
        "lift_df_sum", "lift_df_n", "pen_swing_sum", "land_after_cross", "touch_near", "touch_in_band", "land_on_top")
INF = 9.0


class Zones:
    def __init__(self, env):
        self.env, dev, N = env, env.dev, env.N
        self.dev = dev
        self.stage = START
        self.SX, self.SZ, self.W = STAGES[START]
        self.pts = torch.tensor([[TOE_X, HALF_Y, SOLE_Z], [TOE_X, -HALF_Y, SOLE_Z], [HEEL_X, 0.0, SOLE_Z], [TOE_X, 0.0, SOLE_Z]], device=dev)
        self.line = torch.stack((torch.linspace(HEEL_X, TOE_X, 5), torch.zeros(5), torch.full((5,), SOLE_Z)), -1).to(dev)
        self.crossed = torch.zeros(N, 2, dtype=torch.bool, device=dev)     # the toe crossed a face during this swing
        self.base_h = torch.zeros(N, 2, device=dev)                         # ground the toe left at that crossing
        self.s_long = torch.arange(N_LONG, device=dev).float() * DS
        self.s_short = torch.arange(N_SHORT, device=dev).float() * DS
        self.s_back = (torch.arange(N_BACK, device=dev).float() + 1) * BACK_DS
        self.arm = torch.zeros(N, 2, 2, dtype=torch.bool, device=dev)   # toe centre / heel saw a face ahead (crossing detection)
        self.arm_base = torch.zeros(N, 2, 2, device=dev)               # ground under the point then
        self.arm_top = torch.zeros(N, 2, 2, device=dev)                # that face's top
        self.edge_min = torch.full((N, 2), INF, device=dev)        # closest approach of the foot to an edge in the current swing
        self.df_lift = torch.full((N, 2), INF, device=dev)
        self.prev_hit = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        self.since_cross = torch.full((N, 2), 99, dtype=torch.long, device=dev)
        self.fresh = torch.ones(N, dtype=torch.bool, device=dev)

    def set_stage(self, k):
        self.stage = k
        self.SX, self.SZ, self.W = STAGES[k]

    def reset(self, ids):
        self.edge_min[ids] = INF; self.crossed[ids] = False; self.arm[ids] = False; self.df_lift[ids] = INF; self.prev_hit[ids] = False; self.since_cross[ids] = 99; self.fresh[ids] = True

    def _ray(self, px, py, u, s, clip):
        B, P = px.shape
        wx = px[..., None] + u[:, 0, None, None] * s
        wy = py[..., None] + u[:, 1, None, None] * s
        return self._height(wx.reshape(B, -1), wy.reshape(B, -1), clip).view(B, P, len(s))

    def _height(self, wx, wy, clip):
        """Terrain.height with the course raster interpolated bilinearly, as the physics heightfield is (Terrain.height takes the
        nearest raster point, which the actor's scan keeps using; this is for the zone geometry only)."""
        T = self.env.terrain
        r = T.raster
        if r is None:
            return T.height(wx, wy, clip)
        T.raster = None
        try:
            top = T.height(wx, wy, clip)                                   # prop boxes and the floor
        finally:
            T.raster = r
        g = r["t"]; nx, ny = g.shape
        fi, fj = (wx - r["x0"]) / r["res"], (wy - r["y0"]) / r["res"]
        i0, j0 = fi.floor().long(), fj.floor().long()
        ax, ay = fi - i0, fj - j0
        def at(i, j):
            ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
            return torch.where(ok, g[i.clamp(0, nx - 1), j.clamp(0, ny - 1)], torch.zeros_like(fi))
        h = (at(i0, j0) * (1 - ax) * (1 - ay) + at(i0 + 1, j0) * ax * (1 - ay) + at(i0, j0 + 1) * (1 - ax) * ay + at(i0 + 1, j0 + 1) * ax * ay)
        return torch.maximum(top, h)

    @staticmethod
    def _face(h, s):
        """First rise of RISE..RISE_MAX over h[..., 0] along the ray: distance (INF if none), top within 6 cm past it."""
        rise = h - h[..., :1]
        isf = (rise > RISE) & (rise < RISE_MAX)
        has = isf.any(-1)
        k = isf.float().argmax(-1)
        ds = float(s[1] - s[0])                               # the face lies between samples k-1 and k: take the midpoint
        df = torch.where(has, (s[k] - ds / 2).clamp(min=0.0), torch.full_like(k, INF, dtype=h.dtype))
        idx = torch.arange(h.shape[-1], device=h.device)
        win = (idx >= k[..., None]) & (idx <= k[..., None] + 3)
        top = torch.where(win, h, torch.full_like(h, -INF)).amax(-1)
        top = torch.where(has, top, h[..., 0])
        return df, top, has

    def step(self, gm, p, R, Rb, P, c_now, c_prev, air, Fz, Fxy, wpt_dist, gxy, speed, fam, F, ep_step, goal_r):
        """Goal envs only. Rb, P: (N, 9, 3, 3) link rotations and (N, 9, 3) link origins (feet = 0, 1). Returns the per-env penalty
        (N,) in [0, 2], per-family sums (F, len(COLS)) and histograms (F, 3, NB)."""
        N = p.shape[0]
        gi = gm.nonzero().squeeze(-1)
        pen = torch.zeros(N, device=self.dev)
        zf = torch.zeros(F, len(COLS), device=self.dev)
        zh = torch.zeros(F, 3, NB, device=self.dev)
        if len(gi) == 0:
            return pen, zf, zh
        n = len(gi)
        clip = self.env.motion.clip_id[self.env.f[gi]]
        # direction of travel: to the waypoint; the pelvis heading near a station
        hd = torch.stack((R[gi, 0, 0], R[gi, 1, 0]), -1)
        hd = hd / hd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        dist = wpt_dist[gi]
        u = torch.where((dist > 0.3).unsqueeze(-1), gxy[gi] / dist.clamp(min=1e-6).unsqueeze(-1), hd)
        # sole points of both feet: (n, 2 feet, 4 points, 3) world: toe-L, toe-R, heel-C, toe-C
        wp_ = P[gi, :2, None, :] + torch.einsum("nfij,pj->nfpi", Rb[gi, :2], self.pts)
        x, y, z = wp_[..., 0].reshape(n, 8), wp_[..., 1].reshape(n, 8), wp_[..., 2].reshape(n, 8)
        sel_s = torch.tensor([0, 1, 2, 4, 5, 6], device=self.dev); sel_c = torch.tensor([3, 7], device=self.dev)
        hs = self._ray(x[:, sel_s], y[:, sel_s], u, self.s_short, clip)                    # (n, 6, 16)
        hl = self._ray(x[:, sel_c], y[:, sel_c], u, self.s_long, clip)                     # (n, 2, 21)
        hb = self._ray(x[:, sel_c], y[:, sel_c], -u, self.s_back, clip)                    # (n, 2, 15)
        df_s, top_s, _ = self._face(hs, self.s_short)
        df_c, top_c, has_c = self._face(hl, self.s_long)                                   # (n, 2)
        h0_c = hl[..., 0]
        brk = ((hb - h0_c[..., None]).abs() > RISE)
        run = torch.where(brk.any(-1), self.s_back[brk.float().argmax(-1)], torch.full_like(h0_c, 1.0))
        spare = ((df_c + run - FOOT_L) / 2).clamp(min=0.01)                               # room each side of a centred foot
        zs = z[:, sel_s].view(n, 2, 3); df_s = df_s.view(n, 2, 3); top_s = top_s.view(n, 2, 3); h0_s = hs[..., 0].view(n, 2, 3)
        zc = z[:, sel_c]
        dz_s = (zs - top_s).clamp(min=0.0)
        dft = torch.minimum(df_s[..., :2].amin(-1), df_c)                                  # toe (any toe point) to face
        contact = c_now[gi, :2]
        over = (h0_c - h0_s[..., 2]) > RISE                                                # toe over a top, heel behind its face
        if self.SX > 0 and self.W != 0:
            sx = torch.minimum(torch.full_like(spare, self.SX), spare / 2)[..., None]
            g_app = torch.exp(-(dz_s / self.SZ) ** 2)                                      # approaching: 1 up to the top, then falls
            g_ovr = (zs < top_s - 0.01).float()                                            # landing on it: only points below the top
            fld = torch.exp(-(df_s / sx) ** 2) * torch.where(over[..., None], g_ovr, g_app)   # INF distance -> 0
            sw = fld.amax(-1) * (~contact).float()                                         # swing only
            pen[gi] = sw.sum(-1)
        else:
            sw = torch.zeros(n, 2, device=self.dev)
        # ---- metrics (geometry only)
        lift = c_prev[gi, :2] & ~contact
        touch = contact & ~c_prev[gi, :2] & (air[gi, :2] >= 5)
        fr = self.fresh[gi].unsqueeze(-1)
        edge = torch.sqrt(df_s.clamp(max=INF) ** 2 + dz_s ** 2).amin(-1)                    # closest point of the foot to the edge
        edge_c = torch.sqrt(df_c.clamp(max=INF) ** 2 + (zc - top_c).clamp(min=0.0) ** 2)
        edge = torch.minimum(edge, edge_c)
        em = torch.where(lift, torch.full_like(edge, INF), self.edge_min[gi])
        self.edge_min[gi] = torch.where(~contact, torch.minimum(em, edge), em)
        self.df_lift[gi] = torch.where(lift, torch.where(has_c, df_c, torch.full_like(df_c, INF)), self.df_lift[gi])
        h0 = torch.stack((h0_c, h0_s[..., 2]), -1)                                         # (n, 2 feet, toe / heel)
        # crossing of the face line (toe centre, heel): the point saw a face within 10 cm ahead (armed, remembering the ground it was
        # on and the face top) and is now above the face's mid height (the 40 mm raster's faces are 4 cm ramps in the physics)
        dfp = torch.stack((df_c, df_s[..., 2]), -1); topp = torch.stack((top_c, top_s[..., 2]), -1)
        arm, ab, at = self.arm[gi] & ~fr.unsqueeze(-1), self.arm_base[gi], self.arm_top[gi]
        half = ab + 0.5 * (at - ab)
        see = dfp < 0.10
        upd = see & ~(arm & (h0 > half))
        ab = torch.where(upd, h0, ab); at = torch.where(upd, topp, at); arm = arm | see
        half = ab + 0.5 * (at - ab)
        cross = arm & (h0 > half) & (~contact).unsqueeze(-1) & (ep_step[gi] > 1)[:, None, None]
        margin = torch.stack((zc, zs[..., 2]), -1) - at                                    # sole height over the face top at the line
        arm = arm & ~cross & ~((dfp > 0.20) & (h0 <= half))
        self.arm[gi], self.arm_base[gi], self.arm_top[gi] = arm, ab, at
        cr_t = cross[..., 0]
        self.base_h[gi] = torch.where(cr_t & ~self.crossed[gi], ab[..., 0], self.base_h[gi])
        self.crossed[gi] = torch.where(lift, False, self.crossed[gi]) | cr_t
        # landing after a crossing: on top of the obstacle when the highest ground under the sole's centre line is above the ground the
        # toe left (by RISE) and the sole rests on it (within 3 cm)
        lw = P[gi, :2, None, :] + torch.einsum("nfij,pj->nfpi", Rb[gi, :2], self.line)    # (n, 2, 5, 3)
        hline = self._height(lw[..., 0].reshape(n, 10), lw[..., 1].reshape(n, 10), clip).view(n, 2, 5).amax(-1)
        land = touch & self.crossed[gi]
        on_top = land & (hline > self.base_h[gi] + RISE) & ((lw[..., 2].amin(-1) - hline).abs() < 0.03)
        self.crossed[gi] = self.crossed[gi] & ~touch
        self.since_cross[gi] = torch.where(cross.any(-1), 0, (self.since_cross[gi] + 1).clamp(max=99))
        near = (df_s.amin(-1) < 0.15) | (df_c < 0.15) | (self.since_cross[gi] < 10)
        hit = (Fxy[gi, :2] - 0.5 * Fz[gi, :2] - 20.0) > 0                                  # the eval's side-hit force test
        strike = hit & ~self.prev_hit[gi] & near & ~c_prev[gi, :2]                         # ... on a foot that was in the air: an impact
        self.prev_hit[gi] = hit
        self.fresh[gi] = False
        still = (dist > goal_r) & (speed[gi] < 0.1)
        fg = fam[gi]
        ct, chh = cross[..., 0], cross[..., 1]
        emin = self.edge_min[gi]
        lifted_ok = ct & (self.df_lift[gi] < INF)
        tn = touch & has_c
        cols = torch.stack((torch.ones(n, device=self.dev), still.float(), ct.float().sum(-1),
                            (ct & (emin < NEAR[0])).float().sum(-1), (ct & (emin < NEAR[1])).float().sum(-1), (ct & (emin < NEAR[2])).float().sum(-1),
                            (margin[..., 0] * ct).sum(-1), chh.float().sum(-1), (margin[..., 1] * chh).sum(-1), strike.float().sum(-1),
                            torch.where(lifted_ok, self.df_lift[gi], torch.zeros_like(df_c)).sum(-1), lifted_ok.float().sum(-1),
                            sw.sum(-1), land.float().sum(-1), tn.float().sum(-1), (tn & (df_c < 0.05)).float().sum(-1), on_top.float().sum(-1)), -1)
        zf.index_add_(0, fg, cols)
        b_td = (df_c / 0.01).long().clamp(0, NB - 1); b_m = ((margin[..., 0] + 0.10) / 0.01).long().clamp(0, NB - 1)
        b_l = (self.df_lift[gi].clamp(max=0.399) / 0.01).long().clamp(0, NB - 1)
        for f2 in range(2):
            zh[:, 0].index_put_((fg, b_td[:, f2]), tn[:, f2].float(), accumulate=True)
            zh[:, 1].index_put_((fg, b_m[:, f2]), ct[:, f2].float(), accumulate=True)
            zh[:, 2].index_put_((fg, b_l[:, f2]), lifted_ok[:, f2].float(), accumulate=True)
        return pen, zf, zh


def quantile_from_hist(h, q, lo, w):
    """q-quantile of a 1-cm histogram (lower edge lo, bin width w); None when empty."""
    tot = float(h.sum())
    if tot <= 0:
        return None
    c = torch.cumsum(h, 0) / tot
    k = int((c >= q).float().argmax())
    return round(lo + (k + 0.5) * w, 3)


class ZoneSchedule:
    """Stage controller (in train.py, once per iteration). The state persists in <run>/zone_state.json across supervisor restarts."""

    def __init__(self, run, zones, families, it0):
        self.path = os.path.join(run, "zone_state.json")
        self.z, self.fams = zones, list(families)
        self.stairs = [i for i, f in enumerate(self.fams) if "stair" in f]
        self.st = dict(stage=START, stage_start=it0, base=None, base0=None, fails=0, backs={}, cap=len(STAGES) - 1, history=[],
                       hist=None, last_check=it0)
        if os.path.exists(self.path):
            self.st.update(json.load(open(self.path)))
        self.z.set_stage(self.st["stage"])
        self.win = []

    def _save(self):
        tmp = self.path + ".tmp"
        json.dump(self.st, open(tmp, "w")); os.replace(tmp, self.path)

    @staticmethod
    def _rate(rows, a, b):
        sa, sb = sum(r[a] for r in rows), sum(r[b] for r in rows)
        return sa / sb if sb > 0 else None

    def reading(self):
        w = self.win[-WIN:]
        lv = [r["stair_lvl"] for r in w if r["stair_lvl"] is not None]
        return dict(succ=self._rate(w, "succ", "eps"), stair=self._rate(w, "st_succ", "st_eps"), stair_lvl=sum(lv) / len(lv) if lv else None,
                    still=self._rate(w, "still", "steps"), entry=self._rate(w, "cz", "ct"))

    def _ok(self, c, b, k):
        why = []
        if b is None:
            return True, why
        for key, tol, sign in (("succ", TOL_SUCC, -1), ("stair", TOL_STAIR, -1), ("stair_lvl", TOL_LVL, -1), ("still", TOL_STILL, 1)):
            if c[key] is None or b[key] is None:
                continue
            if sign < 0 and c[key] < b[key] - k * tol:
                why.append(f"{key} {c[key]:.3f} < {b[key]:.3f} - {k * tol:.3f}")
            if sign > 0 and c[key] > b[key] + k * tol:
                why.append(f"{key} {c[key]:.3f} > {b[key]:.3f} + {k * tol:.3f}")
        return not why, why

    def update(self, it, it_fam, zf, zh, goal_eps, goal_succ, g_level, g_fam, gm):
        """it_fam (F, 7) from env info (episodes, successes, ...), zf (F, C) and zh (F, 3, NB) summed over the iteration."""
        st = self.st
        lv = [float(g_level[gm & (g_fam == i)].float().mean()) for i in self.stairs if bool((gm & (g_fam == i)).any())]
        row = dict(eps=goal_eps, succ=goal_succ,
                   st_eps=float(sum(it_fam[i, 0] for i in self.stairs)) if it_fam is not None else 0.0,
                   st_succ=float(sum(it_fam[i, 1] for i in self.stairs)) if it_fam is not None else 0.0,
                   stair_lvl=sum(lv) / len(lv) if lv else None,
                   still=float(zf[:, 1].sum()), steps=float(zf[:, 0].sum()), ct=float(zf[:, 2].sum()), cz=float(zf[:, 4].sum()))
        self.win.append(row); self.win = self.win[-WIN:]
        h = zh.sum(0).tolist()
        st["hist"] = h if st["hist"] is None else [[a + b for a, b in zip(x, y)] for x, y in zip(st["hist"], h)]
        log = {}
        if AUTO and len(self.win) >= WIN and it - st["stage_start"] >= STAGE_IT and it - st["last_check"] >= WIN:
            st["last_check"] = it
            c = self.reading()
            if st["base"] is None:                                     # first judged window of the first stage = the baseline
                st["base"] = st["base0"] = c
            ok1, why1 = self._ok(c, st["base"], 1.0)
            ok0, why0 = self._ok(c, st["base0"], CUM)
            k = st["stage"]
            if ok1 and ok0:
                if k < st["cap"]:
                    self._go(it, k + 1, "advance", c)
                st["fails"] = 0
            else:
                st["fails"] += 1
                if st["fails"] >= 2 and k > 0:
                    st["backs"][str(k)] = st["backs"].get(str(k), 0) + 1
                    if st["backs"][str(k)] >= 2:
                        st["cap"] = k - 1
                    self._go(it, k - 1, "step back: " + "; ".join(why1 + why0), c)
                else:
                    st["history"].append(dict(it=it, stage=k, action="hold: " + "; ".join(why1 + why0), reading=c))
            self._save()
        elif it % 50 == 0:
            self._save()
        log.update({"zone/stage": self.z.stage, "zone/SX": self.z.SX, "zone/SZ": self.z.SZ, "zone/W": self.z.W})
        return log

    def _go(self, it, k, why, c):
        st = self.st
        st["history"].append(dict(it=it, stage_from=st["stage"], stage_to=k, action=why, reading=c))
        print(f"[zone] iteration {it}: stage {st['stage']} -> {k} ({why}); reading {c}", flush=True)
        st["stage"], st["stage_start"], st["fails"] = k, it, 0
        st["base"] = c
        self.z.set_stage(k)


def family_logs(fams, zf, zh):
    """Per-family and overall metric keys for metrics.jsonl."""
    out = {}
    def put(sfx, r, hh):
        g = max(float(r[0]), 1.0); ct = float(r[2]); ch = float(r[7])
        out["zone/still_share" + sfx] = round(float(r[1]) / g, 4)
        out["zone/crossings" + sfx] = int(ct)
        if ct > 0:
            for j, d in enumerate(NEAR):
                out[f"zone/cross_within_{int(d * 100):02d}cm" + sfx] = round(float(r[3 + j]) / ct, 4)
            out["zone/margin_toe_mean" + sfx] = round(float(r[6]) / ct, 4)
            out["zone/margin_toe_p10" + sfx] = quantile_from_hist(hh[1], 0.10, -0.10, 0.01)
            out["zone/strikes_per_crossing" + sfx] = round(float(r[9]) / ct, 4)
        if ch > 0:
            out["zone/margin_heel_mean" + sfx] = round(float(r[8]) / ch, 4)
        if float(r[11]) > 0:
            out["zone/lift_toe_to_face_mean" + sfx] = round(float(r[10]) / float(r[11]), 4)
            out["zone/lift_toe_to_face_p10" + sfx] = quantile_from_hist(hh[2], 0.10, 0.0, 0.01)
        if float(r[14]) > 0:
            out["zone/touch_within_05cm" + sfx] = round(float(r[15]) / float(r[14]), 4)
            for q in (0.05, 0.10, 0.50):
                out[f"zone/touch_toe_to_face_p{int(q * 100):02d}" + sfx] = quantile_from_hist(hh[0], q, 0.0, 0.01)
        out["zone/pen_swing_per_step" + sfx] = round(float(r[12]) / g, 5)
        if float(r[13]) > 0:
            out["zone/landed_on_top_share" + sfx] = round(float(r[16]) / float(r[13]), 4)   # crossings that put the foot on the obstacle
            out["zone/landings_after_crossing" + sfx] = int(r[13])
    put("", zf.sum(0), zh.sum(0))
    for i, f in enumerate(fams):
        if float(zf[i, 0]) > 0:
            put("/" + f, zf[i], zh[i])
    return out
