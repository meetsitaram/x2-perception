"""fix31m (2026-12-02, user via the coordinator): with the padded ring (ACP_RING_PAD=1 + ACP_RING_FACE_ALL=1),
  REWARDS and PLANNER GRADES fire on the PADDED ring tips ("strikes and toe-on-face still weight 0 - but these will be at the ring sphere
  tips right?"), while METRICS keep measuring the TRUE foot ("The metrics and evals should only consider the toe distances instead of
  the ring tips"), so numbers stay comparable with every earlier run. Applied after patch_fix31r.py; active only when env.ring_all.
Padded (reward / grades): face force = horizontal force on all ring spheres (fix31r); strike / graze onset also on any ring touch over
  20 N (heel / side pads included: graze unless the toe is at a face ahead); trip window seeded by a strike OR graze; toe-on-face
  (face_stance), crossing grades (hs), step marks, walk score, stair grades, lambda rates: unchanged code, now fed by the padded events.
True size (metrics): a ring contact is a TRUE contact when its MuJoCo distance is <= -(pad beyond the outline) + 2 mm (the true ring
  sphere would touch: the outline is at the face). True foot forces = all foot forces - padded ring forces + true ring forces. True
  strike / graze / trip / crossing-grade latches and the true toe-on-face run the original rules on those forces. Metrics switched to
  the true events: zone/* strikes, grazes, trips, strike severity, grade_clean / grade_low (zone/strikes_per_crossing ...), approach/
  rate_face_before_lift (the logged value; the lambda keeps the padded rate) and its lead / trail split, liftbin hit share. Padded counts
  logged as ring_pad/strikes, ring_pad/grazes, ring_pad/trips, ring_pad/rate_face_before_lift (+ true/strikes ... for the same window).
NOT split (padded, documented): walk-score fields of walks.jsonl and pq3 grade-code metrics (the planner's signal), stairs up / down unsafe
  metrics (pq3 stair grades, d_nflag nosing contact which also drives the desc_nosing reward), clearance margins are geometric (true).
Usage: python3 patch_fix31m.py CODE_DIR [--dry-run]  (idempotent)."""
import os
import sys

code, dry = sys.argv[1], "--dry-run" in sys.argv
N_EDIT = [0]


def edit(path, anchor, new, mode, tag):
    s = open(path).read()
    if tag in s:
        print("skip", os.path.basename(path), tag[:50]); return
    n = s.count(anchor)
    if n != 1:
        sys.exit(f"FAIL anchor count {n} in {path} for {tag}")
    s2 = s.replace(anchor, anchor + new if mode == "after" else (new + anchor if mode == "before" else new))
    print("edit", os.path.basename(path), tag[:50]); N_EDIT[0] += 1
    if not dry:
        open(path, "w").write(s2)


# ---------------- acp/env.py (inside fix31r's POOL block): padded / true ring forces per foot
EN = f"{code}/acp/env.py"
edit(EN, "            self.geom_ring = gr_\n",
     "            self.geom_ring_toe = torch.tensor([\"_ring_toe_\" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g_) or \"\")   # fix31m\n"
     "                                               for g_ in range(m.ngeom)], dtype=torch.bool, device=dev)\n"
     "            from gear_sonic.supermimic.assets import ring_geometry as _rgeo\n"
     "            _rr, _ri = _rgeo()\n"
     "            self.ring_true_d = -(float(_ri[0][1]) + float(_rr) - 0.148) + 0.002   # true contact: the outline at the face (2 mm tol.)\n"
     "            self.c_dist = wp.to_torch(self.dd.contact.dist)\n"
     "            self.F_ring_z = torch.zeros(N, 2, device=dev); self.F_true_xy = torch.zeros(N, 2, device=dev)\n"
     "            self.F_true_z = torch.zeros(N, 2, device=dev); self.F_ring_toe_xy = torch.zeros(N, 2, device=dev)\n"
     "            self.F_true_toe_xy = torch.zeros(N, 2, device=dev)\n",
     "after", "fix31m\n")
edit(EN, "            self.F_ring_xy = torch.zeros(self.N * 2, device=self.dev).index_add_(0, w * 2 + rg2_.clamp(min=0), fxy * okr2_).view(self.N, 2)\n",
     "            ix2_ = w * 2 + rg2_.clamp(min=0)                            # fix31m: padded z, true-size (deep) contacts, toe spheres\n"
     "            deep_ = okr2_ * (self.c_dist <= self.ring_true_d).float()\n"
     "            toe2_ = self.geom_ring_toe[torch.where(env0, g[:, 1], g[:, 0])].float()\n"
     "            z2_ = lambda v_: torch.zeros(self.N * 2, device=self.dev).index_add_(0, ix2_, v_).view(self.N, 2)   # noqa: E731\n"
     "            self.F_ring_z, self.F_true_xy, self.F_true_z = z2_(fz * okr2_), z2_(fxy * deep_), z2_(fz * deep_)\n"
     "            self.F_ring_toe_xy, self.F_true_toe_xy = z2_(fxy * okr2_ * toe2_), z2_(fxy * deep_ * toe2_)\n",
     "after", "fix31m: padded z, true-size (deep) contacts")

# ---------------- acp/zones.py
ZN = f"{code}/acp/zones.py"
edit(ZN, "        hit = horiz & airb & (front | edge_pt) & ~landing\n",
     "        rf_ = bool(getattr(self.env, \"ring_all\", False))                 # fix31m: padded ring -> strike / graze onset on any ring touch\n"
     "        if rf_:\n"
     "            hit = horiz & airb & (front | edge_pt | (self.env.F_ring_xy[gi] > NT.F_FACE)) & ~landing\n"
     "        else:\n"
     "            hit = horiz & airb & (front | edge_pt) & ~landing\n",
     "replace", "fix31m: padded ring -> strike / graze onset")
edit(ZN, "        self.prev_hit[gi] = hit\n",
     "        if rf_:                                                           # fix31m: TRUE-size events for the metrics (original rule)\n"
     "            if getattr(self, \"m_age\", None) is None or self.m_age.shape[0] != N:\n"
     "                self.m_age = torch.full((N, 2), 99, dtype=torch.long, device=self.dev); self.m_prev_hit = torch.zeros(N, 2, dtype=torch.bool, device=self.dev)\n"
     "                self.m_sw_hit = torch.zeros_like(self.m_prev_hit); self.m_face_stance = torch.zeros_like(self.m_prev_hit)\n"
     "                self.m_trip_t = torch.full((N,), 99, dtype=torch.long, device=self.dev); self.m_trip_v = torch.zeros(N, 2, device=self.dev)\n"
     "                self.m_trip_c = torch.ones(N, device=self.dev)\n"
     "                self.ring_pad_stats = torch.zeros(6, device=self.dev); self.m_counts = torch.zeros(3, device=self.dev)\n"
     "            E_ = self.env\n"
     "            FxyT = Fxy[gi, :2] - E_.F_ring_xy[gi] + E_.F_true_xy[gi]\n"
     "            FzT = Fz[gi, :2] - E_.F_ring_z[gi] + E_.F_true_z[gi]\n"
     "            hitT = (FxyT > 1.1 * FzT + 1.0) & airb & (front | edge_pt) & ~landing\n"
     "            evT = hitT & ~self.m_prev_hit[gi] & (self.m_age[gi] >= 5)\n"
     "            strikeT, grazeT = evT & front, evT & ~front\n"
     "            sevT = ((FxyT - FzT) / 150.0).clamp(0.2, 1.0)\n"
     "            self.m_age[gi] = torch.where(evT, 0, (self.m_age[gi] + 1).clamp(max=99)); self.m_prev_hit[gi] = hitT\n",
     "after", "fix31m: TRUE-size events for the metrics")
edit(ZN, "        trip = torch.zeros(n, dtype=torch.bool, device=self.dev)\n",
     "        tripT = torch.zeros(n, dtype=torch.bool, device=self.dev)        # fix31m: true-size trip (metrics; rf_ only)\n",
     "after", "fix31m: true-size trip (metrics")
edit(ZN, "            any_s = strike.any(-1)\n",
     "            any_s = (strike | graze).any(-1) if rf_ else strike.any(-1)     # fix31m: a padded heel / side touch can start a trip\n",
     "replace", "fix31m: a padded heel / side touch can start a trip")
edit(ZN, "            self.trip_t[gi], self.trip_v[gi], self.trip_c[gi] = tt, tv, tc\n",
     "            if rf_:                                                       # fix31m: the same trip rule seeded by TRUE strikes\n"
     "                aT_ = strikeT.any(-1)\n"
     "                ttT = torch.where(aT_, 0, (self.m_trip_t[gi] + 1).clamp(max=99))\n"
     "                tvT = torch.where(aT_.unsqueeze(-1), vg.to(self.m_trip_v.dtype), self.m_trip_v[gi]); tcT = torch.where(aT_, cz.to(self.m_trip_c.dtype), self.m_trip_c[gi])\n"
     "                dtT = (torch.acos(cz.clamp(-1, 1)) - torch.acos(tcT.clamp(-1, 1))).abs()\n"
     "                tripT = (ttT > 0) & (ttT <= 15) & (((vg - tvT).norm(dim=-1) >= 0.3) | (dtT >= 0.0873))\n"
     "                if ka is not None:\n"
     "                    tripT = tripT & ~(ka[gi] <= ttT)\n"
     "                ttT = torch.where(tripT, torch.full_like(ttT, 99), ttT)\n"
     "                self.m_trip_t[gi], self.m_trip_v[gi], self.m_trip_c[gi] = ttT, tvT, tcT\n",
     "after", "fix31m: the same trip rule seeded by TRUE strikes")
edit(ZN, "        self.sw_hit[gi] = hs & ~land_g\n",
     "        if rf_:                                                           # fix31m: true-size crossing grade latch (metrics) + counts\n"
     "            hsT = self.m_sw_hit[gi] | evT | tripT.unsqueeze(-1)\n"
     "            g_cleanT, g_lowT = land_g & ~hsT, land_g & hsT\n"
     "            self.m_sw_hit[gi] = hsT & ~land_g\n"
     "            self.ring_pad_stats += torch.stack((strike.float().sum(), graze.float().sum(), trip.float().sum(),\n"
     "                                                strikeT.float().sum(), grazeT.float().sum(), tripT.float().sum()))\n",
     "after", "fix31m: true-size crossing grade latch")
edit(ZN, "            fsn_q = fsn                                                    # POOL: kept for pq_step (face_stance is cleared below)\n",
     "            if rf_:                                                       # fix31m: TRUE toe on the face before lift-off (metrics)\n"
     "                f_toeT = (self.env.F_part_xy[gi, :2] - self.env.F_ring_toe_xy[gi] + self.env.F_true_toe_xy[gi]) if NT.TOE_ONLY else FxyT\n"
     "                fforceT = NT.face_force(front_any, FxyT, f_toeT, NT.TOE_ONLY)\n"
     "                fsnT = self.m_face_stance[gi] | (contact & (fforceT > 0))\n",
     "after", "fix31m: TRUE toe on the face before lift-off")
edit(ZN, "            self.app_counts[:3] += torch.stack((cnt_.float().sum(), (cnt_ & (self.df_lift_a[gi] < AT.D_STANCE)).float().sum(), (cnt_ & fsn).float().sum()))\n",
     "            if rf_:                                                       # fix31m: true / padded toe-on-face crossings (logged)\n"
     "                self.m_counts += torch.stack(((cnt_ & fsnT).float().sum(), (cnt_ & fsn).float().sum(), cnt_.float().sum()))\n",
     "after", "fix31m: true / padded toe-on-face crossings")
edit(ZN, "(led & fsn).float().sum(-1)", "(led & (fsnT if rf_ else fsn)).float().sum(-1)", "replace", "(led & (fsnT if rf_ else fsn))")
edit(ZN, "(trl & fsn).float().sum(-1)", "(trl & (fsnT if rf_ else fsn)).float().sum(-1)", "replace", "(trl & (fsnT if rf_ else fsn))")
edit(ZN, "            self.face_stance[gi] = fsn & ~ct_\n",
     "            if rf_:\n"
     "                self.m_face_stance[gi] = fsnT & ~ct_                   # fix31m\n",
     "after", "self.m_face_stance[gi] = fsnT & ~ct_")
edit(ZN, "self.lb_stats[1].index_add_(0, self.pq3_lb[gi][lg_ & hs], torch.ones(int((lg_ & hs).sum()), device=self.dev))",
     "self.lb_stats[1].index_add_(0, self.pq3_lb[gi][lg_ & (hsT if rf_ else hs)], torch.ones(int((lg_ & (hsT if rf_ else hs)).sum()), device=self.dev))",
     "replace", "lg_ & (hsT if rf_ else hs)")
edit(ZN, "(margin[..., 1] * chh).sum(-1), strike.float().sum(-1),",
     "(margin[..., 1] * chh).sum(-1), (strikeT if rf_ else strike).float().sum(-1),", "replace", "(strikeT if rf_ else strike).float().sum(-1),")
edit(ZN, "graze.float().sum(-1), trip.float(), (strike.float() * sev).sum(-1),",
     "(grazeT if rf_ else graze).float().sum(-1), (tripT if rf_ else trip).float(), ((strikeT.float() * sevT) if rf_ else (strike.float() * sev)).sum(-1),",
     "replace", "(grazeT if rf_ else graze).float().sum(-1)")
edit(ZN, "g_clean.float().sum(-1), g_low.float().sum(-1), torch.zeros(n, device=self.dev),",
     "(g_cleanT if rf_ else g_clean).float().sum(-1), (g_lowT if rf_ else g_low).float().sum(-1), torch.zeros(n, device=self.dev),",
     "replace", "(g_cleanT if rf_ else g_clean).float().sum(-1)")
edit(ZN, "(strike & ~fired).float().sum(-1), (trip & self.trip_p[gi]).float(), (trip & ~self.trip_p[gi]).float()",
     "((strikeT if rf_ else strike) & ~fired).float().sum(-1), ((tripT if rf_ else trip) & self.trip_p[gi]).float(), ((tripT if rf_ else trip) & ~self.trip_p[gi]).float()",
     "replace", "((strikeT if rf_ else strike) & ~fired)")
edit(ZN, '        if getattr(self, "sl_up", None) is not None:                   # smpf r7: stair-landing latch per episode\n',
     '        if getattr(self, "m_age", None) is not None:                  # fix31m: true-size latches per episode\n'
     '            self.m_age[ids] = 99; self.m_prev_hit[ids] = False; self.m_sw_hit[ids] = False; self.m_face_stance[ids] = False; self.m_trip_t[ids] = 99\n',
     "before", "fix31m: true-size latches per episode")

# ---------------- acp/train.py: log the true value under the old key, the padded one under ring_pad/*
TR = f"{code}/acp/train.py"
edit(TR, '                f31so_ = getattr(env.zones, "so_stats", None)              # fix31b: clean step-overs seen / paid\n',
     '                f31m_ = getattr(env.zones, "ring_pad_stats", None)         # fix31m: padded (reward / grades) vs true-size (metric) events\n'
     '                if f31m_ is not None:\n'
     '                    f31v_ = (D._ar(f31m_.clone()) if D.ON else f31m_.clone()).tolist(); f31m_.zero_()\n'
     '                    mrow.update({"ring_pad/strikes": int(f31v_[0]), "ring_pad/grazes": int(f31v_[1]), "ring_pad/trips": int(f31v_[2]),\n'
     '                                 "true/strikes": int(f31v_[3]), "true/grazes": int(f31v_[4]), "true/trips": int(f31v_[5])})\n'
     '                f31c_ = getattr(env.zones, "m_counts", None)\n'
     '                if f31c_ is not None:\n'
     '                    f31v_ = (D._ar(f31c_.clone()) if D.ON else f31c_.clone()).tolist(); f31c_.zero_()\n'
     '                    if f31v_[2] > 0:                                     # the logged rate = TRUE foot; lambda used the padded one\n'
     '                        mrow["approach/rate_face_before_lift"] = round(f31v_[0] / f31v_[2], 4)\n'
     '                        mrow["ring_pad/rate_face_before_lift"] = round(f31v_[1] / f31v_[2], 4)\n',
     "before", "fix31m: padded (reward / grades) vs true-size")
print(f"done ({N_EDIT[0]} edits)" + (" (dry run)" if dry else ""))
