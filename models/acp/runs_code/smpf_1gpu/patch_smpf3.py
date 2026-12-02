"""smpf r4 (2026-12-02, user yes; reviewed and reworked from patch_smpf3_DRAFT.py). Two switches, default off:

ACP_PQ3_REF_MARKS=1  reference and harvest walks get the same step marks as goal walks. A second Zones instance (env.zones_ref) is stepped
    on the recorded reference envs only (first rec.n envs that are not goal envs). Its reward, penalty, strike cost, approach terms and
    metrics are discarded and its perturbation is never applied (apply_pert runs on env.zones only), so the tracker reward and the physics
    are unchanged; only its per-step grades (pq3_g/k/gap/clr/stp) reach the recorder for those rows. Walking direction = pelvis heading.
    Family per reference env from its set name: harvest_release@<family> -> that goal family; other sets whose file name says stairs
    (stair*, gs*) -> ext_stairs (stair-landing and riser rules); every other set -> blocks (face-crossing rules).
    Metrics: pq3 bin / grade metrics and the clearance / step values stay goal-only (comparable with r1-r3); new rows
    pq3/tgt_w0_share_{goal,harvest,ref,archive} (share of occupied planner targets at weight 0 per source).
ACP_PQ3_CLOSE_W0=1   a crossing foot that lifts off with the executed toe-to-face under BAND_M (df_lift_a, the BAND measurement) grades the
    crossing BAD with weight 0 (stance clause) even with no contact: onset_weights then gives weight 0 to the touchdown that foot lifted from
    (its pre-crossing stance foothold), as for every BAD crossing (also its landing and the other foot's stance during the swing).
    Not applied to stair families (X2 foot 0.22 m vs treads 0.24-0.25 m: toe near the next riser is normal there).
Usage: python patch_smpf3.py <code dir>"""
import sys
C = sys.argv[1]


def sub(path, old, new):
    p = f"{C}/{path}"
    s = open(p).read()
    assert s.count(old) == 1, (path, s.count(old), old[:90])
    open(p, "w").write(s.replace(old, new))


# ---------------- pq3.py
sub("acp/pq3.py",
    'STANCE_W0 = W0_CLAUSES == "stance"\n',
    'STANCE_W0 = W0_CLAUSES == "stance"\n'
    '# smpf r4 (2026-12-02, user yes): reference / harvest walks graded too (env.zones_ref, grades only; acp/env.py POOL block)\n'
    'REF_MARKS = os.environ.get("ACP_PQ3_REF_MARKS", "0") == "1"\n'
    '# smpf r4 (user: "the previous step landing at that spot needs to be improved as well"): lift-off toe-to-face < BAND_M -> BAD, weight 0\n'
    'CLOSE_W0 = os.environ.get("ACP_PQ3_CLOSE_W0", "0") == "1"\n'
    'SRC_NAMES = ("goal", "harvest", "ref")                   # source of a recorded walk (Recorder.src_tbl: 0 goal, 1 harvest, 2 other)\n'
    'ARCH = [0.0, 0.0]                                       # archive planner samples: occupied targets at weight 0, occupied targets\n')
sub("acp/pq3.py",
    'def set_it(it):\n',
    'def close_latch(prev, rs, ct, df_lift):\n'
    '    """smpf r4 (ACP_PQ3_CLOSE_W0): per-swing latch, reset at the lift-off (rs): set once the toe crosses a face (ct) in a swing whose\n'
    '    lift-off toe-to-face (df_lift, zones.df_lift_a) was under BAND_M. All (n, 2) tensors; returns the new latch."""\n'
    '    return (prev & ~rs) | (ct & (df_lift < BAND_M))\n'
    '\n'
    '\n'
    'def set_it(it):\n')
sub("acp/pq3.py",
    '        n = self.s.get("tgt_n", 0.0)                       # smpf (2026-12-02): share of occupied planner targets at weight 0\n',
    '        for nm in SRC_NAMES:                                # smpf r4: per source\n'
    '            n_ = self.s.get(f"tgt_n_{nm}", 0.0)\n'
    '            if n_ > 0:\n'
    '                r[f"pq3/tgt_n_{nm}"] = int(n_); r[f"pq3/tgt_w0_share_{nm}"] = round(self.s.get(f"tgt_w0_{nm}", 0.0) / n_, 4)\n'
    '        if ARCH[1] > 0:\n'
    '            r["pq3/tgt_n_archive"] = int(ARCH[1]); r["pq3/tgt_w0_share_archive"] = round(ARCH[0] / ARCH[1], 4)\n'
    '        n = self.s.get("tgt_n", 0.0)                       # smpf (2026-12-02): share of occupied planner targets at weight 0\n')

# ---------------- zones.py: CLOSE_W0 latch in the pq3 grading block
sub("acp/zones.py",
    "                g_bad = torch.where(stf_, hs | giant_, bad_ | hs | on_top | giant_)          # stair risers: strikes / trips (up rule)\n",
    "                # POOL> smpf r4 (ACP_PQ3_CLOSE_W0): toe-to-face at lift-off < BAND_M -> BAD (weight 0), no contact needed; not on stairs\n"
    "                if PQ3.CLOSE_W0:\n"
    "                    if getattr(self, \"pq3_close\", None) is None or self.pq3_close.shape[0] != N:\n"
    "                        self.pq3_close = torch.zeros(N, 2, dtype=torch.bool, device=self.dev)\n"
    "                    close_ = PQ3.close_latch(self.pq3_close[gi], rs_, ct_, self.df_lift_a[gi]) & ~stf_\n"
    "                else:\n"
    "                    close_ = torch.zeros_like(ct_)\n"
    "                # <POOL\n"
    "                g_bad = torch.where(stf_, hs | giant_, bad_ | hs | on_top | giant_ | close_)          # stair risers: strikes / trips (up rule)\n")
sub("acp/zones.py",
    "                    w0_ = stf_ | fs_ | hs | giant_\n",
    "                    w0_ = stf_ | fs_ | hs | giant_ | close_                     # smpf r4: close_ is all False unless ACP_PQ3_CLOSE_W0\n")
sub("acp/zones.py",
    "                xd_ = xd_ & ~land_g\n",
    "                if PQ3.CLOSE_W0:                                           # smpf r4: latch cleared at the landing it graded\n"
    "                    self.pq3_close[gi] = close_ & ~land_g\n"
    "                xd_ = xd_ & ~land_g\n")

# ---------------- pool.py: archive weight-0 counter
sub("acp/pool.py",
    "        a = arch.sample(n_a, gen)\n",
    "        a = arch.sample(n_a, gen)\n"
    "        if PQ3.LOG:                                                     # smpf r4: archive targets at weight 0 (metrics only)\n"
    "            oa_ = a[4].bool()\n"
    "            PQ3.ARCH[0] += float((oa_ & (a[5] == 0)).sum()); PQ3.ARCH[1] += float(oa_.sum())\n")

# ---------------- planner.py: goal-only bin metrics, per-source target counts, goal-only clearance / step values
sub("acp/planner.py",
    "                self.p3log.events(out_, ow_ if POOL.PQ3.FHW else torch.ones_like(ow_), nev_)\n",
    "                out_m = out_\n"
    "                if out_ is not None and getattr(self, \"src_tbl\", None) is not None:   # smpf r4: bin / grade metrics from goal walks only\n"
    "                    sg_ = self.src_tbl[self.clip[i].clamp(min=0)][out_[1]] == 0\n"
    "                    out_m = tuple(x[sg_] for x in out_)\n"
    "                self.p3log.events(out_m, ow_ if POOL.PQ3.FHW else torch.ones_like(ow_), nev_)\n")
sub("acp/planner.py",
    "            self.p3log.add(\"tgt_n\", o_.sum()); self.p3log.add(\"tgt_w0\", (o_ & (w_ == 0)).sum())\n",
    "            self.p3log.add(\"tgt_n\", o_.sum()); self.p3log.add(\"tgt_w0\", (o_ & (w_ == 0)).sum())\n"
    "            if getattr(self, \"src_tbl\", None) is not None:                  # smpf r4: per source (goal / harvest / other reference)\n"
    "                s_ = self.src_tbl[self.clip[i].clamp(min=0)][e]\n"
    "                for j_, nm_ in enumerate(POOL.PQ3.SRC_NAMES):\n"
    "                    m_ = o_ & (s_ == j_).unsqueeze(-1)\n"
    "                    self.p3log.add(\"tgt_n_\" + nm_, m_.sum()); self.p3log.add(\"tgt_w0_\" + nm_, (m_ & (w_ == 0)).sum())\n")
sub("acp/planner.py",
    "    def pool_step3(self, g, k, gap, clear, step):\n",
    "    def pool_step3(self, g, k, gap, clear, step, vmask=None):\n")
sub("acp/planner.py",
    "            m = (g[i] > 0) & (k[i] == 0)\n",
    "            m = (g[i] > 0) & (k[i] == 0)\n"
    "            if vmask is not None:                                            # smpf r4: clearance / step metrics from goal rows only\n"
    "                m = m & vmask[i].unsqueeze(-1)\n")

# ---------------- env.py
sub("acp/env.py",
    "                G[\"zone\"] = self.zones.W\n",
    "                # POOL>\n"
    "                if POOL.PQ3.REF_MARKS and POOL.PQ3.EV_ON and self.paper_s3 and self.rec is not None:   # smpf r4: grades of the reference envs\n"
    "                    self._ref_marks_step(gm, p, R, Rb9, P9, c_meas, Fz, Fxy, dist, gxy, v)\n"
    "                # <POOL\n"
    "                G[\"zone\"] = self.zones.W\n")
sub("acp/env.py",
    "        if self.zones is not None:\n            self.zones.reset(ids)\n",
    "        if self.zones is not None:\n            self.zones.reset(ids)\n"
    "        # POOL>\n"
    "        if getattr(self, \"zones_ref\", None) is not None:             # smpf r4: reference-env grading instance\n"
    "            self.zones_ref.reset(ids)\n"
    "        # <POOL\n")
sub("acp/env.py",
    "                self.rec.pool_step3(z3_.pq3_g[:n3_], z3_.pq3_k[:n3_], z3_.pq3_gap[:n3_], z3_.pq3_clr[:n3_], z3_.pq3_stp[:n3_])\n",
    "                zr_ = getattr(self, \"zones_ref\", None)\n"
    "                if zr_ is not None and getattr(zr_, \"pq3_g\", None) is not None:   # smpf r4: reference rows from zones_ref (disjoint masks)\n"
    "                    rg_ = self._ref_mask[:n3_]; r2_ = rg_.unsqueeze(-1)\n"
    "                    self.rec.pool_step3(torch.where(r2_, zr_.pq3_g[:n3_], z3_.pq3_g[:n3_]), torch.where(r2_, zr_.pq3_k[:n3_], z3_.pq3_k[:n3_]),\n"
    "                                        torch.where(r2_, zr_.pq3_gap[:n3_], z3_.pq3_gap[:n3_]), torch.where(r2_, zr_.pq3_clr[:n3_], z3_.pq3_clr[:n3_]),\n"
    "                                        torch.where(r2_, zr_.pq3_stp[:n3_], z3_.pq3_stp[:n3_]), vmask=~rg_)\n"
    "                else:\n"
    "                    self.rec.pool_step3(z3_.pq3_g[:n3_], z3_.pq3_k[:n3_], z3_.pq3_gap[:n3_], z3_.pq3_clr[:n3_], z3_.pq3_stp[:n3_])\n")
p = f"{C}/acp/env.py"
s = open(p).read()
anchor = "    def step(self, a):\n"
assert s.count(anchor) == 1
i = s.index(anchor)
helper = '''    # POOL>
    def _ref_fam_table(self, dev):
        """smpf r4: per data set -> (goal family index used to grade its walks, source 1 harvest / 2 other reference)."""
        import os as _os
        fams = list(self.data.goal_families)
        blk = fams.index("blocks") if "blocks" in fams else 0
        stair = next((fams.index(f) for f in ("ext_stairs", "stairs_up", "stairs_down") if f in fams), blk)
        tbl, src = [], []
        for nm in self.data.set_names:
            base, _, f_ = nm.partition("@")
            b_ = _os.path.basename(base).lower()
            if "harvest" in b_ and f_ in fams:
                tbl.append(fams.index(f_)); src.append(1)
            else:
                tbl.append(stair if (b_.startswith("gs") or "stair" in b_) else blk); src.append(2)
        return torch.tensor(tbl, dtype=torch.long, device=dev), torch.tensor(src, dtype=torch.long, device=dev)

    def _ref_marks_step(self, gm, p, R, Rb9, P9, c_meas, Fz, Fxy, dist, gxy, v):
        """smpf r4 (ACP_PQ3_REF_MARKS): step a second Zones instance on the recorded reference envs (not goal envs) for the step marks only.
        Its return values, rewards, strike cost, approach terms and metrics are discarded and its perturbation is never applied (apply_pert
        is called on self.zones only); walking direction = pelvis heading (dist / gxy zero)."""
        N = p.shape[0]
        if getattr(self, "zones_ref", None) is None:
            self.zones_ref = ZONES.Zones(self)
            self._ref_fam_set, st_ = self._ref_fam_table(p.device)
            cs_ = self.data.clip_set.to(p.device).clamp(min=0)
            self.rec.src_tbl = torch.where(self.data.is_goal.to(p.device), torch.zeros_like(cs_), st_[cs_]).long()
        self.zones_ref.stage = self.zones.stage
        rm = torch.zeros(N, dtype=torch.bool, device=p.device)
        rm[: self.rec.n] = True
        rm &= ~gm
        self._ref_mask = rm
        cl = self.motion.clip_id[self.f]
        fam = torch.where(rm, self._ref_fam_set[self.data.clip_set[cl].clamp(min=0)], self.g_fam)
        self.zones_ref.step(rm, p, R, Rb9, P9, c_meas > 0.5, self.c_prev, self.air, Fz, Fxy, torch.zeros_like(dist), torch.zeros_like(gxy),
                            v[:, :2].norm(dim=-1), fam, len(self.data.goal_families), self.ep_step, GOAL_R3, v=v)
    # <POOL
'''
s = s[:i] + helper + s[i:]
open(p, "w").write(s)
print("patched r4")
