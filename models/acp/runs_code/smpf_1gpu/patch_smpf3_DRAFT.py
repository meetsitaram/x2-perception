"""smpf r4 (2026-12-02, user yes): ACP_PQ3_REF_MARKS=1 - reference and harvest walks get the same step marks as goal walks. A second
Zones instance (env.zones_ref) runs on the recorded reference envs only; its outputs (reward, penalty, strike cost, approach terms,
metrics) are discarded and its perturbation is never applied, so the tracker reward and physics are unchanged; only its per-step grades
(pq3_g/k/gap/clr/stp) reach the recorder. Family per reference env: harvest_release@<family> -> that goal family, any other reference set
-> a non-stair family (face crossings graded by the crossing rules; stair-landing grades only where the family is known). pq3 bin metrics
stay goal-only; new metrics: weight-0 share of occupied planner targets per source (goal / harvest / other reference) and of archive samples."""
import sys
C = sys.argv[1]


def sub(path, old, new):
    p = f"{C}/{path}"
    s = open(p).read()
    assert s.count(old) == 1, (path, s.count(old), old[:80])
    open(p, "w").write(s.replace(old, new))


# ---- pq3.py: flag, source names, archive counter, per-source rows
sub("acp/pq3.py",
    'STANCE_W0 = W0_CLAUSES == "stance"\n',
    'STANCE_W0 = W0_CLAUSES == "stance"\n'
    '# smpf r4 (2026-12-02, user yes): reference / harvest walks graded too (env.zones_ref, grades only; acp/env.py POOL block)\n'
    'REF_MARKS = os.environ.get("ACP_PQ3_REF_MARKS", "0") == "1"\n'
    'SRC_NAMES = ("goal", "harvest", "ref")                   # source of a recorded walk (Recorder.src_tbl)\n'
    'ARCH = [0.0, 0.0]                                       # archive planner samples: occupied targets at weight 0, occupied targets\n')
sub("acp/pq3.py",
    '        n = self.s.get("tgt_n", 0.0)                       # smpf (2026-12-02): share of occupied planner targets at weight 0\n',
    '        for nm in SRC_NAMES:                                # smpf r4: per source\n'
    '            n_ = self.s.get(f"tgt_n_{nm}", 0.0)\n'
    '            if n_ > 0:\n'
    '                r[f"pq3/tgt_n_{nm}"] = int(n_); r[f"pq3/tgt_w0_share_{nm}"] = round(self.s.get(f"tgt_w0_{nm}", 0.0) / n_, 4)\n'
    '        if ARCH[1] > 0:\n'
    '            r["pq3/tgt_n_archive"] = int(ARCH[1]); r["pq3/tgt_w0_share_archive"] = round(ARCH[0] / ARCH[1], 4)\n'
    '        n = self.s.get("tgt_n", 0.0)                       # smpf (2026-12-02): share of occupied planner targets at weight 0\n')

# ---- pool.py: archive weight-0 counter in planner_batch
sub("acp/pool.py",
    "        a = arch.sample(n_a, gen)\n",
    "        a = arch.sample(n_a, gen)\n"
    "        oa_ = a[4].bool()                                               # smpf r4: archive targets at weight 0 (metrics)\n"
    "        PQ3.ARCH[0] += float((oa_ & (a[5].float() == 0)).sum()); PQ3.ARCH[1] += float(oa_.sum())\n")

# ---- planner.py: goal-only events, per-source target counts
sub("acp/planner.py",
    "                self.p3log.events(out_, ow_ if POOL.PQ3.FHW else torch.ones_like(ow_), nev_)\n",
    "                if out_ is not None and getattr(self, \"src_tbl\", None) is not None:   # smpf r4: bin metrics from goal walks only\n"
    "                    sg_ = self.src_tbl[self.clip[i].clamp(min=0)][out_[1]] == 0\n"
    "                    out_ = tuple(x[sg_] for x in out_)\n"
    "                self.p3log.events(out_, ow_ if POOL.PQ3.FHW else torch.ones_like(ow_), nev_)\n")
sub("acp/planner.py",
    "            self.p3log.add(\"tgt_n\", o_.sum()); self.p3log.add(\"tgt_w0\", (o_ & (w_ == 0)).sum())\n",
    "            self.p3log.add(\"tgt_n\", o_.sum()); self.p3log.add(\"tgt_w0\", (o_ & (w_ == 0)).sum())\n"
    "            if getattr(self, \"src_tbl\", None) is not None:                  # smpf r4: per source (goal / harvest / other reference)\n"
    "                s_ = self.src_tbl[self.clip[i].clamp(min=0)][e]\n"
    "                for j_, nm_ in enumerate(POOL.PQ3.SRC_NAMES):\n"
    "                    m_ = o_ & (s_ == j_).unsqueeze(-1)\n"
    "                    self.p3log.add(\"tgt_n_\" + nm_, m_.sum()); self.p3log.add(\"tgt_w0_\" + nm_, (m_ & (w_ == 0)).sum())\n")

# ---- env.py: zones_ref step after the goal zones step, reset, merged grades
sub("acp/env.py",
    "                G[\"zone\"] = self.zones.W\n",
    "                # POOL>\n"
    "                if POOL.PQ3.REF_MARKS and self.paper_s3 and self.rec is not None:   # smpf r4: grades of the recorded reference envs\n"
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
    "                    rg_ = self._ref_mask[:n3_].unsqueeze(-1)\n"
    "                    self.rec.pool_step3(torch.where(rg_, zr_.pq3_g[:n3_], z3_.pq3_g[:n3_]), torch.where(rg_, zr_.pq3_k[:n3_], z3_.pq3_k[:n3_]),\n"
    "                                        torch.where(rg_, zr_.pq3_gap[:n3_], z3_.pq3_gap[:n3_]), torch.where(rg_, zr_.pq3_clr[:n3_], z3_.pq3_clr[:n3_]),\n"
    "                                        torch.where(rg_, zr_.pq3_stp[:n3_], z3_.pq3_stp[:n3_]))\n"
    "                else:\n"
    "                    self.rec.pool_step3(z3_.pq3_g[:n3_], z3_.pq3_k[:n3_], z3_.pq3_gap[:n3_], z3_.pq3_clr[:n3_], z3_.pq3_stp[:n3_])\n")
# helper method: appended to the env class right before its step method definition marker
p = f"{C}/acp/env.py"
s = open(p).read()
anchor = "    def step(self"
assert s.count(anchor) >= 1
i = s.index(anchor)
helper = '''    # POOL>
    def _ref_marks_step(self, gm, p, R, Rb9, P9, c_meas, Fz, Fxy, dist, gxy, v):
        """smpf r4 (ACP_PQ3_REF_MARKS): step a second Zones instance on the recorded reference envs (not goal envs) for the step marks
        only. Its return values, rewards, strike cost, approach terms and metrics are discarded and its perturbation is never applied
        (apply_pert is called on self.zones only); walking direction = heading (dist / gxy zero). Family per env from the clip's set:
        harvest_release@<goal family> -> that family, other reference sets -> a non-stair family."""
        N = p.shape[0]
        if getattr(self, "zones_ref", None) is None:
            self.zones_ref = ZONES.Zones(self)
            fams = list(self.data.goal_families)
            nst = next((k for k, f in enumerate(fams) if f in ("blocks", "ext_blocks", "logs", "ext_single_beams")), 0)
            tbl, src = [], []
            for nm in self.data.set_names:
                f_ = nm.split("@")[-1] if "@" in nm else ""
                hv = "harvest" in nm and f_ in fams
                tbl.append(fams.index(f_) if hv else nst); src.append(1 if hv else 2)
            self._ref_fam_set = torch.tensor(tbl, dtype=torch.long, device=p.device)
            st_ = torch.tensor(src, dtype=torch.long, device=p.device)
            ig_ = self.data.is_goal.to(p.device)
            self.rec.src_tbl = torch.where(ig_, torch.zeros_like(self.data.clip_set), st_[self.data.clip_set.clamp(min=0)]).long()
            self._ref_mask = torch.zeros(N, dtype=torch.bool, device=p.device)
        rm = torch.zeros(N, dtype=torch.bool, device=p.device)
        rm[: self.rec.n] = True
        rm &= ~gm
        self._ref_mask = rm
        cl = self.motion.clip_id[self.f]
        fam = torch.where(rm, self._ref_fam_set[self.data.clip_set[cl].clamp(min=0)], self.g_fam)
        z0 = torch.zeros_like(dist)
        self.zones_ref.step(rm, p, R, Rb9, P9, c_meas > 0.5, self.c_prev, self.air, Fz, Fxy, z0, torch.zeros_like(gxy), v[:, :2].norm(dim=-1),
                            fam, len(self.data.goal_families), self.ep_step, GOAL_R3, v=v)
    # <POOL

'''
s = s[:i] + helper + s[i:]
open(p, "w").write(s)
print("patched r4")
