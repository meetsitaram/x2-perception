"""patch smpf_1gpu/code: planner.py weight-0 target counter (new POOL block), pq3.Log rows, zones.py probe fields of the grades."""
import sys
C = sys.argv[1]


def sub(path, old, new):
    p = f"{C}/{path}"
    s = open(p).read()
    assert s.count(old) == 1, (path, s.count(old), old[:80])
    open(p, "w").write(s.replace(old, new))


sub("acp/planner.py",
    "        e, k = keep.nonzero(as_tuple=True)\n",
    "        e, k = keep.nonzero(as_tuple=True)\n"
    "        # POOL>\n"
    "        if pool_q and getattr(self, \"pxg\", None) is not None:              # smpf (2026-12-02): occupied planner targets at weight 0\n"
    "            o_ = occ.transpose(0, 1)[e, k]; w_ = lw.transpose(0, 1)[e, k]\n"
    "            self.p3log.add(\"tgt_n\", o_.sum()); self.p3log.add(\"tgt_w0\", (o_ & (w_ == 0)).sum())\n"
    "        # <POOL\n")
sub("acp/pq3.py",
    "        if self.clear:\n            q = torch.tensor(self.clear)",
    "        n = self.s.get(\"tgt_n\", 0.0)                       # smpf (2026-12-02): share of occupied planner targets at weight 0\n"
    "        if n > 0:\n"
    "            r[\"pq3/tgt_n\"] = int(n); r[\"pq3/tgt_w0_share\"] = round(self.s.get(\"tgt_w0\", 0.0) / n, 4)\n"
    "        if self.clear:\n            q = torch.tensor(self.clear)")
sub("acp/zones.py",
    "                xd_ = xd_ & ~land_g\n                self.pq3_bad[gi] = bad_ & ~land_g;",
    "                if PQ_PROBE and getattr(self, \"pq_dbg\", None) is not None:  # smpf (2026-12-02): grades next to the raw state (pool.probe_step)\n"
    "                    sep_f = torch.zeros(N, 2, device=self.dev).index_copy_(0, gi, sep_)\n"
    "                    lg_f = torch.zeros(N, 2, dtype=torch.bool, device=self.dev).index_copy_(0, gi, land_g)\n"
    "                    self.pq_dbg.update(pq3_g=self.pq3_g.clone(), pq3_k=self.pq3_k.clone(), pq3_gap=self.pq3_gap.clamp(max=9.0),\n"
    "                                       pq3_clr=self.pq3_clr.clone(), pq3_sep=sep_f, pq3_land=lg_f)\n"
    "                xd_ = xd_ & ~land_g\n                self.pq3_bad[gi] = bad_ & ~land_g;")
print("patched")
