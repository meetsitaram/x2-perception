"""smpf r2 (2026-12-02, user via coordinator: "go with your recommendation"): ACP_PQ3_W0_CLAUSES=stance - a BAD crossing zeroes its planner
weight only for the stance-tied clauses (toe on the face before lift-off, strike / graze / trip in that swing, giant step); clearance < 3 cm,
swing brush and landing on the top stay graded BAD (grade code 3 = BAD, weight kept) and logged. Stairs unchanged. Default = old behaviour."""
import sys
C = sys.argv[1]


def sub(path, old, new):
    p = f"{C}/{path}"
    s = open(p).read()
    assert s.count(old) == 1, (path, s.count(old), old[:80])
    open(p, "w").write(s.replace(old, new))


sub("acp/pq3.py",
    'W_GOOD = float(os.environ.get("ACP_PQ3_W_GOOD", "2.0"))\n',
    'W_GOOD = float(os.environ.get("ACP_PQ3_W_GOOD", "2.0"))\n'
    '# smpf r2 (2026-12-02, user): "stance" = only toe on the face before lift-off, strike / graze / trip in the swing and the giant step give a\n'
    '# crossing W_BAD; clearance < CLEAR_BAD, swing brush and landing on the top are graded BAD with grade code 3 (weight W_GOOD, logged as bad).\n'
    '# "all" (default) = every BAD clause gives W_BAD (pqv3 behaviour; code 3 never occurs). Stairs always W_BAD when bad.\n'
    'W0_CLAUSES = os.environ.get("ACP_PQ3_W0_CLAUSES", "all")\n'
    'STANCE_W0 = W0_CLAUSES == "stance"\n')
sub("acp/pq3.py",
    "    1 bad, 2 clean; the touchdown it grades",
    "    1 bad, 2 clean, 3 bad but weight kept (ACP_PQ3_W0_CLAUSES=stance); the touchdown it grades")
sub("acp/pq3.py",
    "        out = (pre_x, e_, f_, g_, gap[t_, e_, f_].float(), kd)",
    "        g_ = torch.where(g_ == 3, torch.ones_like(g_), g_)              # metrics: code 3 counts as BAD (weight already W_GOOD above)\n"
    "        out = (pre_x, e_, f_, g_, gap[t_, e_, f_].float(), kd)")
sub("acp/pq3.py",
    '                self.add(f"bin_n_{nm}", mk.sum()); self.add(f"bin_w_{nm}", (w * mk).sum()); self.add(f"bin_bad_{nm}", ((g[m] == 1) & mk).sum())',
    '                self.add(f"bin_n_{nm}", mk.sum()); self.add(f"bin_w_{nm}", (w * mk).sum()); self.add(f"bin_bad_{nm}", ((g[m] == 1) & mk).sum())\n'
    '                self.add(f"bin_w0_{nm}", ((w == 0) & mk).sum())             # smpf r2: crossings whose stance target gets weight 0')
sub("acp/pq3.py",
    '                r[f"pq3/bad_bin_{nm}"] = round(self.s[f"bin_bad_{nm}"] / n, 4)',
    '                r[f"pq3/bad_bin_{nm}"] = round(self.s[f"bin_bad_{nm}"] / n, 4)\n'
    '                r[f"pq3/w0_bin_{nm}"] = round(self.s.get(f"bin_w0_{nm}", 0.0) / n, 4)')
sub("acp/zones.py",
    "                self.pq3_g[gi] = torch.where(land_g, torch.where(g_bad, 1, 2), 0)\n",
    "                self.pq3_g[gi] = torch.where(land_g, torch.where(g_bad, 1, 2), 0)\n"
    "                if PQ3.STANCE_W0:                                          # smpf r2: weight 0 only for the stance-tied clauses\n"
    "                    if getattr(self, \"pq3_fs\", None) is None or self.pq3_fs.shape[0] != N:\n"
    "                        self.pq3_fs = torch.zeros(N, 2, dtype=torch.bool, device=self.dev)\n"
    "                    fs_ = (self.pq3_fs[gi] & ~rs_) | (ct_ & fsn_q)            # toe on the face before the lift-off, latched per swing\n"
    "                    w0_ = stf_ | fs_ | hs | giant_\n"
    "                    self.pq3_g[gi] = torch.where(land_g, torch.where(g_bad, torch.where(w0_, 1, 3), 2), 0)\n"
    "                    self.pq3_fs[gi] = fs_ & ~land_g\n")
print("patched r2")
