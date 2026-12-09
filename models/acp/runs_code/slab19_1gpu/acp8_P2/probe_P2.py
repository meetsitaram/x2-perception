"""slab19P2 CPU probe of the landing grade (SlabQ._p2_grade) on synthetic terrain, with the P2 flags in the environment
(PYTHONPATH=<code>; the composed flags file is sourced by the caller). Cases (family, foot pose, swing state) -> expected grade
(1 bad, 2 clean, 0 not graded) and reason. NIST-like open stairs: noses every 0.235 m, rise 0.20 m (top-surface raster: the height
steps at each nose, so the next tread's 3.2 cm overhang reads as overhead ground over the tread below). Slab: 19 cm top from x 1.0 to
2.5. 4x4: 8.9 cm wide beam top 0.089 m along x. Prints PROBE_P2_OK."""
import math
import sys
import types

import torch

from acp import phase2 as P2
from acp import slab19 as SL
from acp import fh_log as FH

assert P2.ON and P2.LABEL and SL.D_ON and SL.E_ON, "source the P2 flags first"
FAMS = ["slab19", "nist_stairs", "ext_single_beams", "flat_walk", "slab19_stairs_down"]
NOSE0, RUN, RISE = 1.0, 0.235, 0.20


def hfn(x, y, clip):
    """clip 0: NIST stairs, 1: slab, 2: 4x4 beam along x at y in [-0.0445, 0.0445], 3: flat."""
    k = torch.clamp(torch.floor((x - NOSE0) / RUN) + 1, 0, 4)
    nist = RISE * k
    slab = torch.where((x >= 1.0) & (x <= 2.5), torch.full_like(x, 0.19), torch.zeros_like(x))
    beam = torch.where(y.abs() <= 0.0445, torch.full_like(x, 0.089), torch.zeros_like(x))
    c = clip.view(-1, *([1] * (x.dim() - 1))).expand_as(x)
    return torch.where(c == 0, nist, torch.where(c == 1, slab, torch.where(c == 2, beam, torch.zeros_like(x))))


def pose(toe_x, y, z_sole):
    """ankle origin for a foot along +x whose toe tip is at toe_x and sole at z_sole."""
    return torch.tensor([toe_x - FH.TOE_X, y, z_sole - FH.SOLE_Z])


CASES = []        # (name, family, clip, toe_x, y, z_sole, swing contact, step-down heel (m or None), expected grade, reason idx or None)
t1 = NOSE0 + RUN                                    # nose of tread 2 (the tread above tread 1)
CASES.append(("nist tread 1, toe 4 cm behind the next nose", "nist_stairs", 0, t1 - 0.04, 0.0, RISE, False, None, 2, None))
CASES.append(("nist tread 1, toe 2 cm under the next nose", "nist_stairs", 0, t1 + 0.02, 0.0, RISE, False, None, 1, 1))
CASES.append(("nist tread 1, toe 1 cm behind the nose (inside the cost band, label kept: NOSE_TOL 0)", "nist_stairs", 0, t1 - 0.01, 0.0, RISE, False, None, 2, None))
CASES.append(("slab top, whole foot on it", "slab19", 1, 1.40, 0.0, 0.19, False, None, 2, None))
CASES.append(("slab top, heel 8 cm over the near edge (share ~0.64)", "slab19", 1, 1.0 + 0.22 - 0.08, 0.0, 0.19, False, None, 1, 0))
CASES.append(("slab top, clean pose but a face hit in that swing", "slab19", 1, 1.40, 0.0, 0.19, True, None, 1, 3))
CASES.append(("step down off the slab, heel 5 cm past the edge", "slab19_stairs_down", 1, 2.5 + 0.05 + 0.22, 0.0, 0.0, False, 0.05, 2, None))
CASES.append(("step down off the slab, heel 2 cm short of the edge", "slab19_stairs_down", 1, 2.5 - 0.02 + 0.22, 0.0, 0.0, False, -0.02, 1, 2))
CASES.append(("4x4 top centred (share < 0.75 by width; no 75 % rule on 4x4s)", "ext_single_beams", 2, 0.50, 0.0, 0.089, False, None, 2, None))
CASES.append(("4x4 top, face scrape in that swing", "ext_single_beams", 2, 0.50, 0.0, 0.089, True, None, 1, 3))
CASES.append(("flat_walk (no cleanup family): not graded", "flat_walk", 3, 0.50, 0.0, 0.0, True, None, 0, None))


def main():
    n = len(CASES)
    N = n
    q = SL.SlabQ(N, "cpu", hfn)
    env = types.SimpleNamespace(data=types.SimpleNamespace(goal_families=FAMS))
    q.env = env
    q.p2acc = P2.new_acc(len(FAMS), "cpu")
    gi = torch.arange(N)
    fgc = torch.tensor([FAMS.index(c[1]) for c in CASES])
    clip = torch.tensor([c[2] for c in CASES])
    P9 = torch.zeros(N, 2, 3); R9 = torch.eye(3).expand(N, 2, 3, 3).clone()
    cnt = torch.zeros(N, 2, dtype=torch.long)
    for i, c in enumerate(CASES):
        P9[i, 0] = pose(c[3], c[4], c[5]); P9[i, 1] = pose(c[3] - 0.3, c[4] + 0.2, c[5])
        cnt[i, 0] = SL.LS_SETTLE
        q.p2_sw[i, 0] = c[6]
        q.p2_dnh[i, 0] = c[7] if c[7] is not None else math.inf
    q.p2_ev.zero_()
    q._p2_grade(cnt, gi, fgc, P9, R9, clip)
    bad = []
    for i, c in enumerate(CASES):
        g = int(q.p2_ev[i, 0])
        ok = g == c[8]
        print("%-4s %-85s grade %d (expected %d)" % ("ok" if ok else "FAIL", c[0], g, c[8]))
        if not ok:
            bad.append(c[0])
        if int(q.p2_ev[i, 1]) != 0:
            bad.append(c[0] + ": foot 1 graded without a settle")
    a = q.p2acc
    tot = a.sum(0)
    print("counts: graded %d bad %d by reason %s" % (int(tot[P2.CI["graded"]]), int(tot[P2.CI["bad"]]),
                                                    {r: int(tot[P2.CI["bad_" + r]]) for r in P2.REASONS}))
    exp_r = {r: sum(1 for c in CASES if c[9] == j) for j, r in enumerate(P2.REASONS)}
    for r in P2.REASONS:
        if r == "ts":
            continue                                  # the nose case also cuts the overhang from top support (ts counted twice)
        if int(tot[P2.CI["bad_" + r]]) != exp_r[r]:
            bad.append("reason count %s %d != %d" % (r, int(tot[P2.CI["bad_" + r]]), exp_r[r]))
    # metric helpers: distance histogram quantiles and the fade readiness (log only)
    acc = P2.new_acc(2, "cpu")
    P2.add_dist(acc, torch.zeros(10, dtype=torch.long), torch.linspace(0, 0.045, 10), torch.ones(10, dtype=torch.bool), torch.zeros(10, dtype=torch.bool))
    m = P2.metrics(acc, ["slab19", "x"])
    print("metric on 0..4.5 cm uniform: p50 %s p90 %s moved %s" % (m["p2/slab19/dist_p50"], m["p2/slab19/dist_p90"], m["p2/slab19/moved"]))
    if not (0.02 <= m["p2/slab19/dist_p50"] <= 0.03 and 0.04 <= m["p2/slab19/dist_p90"] <= 0.05):
        bad.append("quantiles")
    fd = P2.Fade(2, "cpu")
    a2 = P2.new_acc(2, "cpu"); P2.add_dist(a2, torch.zeros(10, dtype=torch.long), torch.full((10,), 0.005), torch.zeros(10, dtype=torch.bool), torch.zeros(10, dtype=torch.bool))
    for _ in range(5):
        fd.update(a2)
    print("fade (flag %s): ready its %s share %s" % (P2.FADE, fd.ready.tolist(), fd.share.tolist()))
    if not P2.FADE and (fd.share != 1.0).any():
        bad.append("fade changed the share with ACP_P2_FADE=0")
    print("PROBE_P2 FAILED: " + "; ".join(bad) if bad else "PROBE_P2_OK")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
