"""ontop (2026-12-02; user: "landing on obstacle stably is also not bad as long as it doesn't land on edges"). One switch, default off:

ACP_PQ3_TOP_OK=1  the step-mark GRADE and the pq3 METRICS of a 4x4 / log / block crossing (face rules; stair families keep their own
    rules) that lands on the top (zones on_top) depend on where the sole rests: STABLE (sole support on the top >= TOP_SUP = 75 %, and the
    toe tip and the heel tip each have the top under them out to TOP_EDGE = 3 cm beyond the tip along the sole's centre line: not within
    3 cm of an edge, not past it; the same rule as stairs down, pq3.down_unsafe) -> the on-top clause no longer makes the crossing BAD
    (clean, code 2, unless another clause is BAD); EDGE landing -> BAD with weight 0 (code 1, stance clause list). Support = share of
    3 x 23 sole points (centre line and both sole edges, 1 cm apart, heel tip to toe tip) whose ground (zones bilinear height) is within
    TOP_TOL = 2 cm of the top (the highest ground under the sole's centre line, zones hline). Computed only on on-top landing rows.
    No tracker reward / penalty change (swing_clear, face_contact_any_phase, strike, swing_brush are untouched; on_top itself unchanged).
    Metrics: pq3/top_n (on-top landings of face-rule crossings), pq3/top_stable_share, pq3/top_of_landings (on-top share of graded
    face-rule landings). Flag off: on_top stays a BAD clause with code 3 (ACP_PQ3_W0_CLAUSES=stance), as before.
Usage: python patch_ontop.py <code dir>     (string substitutions; every anchor must occur exactly once)"""
import sys
C = sys.argv[1]


def sub(path, old, new):
    p = f"{C}/{path}"
    s = open(p).read()
    assert s.count(old) == 1, (path, s.count(old), old[:90])
    open(p, "w").write(s.replace(old, new))


# ---------------- pq3.py: flag, constants, metric accumulators
sub("acp/pq3.py",
    'CLOSE_W0 = os.environ.get("ACP_PQ3_CLOSE_W0", "0") == "1"\n',
    'CLOSE_W0 = os.environ.get("ACP_PQ3_CLOSE_W0", "0") == "1"\n'
    '# POOL> ontop (2026-12-02, user: "landing on obstacle stably is also not bad as long as it doesn\'t land on edges"): grade / metrics only\n'
    'TOP_OK = os.environ.get("ACP_PQ3_TOP_OK", "0") == "1"\n'
    'TOP_SUP, TOP_EDGE, TOP_TOL = 0.75, 0.03, 0.02          # sole support share, tip-to-edge margin (m), height tolerance of "on the top" (m)\n'
    'TOP = [0.0, 0.0, 0.0]                                   # face-rule landings: on top stable, on top at an edge, all graded (sums)\n'
    '# <POOL\n')
# ---------------- pq3.py: geometry and clause helpers
sub("acp/pq3.py",
    'def set_it(it):\n',
    '# POOL> ontop (ACP_PQ3_TOP_OK)\n'
    'def top_points(toe_x, heel_x, half_y, sole_z, dev="cpu", ds=0.01):\n'
    '    """Sole-frame sample points for the on-top landing test: 3 lines (y = -half_y, 0, half_y) from heel_x - TOP_EDGE to toe_x + TOP_EDGE\n'
    '    every ds. Returns pts (P, 3), foot (P,) bool (inside the sole: heel tip .. toe tip), edge (P,) bool (centre line, from each tip to\n'
    '    TOP_EDGE beyond it, tips included)."""\n'
    '    k = int(round((toe_x - heel_x + 2 * TOP_EDGE) / ds)) + 1\n'
    '    xs = torch.linspace(heel_x - TOP_EDGE, toe_x + TOP_EDGE, k)\n'
    '    ys = torch.tensor([-half_y, 0.0, half_y])\n'
    '    X, Y = xs[None, :].expand(3, k), ys[:, None].expand(3, k)\n'
    '    pts = torch.stack((X, Y, torch.full_like(X, sole_z)), -1).reshape(-1, 3)\n'
    '    e = 1e-6\n'
    '    foot = (pts[:, 0] >= heel_x - e) & (pts[:, 0] <= toe_x + e)\n'
    '    edge = (pts[:, 1].abs() < e) & ((pts[:, 0] >= toe_x - e) | (pts[:, 0] <= heel_x + e))\n'
    '    return pts.to(dev), foot.to(dev), edge.to(dev)\n'
    '\n'
    '\n'
    'def top_stable(h, top, foot, edge):\n'
    '    """h (K, P) ground height at top_points, top (K,) the top height (zones hline). Stable = share of sole points on the top (within\n'
    '    TOP_TOL) >= TOP_SUP and every edge point (tips and TOP_EDGE beyond them) on the top. Returns (K,) bool."""\n'
    '    on = (h - top.unsqueeze(-1)).abs() <= TOP_TOL\n'
    '    sup = (on & foot).float().sum(-1) / foot.float().sum().clamp(min=1.0)\n'
    '    return (sup >= TOP_SUP) & (on | ~edge).all(-1)\n'
    '\n'
    '\n'
    'def top_clause(on_top, ok_top):\n'
    '    """(BAD clause, weight-0 clause) of a landing on the top. Flag off: (on_top, none) = the earlier rule (code 3 under the stance list).\n'
    '    ACP_PQ3_TOP_OK=1: a stable landing (ok_top) is not BAD; an edge landing is BAD with weight 0 (code 1)."""\n'
    '    if not TOP_OK:\n'
    '        return on_top, on_top & False\n'
    '    e = on_top & ~ok_top\n'
    '    return e, e\n'
    '\n'
    '\n'
    '# <POOL\n'
    'def set_it(it):\n')
# ---------------- pq3.py: metric rows
sub("acp/pq3.py",
    '        if self.clear:\n',
    '        # POOL> ontop (ACP_PQ3_TOP_OK): on-top landings of face-rule crossings, stable share, share of graded landings\n'
    '        if TOP_OK and float(TOP[0] + TOP[1]) > 0:\n'
    '            nt_ = float(TOP[0] + TOP[1])\n'
    '            r["pq3/top_n"] = int(nt_); r["pq3/top_stable_share"] = round(float(TOP[0]) / nt_, 4)\n'
    '            r["pq3/top_of_landings"] = round(nt_ / max(float(TOP[2]), 1.0), 4)\n'
    '        # <POOL\n'
    '        if self.clear:\n')

# ---------------- zones.py: stability of on-top landings, BAD / weight-0 clause
sub("acp/zones.py",
    "                g_bad = torch.where(stf_, hs | giant_, bad_ | hs | on_top | giant_ | close_)          # stair risers: strikes / trips (up rule)\n",
    "                # POOL> ontop (ACP_PQ3_TOP_OK): stable landing on a 4x4 / log / block top not BAD; edge landing BAD at weight 0\n"
    "                ok_top_ = torch.zeros_like(on_top)\n"
    "                if PQ3.TOP_OK:\n"
    "                    if getattr(self, \"top_pts\", None) is None:\n"
    "                        self.top_pts, self.top_foot, self.top_edge = PQ3.top_points(TOE_X, HEEL_X, HALF_Y, SOLE_Z, self.dev)\n"
    "                    tl_ = land_g & on_top & ~stf_\n"
    "                    ei_, fi_ = tl_.nonzero(as_tuple=True)\n"
    "                    if len(ei_):\n"
    "                        wt_ = P[gi[ei_], fi_][:, None, :] + torch.einsum(\"kij,pj->kpi\", Rb[gi[ei_], fi_], self.top_pts.to(P.dtype))\n"
    "                        ht_ = self._height(wt_[..., 0], wt_[..., 1], clip[ei_]).view(len(ei_), -1)\n"
    "                        ok_top_[ei_, fi_] = PQ3.top_stable(ht_, hline[ei_, fi_], self.top_foot, self.top_edge)\n"
    "                    PQ3.TOP[0] = PQ3.TOP[0] + (tl_ & ok_top_).sum(); PQ3.TOP[1] = PQ3.TOP[1] + (tl_ & ~ok_top_).sum()\n"
    "                    PQ3.TOP[2] = PQ3.TOP[2] + (land_g & ~stf_).sum()\n"
    "                top_bad_, top_w0_ = PQ3.top_clause(on_top, ok_top_)\n"
    "                g_bad = torch.where(stf_, hs | giant_, bad_ | hs | top_bad_ | giant_ | close_)          # stair risers: strikes / trips (up rule)\n"
    "                # <POOL\n")
sub("acp/zones.py",
    "                    w0_ = stf_ | fs_ | hs | giant_ | close_                     # smpf r4: close_ is all False unless ACP_PQ3_CLOSE_W0\n",
    "                    # POOL> ontop: top_w0_ (edge landing under ACP_PQ3_TOP_OK) is all False when the flag is off\n"
    "                    w0_ = stf_ | fs_ | hs | giant_ | close_ | top_w0_           # smpf r4: close_ is all False unless ACP_PQ3_CLOSE_W0\n"
    "                    # <POOL\n")
print("patched ontop")
