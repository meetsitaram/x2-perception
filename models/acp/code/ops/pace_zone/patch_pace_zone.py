"""Pace zone patch (2026-12-04, docs/findings/PACE_ZONE_20261204.md): hooks acp/pace_zone.py (copied in beside this patch) into
approach_terms.py (term pace_open when ACP_PACE_OPEN=1), zones.py (zone rule / open reward / counters) and train.py (logs).
Everything is behind ACP_PACE_ZONE / ACP_PACE_OPEN (default off). Usage: python patch_pace_zone.py CODE_DIR"""
import shutil, sys, os
C = sys.argv[1]
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pace_zone.py"), C + "/acp/pace_zone.py")
shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pace_zone_test.py"), C + "/acp/pace_zone_test.py")
def patch(path, reps):
    s = open(path).read()
    for a, b in reps:
        assert s.count(a) == 1, (path, a)
        s = s.replace(a, b)
    open(path, "w").write(s)
patch(C + "/acp/approach_terms.py", [
('''if "overlift" in TERMS:                           # fix31ol''',
 '''from acp import pace_zone as _PZ                 # pace zone (2026-12-04): open-pace reward outside the approach zone (default off)
if _PZ.OPEN:
    TERMS = TERMS + ("pace_open",); SIGN["pace_open"] = 1; W_BASE["pace_open"] = _PZ.W_OPEN
if "overlift" in TERMS:                           # fix31ol''')])
patch(C + "/acp/zones.py", [
('''from acp import overlift as OL  # noqa: E402''', '''from acp import pace_zone as PZ  # noqa: E402   pace zone / open pace (ACP_PACE_ZONE / ACP_PACE_OPEN, default off)
from acp import overlift as OL  # noqa: E402'''),
('''            pc_ = AT.pace_near_obstacle(speed[gi], dpv[:, 0])
''', '''            pc_ = AT.pace_near_obstacle(speed[gi], dpv[:, 0])
            po_ = None
            if PZ.ON:                                                     # pace zone: penalty only in the real approach; open-pace reward
                if getattr(self, "pz", None) is None or self.pz.t_out.shape[0] != N:
                    self.pz = PZ.Tracker(N, self.dev)
                blk_ = torch.zeros(n, dtype=torch.bool, device=self.dev)
                if getattr(self.env, "g_succ", None) is not None:
                    blk_ = blk_ | self.env.g_succ[gi]
                if getattr(self.env, "pad", None) is not None:
                    blk_ = blk_ | self.env.pad.mask[gi]
                pcz_, po_ = self.pz.step(self, gi, p, v, speed, u, dpv[:, 0], clip, dist, goal_r, lift, touch, P[gi, :2, :2],
                                         self.fresh[gi], blk_, AT)
                if pcz_ is not None:
                    pc_ = pcz_
'''),
('''                           ("stall", stl_), ("in_place", inp_)):
                full = torch.zeros(N, device=self.dev); full[gi] = v_; self.app_raw[k_] = full
''', '''                           ("stall", stl_), ("in_place", inp_)) + ((("pace_open", po_),) if po_ is not None else ()):
                full = torch.zeros(N, device=self.dev); full[gi] = v_; self.app_raw[k_] = full
''')])
patch(C + "/acp/train.py", [
('''                c_ = [float(x) for x in env.zones.app_counts]; env.zones.app_counts.zero_()
''', '''                c_ = [float(x) for x in env.zones.app_counts]; env.zones.app_counts.zero_()
                if getattr(env.zones, "pz", None) is not None:           # pace zone logs (acp/pace_zone.py)
                    pzc_ = D._ar(env.zones.pz.c.clone()) if D.ON else env.zones.pz.c
                    mrow.update(ZONES.PZ.log_row([float(x) for x in pzc_])); env.zones.pz.c.zero_()
''')])
print("patched", C)
