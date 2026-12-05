"""approach_family_logs (train.py): per-family pace near faces and lead / trail rates from zones.app_fam (2026-11-30 restart/pace).
    python -m acp.approach_logs_test"""
import types

import torch

from acp import zones as ZONES
from acp.train import approach_family_logs


def main():
    ok = True
    fams = ["ext_single_beams", "beam_fields", "flat"]
    a = torch.zeros(3, len(ZONES.APP_FAM_COLS))
    # single beams: 100 near-face steps, mean speed 0.5, pace sum 50, 80 over 0.40, 40 over 0.50; lead 10 (gap 2, fbl 1), trail 10 (6, 3)
    a[0] = torch.tensor([100, 50.0, 50.0, 80, 40, 10, 2, 1, 10, 6, 3])
    a[1] = torch.tensor([100, 30.0, 0.0, 0, 0, 10, 10, 10, 10, 10, 10])     # cluttered: out of the overall numbers
    env = types.SimpleNamespace(data=types.SimpleNamespace(goal_families=fams),
                                zones=types.SimpleNamespace(app_fam=a.clone(), fam_clutter=torch.tensor([False, True, False])))
    out = approach_family_logs(env)
    def chk(name, got, want):
        nonlocal ok
        g = out.get(got, None)
        r = g is not None and abs(g - want) < 1e-6
        ok &= r
        print("%-50s %s (got %s, want %s)" % (name, "PASS" if r else "FAIL", g, want))
    chk("overall speed near face (clutter out)", "approach/pace_speed_near_face", 0.5)
    chk("overall pace mean", "approach/pace_mean", 0.5)
    chk("overall over 0.40 share", "approach/pace_over_v0_share", 0.8)
    chk("overall over 0.50 share", "approach/pace_over_050_share", 0.4)
    chk("overall stance-gap rate lead", "approach/rate_stance_gap_lead", 0.2)
    chk("overall stance-gap rate trail", "approach/rate_stance_gap_trail", 0.6)
    chk("overall face-before-lift trail", "approach/rate_face_before_lift_trail", 0.3)
    chk("per family: cluttered speed", "approach/pace_speed_near_face/beam_fields", 0.3)
    chk("per family: beams trail crossings", "approach/crossings_trail/ext_single_beams", 10)
    r = "approach/pace_mean/flat" not in out and float(env.zones.app_fam.abs().sum()) == 0.0
    ok &= r; print("%-50s %s" % ("empty family not logged; table zeroed", "PASS" if r else "FAIL"))
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
