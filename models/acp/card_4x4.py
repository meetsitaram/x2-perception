"""4x4 crossing card on solid beams with perfect maps (2026-11-30): per crossing, swing toe height over the beam top at the face line,
where the swing starts (toe-to-face at lift-off), planned-landing flips per approach, and clean / low quality / failed with the eval's
own contact events as strikes (models/acp/zone_eval.py, ZE_STRIKES=events).

Courses: acp_log_L1 (5 cm beam, square-on), acp_log_L2 (8.9 cm 4x4 at 20 deg) and acp_log_sq (8.9 cm 4x4 square-on: log level 2 without
the skew, built here from eval/ladder_synth.py, not added to the eval's own course list). Truth maps (ACPD_MODE=truth), planned landings
recorded with ACPD_EXTRA.

    python3 models/acp/card_4x4.py <pair dir> <out dir> <course> [trials=24]     (one course per process; desktop CPU in a memory-capped scope)
"""
import math, os, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "eval")); sys.path.insert(0, str(HERE))
os.environ.setdefault("ACPD_MODE", "truth"); os.environ.setdefault("ZE_STRIKES", "events")
# CARD_MATCH_DEPLOY (default 1; user, 2026-11-30: "make sure the evals use the same approach to match closer to reality"): the card
# reproduces the deploy sim, i.e. the robot's own pipeline. With perfect maps the eval was 9/10 clean where the deploy sim hit with both
# feet on 8-9 of 10 beams (docs/FINDINGS.md 2026-11-30 MISMATCH). Measured in the deploy sim: its maps are 80-100 ms old (best match
# of the planner scan to the true pose), plus the command path; in the eval, maps 140 ms late (ACPD_DELAY_STEPS=7) flip the release
# pair to 0/10 clean, 120 ms 6/10, 100 ms 8/10. So the card delivers maps 7 steps late unless ACPD_DELAY_STEPS is given, and the
# square-on course has a 3.1 m run-up (the old 1.1 m reached the beam still accelerating, 0.35 instead of ~0.63 m/s).
# CARD_MATCH_DEPLOY=0: the old card (maps current, 1.1 m run-up).
MATCH = os.environ.get("CARD_MATCH_DEPLOY", "1") == "1"
if MATCH:
    os.environ.setdefault("ACPD_DELAY_STEPS", "7")
import numpy as np  # noqa: E402
import ladder as L  # noqa: E402
import ladder_synth as LS  # noqa: E402


def log_square():
    g = np.zeros((LS.N, LS.N))
    if MATCH:                                       # beam 2 m further from the start: 3.1 m run-up, waypoint 1.0 m past it
        b = LS._beam(g, 0.8, 0.0, math.radians(90), 2.4, 0.089)
        return LS._course("log_L2", g, [], [-2.3, 0.0, 0.0], [LS.wp(1.8, 0.0, hold=1.0, name="1.0 m past the log, stand 1 s")], [b])
    b = LS._beam(g, -1.2, 0.0, math.radians(90), 2.4, 0.089)
    return LS._course("log_L2", g, [], [-2.3, 0.0, 0.0], [LS.wp(-0.2, 0.0, hold=1.0, name="0.9 m past the log, stand 1 s")], [b])


L.STEPS[20]["acp_log_sq"] = log_square


def main():
    pair, out, course = sys.argv[1], pathlib.Path(sys.argv[2]), sys.argv[3]
    trials = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    os.environ["ACP_HANDOVER_DIR"] = pair
    d = out / L.STEP_DIR[20] / course
    os.environ["ACPD_EXTRA"] = str(d / "extra")
    L.run("acp_depth:ACPDepth", None, 20, [course], trials, out, "nominal", "4x4 card, truth maps")
    import gc
    from adapters.acp_depth import ACPDepth
    for o in gc.get_objects():                      # write the last walk's planned landings now
        if isinstance(o, ACPDepth):
            o._flush_extra()
    import zone_eval as E
    sys.argv = ["zone_eval", str(out), "--out", str(out / ("zone_%s.json" % course))]
    E.main()


if __name__ == "__main__":
    main()
