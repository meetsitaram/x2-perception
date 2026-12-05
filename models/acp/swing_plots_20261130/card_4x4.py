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
import numpy as np  # noqa: E402
import ladder as L  # noqa: E402
import ladder_synth as LS  # noqa: E402


def log_square():
    g = np.zeros((LS.N, LS.N))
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
