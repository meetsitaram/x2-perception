"""CPU test of the riser fix in tools/solid_prims.raster_risers (2026-12-01, phantom riser boxes): no riser box reaches more than 3 cm
past its source cells; the old function (git HEAD copy, if given) does on the same rasters; config/sim_realism.riser_reach agrees.
    python tools/riser_fix_test.py [old_solid_prims.py]"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_cfg = os.path.join(HERE, "..", "config")                                   # the code dir's config (a frozen run's own copy)
sys.path.insert(0, _cfg if os.path.exists(os.path.join(_cfg, "sim_realism.py")) else os.path.join(HERE, "..", "..", "..", "..", "config"))
import solid_prims as SP  # noqa: E402
import sim_realism as SR  # noqa: E402

RES, O = 0.02, -1.0


def rasters():
    n = 100
    X = O + RES * (np.arange(n) + 0.5)
    out = {}
    a = np.zeros((n, n)); a[:, 50:] = 0.15                                          # plain step: one upright box
    out["flat step"] = a
    b = np.zeros((n, n)); m = (X[:, None] > -0.3) & (X[:, None] < 0.5)               # sloped tall stringer: top 0.2 -> 0.9 along x
    b[:, 50:] = np.where(m, 0.2 + (X[:, None] + 0.3) / 0.8 * 0.7, 0.0)
    out["sloped stringer"] = b
    c = np.zeros((n, n)); c[45:50, 50:] = np.linspace(0.04, 0.34, 5)[:, None]           # lever: 0.04 -> 0.34 m over 10 cm
    out["short steep edge"] = c
    return out


def rows(prims):
    return [(0, list(cn) + list(h) + list(q)) for cn, h, q in prims]


def main():
    old = None
    if len(sys.argv) > 1:
        spec = importlib.util.spec_from_file_location("sp_old", sys.argv[1]); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    for name, hp in rasters().items():
        st = {"_riser_src": []}
        prims, _ = SP.raster_risers(hp, RES, O, stats=st)
        past = SP.riser_past_source(prims, st["_riser_src"])
        n, bad = SR.riser_reach(rows(prims), floor=lambda P: np.zeros(len(P)))
        mx = max(p for _, p in past)
        print(f"{name}: {len(prims)} riser boxes (split edges {st.get('raster risers split upright (sloped tall edges)', 0)}), "
              f"max past source {100 * mx:.1f} cm, riser_reach bad {len(bad)} of {n}", end="")
        assert len(past) == len(prims) and mx <= 0.03 + 1e-6, past
        assert not bad, bad
        if old is not None:
            po, _ = old.raster_risers(hp, RES, O)
            no, bo = SR.riser_reach(rows(po), floor=lambda P: np.zeros(len(P)))
            print(f" | old: {len(po)} boxes, riser_reach bad {len(bo)} (worst {max([b[1] for b in bo], default=0):.2f} m)", end="")
            if name != "flat step":
                assert bo, "the old function no longer reproduces the phantom on " + name
        print()
    print("riser_fix_test ok")


if __name__ == "__main__":
    main()
