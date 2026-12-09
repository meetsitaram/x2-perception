"""CPU test of tools/wall_stations.py (synthetic tiles and rasters).   python tools/wall_stations_test.py"""
import copy
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wall_stations as WS  # noqa: E402


class R:
    def __init__(self, g):
        self.g, self.x0, self.y0, self.res = g, 0.0, 0.0, 0.04

    __call__ = WS.Raster.__call__


def tile(name, fam, lvl, end, tid="t0", boxes=None):
    return dict(name=name, family=fam, level=lvl, boxes=boxes or [], spawn=[1.0, 5.0, 0.0, 0.0],
                route=[[2.5, 5.0, 0.0, 0.0, 0.0], [end[0], end[1], 0.0, 0.0, 1.0]], v_max=0.5, info=dict(tile_id=tid))


def main():
    g = np.zeros((250, 250))
    scan, phys = R(g), R(g)
    wall = [5.5, 5.0, 0.6, 0.1, 1.0, 0.6, 1.0, 0.0, 0.0, 0.0]          # face at x = 5.4, 1.2 m tall
    low = [5.5, 5.0, 0.05, 0.1, 1.0, 0.05, 1.0, 0.0, 0.0, 0.0]         # a 10 cm beam: not tall
    rng = np.random.default_rng(0)
    t = tile("a", "f", 0, (4.0, 5.0))
    v = None
    for _ in range(20):
        v = WS.candidate(t, np.array([wall]), scan, phys, rng)
        if v is not None:
            break
    assert v is not None, "no candidate on a clean flat tile with a wall 1.4 m from the route end"
    def check(v):
        si = v["info"]["wall_station"]["station_index"]
        st = v["route"][si]
        P = np.array(st[:2])
        d = WS.foot_dist(np.array([wall]), P[None])[0, 0]
        assert 0.25 <= d <= 0.35, d
        assert st[4] == 1.0 and v["route"][si - 1][4] == 0.0 and v["name"] == "a_wst"
        # squared up to the wall: the wall face is x = 5.4 and spans y 4-6, so facing it = heading 0 (+x), within 0.1 rad
        assert abs(math.remainder(st[3], 2 * math.pi)) <= 0.1 + 1e-9, st[3]
        if v["info"]["wall_station"]["leaves"]:
            tr, en = v["route"][si + 1], v["route"][si + 2]
            assert si + 3 == len(v["route"])
            assert abs(tr[0] - st[0]) < 1e-9 and abs(tr[1] - st[1]) < 1e-9 and tr[4] == 1.0, "no in-place turn after the station"
            assert abs(math.remainder(tr[3] - math.pi, 2 * math.pi)) <= 0.6 + 1e-9, tr[3]          # turned away (towards -x)
            assert en[0] < st[0] - 0.3, "the leg after the turn does not go to the open side"
            assert WS.foot_dist(np.array([wall]), np.array([en[:2]]))[0, 0] > d
        else:
            assert si == len(v["route"]) - 1
    check(v)
    seen = set()
    for cp in (0.0, 1.0):
        WS.CONT_P = cp
        for _ in range(30):
            v2 = WS.candidate(t, np.array([wall]), scan, phys, rng)
            if v2 is not None:
                check(v2); seen.add(v2["info"]["wall_station"]["leaves"])
                break
    WS.CONT_P = 0.5
    assert seen == {False, True}, seen
    assert t["route"][-1][4] == 1.0 and len(t["route"]) == 2, "source tile modified"
    assert WS.candidate(t, np.array([low]), scan, phys, rng) is None, "a low box counted as a wall"
    g2 = g.copy(); g2[int(5.0 / 0.04):int(5.4 / 0.04), int(4.6 / 0.04):int(5.4 / 0.04)] = 0.15      # a step in front of the wall
    assert all(WS.candidate(t, np.array([wall]), R(g2), R(g2), rng) is None for _ in range(10)), "station on a step accepted"
    blk = dict(center=[4.6, 5.0, 0.1], half=[0.05, 0.6, 0.1], yaw=0.0)  # a route box across the new leg
    tb = tile("b", "f", 0, (4.0, 5.0), boxes=[blk])
    assert all(WS.candidate(tb, np.array([wall]), scan, phys, rng) is None for _ in range(10)), "leg through a route box accepted"
    far = tile("c", "f", 0, (2.6, 5.0))                                  # wall 2.8 m away: out of reach
    assert WS.candidate(far, np.array([wall]), scan, phys, rng) is None
    # build: base order kept, beam pile appended with its family, variants appended, share
    base_t = [tile(f"f{f}_L{l}_{i}", f"fam{f}", l, (4.0, 5.0)) for f in range(4) for l in range(2) for i in range(160)]
    base = dict(tiles=base_t, families=[f"fam{f}" for f in range(4)], tile_walls={"t0": [wall]}, note="n")
    beam = copy.deepcopy(base); beam["tiles"] = beam["tiles"][:40] + [tile(f"bp{i}", "ext_beam_pile", l, (4.0, 5.0), tid="tb") for l in range(2) for i in range(5)] + beam["tiles"][40:]
    out, rep = WS.build(base, beam, scan, phys)
    assert out["tiles"][:len(base_t)] == base_t, "base tiles reordered"
    assert [t["family"] for t in out["tiles"][len(base_t):len(base_t) + 10]] == ["ext_beam_pile"] * 10
    assert out["families"] == base["families"] + ["ext_beam_pile"]
    wst = out["tiles"][len(base_t) + 10:]
    assert wst and all(t["name"].endswith("_wst") for t in wst)
    assert rep["families_with_candidates"] == [f"fam{f}" for f in range(4)], rep   # beam pile tiles here have no walls
    # 4 of 5 families eligible -> share per family min(0.15, 0.05 * 5 / 4) = 0.0625; overall 4 / 5 of it = 0.05
    assert abs(rep["share_per_eligible_family"] - 0.0625) < 1e-9, rep
    assert abs(rep["expected_share_of_drawn_goal_routes"] - 0.05) < 0.008, rep   # one turn variant weighs 4
    bad = copy.deepcopy(beam); bad["tiles"][0]["route"][0][0] += 0.1
    try:
        WS.build(base, bad, scan, phys)
        raise AssertionError("a beam import that differs from the base was accepted")
    except AssertionError as e:
        assert "differs" in str(e), e
    assert rep["heading_err_max_rad"] <= 0.1 + 1e-9 and 0 < rep["leaving_by_turn"] < len(wst), rep
    print("wall_stations_test ok:", {k: rep[k] for k in ("wall_station_routes", "leaving_by_turn", "heading_err_max_rad", "share_per_eligible_family", "expected_share_of_drawn_goal_routes", "dist_m")})


if __name__ == "__main__":
    main()
