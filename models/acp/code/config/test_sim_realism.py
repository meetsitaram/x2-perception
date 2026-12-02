"""Tests of the sim realism requirement (config/sim_realism.py + models/acp/code/tools/audit_solid.py + solid_prims.py).

    python3 -m pytest -q config/test_sim_realism.py        (or: python3 config/test_sim_realism.py)
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "models", "acp", "code", "tools"))
import sim_realism as SR  # noqa: E402
import solid_prims as SP  # noqa: E402


def _expect_refusal(fn, *a, **k):
    try:
        fn(*a, **k)
    except SR.RealismError as e:
        return str(e)
    raise AssertionError("expected a refusal")


def _tile(step_as_box, diagonal=False):
    """one goal tile on a 4 cm physics raster: a 20 cm step across the route, as a raster-only face or under a solid box"""
    res, n = 0.04, 100
    X, Y = np.meshgrid(np.arange(n) * res, np.arange(n) * res, indexing="ij")
    if diagonal:                                                    # an angled riser: the 4 cm teeth of the original artifact
        G = np.where(X + 0.5 * Y > 2.2, 0.2, 0.0).astype(np.float32)
    else:
        G = np.where(X > 2.0, 0.2, 0.0).astype(np.float32)
    walls = []
    if step_as_box:
        G[:] = 0.0                                                  # the solid replaces the raster column (no double-up)
        if diagonal:
            ang = np.arctan2(-1.0, 0.5)                             # box edge along x + 0.5 y = 2.2
            u = np.array([np.cos(ang + np.pi / 2), np.sin(ang + np.pi / 2)])
            c = np.array([2.2, 0.0]) + u * 1.0
            q = [np.cos(ang / 2), 0, 0, np.sin(ang / 2)]
            walls = [[c[0] + 0.0, 2.0, 0.1, 1.2, 4.0, 0.1] + q]
        else:
            walls = [[3.0, 2.0, 0.1, 1.0, 2.5, 0.1, 1.0, 0.0, 0.0, 0.0]]
    t = dict(name="test_step_L0_v0_r0", family="ext_test", level=0, spawn=[0.5, 2.0, 0.0, 0.0], route=[[3.5, 2.0, 0.2, 0.0, 1.0]],
             info=dict(tile_id="test_step_L0_v0"), boxes=[])
    return dict(tiles=[t], tile_walls={"test_step_L0_v0": walls}), dict(grid=G, x0=0.0, y0=0.0, res=res)


def test_missing_config_fails():
    old = os.environ.get("SIM_REALISM_CONFIG")
    os.environ["SIM_REALISM_CONFIG"] = "/nonexistent/sim_realism.yaml"
    try:
        _expect_refusal(SR.require, "acp_training", {"training_p": 0.4})
    finally:
        os.environ.pop("SIM_REALISM_CONFIG") if old is None else os.environ.__setitem__("SIM_REALISM_CONFIG", old)


def test_config_loads_and_matches():
    cfg, sha, p = SR.load()
    assert len(sha) == 64 and cfg["solid_obstacles"]["required"] is True
    with tempfile.TemporaryDirectory() as d:
        rec = os.path.join(d, "launch_flags.txt")
        SR.require("acp_training", {"training_enabled": True, "training_p": 0.4, "training_c_ns_per_m": [400.0, 800.0], "v_max_cap_mps": 0.5}, record=rec)
        line = open(rec).read()
        assert sha in line and "acp_training" in line


def test_mismatched_setting_fails():
    msg = _expect_refusal(SR.require, "acp_training", {"training_p": 0.2})
    assert "training_p" in msg
    _expect_refusal(SR.require, "deploy_sim", {"deploy_sim_depth_latency_ms": 0})
    _expect_refusal(SR.require, "acp_training", {"v_max_cap_mps": 0.8})


def test_override_is_explicit_and_recorded():
    os.environ["SIM_REALISM_OVERRIDE"] = "training_p=0.2"
    try:
        with tempfile.TemporaryDirectory() as d:
            rec = os.path.join(d, "launch_flags.txt")
            r = SR.require("acp_training", {"training_p": 0.2}, record=rec)
            assert r["overrides"] == {"training_p": 0.2} and "overrides" in open(rec).read()
        _expect_refusal(SR.require, "acp_training", {"training_p": 0.3})          # an override covers only its own value
    finally:
        os.environ.pop("SIM_REALISM_OVERRIDE")


def test_raster_only_step_fails_the_gate():
    A = SR._audit_module()
    for diag in (False, True):
        g, P = _tile(step_as_box=False, diagonal=diag)
        res = A.audit_files(g, P, wall_slots=96)
        assert res["ext_test|0"]["raster_only_tiles"] == 1
        msg = _expect_refusal(SR.heightfield_gate, result=res, families=["ext_test"], label="synthetic")
        assert "ext_test" in msg


def test_solid_step_passes_the_gate():
    A = SR._audit_module()
    for diag in (False, True):
        g, P = _tile(step_as_box=True, diagonal=diag)
        res = A.audit_files(g, P, wall_slots=96)
        assert res["ext_test|0"]["raster_only_tiles"] == 0, res
        assert SR.heightfield_gate(result=res, families=["ext_test"]) == {"ext_test": 0}


def test_allow_list_is_explicit():
    A = SR._audit_module()
    g, P = _tile(step_as_box=False)
    res = A.audit_files(g, P, wall_slots=96)
    os.environ["ACP_ALLOW_HEIGHTFIELD"] = "ext_test"
    try:
        with tempfile.TemporaryDirectory() as d:
            rec = os.path.join(d, "launch_flags.txt")
            assert SR.heightfield_gate(result=res, families=["ext_test"], record=rec) == {"ext_test": 1}
            assert '"allowed": ["ext_test"]' in open(rec).read()
    finally:
        os.environ.pop("ACP_ALLOW_HEIGHTFIELD")


def test_slot_cap_dropping_a_solid_fails():
    A = SR._audit_module()
    g, P = _tile(step_as_box=True)
    res = A.audit_files(g, P, wall_slots=0 + 1)
    assert res["ext_test|0"]["raster_only_tiles"] == 0
    g["tile_walls"]["test_step_L0_v0"] = [[3.0 + 0.01 * k, 2.0, 0.01, 0.05, 0.05, 0.01, 1, 0, 0, 0] for k in range(5)] + g["tile_walls"]["test_step_L0_v0"]
    res = A.audit_files(g, P, wall_slots=2)
    assert res["ext_test|0"]["tiles_with_dropped_solids"] == 1


def test_riser_conversion_removes_a_raster_step():
    """solid_prims.raster_risers turns a raster-only angled step into riser boxes and lowers the raster under them"""
    n = 400
    X, Y = np.meshgrid(-3.99 + 0.02 * np.arange(n), -3.99 + 0.02 * np.arange(n), indexing="ij")
    hp = np.where(X + 0.4 * Y > 0.3, 0.18, 0.0).astype(np.float32)
    prims, out = SP.raster_risers(hp)
    assert prims, "no riser boxes"
    h4 = out.reshape(200, 2, 200, 2).max(axis=(1, 3)); x4 = -3.98 + 0.04 * np.arange(200)
    X4, Y4 = np.meshgrid(x4, x4, indexing="ij")
    cov = SP.footprint(X4, Y4, prims, grow=0.02)
    fx, fy = SP.step_faces(h4, 0.04)
    fx &= ~(cov[1:] & cov[:-1]); fy &= ~(cov[:, 1:] & cov[:, :-1])
    inner = slice(5, 195)                                              # tile border cells have no outer neighbour
    assert int(fx[inner, inner].sum() + fy[inner, inner].sum()) == 0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f(); print("ok", f.__name__)
    print(len(fns), "passed")
