"""Every consumer of the NIST apparatus loads NIST r3 (eval/nist_canonical.py; user 2026-12-06). Run: $PY eval/test_nist_canonical.py
(or pytest). Needs the local data (eval/data/apparatus/ours_v4; ~/acp_local for the training files); a test whose data is not on
this machine is skipped and says so.

  eval          Apparatus("ours_v4") = the r3 tile's own boxes (all 720 rows, 1e-9) and its data md5s; old names refused
  training      acp/realism_gate.nist_canonical on a cfg with the r3 tile passes, on the source tile / r1 / r2 is refused;
                acp/nist_canonical.py is a byte copy of eval/nist_canonical.py
  sim           every built scene with an apparatus tile (scenes/park_all*, .next included) is r3 or refused; make_scene's default
  renders       the eval course's look (textures) loads and eval/x2.build applies it
"""
import glob
import json
import os
import pathlib
import sys

EV = pathlib.Path(__file__).resolve().parent
REPO = EV.parent
sys.path.insert(0, str(EV))
import nist_canonical as NC  # noqa: E402

R3 = pathlib.Path(os.path.expanduser(os.environ.get("NIST_R3_DIR", "~/acp_local/nist_r3/r3")))
SKIPPED = []


def _skip(why):
    SKIPPED.append(why)
    try:
        import pytest
        pytest.skip(why)
    except ImportError:
        pass
    return True


def _refused(fn):
    keep = os.environ.pop(NC.OVERRIDE_ENV, None)
    try:
        fn()
        return False
    except Exception as e:                              # noqa: BLE001  (eval's or the training copy's NonCanonicalNIST)
        if type(e).__name__ == "NonCanonicalNIST":
            return True
        raise
    finally:
        if keep is not None:
            os.environ[NC.OVERRIDE_ENV] = keep


def test_registry_copy_in_training_code():
    a = (EV / "nist_canonical.py").read_bytes()
    b = (REPO / "models" / "acp" / "code" / "acp" / "nist_canonical.py").read_bytes()
    assert a == b, "models/acp/code/acp/nist_canonical.py differs from eval/nist_canonical.py: copy it"


def test_eval_course_is_r3():
    from apparatus import Apparatus, data_dir
    if not (data_dir() / NC.EVAL_COURSE / "route.json").exists():
        return _skip("no ours_v4 data here")
    os.environ.pop(NC.OVERRIDE_ENV, None)
    a = Apparatus(NC.EVAL_COURSE)
    assert NC.check_data_dir(a.dir)
    assert len(a.boxes) == 432 and len(a.solid_boxes) == 288
    tile = R3 / "fixed_tile_walls_app_nist_r3.json"
    if tile.exists():
        import numpy as np
        rows = json.load(open(tile))
        assert NC.tile_md5(rows) == NC.TILE_WALLS_MD5
        OX, OY, ZS = _offset()
        built = {b["tile_row"]: b for b in a.boxes + a.solid_boxes}
        assert sorted(built) == list(range(len(rows)))
        for k, r in enumerate(rows):
            b = built[k]
            assert np.allclose(np.array(r[:3]) - [OX, OY, ZS], b["center"], atol=1e-9)
            assert np.allclose(r[3:6], b["half"], atol=1e-12) and np.allclose(r[6:10], b["quat"], atol=1e-12)
    else:
        _skip("no r3 tile file here (%s): box identity not checked" % tile)


def _offset():
    sys.path.insert(0, os.path.expanduser("~/acp_local/slab19D/nist_fix"))
    from _common import OX, OY, ZS
    return OX, OY, ZS


def test_old_courses_refused():
    from apparatus import Apparatus
    for n in ("ours_v2", "ours_v3", "ours_v3_nosed", "nist"):
        assert _refused(lambda n=n: Apparatus(n)), n
        assert _refused(lambda n=n: NC.check_course_name("apparatus:" + n)), n


def test_training_tiles():
    sys.path.insert(0, str(REPO / "models" / "acp" / "code"))
    good = pathlib.Path(os.path.expanduser("~/acp_local/slab19D/data/goals/goal_tiles_v5zb_app_rs_v3c_slab19D.json"))
    if not good.exists():
        return _skip("no slab19D goal tiles here")
    assert NC.check_goal_tiles(str(good))
    for f in ("~/acp_local/slab19D/nist_fix/fixed_tile_walls_app_nist.json", "~/acp_local/slab19D/nist_fix/fixed_tile_walls_app_nist_r2.json"):
        p = os.path.expanduser(f)
        if os.path.exists(p):
            rows = json.load(open(p))
            assert _refused(lambda rows=rows: NC.check_tile_rows(rows, p)), p
    for k in ("phys", "scan"):
        p = R3 / ("hmap_ext_v5zb_app_v3_phys_nistfix_r3_40mm.npz" if k == "phys" else "hmap_ext_v5zb_app_v3b_nistfix_r3_40mm.npz")
        if p.exists():
            assert NC.check_hmap(str(p), k)
    old = pathlib.Path(os.path.expanduser("~/acp_local/slab19D/nist_fix/hmap_ext_v5zb_app_v3_phys_nistfix_r2_40mm.npz"))
    if old.exists():
        assert _refused(lambda: NC.check_hmap(str(old), "phys"))
    cfg_new = pathlib.Path(os.path.expanduser("~/acp_local/slab19D/data/goals/src_cfg_v3c_slab19D.json"))
    cfg_old = pathlib.Path(os.path.expanduser("~/acp_local/slab19D/data/src_cfg_v3c.json"))
    if cfg_new.exists():
        from acp import realism_gate as RG
        assert RG.nist_canonical(str(cfg_new)) == {"nist_r3": 1}
        if cfg_old.exists():
            assert _refused(lambda: RG.nist_canonical(str(cfg_old)))


def test_sim_scenes():
    sys.path.insert(0, str(REPO / "deploy" / "hiking" / "sim"))
    src = (REPO / "deploy" / "hiking" / "sim" / "make_scene.py").read_text()
    assert 'PARK_ALL_APP = os.environ.get("PARK_ALL_APP", "apparatus:ours_v4")' in src
    n = 0
    for d in sorted(glob.glob(str(REPO / "deploy" / "hiking" / "sim" / "scenes" / "park_all*"))):
        sj = pathlib.Path(d) / "scene.json"
        if not sj.exists() or "_prev_" in d or "superseded" in d:
            continue
        courses = [t.get("course", "") for t in json.load(open(sj)).get("tiles", [])]
        if not any(c.startswith(("apparatus:ours_v", "apparatus:nist")) for c in courses):
            continue
        n += 1
        if NC.SIM_TILE in courses:
            assert NC.check_scene(d), d
        else:
            assert _refused(lambda d=d: NC.check_scene(d)), d
    if not n:
        _skip("no built NIST sim scene here")


def test_seen_map_tall_walls():
    """2026-12-07 (X24): the eval perfect map of ours_v4 is the registered one in both modes; with EVAL_SEEN_TALL_WALLS=1 the B1 end panel
    (group_38, 1.2 cm thick) holds its top over its whole length, and no route point's cell changes"""
    from apparatus import Apparatus, data_dir
    if not (data_dir() / NC.EVAL_COURSE / "route.json").exists():
        return _skip("no ours_v4 data here")
    try:
        import numpy as np
        import x2 as X
        import seen_map
    except Exception:                                   # noqa: BLE001
        return _skip("no mujoco / robot assets here: seen map not checked")
    keep = os.environ.get("EVAL_SEEN_TALL_WALLS")
    try:
        a = Apparatus(NC.EVAL_COURSE)
        grids = {}
        for on in (0, 1):
            os.environ["EVAL_SEEN_TALL_WALLS"] = str(on)
            X.build(a, render_size=(64, 48))
            grids[on] = a.seen_grid.copy()
            assert NC.check_seen_grid(a, bool(on))
        b = [b for b in a.boxes if (b.get("name") or "").endswith("group_38")][0]
        c, h = np.asarray(b["center"]), np.asarray(b["half"])
        ys = np.arange(c[1] - h[1] + 0.01, c[1] + h[1] - 0.01, a.res)
        xs = np.arange(c[0] - 0.06, c[0] + 0.06, 0.005)
        top = c[2] + h[2]
        rows = [max(float(grids[1][a.cell(np.array([x_]), np.array([y_]))][0]) for x_ in xs) for y_ in ys]
        assert min(rows) >= top - 0.05, "panel missing in the tall-wall map at %d of %d rows" % (sum(r < top - 0.05 for r in rows), len(rows))
        P = seen_map.route_floor(a)
        ij = a.cell(P[:, 0], P[:, 1])
        assert np.array_equal(grids[0][ij], grids[1][ij]), "tall-wall stamping changed the map under the route"
    finally:
        if keep is None:
            os.environ.pop("EVAL_SEEN_TALL_WALLS", None)
        else:
            os.environ["EVAL_SEEN_TALL_WALLS"] = keep


def test_render_look():
    from apparatus import Apparatus, data_dir
    if not (data_dir() / NC.EVAL_COURSE / "route.json").exists():
        return _skip("no ours_v4 data here")
    a = Apparatus(NC.EVAL_COURSE)
    assert a.look and a.vis
    for e in a.look["materials"].values():
        if e.get("tex"):
            assert (pathlib.Path(a.look["dir"]) / e["tex"]).exists()
    try:
        import mujoco
        import x2 as X
    except Exception:                                   # noqa: BLE001
        return _skip("no mujoco / robot assets here: x2.build not checked")
    x = X.build(a, render_size=(64, 48))
    m = x.model
    names = {m.material(i).name for i in range(m.nmat)}
    assert "look_nist_osb" in names and "look_nist_pine" in names


if __name__ == "__main__":
    bad = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f(); print("ok   %s" % k)
            except AssertionError as e:
                bad += 1; print("FAIL %s: %s" % (k, e))
    for s in SKIPPED:
        print("skip: %s" % s)
    sys.exit(1 if bad else 0)
