"""The one canonical NIST apparatus: NIST r3 (user, 2026-12-06: "Make sure the training, eval, sim setup all use the same one so we
don't get into incorrect maps again and again"). Holds names and md5s only; the geometry stays local (eval/data/apparatus/ours_v4,
gitignored; ~/acp_local/nist_r3 on the desktop; NIST geometry is never in tracked files).

  eval course   ours_v4          eval/data/apparatus/ours_v4 (or PA_APPARATUS_DIR / the nodes' data/apparatus), files of OURS_V4_MD5
  training tile app_nist (r3)    goal tiles' tile_walls["app_nist"] with md5(json.dumps(rows)) == TILE_WALLS_MD5, rasters of HMAP_MD5
  sim scenes    apparatus:ours_v4 (deploy/hiking/sim/make_scene.py; park_all, park_all_v2, park_all_nist)
  renders       the eval course ours_v4 (textures from its r3_look.json)

Why this file exists: the wedge "teeth" survived for days (2026-12-03..06) because each fix got a new name (ours_v3, r1, r2) while
consumers kept naming the old build and nobody checked them (docs/FINDINGS.md X18). Every consumer now calls a check here at load
time; an old build is refused unless NIST_NONCANONICAL_REASON names why (old-result comparisons, building the next version).
Test: eval/test_nist_canonical.py. CLI: python eval/nist_canonical.py <goal_tiles.json | hmap.npz | scene dir | course name> ...
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys

CANONICAL = "nist_r3"
EVAL_COURSE = "ours_v4"                      # eval / sim / render name of NIST r3
SIM_TILE = "apparatus:ours_v4"
TILE_KEY = "app_nist"                        # tile_walls key of the NIST training tile (its content is r3 since 2026-12-06)
TILE_WALLS_MD5 = "5baa918646ef7d6c97cb717dab8c66ad"     # md5(json.dumps(tile_walls["app_nist"])) of r3 (720 rows)
HMAP_MD5 = {"phys": "76d61a76169736318343fddd844edd9f",  # hmap_ext_v5zb_app_v3_phys_nistfix_r3_40mm.npz (whole map file)
            "scan": "53497dab72655a66d0a55a1231c8f5ff"}  # hmap_ext_v5zb_app_v3b_nistfix_r3_40mm.npz
# md5 of the NIST window of the 40 mm v5zb_app map layout (cells [I0:I0+NX, J0:J0+NY] as float32): a map file that is not the r3
# file itself (another build of the same layout) is accepted when its NIST window is r3's
HMAP_WINDOW = (260, 11820, 372, 158)
HMAP_WINDOW_MD5 = {}                         # filled below
OURS_V4_MD5 = {}                             # filled below: data folder file -> md5
# known older builds (refused by default; listed so a refusal can say which one it found)
OLD_COURSES = {"ours_v2": "NIST CAD build of 2026-12-01 (flat-topped risers: wedge teeth)",
               "ours_v3": "ours_v2 + slope-following riser tops (2026-12-04; riser pieces on the wedges)",
               "ours_v2_nosed": "ours_v2 + nosed stairs", "ours_v3_nosed": "ours_v3 + nosed stairs (2026-12-05)",
               "nist": "first NIST course (November 2026)"}
OLD_TILE_MD5 = {"31b3e0cbe1e2e78d31dea8fb20ee39d1": "source tile (v3c, 723 rows: fitted risers on the wedges)",
                "ddb01b01405d2d0630a65f37aaa826ad": "app_nist r1 (2026-12-05, 760 rows)",
                "02796b1fb6e7cc70301af9973b6f757a": "app_nist r2 (2026-12-06, 759 rows)"}
OLD_HMAP_MD5 = {"5a26a93bb9aeac48f85a19c516a79618": "r1 scan", "3142824bd40d14c458481cc1eb82d175": "r1 phys",
                "fd2cbd5c545351ac0e56f64086396e6f": "r2 scan", "31b41b5c2badc8c857c0b1a1d1262eb0": "r2 phys",
                "8fe1495f1ad3e7c6f59ed2e0cc612442": "source scan (v3b)", "52d813895427d3c35e6e807a582cdd62": "source phys (v3)"}
OVERRIDE_ENV = "NIST_NONCANONICAL_REASON"
# The eval's perfect map of ours_v4 (eval/seen_map.attach: app.seen_grid, float32 bytes). "walk" = as before (walls stamped where a cell
# centre falls inside them: the B1 end panel, 1.2 cm thick, falls between centres over its whole tail); "tall_walls" = EVAL_SEEN_TALL_WALLS=1
# (2026-12-07, docs/FINDINGS.md X24: every wall box stamped over every cell it overlaps), the map that matches training's
# ACP_SEEN_TALL_WALLS=1. Reference copies (new files, the canonical data untouched): ~/acp_local/nist_r3/walls_b1/r3_seen_20mm.npz,
# r3_seen_tallwalls_20mm.npz. The training side is guarded by acp/realism_gate.wall_cover (every wall in the per-route map).
SEEN_GRID_MD5 = {"walk": "5e69271598bee4d500db7e627c23a2a0", "tall_walls": "f2ed829b5c4c33a475357ba866d4df2f"}   # tall_walls: raised boxes included (bottom < 1.2 m)


class NonCanonicalNIST(RuntimeError):
    pass


def _md5_file(p) -> str:
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def tile_md5(rows) -> str:
    return hashlib.md5(json.dumps(rows).encode()).hexdigest()


def window_md5(grid) -> str:
    import numpy as np
    i0, j0, nx, ny = HMAP_WINDOW
    return hashlib.md5(np.ascontiguousarray(np.asarray(grid)[i0:i0 + nx, j0:j0 + ny], np.float32).tobytes()).hexdigest()


def refuse(what: str):
    """raise NonCanonicalNIST, unless NIST_NONCANONICAL_REASON names a reason (then a red warning on stderr)"""
    why = os.environ.get(OVERRIDE_ENV, "").strip()
    msg = "non-canonical NIST geometry: %s. The NIST apparatus is %s (eval course %s, training tile %s md5 %s; eval/nist_canonical.py)" % (
        what, CANONICAL, EVAL_COURSE, TILE_KEY, TILE_WALLS_MD5[:8])
    if why:
        sys.stderr.write("\033[31mNIST CANONICAL CHECK OVERRIDDEN (%s=%r): %s\033[0m\n" % (OVERRIDE_ENV, why, msg))
        return False
    raise NonCanonicalNIST(msg + ". Override (old-result comparisons only): %s='<reason>'" % OVERRIDE_ENV)


def check_course_name(name: str) -> bool:
    """eval / sim / render course names: the old NIST builds are refused"""
    n = str(name).replace("apparatus:", "")
    if n in OLD_COURSES:
        return refuse("course %s = %s" % (n, OLD_COURSES[n]))
    return True


def check_data_dir(d, route_file="route.json") -> bool:
    """the ours_v4 data folder: every file of OURS_V4_MD5 present with its md5"""
    d = pathlib.Path(d)
    bad = []
    for f, m in OURS_V4_MD5.items():
        if f.startswith("route") and f != route_file and not (d / f).exists():
            continue
        p = d / f
        if not p.exists():
            bad.append("%s missing" % f)
        elif _md5_file(p) != m:
            bad.append("%s md5 %s != %s" % (f, _md5_file(p)[:8], m[:8]))
    if bad:
        return refuse("course data %s: %s" % (d, "; ".join(bad)))
    return True


def check_tile_rows(rows, where="") -> bool:
    m = tile_md5(rows)
    if m != TILE_WALLS_MD5:
        return refuse("%s tile_walls[%s] md5 %s (%s, %d rows)" % (where, TILE_KEY, m[:8], OLD_TILE_MD5.get(m, "unknown build"), len(rows)))
    return True


def check_goal_tiles(gt, where="") -> bool:
    """goal tiles dict (or path): if it has the NIST tile, its rows must be r3"""
    if not isinstance(gt, dict):
        where = where or str(gt)
        gt = json.load(open(gt))
    tw = gt.get("tile_walls") or {}
    if TILE_KEY in tw:
        return check_tile_rows(tw[TILE_KEY], where)
    return True


def uses_nist(cfg_or_tiles) -> bool:
    s = json.dumps(cfg_or_tiles) if not isinstance(cfg_or_tiles, str) else cfg_or_tiles
    return "app_nist" in s


def check_hmap(path, kind=None) -> bool:
    """a 40 mm map that holds the NIST tile: the r3 file, or a map whose NIST window equals r3's"""
    import numpy as np
    m = _md5_file(path)
    if m in HMAP_MD5.values():
        return True
    if m in OLD_HMAP_MD5:
        return refuse("map %s = %s" % (path, OLD_HMAP_MD5[m]))
    try:
        w = window_md5(np.load(path)["grid"])
    except Exception as e:                    # noqa: BLE001
        return refuse("map %s: NIST window unreadable (%s)" % (path, e))
    kinds = [kind] if kind else list(HMAP_WINDOW_MD5)
    if any(w == HMAP_WINDOW_MD5[k] for k in kinds):
        return True
    return refuse("map %s: NIST window md5 %s is not r3's (%s)" % (path, w[:8], ", ".join(HMAP_WINDOW_MD5[k][:8] for k in kinds)))


def seen_md5(grid) -> str:
    import numpy as np
    return hashlib.md5(np.ascontiguousarray(np.asarray(grid), np.float32).tobytes()).hexdigest()


def check_seen_grid(app, tall_walls: bool) -> bool:
    """the eval course's perfect map (app.seen_grid) is the registered one for its mode (walk / tall_walls)"""
    if getattr(app, "name", None) != EVAL_COURSE or getattr(app, "seen_grid", None) is None:
        return True
    k = "tall_walls" if tall_walls else "walk"
    m = seen_md5(app.seen_grid)
    if m != SEEN_GRID_MD5[k]:
        return refuse("ours_v4 seen map (%s) md5 %s != %s" % (k, m[:8], SEEN_GRID_MD5[k][:8]))
    return True


def check_train_cfg(cfg: dict, where="") -> bool:
    """training data cfg (acp src cfg) that trains on the NIST tile: goal tiles r3, physics and scan maps r3"""
    ok = True
    for key in ("goal_tiles", "goals", "goal_file"):
        p = cfg.get(key)
        if isinstance(p, str) and p.endswith(".json") and os.path.exists(p):
            gt = json.load(open(p))
            if TILE_KEY not in (gt.get("tile_walls") or {}):
                return True                    # no NIST tile in this cfg
            ok &= check_goal_tiles(gt, p)
    for key, kind in (("hmap_phys", "phys"), ("hmap", "scan")):
        p = cfg.get(key)
        if isinstance(p, str) and os.path.exists(p):
            ok &= check_hmap(p, kind)
    return ok


def check_scene(scene_dir) -> bool:
    """a built sim scene (scene.json): no old NIST tile, and its ours_v4 tile carries the r3 md5 stamp"""
    sj = json.load(open(pathlib.Path(scene_dir) / "scene.json"))
    ok = True
    for t in sj.get("tiles", []):
        c = t.get("course", "")
        if c.startswith("apparatus:"):
            ok &= check_course_name(c)
    st = sj.get("nist_canonical")
    if any(t.get("course") == SIM_TILE for t in sj.get("tiles", [])) and (not st or st.get("ours_v4_md5") != OURS_V4_MD5):
        ok &= refuse("scene %s: ours_v4 tile without the r3 md5 stamp (built from other data)" % scene_dir)
    return ok


def stamp() -> dict:
    """what a consumer writes next to its output (scene.json, summary.json)"""
    return dict(canonical=CANONICAL, course=EVAL_COURSE, tile_walls_md5=TILE_WALLS_MD5, ours_v4_md5=dict(OURS_V4_MD5))


# ---- md5 of the ours_v4 data folder (~/acp_local/nist_r3/build_ours_v4.py, 2026-12-06) ----
OURS_V4_MD5.update({'cad_20mm_walk_design.npz': 'b8a4e33e7ccb10d41d74f7752c3e3d24', 'r3_cad_solids.json': '62d59485a2e9f81988128e9d1248baef', 'r3_look.json': 'f001994d4d45b8fd23c8d5b99135075c', 'r3_scan_20mm.npz': '02586ce87cafc183dab1992c375b4959', 'r3_solid.npz': 'bb3a077b9880fd075ed2f57c5cd7967c', 'r3_walls.json': '6ca3487b428758f396ddd77acb37a7ac', 'route.json': 'ee85568027402531a2ac546a38362913', 'route_full_render.json': '220894c434984917c1be589e5081d1a0'})
HMAP_WINDOW_MD5.update({'phys': 'd7cc548289de60f9bed0ad273b6bdca9', 'scan': '03a6727bbe0e6fbc2be42e995a3c66fd'})


if __name__ == "__main__":
    rc = 0
    for a in sys.argv[1:]:
        try:
            if a.endswith(".npz"):
                check_hmap(a)
            elif a.endswith(".json"):
                check_goal_tiles(a)
            elif os.path.isdir(a) and (pathlib.Path(a) / "scene.json").exists():
                check_scene(a)
            elif os.path.isdir(a):
                check_data_dir(a)
            else:
                check_course_name(a)
            print("OK   %s" % a)
        except NonCanonicalNIST as e:
            print("FAIL %s: %s" % (a, e)); rc = 1
    sys.exit(rc)
