"""Regression check of the apparatus-tile gate (2026-12-03): tools/audit_objects.py accepts ext_app_ours / ext_app_nist only on a clean
audit_app_tiles.py stamp for the current goal content. Cases, on a copy of BUILD_DIR in a temp dir:
  1. the clean build + its stamp                                   -> accepted (0 dropped)
  2. one apparatus waypoint moved inside a box, re-audited          -> refused (stamp reports waypoints_in_box > 0)
  3. the same moved goal against the clean stamp (not re-audited)   -> refused (no stamp for this content / goal sha changed)
  4. (2026-12-04) the scan raster of before the wedge fix (*.prev_20261204: flat slabs on the ramps), re-audited -> refused (slope check)
  5. the clean stamp with the scan raster swapped for the old one (not re-audited)                        -> refused (scan sha changed)
  6. a stamp without the slope fields (the stamps of 2026-12-03)                                          -> refused
    python eval/tools/audit_app_tiles_test.py BUILD_DIR      (exit 0 = all as expected)
"""
import json, os, pathlib, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "models" / "acp" / "code" / "tools"))
import audit_objects as AO  # noqa: E402

B = pathlib.Path(sys.argv[1]).resolve()
GF, HF = "goal_tiles_v5zb_app.json", "hmap_ext_v5zb_app_phys_40mm.npz"
SF, RF = "hmap_ext_v5zb_app_40mm.npz", "build_report.json"


def gate(d):
    G = json.load(open(d / GF)); G = dict(G, tiles=[t for t in G["tiles"] if t["family"] in AO.APP_FAMS])
    AO.APP_AUDIT_DIR = str(d)
    r = AO.audit(G, WS, do_stage3=True)
    return AO.total_dropped(r), [x.get("why") for x in r["drops"]][:1]


WS = int(os.environ.get("APP_WALL_SLOTS", "768"))


def audit(d):
    subprocess.run([sys.executable, str(HERE / "audit_app_tiles.py"), str(d)], check=True, stdout=subprocess.DEVNULL)


ok = True
with tempfile.TemporaryDirectory() as tmp:
    clean, moved = pathlib.Path(tmp, "clean"), pathlib.Path(tmp, "moved")
    for d in (clean, moved):
        d.mkdir(); shutil.copy(B / GF, d / GF); os.symlink(B / HF, d / HF); os.symlink(B / SF, d / SF); os.symlink(B / RF, d / RF)
    audit(clean)
    n, why = gate(clean); ok &= n == 0; print("1 clean build:", "accepted" if n == 0 else "REFUSED", n, why)
    G = json.load(open(moved / GF))
    t = next(t for t in G["tiles"] if t["family"] == "ext_app_ours")
    W = G["tile_walls"][t["info"]["tile_id"]]
    w = max(W, key=lambda w: w[3] * w[4] * w[5])                    # the largest box of the tile; its centre is inside it
    t["route"][1][:3] = [w[0], w[1], w[2] - 0.10]                   # the audit tests the point 10 cm above the waypoint
    json.dump(G, open(moved / GF, "w"))
    shutil.copy(clean / (GF + ".app_solid_audit.json"), moved / (GF + ".app_solid_audit.json"))
    n, why = gate(moved); ok &= n > 0; print("3 moved waypoint, clean stamp:", "refused" if n else "ACCEPTED", n, why)
    audit(moved)
    st = json.load(open(moved / (GF + ".app_solid_audit.json")))
    n, why = gate(moved); ok &= n > 0 and st["waypoints_in_box"] > 0
    print("2 moved waypoint, re-audited (waypoints_in_box %d):" % st["waypoints_in_box"], "refused" if n else "ACCEPTED", n, why)
    slab = pathlib.Path(tmp, "slab"); slab.mkdir()
    shutil.copy(B / GF, slab / GF); os.symlink(B / HF, slab / HF); os.symlink(B / RF, slab / RF); os.symlink(B / (SF + ".prev_20261204"), slab / SF)
    shutil.copy(clean / (GF + ".app_solid_audit.json"), slab / (GF + ".app_solid_audit.json"))
    n, why = gate(slab); ok &= n > 0; print("5 old scan raster, clean stamp:", "refused" if n else "ACCEPTED", n, why)
    audit(slab)
    st = json.load(open(slab / (GF + ".app_solid_audit.json")))
    n, why = gate(slab); ok &= n > 0 and st["slope_map_phys_over3"] > 0
    print("4 old scan raster, re-audited (map vs physics over 3 cm: %d cells, share %.4f):" % (st["slope_map_phys_over3"], st["slope_map_phys_share"]), "refused" if n else "ACCEPTED", n, why)
    st = json.load(open(clean / (GF + ".app_solid_audit.json")))
    json.dump({k: v for k, v in st.items() if not k.startswith("slope") and not k.startswith("hmap_scan")}, open(clean / (GF + ".app_solid_audit.json"), "w"))
    n, why = gate(clean); ok &= n > 0; print("6 stamp without the slope fields:", "refused" if n else "ACCEPTED", n, why)
print("REGRESSION", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
