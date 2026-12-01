"""Sim realism gate for ACP training (2026-11-30; user: "Can we have a config file that needs to be loaded for every sim with these
settings and make it a hard requirement?", after the 5th-6th solid-obstacle fix). Called by acp.train.main before anything is built
and by the launchers (supervise.sh, ops/desk_run.sh, ops/desk_next1.sh) before they start a trainer, so a refusal never becomes a
restart loop:

    python -m acp.realism_gate --data <data cfg> --run <run dir>      (exit 3 = refused)

Checks config/sim_realism.yaml (found at $SIM_REALISM_CONFIG or by walking up from this file: the repo root, or the track folder on the
node): (1) the run's own realism settings (strike perturbation from acp.zones, speed cap from acp.data) equal the config's, (2) the
solid audit of the exact data cfg: zero height-field-only obstacles in every goal family the run trains on (ACP_GOAL_FAM_W weight
0 = not trained on). The result, with the config's sha256, is appended to <run>/launch_flags.txt.
"""
import argparse
import json
import os
import sys


def _sr():
    here = os.path.dirname(os.path.abspath(__file__))
    d = here
    cands = [os.path.dirname(os.environ["SIM_REALISM_CONFIG"])] if os.environ.get("SIM_REALISM_CONFIG") else []
    while os.path.dirname(d) != d:
        cands.append(os.path.join(d, "config")); d = os.path.dirname(d)
    for c in cands:
        if os.path.isfile(os.path.join(c, "sim_realism.py")):
            sys.path.insert(0, c)
            os.environ.setdefault("ACP_TOOLS_DIR", os.path.join(os.path.dirname(here), "tools"))
            import sim_realism
            return sim_realism
    sys.stderr.write("\033[1;31msim realism refused: config/sim_realism.py / .yaml not found above %s (set SIM_REALISM_CONFIG)\033[0m\n" % here)
    sys.exit(3)


def trained_families(data_cfg):
    c = json.load(open(data_cfg))
    gt = c["goal_tiles"]["file"] if isinstance(c.get("goal_tiles"), dict) else c.get("goal_tiles")
    if not gt:
        return []
    fams = list(json.load(open(gt)).get("families") or [])
    w = {}
    for kv in [x for x in os.environ.get("ACP_GOAL_FAM_W", "").split(",") if x]:
        f, v = kv.split(":"); w[f] = int(v)
    return [f for f in fams if w.get(f, 1) > 0]


def _sha(paths):
    import hashlib
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
    return h.hexdigest()


def solid_objects(data_cfg, rec=None):
    """2026-11-30 (user: "Fix them once and for all ... everything"; "the realism gate refuses any drop"): (1) every props box cut
    from a world solid ("kind": "wall") carries its full rotation ("quat"); a tilted solid stored as yaw only is flattened. (2) the
    object audit (tools/audit_objects.py): every extended_v5 object within 2 m of a route is loaded, in the stage-3 goal tiles (their
    wall_slots) and in the stage-1 props of reference clips that name their routes (a manifest.json beside the props file; goal tiles
    from cfg "props_goal_tiles"). The audit result is cached beside the goal tiles by the inputs' sha256, so a machine without the
    extended_v5 sources (the desktop) uses the node's result; with neither, refused. Returns {check: count}; raises on a drop."""
    SR = _sr()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(os.path.dirname(here), "tools"))
    import audit_objects as AO
    c = json.load(open(data_cfg)); d = c["dir"]
    out, bad = {}, []
    for s in c.get("sets", []):
        if not s.get("props"):
            continue
        pf = s["props"] if os.path.isabs(s["props"]) else os.path.join(d, s["props"])
        P = json.load(open(pf))
        n = sum(1 for bs in P.values() for b in bs if b.get("kind") == "wall" and b.get("quat") is None)
        if n:
            bad.append("%s: %d world solids without \"quat\" (rotation lost: tilted boxes flattened)" % (pf, n))
        man = os.path.join(os.path.dirname(pf), "manifest.json")
        if os.path.exists(man) and any(b.get("kind") == "wall" for bs in P.values() for b in bs):
            gt = c.get("props_goal_tiles")
            if not gt:
                bad.append("%s: reference clips with route solids but no cfg \"props_goal_tiles\" to audit them against" % pf); continue
            key = _sha([gt, pf, man])[:16]
            cache = "%s.objaudit_s1_%s.json" % (gt, key)
            if os.path.exists(cache):
                res = json.load(open(cache))
            else:
                G = json.load(open(gt))
                if not AO.sources_present(G):
                    bad.append("%s: no cached object audit (%s) and the extended_v5 sources are not here" % (pf, cache)); continue
                res = AO.audit(G, 10 ** 6, pf, man, do_stage3=False)
                json.dump(res, open(cache, "w"))
            k = sum(r.get("dropped", 0) + r.get("tile offset not found", 0) for r in res["stage1"].values())
            out["stage1 dropped " + os.path.basename(pf)] = k
            if k:
                bad.append("%s: %d objects within 2 m of a route missing from the clip props (%s)" % (pf, k, cache))
    g = c.get("goal_tiles")
    gt = (g["file"] if isinstance(g, dict) else g) if g else None
    if gt and c.get("hmap_phys"):
        gt = gt if os.path.isabs(gt) else os.path.join(d, gt)
        ws = int(c.get("wall_slots", 0))
        key = _sha([gt])[:16]
        cache = "%s.objaudit_s3_ws%d_%s.json" % (gt, ws, key)
        G = None
        if os.path.exists(cache):
            res = json.load(open(cache))
        else:
            G = json.load(open(gt))
            if not AO.sources_present(G):
                bad.append("%s: no cached object audit (%s) and the extended_v5 sources are not here" % (gt, cache)); res = None
            else:
                res = AO.audit(G, ws, do_stage3=True)
                json.dump(res, open(cache, "w"))
        if res is not None:
            fams = set(trained_families(data_cfg))
            k = sum(r.get("dropped", 0) + r.get("tile offset not found", 0) for f, r in res["stage3"].items() if not fams or f in fams)
            out["stage3 dropped"] = k
            if k:
                bad.append("%s: %d objects within 2 m of a route not loaded in the trained families (wall_slots %d; %s)" % (gt, k, ws, cache))
    if rec:
        with open(rec, "a") as f:
            f.write("solid_objects %s %s\n" % (json.dumps(out, sort_keys=True), "REFUSED" if bad else "ok"))
    if bad:
        raise SR.RealismError("sim realism refused (solid objects):\n  " + "\n  ".join(bad))
    return out


def families_or_refuse(data_cfg):
    """trained goal families; [] only for a reference-only cfg (no goal tiles). 2026-11-30: "if fams else {}" skipped the audit;
    goal tiles with no trained family is a cfg error, refused"""
    SR = _sr()
    fams = trained_families(data_cfg)
    if not fams and json.load(open(data_cfg)).get("goal_tiles"):
        raise SR.RealismError("sim realism refused: %s has goal tiles but no trained goal family (ACP_GOAL_FAM_W?)" % data_cfg)
    return fams


def check_model(m, run_dir=None):
    """the compiled training model (Dataset.x2.model): sim_realism.check_contact_model (every obstacle geom with the floor's
    contact, the configured foot collider). RealismError on a mismatch."""
    SR = _sr()
    rec = os.path.join(run_dir, "launch_flags.txt") if run_dir and os.environ.get("RANK", "0") == "0" else None
    return SR.check_contact_model(m, record=rec, label="acp training model")


def check(data_cfg, run_dir, quiet=False):
    SR = _sr()
    rank0 = os.environ.get("RANK", "0") == "0"
    rec = os.path.join(run_dir, "launch_flags.txt") if rank0 else None
    from acp import zones as Z
    from acp import data as Dm
    actual = dict(training_enabled=bool(Z.PERT_ON), training_p=float(Z.PERT_P), training_c_ns_per_m=list(Z.PERT_C),
                  training_fmax_n=list(Z.PERT_F), training_hold_s=list(Z.PERT_T), training_riser_hold_s=float(Z.PERT_T_RISER),
                  training_refractory_s=float(Z.PERT_REFRACT), training_release=bool(Z.PERT_RELEASE),
                  training_release_deg=float(Z.PERT_REL_DEG), training_release_vz_mps=float(Z.PERT_REL_VZ),
                  training_release_push_n=float(Z.PERT_REL_F), v_max_cap_mps=float(getattr(Dm, "VMAX_CAP", 0.0)))
    # contact (user 2026-11-30 late: obstacle contact = floor contact; foot ring): what terrain.box_contact / add_hfield and
    # assets.build_x2 will build; floor and box must agree with each other and with the config
    from gear_sonic.supermimic.terrain import contact_params
    from gear_sonic.supermimic.assets import foot_ring_on
    (fsr, fpr), (bsr, bpr) = contact_params()
    if fsr != bsr or fpr != bpr:
        raise SR.RealismError("sim realism refused: box contact %s / priority %s differs from the floor's %s / %s (ACP_BOX_SOLREF?)" % (bsr, bpr, fsr, fpr))
    actual.update(solref=list(bsr), priority=int(bpr), solimp=None, foot_ring=bool(foot_ring_on()), foot_terrain=not foot_ring_on())
    r = SR.require("acp_training", actual, record=rec)
    fams = families_or_refuse(data_cfg)
    # reference-only cfg (no goal tiles): no height-field audit to run; solid_objects below audits its props
    counts = SR.heightfield_gate(data_cfg, fams, record=rec) if fams else {"reference_only": 1}
    counts = dict(counts, **{"objects: " + k: v for k, v in solid_objects(data_cfg, rec).items()})
    if rec:
        with open(rec, "a") as f:
            f.write("sim_realism_summary sha256=%s data=%s map_delay=%s solid_audit=%s\n" % (r["sha256"], data_cfg, os.environ.get("ACP_MAP_DELAY", "0"),
                                                                                      json.dumps(counts, sort_keys=True)))
    if not quiet:
        print("[realism] config %s sha256 %s: settings ok; solid audit %s" % (r["config"], r["sha256"][:12], counts or "no goal families"), flush=True)
    return r, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--run", required=True)
    a = ap.parse_args()
    SR = _sr()
    try:
        check(a.data, a.run)
    except SR.RealismError as e:
        sys.stderr.write("\033[1;31m%s\033[0m\n" % e); sys.exit(3)


if __name__ == "__main__":
    main()
