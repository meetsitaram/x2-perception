"""CPU checks of the solid-object holes closed on 2026-11-30 (deploy/eval agent's review): (1) a cfg with goal tiles but no trained
family is refused (was: audit skipped); a reference-only cfg passes only through the props audit; (2) sim_realism._cached_audit refuses
a cfg without goal tiles or without hmap_phys (was: {} = pass); (3) props with world solids ("kind": "wall") but no "quat" are refused,
and reference clips with route solids need "props_goal_tiles".    python -m acp.realism_gate_test"""
import json, os, tempfile

from acp import realism_gate as G

SR = G._sr()
d = tempfile.mkdtemp()


def cfg(name, **kw):
    p = os.path.join(d, name)
    json.dump(dict(dir=d, sets=[], **kw), open(p, "w"))
    return p


def refused(fn, *a):
    try:
        fn(*a)
    except SR.RealismError as e:
        return str(e)
    return None


json.dump(dict(families=["ext_wedges"], tiles=[]), open(os.path.join(d, "gt.json"), "w"))
os.environ["ACP_GOAL_FAM_W"] = "ext_wedges:0"
assert refused(G.families_or_refuse, cfg("a.json", goal_tiles=dict(file=os.path.join(d, "gt.json")))), "(1) goal tiles, no family"
os.environ.pop("ACP_GOAL_FAM_W")
assert G.families_or_refuse(cfg("b.json")) == [], "(1) reference-only cfg"
import importlib.util, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(here), "tools"))
import audit_solid as AS
assert "no goal_tiles" in refused(SR._cached_audit, AS, cfg("c.json"), None), "(2) no goal tiles"
assert "no hmap_phys" in refused(SR._cached_audit, AS, cfg("d.json", goal_tiles=dict(file=os.path.join(d, "gt.json"))), None), "(2) no hmap_phys"
json.dump({"clip": [dict(kind="wall", center=[0, 0, 0.1], half=[0.5, 0.4, 0.05], yaw=0.0)]}, open(os.path.join(d, "p_noquat.json"), "w"))
c_ = cfg("e.json"); c = json.load(open(c_)); c["sets"] = [dict(pkl="x.pkl", props="p_noquat.json", weight=1.0)]; json.dump(c, open(c_, "w"))
assert "without \"quat\"" in refused(G.solid_objects, c_), "(3) wall without quat"
json.dump({"clip": [dict(kind="wall", center=[0, 0, 0.1], half=[0.5, 0.4, 0.05], yaw=0.0, quat=[0.98, 0, 0.17, 0])]}, open(os.path.join(d, "p_q.json"), "w"))
json.dump(dict(clips=[dict(clip="clip", family="ext_wedges", route="r")]), open(os.path.join(d, "manifest.json"), "w"))
c["sets"][0]["props"] = "p_q.json"; json.dump(c, open(c_, "w"))
assert "props_goal_tiles" in refused(G.solid_objects, c_), "(3) route solids without props_goal_tiles"
os.remove(os.path.join(d, "manifest.json"))
assert G.solid_objects(c_) == {}, "(3) quat present, no manifest: pass"
print("realism_gate_test: all checks pass")
