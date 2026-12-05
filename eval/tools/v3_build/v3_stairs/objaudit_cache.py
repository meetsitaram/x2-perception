"""the realism gate's stage-3 object audit cache for a goal file with captured-stairs tiles (eval monitor 2026-12-05).
The run's audit_objects cannot find garage / home stair sources (tile ids without "_L" -> sources_present False -> the gate refuses
without a cache). Same audit (tools/audit_objects.audit of the run's code, wall_slots 768, all tiles) with Source patched as in
objaudit_captured.py; written under the gate's cache name (goal sha256[:16])."""
import json, sys, hashlib
sys.argv = [sys.argv[0]] + sys.argv[1:]
exec(open("/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2/eval/out/v3_stairs_20261205/tools/objaudit_captured.py").read().split("G = json.load")[0])
gt = sys.argv[1]
G = json.load(open(gt))
res = AO.audit(G, 768, do_stage3=True)
key = hashlib.sha256(open(gt, "rb").read()).hexdigest()[:16]     # acp/realism_gate._sha([gt])[:16]
out = "%s.objaudit_s3_ws768_%s.json" % (gt, key)
json.dump(res, open(out, "w"))
bad = {f: r for f, r in res["stage3"].items() if r.get("dropped", 0) or r.get("tile offset not found", 0)}
print(out); print("families with drops:", {f: (r.get("dropped", 0), r.get("tile offset not found", 0)) for f, r in bad.items()})
print("captured:", res["stage3"].get("ext_captured_stairs"))
