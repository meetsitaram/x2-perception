"""Walk chosen extended_v5 stair routes with ACP pair 029500 (perfect maps), saving trajectories (ladder.run keeps traj/<seed>.npz).
    python walk_stairs.py OUT ttype:tile_id:route[,...] TRIALS SEED0"""
import os, sys, pathlib, time
REPO = pathlib.Path(__file__).resolve().parents[2]
out = pathlib.Path(sys.argv[1]); specs = sys.argv[2].split(","); trials = int(sys.argv[3]); seed0 = int(sys.argv[4])
sys.path.insert(0, str(REPO / "eval"))
import ladder as L
for sp in specs:
    ttype, tid, r = sp.split(":"); r = int(r)
    name = "tp_%s_%s_r%d" % (ttype, tid, r)
    L.STEPS[30] = {name: (lambda n=name, a=ttype, b=tid, c=r: L.tile(n, a, b, c))}
    L.STEP_DIR[30] = "tp"
    t0 = time.time()
    try:
        L.run(os.environ.get("REVIEW_ADAPTER", "acp:ACPHandover"), None, 30, [name], trials, out, "nominal", "ACP s3_v6f 033000 perfect map, review", seed0=seed0)
        print("OK", name, "%.0f s" % (time.time() - t0), flush=True)
    except BaseException as e:
        print("FAIL", name, repr(e)[:300], flush=True)
print("DONE", flush=True)
