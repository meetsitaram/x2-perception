"""One video of every failed route of a scored export: each failure re-walked with its eval seed, shown from a few seconds before
the failure point to just after (user, 2026-11-28: "show me renders of all these 38 failures in a video along with label ...
only show the route a few seconds before and after the failure points").
    python fail_reel.py PAIR_DIR OUT_DIR LABEL        (env as models/acp/pull_eval_s3v5.sh; needs imageio on PYTHONPATH, ffmpeg)"""
import json, os, pathlib, re, subprocess, sys, time
REPO = pathlib.Path("/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2")
pair, out, label = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
plan = [tuple(c) for c in json.load(open(pair / "routes" / "plan.json"))["courses"]]
idx = {"tp_%s_%s_r%d" % c: i for i, c in enumerate(plan)}
fails = []
for ln in open(pair / "routes.log", errors="ignore"):
    m = re.match(r"^(tp_\S+) headline (\d+) ", ln)
    if m and m.group(2) == "0":
        fails.append(m.group(1))
print(len(fails), "failed routes", flush=True)
sys.path.insert(0, str(REPO / "eval")); sys.path.insert(0, str(REPO / "models" / "acp"))
import ladder as L
clips = []
if "--render-only" not in sys.argv:
    for name in fails:
        ttype, tid, r = plan[idx[name]]
        L.STEPS[30] = {name: (lambda n=name, a=ttype, b=tid, c=r: L.tile(n, a, b, c))}; L.STEP_DIR[30] = "tp"
        try:
            L.run("acp:ACPHandover", None, 30, [name], 1, out, "nominal", "failure review " + label, seed0=5000 + 10 * idx[name])
        except BaseException as e:
            print("WALK FAIL", name, repr(e)[:200], flush=True)
    print("WALKS DONE", flush=True); sys.exit(0)
os.environ.setdefault("RENDER_CHASE_DIST", "3.4"); os.environ.setdefault("RENDER_CHASE_ELEV", "-20")
sys.argv = [sys.argv[0], "x", "0", "x", "x"]
import importlib.util
src = open(REPO / "models" / "acp" / "render_walk_default_look.py").read().split("run, seed, cap, outp = ")[0]   # the look patch only
exec(compile(src, "look", "exec"))
import render as RN
order = sorted(fails, key=lambda n: (plan[idx[n]][0], n))
for k, name in enumerate(order, 1):
    ttype, tid, r = plan[idx[name]]; run = out / "tp" / name; seed = 5000 + 10 * idx[name]
    try:
        res = {x["seed"]: x for x in json.load(open(run / "results.json"))}[seed]
    except Exception as e:
        print("no result", name, e, flush=True); continue
    T = float(res["sim_time"]); reason = str(res["reason"]); last = res["reach_t"][-1] if res["reach_t"] else 0.0
    if res.get("headline_success"):
        print("PASSED on re-walk (not reproduced):", name, flush=True); continue
    if reason.startswith("fall") or "course" in reason:
        t0, t1 = max(0.0, T - 5.0), T
    else:                                                          # stalled / time limit: where progress stopped
        t0, t1 = max(0.0, last - 2.0), min(T, last + 8.0)
    cap = "%d / %d  %s  %s route %d | %s | waypoints %d of %d, last reached at %.1f s | shown %.1f-%.1f s of %.1f s | %s" % (
        k, len(order), ttype.replace("_", " "), tid, r, reason, res["waypoints"], res["of"], last, t0, t1, T, label)
    mp4 = out / ("%02d_%s.mp4" % (k, name[3:]))
    try:
        RN.render(run, seed, "chase", "acp", t0=t0, t1=t1, stills=1, caption=cap, out_path=str(mp4), app=L.tile(name, ttype, tid, r))
        clips.append(mp4); print("rendered", mp4.name, reason, flush=True)
    except BaseException as e:
        print("RENDER FAIL", name, repr(e)[:300], flush=True)
lst = out / "list.txt"; lst.write_text("".join("file '%s'\n" % c for c in clips))
reel = out / ("failures_%s.mp4" % re.sub(r"\W+", "_", label))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", str(reel)], check=True)
print("REEL", reel, len(clips), "clips", flush=True)
