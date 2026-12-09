"""Leg-hole test in sim: the S4 student (ONNX) on sim training episodes (data_s5p, R3-era DAgger, sim depth incl. the rendered legs) as
recorded, and with the leg pixels (0 < z < 0.55 m) set to 0 = invalid, as the real D435 returns them. Compare each map with the true map
(scan_plan in the episode) and run R3 38,000's planner with the episode's own proprio history / goal on true / student / student-with-holes."""
import glob, os, sys, numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import replay
SIM = "/tmp/claude-1000/-home-stickbot-projects-x2-perception/6e3fe5b7-4b53-4768-86bb-e8c6258e406f/scratchpad/simdepth"
so = ort.SessionOptions(); so.intra_op_num_threads = 4
S = ort.InferenceSession(os.path.expanduser("~/acp_robot_candidates/pkg_S4_R3_38000/student.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
PL = replay.S
def student(depth, prop, camT):
    h = np.zeros((1, 13, 4, 52, 44), np.float32); first = 1.0; out = []
    for z, p, c in zip(depth, prop, camT):
        plan, track, h, fine = S.run(None, dict(depth=z[None, None].astype(np.float32), prop=p[None].astype(np.float32), cam_T=c.reshape(1, -1).astype(np.float32), h=h, first=np.array([first], np.float32)))
        first = 0.0; out.append(np.clip(plan[0], -2, 2))
    return np.array(out)
def planner(hist, goal, maps):
    m = []
    for hh, g, s in zip(hist, goal, maps):
        tg, oc = PL.run(["contact_targets", "occupancy"], {"proprio_history": hh[None].astype(np.float32), "goal_command": g[None].astype(np.float32), "scan_17x11": s.reshape(1, -1).astype(np.float32)})
        m.append(replay.metrics(tg, oc)[0])
    return np.array(m)
R = {k: [] for k in ("err_clean", "err_holes", "m_true", "m_clean", "m_holes", "dev_holes_near", "dev_clean_near")}
for f in sorted(glob.glob(SIM + "/*.npz")):
    z = np.load(f, allow_pickle=True); dep = z["depth"].astype(np.float32) / 1000.0; holes = dep.copy(); holes[(dep > 0) & (dep < 0.55)] = 0.0
    try:
        a = student(dep, z["prop"], z["cam_T"]); b = student(holes, z["prop"], z["cam_T"])
    except Exception as e:
        print("cam_T shape issue:", z["cam_T"].shape, e); raise
    tr = z["scan_plan"]; walk = np.linalg.norm(z["goal"][:, :2], axis=1) > 0.5; idx = np.where(walk)[0][::3]
    R["err_clean"].append(np.abs(a - tr)[idx]); R["err_holes"].append(np.abs(b - tr)[idx])
    for nm, M in (("true", tr), ("clean", a), ("holes", b)): R["m_" + nm].append(planner(z["plan_hist"][idx], z["goal"][idx], M[idx]))
    print(os.path.basename(f), "frames", len(dep), "walking rows used", len(idx), flush=True)
for k in list(R):
    if R[k]: R[k] = np.concatenate(R[k])
    else: del R[k]
for nm in ("clean", "holes"):
    e = R["err_" + nm].reshape(-1, 17, 11)
    print("student %-5s vs true map: |err| p50 %.1f p90 %.1f cm; near band (x 0..0.3) p90 %.1f cm; ahead (x 0.4..0.8) p90 %.1f cm; cells off > 4 cm %.1f %%" % (
        nm, 100 * np.median(e), 100 * np.percentile(e, 90), 100 * np.percentile(e[:, 8:12], 90), 100 * np.percentile(e[:, 12:], 90), 100 * (e > 0.04).mean()))
for nm in ("true", "clean", "holes"):
    m = R["m_" + nm]; print("planner on sim proprio, %-5s map: reach p50 %.2f m, step p50 %.2f m (%d rows)" % (nm, np.nanmedian(m[:, 0]), np.nanmedian(m[:, 1]), len(m)))
