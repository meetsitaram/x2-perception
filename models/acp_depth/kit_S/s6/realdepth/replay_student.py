"""Re-run the robot's student (S4, ONNX as deployed) on the recorded real depth of walk 1 with the recorded IMU (on the pelvis, as
--imu-on-pelvis) and waist joints, at a given camera pitch: -> the planner maps. Check at -2 deg (the deployed value) against the logged
maps, then other pitches. Output npz: frame t, plan maps.  usage: replay_student.py PITCH_DEG [MAX_FRAMES]"""
import glob, os, sys, numpy as np, onnxruntime as ort
REPO = "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2"
sys.path.insert(0, REPO + "/deploy/acp"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acp_deploy import core
import load
L = os.path.expanduser("~/acp_robot_logs/20261208_S4_38000"); BB = L + "/blackbox/run_20261209_015327"
D = L + "/video/run_20261209_015317/walk_t0001094.7"; O = os.path.expanduser("~/acp_local/student_S/realdepth")
pitch = float(sys.argv[1]); nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
so = ort.SessionOptions(); so.intra_op_num_threads = 4
S = ort.InferenceSession(os.path.expanduser("~/acp_robot_candidates/pkg_S4_R3_38000/student.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
def csv(f):
    hdr = open(f).readline().strip().split(","); return hdr, np.loadtxt(f, delimiter=",", skiprows=1)
cache = O + "/bb_cache.npz"
if os.path.exists(cache):
    z = np.load(cache); it, IQ, jt, JQ = z["it"], z["IQ"], z["jt"], z["JQ"]; jh = list(z["jh"])
else:
    ih, I = csv(BB + "/imu.csv"); jh, J = csv(BB + "/joint_pos.csv")
    it, IQ, jt, JQ = I[:, 0], I[:, 1:5], J[:, 0], J[:, 1:]; jh = jh[1:]
    np.savez(cache, it=it, IQ=IQ, jt=jt, JQ=JQ, jh=np.array(jh))
iw = [jh.index(n) for n in ("waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint")]
def R_of(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
d = load.load(); pt, prop = d["t"], d["prop"]
fr, ft = [], []
for f in sorted(glob.glob(D + "/depth_*.npz")):
    z = np.load(f); fr.append(z["d"]); ft.append(z["t"])
fr = np.concatenate(fr)[:nmax]; ft = np.concatenate(ft)[:nmax]
h = np.zeros((1, 13, 4, 52, 44), np.float32); first = 1.0; out = []
for k, (img, t) in enumerate(zip(fr, ft)):
    i = min(np.searchsorted(it, t), len(it) - 1); j = min(np.searchsorted(jt, t), len(jt) - 1); p = min(np.searchsorted(pt, t), len(pt) - 1)
    Rp = R_of(IQ[i]); camT = core.cam_T(Rp, JQ[j, iw], pitch, 0.0)
    plan, track, h, fine = S.run(None, dict(depth=(img.astype(np.float32) / 1000.0)[None, None], prop=prop[p][None].astype(np.float32),
                                            cam_T=np.asarray(camT, np.float32)[None], h=h, first=np.array([first], np.float32)))
    first = 0.0; out.append(np.clip(plan[0], -2, 2))
    if k % 1000 == 0: print("pitch %+.1f frame %d / %d" % (pitch, k, len(fr)), flush=True)
np.savez(O + "/student_replay_p%+.1f.npz" % pitch, t=ft, plan=np.array(out))
print("done", O + "/student_replay_p%+.1f.npz" % pitch)
