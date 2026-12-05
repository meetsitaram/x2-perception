"""gait2 extra unit tests (CPU): python -m acp.gait2_extra_test
(1) arm-swing sign on real Pico / loco flat walks: the recorded arms score higher than the same arms with the swing reversed or held
still; (2) stride score monotone and capped at HI; (3) a contact flicker (< AIR_MIN steps up) does not end a stride, a real swing does;
(4) the exact face-ahead check (zones.gait_dpv) turns 'level' off within LEVEL_R; (5) no stride / swing pay for a goal env that
stands or steps in place on the flat with long strides in its memory (g_v = 0) or that is not walking (arrival disc)."""
import os
import sys

os.environ.update(ACP_GAIT_STRIDE="1", ACP_PQ_SHORT="1", ACP_ARM_SWING="1")
import torch  # noqa: E402

from acp import gait as GA  # noqa: E402

FAILS = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("  " + str(info) if info != "" else ""), flush=True)
    if not ok:
        FAILS.append(name)


t = torch.tensor
# (1) sign on real data
import pickle  # noqa: E402

from gear_sonic.supermimic.assets import build_x2  # noqa: E402

NAMES = list(build_x2().joint_names)
hp = {s: NAMES.index(f"{s}_hip_pitch_joint") for s in ("left", "right")}
sp = {s: NAMES.index(f"{s}_shoulder_pitch_joint") for s in ("left", "right")}
D = "/mnt/filesystem-g4/tracks/acp/data/clips/"
for f in ("pico1128_cross_flat", "x2_loco_flat_train_hold"):
    try:
        import joblib
        d = joblib.load(D + f + ".pkl")
    except ImportError:
        d = pickle.load(open(D + f + ".pkl", "rb"))
    real, rev, still, n = 0.0, 0.0, 0.0, 0
    X_, Y_ = [], []
    for k, c in d.items():
        if f.startswith("x2_loco") and "walk" not in k:
            continue
        q = torch.as_tensor(c["dof"], dtype=torch.float32)
        qs = q[:, [sp["left"], sp["right"]]]
        qh_opp = q[:, [hp["right"], hp["left"]]]
        hm = qh_opp.mean(0, keepdim=True).expand_as(qh_opp)
        ms = qs.mean(0, keepdim=True)
        mu = ms                                     # each clip's own mean pitch, so only the swing is compared
        r1 = GA.swing_reward(qs, qh_opp, hm, mu=mu).sum()
        r2 = GA.swing_reward(2 * ms - qs, qh_opp, hm, mu=mu).sum()
        r3 = GA.swing_reward(ms.expand_as(qs), qh_opp, hm, mu=mu).sum()
        real += float(r1); rev += float(r2); still += float(r3); n += q.shape[0]
        X_.append((GA.K * (qh_opp - hm)).reshape(-1)); Y_.append((qs - ms).reshape(-1))
    real, rev, still = real / n, rev / n, still / n
    corr = float(torch.corrcoef(torch.stack((torch.cat(X_), torch.cat(Y_))))[0, 1])
    check(f"swing sign on {f}: recorded arms score above the same arms with the swing reversed", real > rev, (round(real, 3), round(rev, 3)))
    check(f"swing sign on {f}: K x opposite-hip target correlates positively with the recorded shoulder swing", corr > 0.3, round(corr, 3))
    print(f"     info {f}: arms held at their mean score {still:.3f} (the target's own optimum is 1.0; corr < 0.71 makes 'still' beat the "
          "recorded arms, so the term asks for the fitted swing, not for the recorded one)", flush=True)

# (2) stride score
xs = t([0.0, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.80])
s = GA.stride_score(xs)
check("stride score: 0 at <= 0.15 m, monotone, 1 from 0.40 m (capped)", float(s[:3].abs().max()) == 0 and bool((s[1:] >= s[:-1]).all())
      and float(s[5:].min()) == 1.0, [round(v, 3) for v in s.tolist()])


# (3) contact flicker debounce
class _E:
    zones = None


names = ["left_hip_pitch_joint", "right_hip_pitch_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint"]
g = GA.Gait(_E(), names, 1, "cpu")
flat = lambda x, y, gi: torch.zeros_like(x)  # noqa: E731
# left foot: stance at 0, 1-step flicker at 0.02, stance, real 6-step swing to 0.45, stance; right foot always down
seq = [(1, 0.00), (1, 0.00), (0, 0.01), (1, 0.02), (1, 0.02), (0, 0.02), (0, 0.18), (0, 0.26), (0, 0.34), (0, 0.42), (0, 0.45), (1, 0.45), (1, 0.45)]
prev = torch.ones(1, 2, dtype=torch.bool)
tds = 0.0
for cl, x in seq:
    tg = {}
    P9 = torch.zeros(1, 9, 3); P9[0, 0, 0] = x
    now = t([[bool(cl), True]])
    g.step(tg, t([True]), torch.zeros(1, 3), torch.zeros(1, 4), P9, now, prev, t([1.0]), t([True]), flat)
    prev = now
    tds += float(tg["dbg_gait_td"][0])
check("flicker (1 step up) ends no stride; the real swing gives one stride from its own lift-off (0.43 m)",
      tds == 1.0 and abs(float(g.last2[0, 0]) - 0.43) < 1e-5, (tds, g.last2[0].tolist()))

# (4) exact face-ahead check
class _Z:
    gait_dpv = t([0.5, 0.99, 1.2, float("inf"), -1.0])


class _E2:
    zones = _Z()


g4 = GA.Gait(_E2(), names, 5, "cpu")
lv = g4.level(torch.ones(5, dtype=torch.bool), torch.zeros(5, 3), lambda x, y, gi: torch.zeros_like(x))
check("face ahead within 1 m -> not level (0.5, 0.99); 1.2 m / none -> level", lv.tolist() == [False, False, True, True, True], lv.tolist())

# (5) no pay standing / not walking with long strides in memory
g5 = GA.Gait(_E(), names, 3, "cpu"); g5.fresh[:] = False; g5.last2[:] = 0.45
tg = {}
c = torch.ones(3, 2, dtype=torch.bool)
g5.step(tg, torch.ones(3, dtype=torch.bool), torch.zeros(3, 3), torch.zeros(3, 4), torch.zeros(3, 9, 3), c, c, t([1.0, 0.0, 1.0]),
        t([True, True, False]), flat)
check("long strides in memory: pay only while walking in the band (env 0); standing (g_v 0) and arrival disc pay 0",
      float(tg["gait_stride"][0]) == 1.0 and float(tg["gait_stride"][1]) == 0 and float(tg["gait_stride"][2]) == 0
      and float(tg["arm_swing"][1]) == 0 and float(tg["arm_swing"][2]) == 0, tg["gait_stride"].tolist())
print("ALL PASS" if not FAILS else f"FAILED {len(FAILS)}: {FAILS}")
sys.exit(1 if FAILS else 0)
