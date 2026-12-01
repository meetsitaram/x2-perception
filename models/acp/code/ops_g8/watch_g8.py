"""Watchdog + population selection for the 4x4 runs on the 8-GPU node (2026-11-30; user: "how will you make sure to monitor all of
them without missing anything important and waste several hours of gpu compute?"; "use all the 8 gpus for one task - clean steps
over the 4x4s first").

Runs as root (systemd service acp-watch in acp-aux.slice); every file it writes on the shared filesystem is written as uid 1001.
Every 2 minutes it writes runs/pbt_status.txt: one line per run and ALERT lines. Automatic actions (each logged in runs/pbt_log.md):
  - FILL: a run whose service is no longer active (the supervisor gives up after more than 2 restarts in an hour) gets the best run's
    latest checkpoint, zone_state.json, zone_ctrl.txt, frozen code and settings, on the same GPU (its own folder is archived).
  - SELECT (population step, coordinator 2026-11-30): when every eligible run has passed a new zone-stage boundary since the last
    step (or 75 minutes have passed), rank by the 4x4 families' clean share over the last 100 iterations among runs whose controller
    did not hold or step back at its last reading; the best run's latest checkpoint (+ zone_state.json, zone_ctrl.txt, code) goes over
    the worst two: one keeps the best run's settings exactly, the other gets them with one setting varied (VARIATIONS, the next one
    not already in the best's settings). Never copied: a run that is holding or stepping back.
    python3 watch_g8.py [--once]
"""
import json, os, shlex, subprocess, sys, time, glob, re

T = "/mnt/filesystem-g4/tracks/acp"; R = T + "/runs"; OPS = T + "/ops_g8"
STATUS = R + "/pbt_status.txt"; LOG = R + "/pbt_log.md"; STATE = "/opt/acp_home/watch_state.json"
RUNS_FILE = OPS + "/runs.txt"            # lines "GPU run [fixed]"; a fixed run is shown and watched but never selected, copied or filled
FIXED = set()
F4 = ["ext_single_beams", "ext_beam_fields", "ext_beam_pile", "ext_log_corridors", "logs"]
FS = ["ext_stairs", "stairs_up", "stairs_down", "ext_real_stairs", "ext_nosed_stairs"]
U = ["setpriv", "--reuid=1001", "--regid=1001", "--clear-groups", "env", "HOME=/opt/acp_home"]
VARIATIONS = [   # (name, test "already in profile", transform of PROFILE_ENV / FAMW / SEED)
    ("strike perturbation from stage 1", lambda p: "ACP_STRIKE_PERT_STAGE=1" in p["PROFILE_ENV"], lambda p: p.update(PROFILE_ENV=re.sub(r"ACP_STRIKE_PERT_STAGE=\d", "ACP_STRIKE_PERT_STAGE=1", p["PROFILE_ENV"]))),
    ("seed + 1", lambda p: False, lambda p: p.update(SEED=str(int(p.get("SEED") or 0) + 1))),
    ("strike cost x2", lambda p: ":-4:8" in p["PROFILE_ENV"] or ":-8:8" in p["PROFILE_ENV"], lambda p: p.update(PROFILE_ENV=_stages(p, s_mult=2))),
    ("zone weight x2", lambda p: ":-8:" in p["PROFILE_ENV"], lambda p: p.update(PROFILE_ENV=_stages(p, w_mult=2))),
    ("zone sizes x2", lambda p: "0.16:0.08" in p["PROFILE_ENV"], lambda p: p.update(PROFILE_ENV=_stages(p, sz_mult=2))),
]
DEFAULT_STAGES = "0:0:0:0,0.01:0.005:-4:1,0.02:0.01:-4:2,0.03:0.015:-4:3,0.04:0.02:-4:4,0.06:0.03:-4:4,0.08:0.04:-4:4"


def _stages(p, s_mult=1, w_mult=1, sz_mult=1):
    m = re.search(r"ACP_ZONE_STAGES=(\S+)", p["PROFILE_ENV"])
    cur = m.group(1) if m else DEFAULT_STAGES
    out = []
    for st in cur.split(","):
        sx, sz, w, s = (float(v) for v in st.split(":"))
        out.append("%g:%g:%g:%g" % (sx * sz_mult, sz * sz_mult, w * w_mult, min(s * s_mult, 8)))
    env = re.sub(r"\s*ACP_ZONE_STAGES=\S+", "", p["PROFILE_ENV"])
    return (env + " ACP_ZONE_STAGES=" + ",".join(out)).strip()


def sh(cmd, user=True, check=False):
    c = (U + cmd) if user else cmd
    return subprocess.run(c, capture_output=True, text=True, check=check)


def write_as(path, text, append=False):
    p = subprocess.run(U + ["tee", "-a", path] if append else U + ["tee", path], input=text, capture_output=True, text=True)
    return p.returncode == 0


def log(msg):
    write_as(LOG, "| %s | %s |\n" % (time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), msg), append=True)


def runs():
    out = []
    for line in open(RUNS_FILE):
        if line.strip() and not line.startswith("#"):
            g, r = line.split()[:2]
            out.append((int(g), r))
            if "fixed" in line.split()[2:]:
                FIXED.add(r)
    return out


def rows(run, n=200):
    try:
        with open(os.path.join(R, run, "metrics.jsonl"), "rb") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - 4000000))   # rows are ~20-30 kB each
            lines = f.read().decode(errors="ignore").splitlines()[1:]
        return [json.loads(l) for l in lines[-n:] if l.startswith("{")]
    except Exception:
        return []


def clean4(rs):
    num = den = 0.0
    for r in rs:
        for f in F4:
            c = r.get("zone/crossings/" + f) or 0; g = r.get("zone/grade_clean/" + f)
            if g is not None and c:
                num += g * c; den += c
    return num / den if den else None


def strikes4(rs):
    num = den = 0.0
    for r in rs:
        for f in F4:
            c = r.get("zone/crossings/" + f) or 0; g = r.get("zone/strikes_per_crossing/" + f)
            if g is not None and c:
                num += g * c; den += c
    return num / den if den else 9.0


def zstate(run):
    try:
        return json.load(open(os.path.join(R, run, "zone_state.json")))
    except Exception:
        return {}


def profile(run):
    p = {"FAMW": "", "PROFILE_ENV": "", "SEED": "0", "GPU": "", "DATA_CFG": ""}
    try:
        for line in open(os.path.join(R, run, "profile.env")):
            k, v = line.rstrip("\n").split("=", 1)
            p[k] = shlex.split(v)[0] if v.strip() else ""
    except Exception:
        pass
    return p


def gpu_info():
    o = sh(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits"], user=False).stdout
    d = {}
    for line in o.splitlines():
        i, u, m = (x.strip() for x in line.split(","))
        d[int(i)] = (float(u), float(m))
    return d


def svc_mem(run):
    o = sh(["systemctl", "show", "acp-" + run, "-p", "MemoryCurrent", "-p", "MemoryMax", "-p", "ActiveState"], user=False).stdout
    kv = dict(l.split("=", 1) for l in o.splitlines() if "=" in l)
    def num(x):
        try:
            return float(x)
        except Exception:
            return None
    return num(kv.get("MemoryCurrent")), num(kv.get("MemoryMax")), kv.get("ActiveState")


def free_gb(path):
    s = os.statvfs(path); return s.f_bavail * s.f_frsize / 2**30


def relaunch(gpu, run, src, keep_settings, varied=None):
    """Copy the source run's latest checkpoint, zone state, controller file and frozen code into `run` and restart it on `gpu`."""
    rd, sd = os.path.join(R, run), os.path.join(R, src)
    sh(["touch", rd + "/STOP"])
    for _ in range(90):
        if svc_mem(run)[2] not in ("active", "activating"):
            break
        time.sleep(5)
    stamp = time.strftime("%Y%m%d_%H%M", time.gmtime())
    arch = os.path.join(T, "_trash", "%s_before_copy_%s" % (run, stamp))
    sh(["mkdir", "-p", arch])
    for f in ("metrics.jsonl", "log.jsonl", "zone_state.json", "code_hash.txt", "profile.env", "train.out", "restart_times", "GAVE_UP", "STOP"):
        if os.path.exists(os.path.join(rd, f)):
            sh(["mv", os.path.join(rd, f), arch])
    if os.path.isdir(rd + "/code_frozen"):
        sh(["mv", rd + "/code_frozen", arch + "/code_frozen"])
    sh(["cp", "-p", sd + "/latest.pt", rd + "/latest.pt"])
    for f in ("zone_state.json", "zone_ctrl.txt", "code_hash.txt"):
        if os.path.exists(os.path.join(sd, f)):
            sh(["cp", "-p", os.path.join(sd, f), os.path.join(rd, f)])
    sh(["cp", "-a", sd + "/code_frozen", rd + "/code_frozen"])
    p = profile(src)
    if varied is not None:
        varied[2](p)
    env = dict(os.environ, GPU=str(gpu), RUN_NAME=run, FAMW=p["FAMW"], PROFILE_ENV=p["PROFILE_ENV"], SEED=str(p.get("SEED") or 0),
               DATA_CFG=p.get("DATA_CFG") or (T + "/data/cfg/stage3v5_sets.json"),
               LABEL="population copy from %s (%s)" % (src, "same settings" if varied is None else "varied: " + varied[0]))
    out = subprocess.run(["bash", OPS + "/run_g8.sh", os.path.join(R, "s3_v6f", "ckpt_034500.pt"), "3000"], env=env, capture_output=True, text=True)
    return out.stdout.strip().splitlines()[-1:] + out.stderr.strip().splitlines()[-2:]


def launch_new(gpu, old_run, new_run, from_ckpt, src_profile, zctrl, label):
    """Stop old_run on gpu and start a NEW run there from another checkpoint (own folder, frozen code from tracks/acp/code, fresh
    zone controller); runs.txt maps the GPU to the new run."""
    sh(["touch", os.path.join(R, old_run, "STOP")])
    for _ in range(90):
        if svc_mem(old_run)[2] not in ("active", "activating"):
            break
        time.sleep(5)
    p = profile(src_profile)
    env = dict(os.environ, GPU=str(gpu), RUN_NAME=new_run, FAMW=p["FAMW"], PROFILE_ENV=p["PROFILE_ENV"], SEED=str(p.get("SEED") or 0),
               DATA_CFG=p.get("DATA_CFG") or (T + "/data/cfg/stage3v5_sets.json"), ZCTRL=zctrl, LABEL=label)
    out = subprocess.run(["bash", OPS + "/run_g8.sh", from_ckpt, "3000"], env=env, capture_output=True, text=True)
    lines = [l for l in open(RUNS_FILE)]
    lines = [("%d %s\n" % (gpu, new_run)) if (l.split() and l.split()[1] == old_run) else l for l in lines]
    write_as(RUNS_FILE, "".join(lines))
    return out.stdout.strip().splitlines()[-1:] + out.stderr.strip().splitlines()[-2:]


def main(once=False):
    st = {}
    if os.path.exists(STATE):
        st = json.load(open(STATE))
    st.setdefault("last", {}); st.setdefault("hash0", {}); st.setdefault("lowgpu", {}); st.setdefault("sel_t", time.time()); st.setdefault("sel_hist", {})
    st.setdefault("var_i", 0)
    while True:
        now = time.time(); lines, alerts = [], []
        gi = gpu_info(); info = {}
        for g, run in runs():
            rs = rows(run); it = rs[-1]["it"] if rs else -1
            tt = lambda r: time.mktime(time.strptime(r["time"], "%Y-%m-%dT%H:%M:%S"))
            win = [r for r in rs if r.get("time") and now - tt(r) < 900]
            ith = int(3600 * (win[-1]["it"] - win[0]["it"]) / max(tt(win[-1]) - tt(win[0]), 1)) if len(win) >= 2 else 0   # true iterations per hour
            zs = zstate(run); hist = zs.get("history", [])
            act = hist[-1]["action"].split(":")[0] if hist else "-"
            c4 = clean4(rs[-100:])
            u, m = gi.get(g, (-1, -1))
            mem, cap, active = svc_mem(run)
            try:
                hline = [l for l in open(os.path.join(R, run, "code_hash.txt")) if l.startswith("combined")][-1].split()[1]
            except Exception:
                hline = "-"
            info[run] = dict(g=g, it=it, c4=c4, act=act, active=active, hist=len(hist), hash=hline, stage=zs.get("stage") or 0, s4=strikes4(rs[-100:]))
            dver = re.sub(r"^stage3|_sets[.]json$", "", os.path.basename(profile(run).get("DATA_CFG") or "stage3v5_sets.json"))
            lines.append(("data %-4s " % dver) + "GPU%d %-12s it %6s  %4d it/h  stage %s  4x4 clean %s  guard %-10s gpu %3.0f%% %5.0f MiB  mem %s / %s GB  %s  code %s" % (
                g, run, it, ith, zs.get("stage", "-"), "-" if c4 is None else "%.3f" % c4, act, u, m,
                "-" if mem is None else "%.0f" % (mem / 2**30), "-" if cap is None else "%.0f" % (cap / 2**30), active, hline))
            # alerts
            last = st["last"].get(run, [it, now])
            if it != last[0]:
                st["last"][run] = [it, now]
            elif now - last[1] > 600:
                alerts.append("ALERT %s: iteration %s not advancing for %d min" % (run, it, (now - last[1]) / 60))
            if u >= 0 and u < 50:
                st["lowgpu"].setdefault(run, now)
                if now - st["lowgpu"][run] > 600:
                    alerts.append("ALERT %s: GPU%d util %.0f %% for more than 10 min" % (run, g, u))
            else:
                st["lowgpu"].pop(run, None)
            try:
                tail = subprocess.run(["tail", "-n", "300", os.path.join(R, run, "train.out")], capture_output=True, text=True).stdout
                if "Traceback" in tail or "non-finite" in tail or " nan" in tail.lower():
                    alerts.append("ALERT %s: traceback / NaN in train.out" % run)
            except Exception:
                pass
            try:
                rt = [float(x) for x in open(os.path.join(R, run, "restart_times"))]
                if sum(1 for x in rt if now - x < 3600) > 2:
                    alerts.append("ALERT %s: more than 2 trainer restarts in an hour" % run)
            except Exception:
                pass
            holds = [h for h in hist[-3:] if h.get("action", "").startswith("hold")]
            if len(holds) >= 2 or any(h.get("action", "").startswith("step back") for h in hist[-2:]):
                alerts.append("ALERT %s: guard holding twice or stage step-back (%s)" % (run, act))
            if mem and cap and mem > 0.9 * cap:
                alerts.append("ALERT %s: memory %.0f of %.0f GB" % (run, mem / 2**30, cap / 2**30))
            h0 = st["hash0"].setdefault(run, hline)
            if hline != h0 and hline != "-":
                alerts.append("ALERT %s: code hash changed %s -> %s" % (run, h0, hline))
            if active not in ("active", "activating") and not os.path.exists(os.path.join(R, run, "FILLING")):
                alerts.append("ALERT %s: service %s - filling from the best run" % (run, active))
        hashes = {v["hash"] for v in info.values() if v["hash"] != "-"}
        if len(hashes) > 1:
            alerts.append("ALERT code hashes differ between runs: %s" % ", ".join("%s=%s" % (k, v["hash"]) for k, v in info.items()))
        for path, name in (("/", "local disk"), (T, "shared filesystem")):
            if free_gb(path) < 20:
                alerts.append("ALERT %s: %.0f GB free" % (name, free_gb(path)))
        # best eligible run
        elig = {k: v for k, v in info.items() if v["c4"] is not None and v["act"] not in ("hold", "step back") and v["active"] == "active" and k not in FIXED}
        # rank (coordinator 2026-11-30): 4x4 clean share; within 2 points of the top, fewer strikes per crossing wins
        best = None
        if elig:
            top = max(v["c4"] for v in elig.values())
            best = min([k for k, v in elig.items() if v["c4"] >= top - 0.02], key=lambda k: elig[k]["s4"])
        # FILL dead runs
        for run, v in info.items():
            fills = [x for x in st.setdefault("fills", {}).get(run, []) if now - x < 3600]
            if v["active"] not in ("active", "activating") and best and run != best and run not in FIXED and len(fills) < 2:
                st["fills"][run] = fills + [now]
                res = relaunch(v["g"], run, best, True)
                log("FILL | %s (GPU%d, service %s) <- %s it %s | %s" % (run, v["g"], v["active"], best, info[best]["it"], " ".join(res)))
        # SELECT
        passed = [k for k, v in elig.items() if v["hist"] > st["sel_hist"].get(k, 0)]
        # first selection only after every variant has trained one full penalty stage (all in stage >= 2), then at every boundary
        ready = elig and all(v["stage"] >= 2 for v in elig.values()) and len(elig) == len([k for k in info if k not in FIXED])
        if os.path.exists(OPS + "/SELECT_OFF"):      # paused (2026-11-30: twins on old / corrected data must stay comparable)
            ready = False
        if best and ready and len(passed) == len(elig):
            ranked = sorted([k for k in info if k not in FIXED], key=lambda k: (info[k]["c4"] if info[k]["c4"] is not None else -1))
            worst = [k for k in ranked if k != best][:2]
            bp = profile(best)
            var = None
            for j in range(len(VARIATIONS)):
                cand = VARIATIONS[(st["var_i"] + j) % len(VARIATIONS)]
                if not cand[1](bp):
                    var = cand; st["var_i"] = (st["var_i"] + j + 1) % len(VARIATIONS); break
            table = ", ".join("%s %.3f (%s)" % (k, info[k]["c4"] if info[k]["c4"] is not None else -1, info[k]["act"]) for k in ranked)
            log("SELECT | best %s it %s 4x4 clean %.3f | ranking (worst first): %s" % (best, info[best]["it"], info[best]["c4"], table))
            if len(worst) == 2:
                r1 = relaunch(info[worst[0]]["g"], worst[0], best, True)
                log("COPY | %s <- %s, same settings | %s" % (worst[0], best, " ".join(r1)))
                flag = OPS + "/next_select_r23"
                if os.path.exists(flag):          # coordinator 2026-11-30: one variant from the release pair's training checkpoint
                    r2 = launch_new(info[worst[1]]["g"], worst[1], "s3_z4_r23", os.path.join(R, "s3_v2", "ckpt_023000.pt"), best,
                                    "stage_it=250 win=100 stage0_it=150", "population member from s3_v2 23,000 (the release pair) with %s's settings" % best)
                    sh(["rm", "-f", flag])
                    log("NEW | GPU%d: %s stopped, s3_z4_r23 started from s3_v2 ckpt_023000 with %s's settings, zone stage 0 | %s" % (info[worst[1]]["g"], worst[1], best, " ".join(r2)))
                else:
                    r2 = relaunch(info[worst[1]]["g"], worst[1], best, False, varied=var)
                    log("COPY | %s <- %s, varied: %s | %s" % (worst[1], best, var[0] if var else "none", " ".join(r2)))
            st["sel_t"] = now
            st["sel_hist"] = {k: zstate(k).get("history", []).__len__() for k in info}
        text = "# pbt_status (written %s by ops_g8/watch_g8.py every 2 min; best eligible: %s)\n" % (time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), best)
        text += "\n".join(lines) + "\n" + ("\n".join(alerts) + "\n" if alerts else "no alerts\n")
        write_as(STATUS, text)
        json.dump(st, open(STATE, "w"))
        if once:
            print(text); return
        time.sleep(120)


if __name__ == "__main__":
    main("--once" in sys.argv)
