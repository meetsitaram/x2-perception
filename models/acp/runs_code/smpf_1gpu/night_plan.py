"""smpf_1gpu overnight plan (2026-12-02, user: "try out all options over the night and get the clean steps over 4x4s and up and down the
stairs"; coordinator plan). One GPU job, sequential steps, each judged on full 500-iteration windows; every checkpoint kept.
  step 1 = r4 (REF_MARKS + CLOSE_W0, BAND kept), started by r4_switch.sh at iteration S1 (read from progress.log).
  step 2 = + ACP_PQ3_CLEAR=1 (IT0 = its restart iteration), after 1,000 its of step 1, or 500 if step 1's first window is flat / worse.
  step 3 (Part C, ACP_PQ3_ALT) is NOT automated: applied by an agent once partc_build reports ready and step 2 has run >= 500 its.
Rollback rule per step (checked at each of its windows vs the window that ended at its start): success down > 5 points over two
windows (or > 8 in one), in-place rate doubled, or a clean-walk metric clearly worse (4x4 zero-contact share -1.5 pts, low clearance per
crossing +0.03, toe on face +0.03, stairs down / up unsafe +0.05, contacts per walk +0.3) -> restart from the step's start checkpoint with
the previous flags (later iterations' logs / checkpoints / export pairs moved to rb_<it>/), then go on to the next step.
State: night_state.json; log lines in progress.log (prefix "night:"). Usage: python night_plan.py (runs until step 2 is judged)."""
import glob, json, os, re, shutil, subprocess, time

N = "/mnt/filesystem-g4/tracks/acp/runs/smpf_1gpu"
E = "/mnt/filesystem-g4/tracks/acp/eval"
ST = N + "/night_state.json"
PY = os.path.expanduser("~/acp_env/bin/python")


def log(msg):
    with open(N + "/progress.log", "a") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " night: " + msg + "\n")


def reports():
    out = {}
    for l in open(N + "/ckpt_reports.jsonl"):
        if l.startswith("{"):
            try:
                r = json.loads(l); out[r["it"]] = r
            except Exception:
                pass
    return out


def clean(a, b):
    try:
        return json.loads(subprocess.run(["python3", N + "/clean_report.py", N, str(a), str(b)], capture_output=True, text=True, timeout=600).stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"err": str(e)}


def window(it, rep):
    r = dict(rep.get(it, {}))
    r.update({k: v for k, v in clean(it - 500, it).items() if k not in ("it_from", "it_to")})
    return r


def verdict(base, w, n_win, w_prev=None):
    why = []
    ds = w.get("success", 0) - base.get("success", 0)
    if ds < -0.08 or (n_win >= 2 and w_prev is not None and ds < -0.05 and w_prev.get("success", 0) - base.get("success", 0) < -0.02):
        why.append("success %.3f vs %.3f" % (w.get("success", 0), base.get("success", 0)))
    if base.get("inplace_rate") and w.get("inplace_rate", 0) > 2 * base["inplace_rate"]:
        why.append("in-place %.3f vs %.3f" % (w["inplace_rate"], base["inplace_rate"]))
    for k, lim, sgn in (("zero_contact_share", 0.015, -1), ("low_clear_per_crossing", 0.03, 1), ("toe_on_face", 0.03, 1),
                        ("stairs_down_unsafe", 0.05, 1), ("stairs_up_unsafe", 0.05, 1), ("contacts_per_walk", 0.3, 1)):
        if k in w and k in base and sgn * (w[k] - base[k]) > lim:
            why.append("%s %.3f vs %.3f" % (k, w[k], base[k]))
    better = ds > 0.005 or w.get("zero_contact_share", 0) - base.get("zero_contact_share", 0) > 0.01
    return why, better


def train_pid():
    r = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "^%s -m acp.train --data .* --run %s " % (PY, N)], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def stop_train():
    for p in train_pid():
        os.kill(p, 15)
    for _ in range(90):
        if not train_pid():
            break
        time.sleep(2)
    if train_pid():
        raise RuntimeError("train still alive")
    subprocess.run(["tmux", "kill-session", "-t", "smpf_train"], capture_output=True)


def move_after(it):
    """rollback: files of iterations > it go to rb_<it>/ (kept for comparison / eval), logs truncated to <= it."""
    d = N + "/rb_%d_%d" % (it, int(time.time()))
    os.makedirs(d, exist_ok=True)
    for ck in glob.glob(N + "/ckpt_*.pt"):
        if int(re.findall(r"ckpt_(\d+)", ck)[0]) > it:
            shutil.move(ck, d)
    for p in glob.glob(E + "/pair_smpf_1gpu_*"):
        if int(p.rsplit("_", 1)[1]) > it:
            shutil.move(p, d)
    for fn in ("metrics.jsonl", "walks.jsonl", "ckpt_reports.jsonl", "log.jsonl"):
        f = N + "/" + fn
        if not os.path.exists(f):
            continue
        keep, gone = [], []
        for l in open(f):
            try:
                i = json.loads(l).get("it", json.loads(l).get("iteration", 0))
            except Exception:
                i = 0
            (gone if i and i > it else keep).append(l)
        open(d + "/" + fn, "w").writelines(gone)
        open(f, "w").writelines(keep)
    return d


def restart(ck_it, flags_src, note):
    stop_train()
    shutil.copy(N + "/ckpt_%06d.pt" % ck_it, N + "/latest.pt")
    shutil.copy(flags_src, N + "/flags_smpf.env")
    for m in ("DONE", "FAILED"):
        if os.path.exists(N + "/" + m):
            os.remove(N + "/" + m)
    log("restart from ckpt_%06d with %s: %s" % (ck_it, os.path.basename(flags_src), note))
    subprocess.run(["tmux", "new-session", "-d", "-s", "smpf_train", "bash %s/run.sh" % N])
    for s, sh in (("smpf_export", "export_watch.sh"), ("smpf_ckpt", "ckpt_watch.sh")):
        if subprocess.run(["tmux", "has-session", "-t", s], capture_output=True).returncode:
            time.sleep(5); subprocess.run(["tmux", "new-session", "-d", "-s", s, "bash %s/%s" % (N, sh)])


def make_clear_flags(base_flags, it):
    dst = N + "/flags_r5_clear.env"
    s = open(base_flags).read()
    s += "# night step 2 (2026-12-02, coordinator plan; reward-hacking table in progress.log): tracker swing_clear on, ramp from the restart\nACP_PQ3_CLEAR=1\nACP_PQ3_IT0=%d\n" % it
    open(dst, "w").write(s)
    return dst


def main():
    st = json.load(open(ST)) if os.path.exists(ST) else {}
    if "s1" not in st:
        m = [l for l in open(N + "/progress.log") if "r4 switch:" in l and "restart from ckpt_" in l]
        if not m:
            log("no r4 switch line yet; waiting");
        while not m:
            time.sleep(120)
            m = [l for l in open(N + "/progress.log") if "r4 switch:" in l and "restart from ckpt_" in l]
        st = dict(s1=int(re.findall(r"restart from ckpt_(\d+)", m[-1])[0]), step=1, flags1=N + "/flags_r4.env", flags0=N + "/flags_smpf_r3.env")
        json.dump(st, open(ST, "w"))
        log("watching step 1 (r4) from %d; decisions at %d / %d" % (st["s1"], st["s1"] + 500, st["s1"] + 1000))
    while True:
        rep = reports()
        if st["step"] == 1:
            s1 = st["s1"]
            if s1 not in rep:
                time.sleep(120); continue
            base = window(s1, rep)
            if s1 + 500 in rep and "w1" not in st:
                w1 = window(s1 + 500, rep); st["w1"] = w1; json.dump(st, open(ST, "w"))
                why, better = verdict(base, w1, 1)
                log("step 1 window %d-%d: %s | base %s | rollback triggers: %s" % (s1, s1 + 500, json.dumps(w1)[:1500], json.dumps(base)[:600], why or "none"))
                if why or not better:
                    st["s1_end"] = s1 + 500
            end = st.get("s1_end", s1 + 1000)
            if end in rep:
                w = window(end, rep)
                why, better = verdict(base, w, 2 if end > s1 + 500 else 1, st.get("w1"))
                log("step 1 judged at %d: %s; rollback triggers: %s" % (end, json.dumps(w)[:1500], why or "none"))
                if why:
                    stop_train(); move_after(s1)
                    st.update(step=2, s2=s1, flags_base=st["flags0"], rolled1=True)
                    log("step 1 ROLLED BACK (%s) -> step 2 on r3 flags from %d" % ("; ".join(why), s1))
                else:
                    st.update(step=2, s2=end, flags_base=st["flags1"])
                    log("step 1 kept -> step 2 from %d" % end)
                fl = make_clear_flags(st["flags_base"], st["s2"])
                st["flags2"] = fl; json.dump(st, open(ST, "w"))
                restart(st["s2"], fl, "step 2 ACP_PQ3_CLEAR=1 (IT0 %d)" % st["s2"])
                continue
        elif st["step"] == 2:
            s2 = st["s2"]
            base = window(s2, rep) if s2 in rep else None
            if base is None:
                time.sleep(120); continue
            for k, end in ((1, s2 + 500), (2, s2 + 1000)):
                key = "w2_%d" % k
                if end in rep and key not in st:
                    w = window(end, rep); st[key] = w; json.dump(st, open(ST, "w"))
                    why, better = verdict(base, w, k, st.get("w2_1"))
                    log("step 2 window %d-%d: %s; rollback triggers: %s" % (end - 500, end, json.dumps(w)[:1500], why or "none"))
                    if why and (k == 2 or any("success" not in x for x in why) or w.get("success", 1) < base.get("success", 0) - 0.08):
                        stop_train(); move_after(s2)
                        restart(s2, st["flags_base"], "step 2 ROLLED BACK (%s); continuing on step-2 base flags" % "; ".join(why))
                        st["step"] = 3; st["rolled2"] = True; json.dump(st, open(ST, "w"))
                        log("step 2 rolled back; Part C (step 3) waits for an agent"); return
                    if k == 2:
                        st["step"] = 3; json.dump(st, open(ST, "w"))
                        log("step 2 kept after 1,000 its; training continues; Part C (step 3) waits for an agent"); return
        time.sleep(120)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log("night_plan FAILED: %r" % e)
        raise
