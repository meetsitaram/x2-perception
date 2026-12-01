import sys, json, numpy as np, mujoco
W = "/home/stickbot/projects/x2-perception/.claude/worktrees/funny-edison-4f12a2"
sys.path.insert(0, W + "/models/acp/stairs")
import stairs_metrics as SM
XML = W + "/deploy/hiking/sim/scenes/stairs2/scene.xml"
m = mujoco.MjModel.from_xml_path(XML)
def edges(xa, h, T):  # descending edge x of level k (k=1..5)
    return {k: xa + 4 * T + 1.2 + (6 - k) * T for k in range(1, 6)}
out = {}
for it in sys.argv[1:]:
    rows = []
    for walk in ("walk1", "walk2"):
        rd = "/home/stickbot/acp_local_runs/node_s3_all8/stairs/%s/%s" % (it, walk)
        try:
            t, q = SM.load(rd)
        except Exception as e:
            continue
        tip, heel, low, on, sup, cons, pel = SM.replay(m, q)
        on = SM.debounce(on)
        for f in (0, 1):
            st = SM.stances(on, sup, tip, heel, f)
            for fl, (xa, h, T) in enumerate(SM.STAIRS2):
                E = edges(xa, h, T)
                for i, (n0, n1, z, tmax, hx) in enumerate(st):
                    x_mid = 0.5 * (tip[n0, f, 0] + heel[n0, f, 0])
                    if not (E[5] - 0.2 < x_mid < E[1] + 0.6):
                        continue
                    j = int(round(z / h))
                    if j > 4 or j < 0 or abs(z - j * h) > 0.03:
                        continue
                    riser = E[j + 1]; nose = E[j] if j >= 1 else None
                    if heel[n0, f, 0] < riser - 0.12:   # not on this descent tread
                        continue
                    # previous stance of this foot = the one it lifted off from
                    prev = st[i - 1] if i > 0 else None
                    lo = None
                    if prev is not None:
                        pz = prev[2]; pj = int(round(pz / h))
                        if pj >= j + 1 and pj <= 5:
                            lo = E[pj] - tip[prev[1], f, 0]     # edge stepped off minus toe at lift-off (neg = toe over edge)
                    rows.append(dict(it=it, walk=walk, foot="LR"[f], flight="AB"[fl], level=j, h=h, T=T,
                                     heel_from_riser=round(100 * (heel[n0, f, 0] - riser), 1),
                                     toe_to_nose=None if nose is None else round(100 * (nose - tip[n0, f, 0]), 1),
                                     liftoff_toe_to_edge=None if lo is None else round(100 * lo, 1),
                                     skipped=None if prev is None else int(round(prev[2] / h)) - j))
    out[it] = rows
for k in out: out[k] = [r for r in out[k] if (r["skipped"] or 0) >= 1]
json.dump(out, open("desc_first.json", "w"), indent=0)
for it, rows in out.items():
    tr = [r for r in rows if r["level"] >= 1]
    hf = np.array([r["heel_from_riser"] for r in tr]); tn = np.array([r["toe_to_nose"] for r in tr])
    lo = np.array([r["liftoff_toe_to_edge"] for r in rows if r["liftoff_toe_to_edge"] is not None])
    sk = [r["skipped"] for r in rows]
    print(it, "n_tread_landings", len(tr), "heel_from_riser med %.1f [%.1f..%.1f]" % (np.median(hf), hf.min(), hf.max()),
          "toe_to_nose med %.1f [%.1f..%.1f]" % (np.median(tn), tn.min(), tn.max()), "liftoff toe-to-edge med %.1f [%.1f..%.1f]" % (np.median(lo), lo.min(), lo.max()),
          "skips", {s: sk.count(s) for s in set(sk)})
    for fl in "AB":
        a = [r for r in tr if r["flight"] == fl]
        if a: print("   flight", fl, "heel_from_riser med %.1f  toe_to_nose med %.1f  n %d" % (np.median([r["heel_from_riser"] for r in a]), np.median([r["toe_to_nose"] for r in a]), len(a)))
