"""slab19SA landing-overhang probe (CPU): replays the broad eval's stair episodes (analyze_D.replay: the real foot's toe front / heel rear,
the eval course) and applies the ACP_STAIR_OVER rule at every touchdown, LAG control steps after it (default 1 = the second contact step; rolling feet leave the tread before 5 steps): along the flight's
up axis, the tread is the one under the foot's uphill end (the last nose at or below it, minus 1 cm) with that end at the tread's top
(within 3 cm); overhang = that tread's lower edge minus the foot's downhill end (> 0: the sole sticks out over the lower tread); cost =
clamp((overhang - 2 cm) / 6 cm, 0, 1). Families: garage_down / garage_up (eval route; edges from sim_D.garage_edges), stairs_down /
stairs_up (block stairs). Rows per tag / family: landings judged, overhang p50 / p90, share > 2 / > 8 cm, cost per episode (W 30 / landing).
    python probe_over.py BROAD_DIR TAG[=FAMDIR] ... [--mode det]"""
import argparse, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scorer_D"))
import analyze_D as AD  # noqa: E402

O0, O1, W = 0.02, 0.08, float(os.environ.get("W_OVER", "40"))
LAG = int(os.environ.get("LAG", "1"))          # control steps after the touchdown (training: the 2nd contact step)


def lanes(E):
    out = {}
    for e in E:
        if "riser" not in e["name"]:
            continue
        k = (round(e["o"][1], 2), e["u"][0])
        out.setdefault(k, []).append(e)
    return [(sorted(v, key=lambda e: e["o"][0] * e["u"][0])) for v in out.values()]


def episode(jf, run):
    r = json.load(open(jf))
    t, Q, load, wp, T, F, pitch, con = AD.replay(r, run, 1)
    L = lanes(r["edges"]); res = []
    for i in range(2):
        f = F[i]; sw, st = AD.stance_walk(load[:, i], t)
        for s0, s1 in st[1:]:                                  # every touchdown after the first stance
            k = int(np.searchsorted(T, s0)) + LAG
            if k >= len(T):
                continue
            for E in L:
                ux = E[0]["u"][0]; y0 = E[0]["o"][1]; half = E[0]["half"]
                pts = {"toe": (f["toe"][k], f["toe_z"][k]), "heel": (f["heel"][k], f["heel_z"][k])}
                if max(abs(p[1] - y0) for p, _ in pts.values()) > half + 0.05:
                    continue
                s = {n: p[0] * ux for n, (p, _) in pts.items()}
                up = max(s, key=s.get); dn = min(s, key=s.get)
                nos = [e["o"][0] * ux for e in E]
                j = [q for q in range(len(E)) if nos[q] <= s[up] - 0.01]
                if not j:
                    continue
                j = j[-1]
                if abs(pts[up][1] - E[j]["z_hi"]) > 0.03:
                    continue
                res.append(nos[j] - s[dn])
                break
    return res, bool(r.get("success"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("broad"); ap.add_argument("tags", nargs="+"); ap.add_argument("--mode", default="det")
    a = ap.parse_args()
    print("| tag | family | eps | landings judged | overhang p50 / p90 cm | > 2 cm | > 8 cm | cost / ep (W %g per landing) |\n|---|---|---|---|---|---|---|---|" % W)
    out = {}
    for tg in a.tags:
        tag, _, fd = tg.partition("=")
        fd = fd or os.path.join(a.broad, tag, "fam", a.mode)
        for fam in ("garage_down", "garage_up", "stairs_down", "stairs_up"):
            J = sorted(glob.glob(os.path.join(fd, "jobs", fam + "__[0-9][0-9][0-9].json")))
            if not J:
                continue
            ov = []
            for jf in J:
                ov += episode(jf, fd)[0]
            ov = np.array(ov); c = np.clip((ov - O0) / (O1 - O0), 0, 1)
            out[tag + "/" + fam] = dict(n=len(ov), p50=float(np.median(ov)), p90=float(np.percentile(ov, 90)), gt2=float((ov > O0).mean()),
                                        gt8=float((ov > O1).mean()), cost_ep=float(W * c.sum() / len(J)))
            r = out[tag + "/" + fam]
            print("| %s | %s | %d | %d | %.1f / %.1f | %.0f %% | %.0f %% | %.1f |" % (tag, fam, len(J), r["n"], 100 * r["p50"], 100 * r["p90"],
                  100 * r["gt2"], 100 * r["gt8"], r["cost_ep"]))
    json.dump(out, open(os.path.expanduser("~/acp_local/slab19SA/probe_over_lag%d.json" % LAG), "w"), indent=1)
    print("PROBE_OVER_OK")


if __name__ == "__main__":
    main()
