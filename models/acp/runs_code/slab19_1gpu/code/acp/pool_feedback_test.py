"""CPU tests of the 2026-12-01 planner-feedback switches (acp/pool.py header: ACP_POOL_ADMIT / NEWEST / REBAL / QV2 / WMODE).

The switches are read at import, so every scenario runs in a subprocess with its own environment.

    python -m acp.pool_feedback_test               # all checks
    python -m acp.pool_feedback_test --orig DIR    # also: flags off == the code in DIR (a copy of acp/ with the old pool / planner)

Scenario (synthetic, CPU): R routes, each iteration M successful walks on random routes; a walk's Q = route base + noise (sd 0.15,
so most walks of a route fall in the same or the next 0.25 bucket, as on acp8: 54 % of multi-walk archive routes have a bucket tie);
key = floor(Q / 0.25) + work tie-break, as walk_quality. Every ROT iterations the archive merges (as train.py at a rotation).
"""
import json
import os
import subprocess
import sys
import tempfile

SCEN = r'''
import json, os, sys, math, tempfile
import numpy as np, torch
sys.path.insert(0, os.environ["PFT_ROOT"])
from acp import planner as P, pool as POOL
R, M, ITERS, ROT = 60, 24, int(os.environ.get("PFT_ITERS", "400")), 25
rng = np.random.default_rng(0); torch.manual_seed(0)
clip_type = torch.tensor(rng.integers(0, 3, R))
rep = P.QTileReplay(20000, 8, torch.device("cpu"), clip_type)
td = tempfile.mkdtemp()
arch = POOL.RouteArchive(td, 0, 1, clip_type, torch.device("cpu")) if POOL.ARCHIVE_ON else None
base = rng.uniform(0.3, 1.2, R)
born_ok = []
admit = []; arch_rep = []
for it in range(ITERS):
    if hasattr(rep, "it_now"):
        rep.it_now = it
    if arch is not None and it > 0 and it % ROT == 0:
        r0 = arch.stats["arch_replaced"]; arch.merge(rep); arch.save(); arch_rep.append(arch.stats["arch_replaced"] - r0)
    k = rng.integers(0, R, M); ln = rng.integers(20, 60, M)
    Q = base[k] + rng.normal(0, 0.15, M).clip(-0.3, 0.6); wpm = rng.uniform(50, 150, M)
    key = np.floor(Q / 0.25) + 0.5 * wpm / (wpm + 100)
    e = torch.from_numpy(np.repeat(np.arange(M), ln)); n = len(e)
    a0 = rep.stats["added"]
    if getattr(POOL, "META_ON", False):
        rep.q_next = (torch.tensor(Q), torch.tensor(key))
    rep.push_episodes(torch.randn(n, 8), torch.randn(n, P.NP), torch.randn(n, 3), torch.randn(n, P.NB, 3), torch.rand(n, P.NB) > 0.5,
                      torch.from_numpy(k[e.numpy()]), e, torch.tensor(key))
    admit.append((rep.stats["added"] - a0) / M)
if arch is not None:                                       # regression (2026-12-01): a route key with no walks left must not crash a merge
    rep.tile_eps[R + 7] = []
    arch.merge(rep)
out = dict(admit_late=float(np.mean(admit[ITERS // 2:])), arch_rep=arch_rep[-4:], stats={k_: v for k_, v in rep.stats.items()},
           eps=sorted((int(v[0]), round(float(v[1]), 6), int(len(v[2]))) for v in rep.eps.values()))
w = rep.weights(); out["wsum"] = float(w.sum()); out["w_md5"] = float((w * torch.arange(len(w))).sum())
if arch is not None:
    arch.save(); out["arch"] = dict(walks=arch.stats["arch_walks"], samples=arch.size, routes=arch.stats["arch_routes"])
    g = torch.Generator().manual_seed(1); smp = arch.sample(64, g); out["arch_sample"] = float(smp[1].sum())
    ck = torch.load(arch.path(), weights_only=False); out["arch_keys"] = sorted(ck.keys())
    a2 = POOL.RouteArchive(td, 0, 1, clip_type, torch.device("cpu")); a2.load()
    if getattr(POOL, "META_ON", False):
        borns = [e_[4]["born"] for v in a2.table.values() for e_ in v]
        out["born_after_load_min"] = int(min(borns)); out["newest_slots"] = sum(1 for v in a2.table.values() for e_ in v if e_[4].get("nw"))
        ages = [ITERS - b for b in borns]; out["arch_age_median"] = float(np.median(ages))
    else:
        out["born_after_load_min"] = -1
        out["arch_age_median"] = None
    out["arch_reload_walks"] = a2.stats["arch_walks"]
print("PFT" + json.dumps(out))
'''


def run(root, env):
    e = dict(os.environ, PFT_ROOT=root, ACP_POOL_Q="1", ACP_POOL_ARCHIVE="1", **env)
    for k in list(e):
        if k.startswith(("ACP_POOL_", "ACP_PQ_")) and k not in env and k not in ("ACP_POOL_Q", "ACP_POOL_ARCHIVE"):
            del e[k]
    r = subprocess.run([sys.executable, "-c", SCEN], env=e, capture_output=True, text=True, timeout=600)
    line = [x for x in r.stdout.splitlines() if x.startswith("PFT")]
    if not line:
        raise RuntimeError(r.stderr[-3000:])
    return json.loads(line[-1][3:])


def unit_checks():
    """In-process checks of the pure functions with the v2 / adv switches on."""
    os.environ.update(ACP_POOL_QV2="1", ACP_POOL_WMODE="adv", ACP_POOL_BETA="2.0")
    import importlib
    import torch
    from acp import pool as POOL
    importlib.reload(POOL)
    res = {}
    # 1. v2 separates walks that tie on today's key: same C (0) and S, different crossing / descent / giant / stand parts
    m = 6
    p2 = torch.zeros(m, len(POOL.PQ_PARTS))
    I = {n: i for i, n in enumerate(POOL.PQ_PARTS)}
    p2[1, I["contact"]] = 0.1                       # one light brush (severity 0.1)
    p2[2, I["desc_marg"]] = 2                       # two marginal descent landings
    p2[3, I["cross_face"]] = 1; p2[3, I["cross_gap"]] = 1
    p2[4, I["trip"]] = 1; p2[4, I["stumble"]] = 0.5
    p2[5, I["retry"]] = 2                           # two retries near a face (+0.25 each)
    giant = torch.tensor([0, 0, 0, 0, 0, 2.0]); stand = torch.tensor([0, 0, 0, 0, 0, 1.0])
    S = torch.full((m,), 2.0); wpm = torch.full((m,), 100.0)
    v1 = torch.floor((0.0 + 0.2 * S) / 0.25)        # today's key bucket: all 6 equal
    key, Q, parts = POOL.walk_quality_v2(p2, S, giant, stand, wpm)
    res["v1_buckets"] = sorted(set(v1.tolist())); res["v2_Q"] = [round(x, 3) for x in Q.tolist()]
    res["v2_buckets"] = len(set(torch.floor(key).tolist()))
    res["retry_part"] = round(float(parts["retry"][5]), 3)
    # 2. severity: a 2-step brush at 8 N = 0.1, a 3-step push peaking at 300 N = 1.0 (paid as the peak grows)
    ec = POOL.EventCounter(2, torch.device("cpu"))
    tot = torch.zeros(2)
    seq = [(8, 30), (8, 120), (0, 300), (0, 0)]
    for f0, f1 in seq:
        F = torch.zeros(2, 10); F[0, 0] = f0; F[1, 3] = f1
        cond = F > 5
        ec.update(cond[:, :2], cond[:, 2], cond[:, 3:], None, torch.zeros(2, 2, dtype=torch.bool), None)
        tot += ec.severity(cond, F)
    res["severity"] = [round(x, 3) for x in tot.tolist()]
    # 3. giant steps: 10 steps of 0.25 m and one of 0.55 m along the heading
    T = 240
    c = torch.zeros(1, T, 2, dtype=torch.bool); pts = torch.zeros(1, T, 2, 3); root = torch.zeros(1, T, 4)
    xl = xr = 0.0
    for s_ in range(11):
        t0 = 10 + 20 * s_
        L = 0.55 if s_ == 7 else 0.25
        if s_ % 2 == 0:
            xl = xr + L
        else:
            xr = xl + L
        pts[0, t0:, 0, 0] = xl; pts[0, t0:, 1, 0] = xr
        c[0, t0:t0 + 15, s_ % 2] = True
    g, med, nst = POOL.step_lengths(c, pts, root, torch.tensor([T]))
    res["giant"] = [float(g[0]), round(float(med[0]), 3), float(nst[0])]
    # 4. stand at goal: stable after the cut -> 0, wobbling (rate 90 deg/s) for the whole 2 s -> 1, no data after cut -> 0
    rpr = torch.zeros(3, 300, 3); rt = torch.zeros(3, 300, 4)
    rpr[1, 100:, 2] = 1.6
    st = POOL.stand_unstable(rpr, rt, torch.tensor([100, 100, 280]), torch.tensor([300, 300, 300]))
    res["stand"] = st.tolist()
    # 5. weights: adv vs rank on three walks Q = 0.5, 0.55, 1.5
    res["w_adv"] = [round(x, 3) for x in POOL.walk_weights([2.1, 2.2, 6.0], [0.5, 0.55, 1.5]).tolist()]
    _, wr = POOL.rank_weights([2.1, 2.2, 6.0]); res["w_rank"] = [round(x, 3) for x in wr.tolist()]
    return res


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    orig = sys.argv[sys.argv.index("--orig") + 1] if "--orig" in sys.argv else None
    ok = True
    u = unit_checks()
    print("unit", json.dumps(u))
    ok &= len(u["v1_buckets"]) == 1 and u["v2_buckets"] >= 4 and abs(u["retry_part"] - 0.5) < 1e-6
    ok &= abs(u["severity"][0] - 0.1) < 1e-6 and abs(u["severity"][1] - 1.0) < 1e-6
    ok &= u["giant"][0] == 1.0 and abs(u["giant"][1] - 0.25) < 1e-6
    ok &= u["stand"] == [0.0, 1.0, 0.0]
    ok &= u["w_adv"][0] > u["w_adv"][1] > u["w_adv"][2]
    off = run(here, {})
    print("off ", json.dumps({k: off[k] for k in ("admit_late", "arch_rep", "arch", "arch_keys", "arch_age_median")}))
    if orig:
        o = run(orig, {})
        same = all(o[k] == off[k] for k in ("eps", "stats", "wsum", "w_md5", "arch", "arch_sample", "arch_keys"))
        print("flags off == original:", same); ok &= same
    on = run(here, dict(ACP_POOL_ADMIT="age", ACP_POOL_NEWEST="1", ACP_POOL_REBAL="1", ACP_POOL_ARCH_K="2", ACP_POOL_WMODE="adv"))
    print("on  ", json.dumps({k: on[k] for k in ("admit_late", "arch_rep", "arch", "arch_keys", "born_after_load_min", "newest_slots",
                                                 "arch_age_median")}))
    ok &= on["admit_late"] > off["admit_late"] + 0.2 and sum(on["arch_rep"]) > 2 * max(sum(off["arch_rep"]), 1)
    ok &= on["born_after_load_min"] >= 0 and on["newest_slots"] > 0 and "meta" in on["arch_keys"]
    cap = run(here, dict(ACP_POOL_ADMIT="age", ACP_POOL_NEWEST="1", ACP_POOL_REBAL="1", ACP_POOL_ARCH_K="2", ACP_POOL_ARCH_MAX="4000"))
    print("cap ", json.dumps({k: cap[k] for k in ("arch", "arch_reload_walks")}))
    ok &= cap["arch"]["samples"] <= 4000 and cap["arch"]["routes"] >= 55
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
