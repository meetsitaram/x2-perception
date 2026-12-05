"""CPU unit tests of the planner pool redesign (acp/pool.py, planner.py QTileReplay / Recorder pool path, docs/PLANNER_POOL_DESIGN.md).

    cd models/acp/code && python -m pytest -q tests/test_pool.py      (or: python tests/test_pool.py)
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from acp import pool as POOL          # noqa: E402
from acp import planner as P          # noqa: E402

DEV = torch.device("cpu")
HD = 8


def _ep(n, clip, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, HD, generator=g), torch.randn(n, P.NP, generator=g), torch.randn(n, 3, generator=g),
            torch.randn(n, P.NB, 3, generator=g), torch.rand(n, P.NB, generator=g) < 0.5, torch.full((n,), clip, dtype=torch.long))


def _push(rep, walks, tw=None):
    """walks: list of (clip, q, n). One push_episodes call with episode ids 0..m-1."""
    parts = [_ep(n, c, seed=i) for i, (c, q, n) in enumerate(walks)]
    cat = [torch.cat([p[j] for p in parts]) for j in range(6)]
    e = torch.cat([torch.full((n,), i, dtype=torch.long) for i, (c, q, n) in enumerate(walks)])
    q = torch.tensor([q for c, q, n in walks], dtype=torch.float)
    rep.push_episodes(*cat, e, q, tw=tw)


def _rep(cap=1000, keep=5, ntiles=4):
    clip_type = torch.tensor([0, 0, 1, 1][:ntiles])                    # tiles 0, 1 of type 0; 2, 3 of type 1
    return P.QTileReplay(cap, HD, DEV, clip_type, keep=keep)


def _route_qs(rep, k):
    return sorted(rep.eps[e][1] for e in rep.tile_eps.get(k, []))


def test_rank_weights():
    r, w = POOL.rank_weights([3.0, 1.0, 2.0])
    assert list(r) == [2, 0, 1]
    np.testing.assert_allclose(w, np.array([0.25, 1.0, 0.5]) / 1.75)


def test_ranking_within_route_only():
    rep = _rep()
    _push(rep, [(0, 5.0, 10), (0, 1.0, 10), (0, 3.0, 10), (2, 100.0, 10), (2, 200.0, 20)])
    assert _route_qs(rep, 0) == [1.0, 3.0, 5.0] and _route_qs(rep, 2) == [100.0, 200.0]   # bad route kept: no cross-route test
    w = rep.weights()
    tot = {k: float(w[rep.clip == k].sum()) for k in (0, 2)}
    assert abs(tot[0] - 0.5) < 1e-6 and abs(tot[2] - 0.5) < 1e-6        # route totals unchanged (types -> routes)
    by_q = {rep.eps[e][1]: float(w[torch.from_numpy(rep.eps[e][2])].sum()) for e in rep.tile_eps[0]}
    np.testing.assert_allclose([by_q[1.0], by_q[3.0], by_q[5.0]], np.array([1.0, 0.5, 0.25]) / 1.75 * 0.5, rtol=1e-5)
    by_q2 = {rep.eps[e][1]: float(w[torch.from_numpy(rep.eps[e][2])].sum()) for e in rep.tile_eps[2]}
    np.testing.assert_allclose([by_q2[100.0], by_q2[200.0]], np.array([2 / 3, 1 / 3]) * 0.5, rtol=1e-5)   # rank, not length


def test_eviction_route_worst_first():
    rep = _rep(keep=2)
    _push(rep, [(0, 1.0, 10), (0, 3.0, 10), (1, 9.0, 10)])
    _push(rep, [(0, 2.0, 10)])                                           # beats the route's worst (3): replaces it
    assert _route_qs(rep, 0) == [1.0, 2.0]
    _push(rep, [(0, 5.0, 10)])                                           # worse than the route's worst: dropped
    assert _route_qs(rep, 0) == [1.0, 2.0] and rep.stats["q_drop_route"] == 1
    assert _route_qs(rep, 1) == [9.0]                                    # other route untouched
    assert int(rep.used.sum()) == 30 and rep.size == 30


def test_capacity_space_rule():
    rep = _rep(cap=40, keep=5)
    _push(rep, [(0, 1.0, 10), (0, 2.0, 10), (0, 3.0, 10), (0, 4.0, 10)])
    _push(rep, [(2, 50.0, 10)])                                          # full buffer, route 2 under its share: route 0 (largest)
    assert _route_qs(rep, 2) == [50.0] and _route_qs(rep, 0) == [1.0, 2.0, 3.0]   # gives up its worst walk


def test_target_weights_stored():
    rep = _rep()
    tw = torch.ones(20, P.NB); tw[:5] = 0.25
    _push(rep, [(0, 1.0, 20)], tw=tw)
    sl = torch.from_numpy(rep.eps[rep.tile_eps[0][0]][2])
    assert float(rep.take_w(sl).sum()) == 5 * P.NB * 0.25 + 15 * P.NB


def test_walk_quality_and_tiebreak():
    m, T = 3, 120
    rpr = torch.zeros(m, T, 3); root = torch.zeros(m, T, 4); root[..., 0] = torch.linspace(0, 1.2, T)
    ln = torch.full((m,), T)
    C = torch.tensor([0.0, 0.0, 2.0]); wpm = torch.tensor([200.0, 100.0, 50.0])
    key, Q, S = POOL.walk_quality(C, rpr, root, ln, torch.ones(m) * 4, torch.zeros(m), wpm)
    assert key[1] < key[0] < key[2]                                      # same Q: lower work per metre wins; contacts dominate
    rpr[0, :, 0] = 0.2                                                   # rolling walk: higher instability
    key2, Q2, S2 = POOL.walk_quality(C, rpr, root, ln, torch.ones(m) * 4, torch.zeros(m), wpm)
    assert S2[0] > 1.5 and Q2[0] > Q2[1]
    root[1, 40:60, 1] = 0.08                                             # sideways sway of 8 cm: 2 units
    s = POOL.lateral_sway(root[..., :2], ln)
    assert s[1] > 0.07 and s[0] < 1e-6


def test_label_core_event_weights():
    T, N = 60, 1
    c = torch.zeros(T, N, P.NB, dtype=torch.bool); c[30:, :, 0] = True       # left foot touchdown at t = 30
    pts = torch.zeros(T, N, P.NB, 3); pts[..., 0] = 0.3
    root = torch.zeros(T, N, 4); valid = torch.ones(T, N, dtype=torch.bool)
    pos, occ = P.label_core(c, pts, root, valid, 2)
    ev = torch.zeros(N, T, dtype=torch.bool); ev[0, 25] = True               # contact event 0.1 s before the onset
    w = P.label_weights(c, valid, POOL.near_events(ev, torch.tensor([T])), 2)
    assert w.shape == occ.shape and bool(occ[0, 0, 0]) and float(w[0, 0, 0]) == 0.25
    ev[0, 25] = False; ev[0, 5] = True                                       # event 0.5 s before the onset: clean target
    w3 = P.label_weights(c, valid, POOL.near_events(ev, torch.tensor([T])), 2)
    assert float(w3[0, 0, 0]) == 1.0


def test_recorder_flush_pool_path():
    POOL.Q_ON = True
    P.Recorder.MAXT = 100
    try:
        rec = P.Recorder(3, HD, DEV)
        rep = _rep()
        rec.start(torch.arange(3), torch.tensor([0, 0, 2]), torch.full((3,), 2.0))
        for t in range(80):
            rec.c[:, t, 0] = (t // 20) % 2 == 1; rec.c[:, t, 1] = (t // 20) % 2 == 0
            rec.pts[:, t, :, 0] = 0.01 * t; rec.root[:, t, 0] = 0.01 * t
            sc = torch.tensor([0.0, 2.0 if t == 30 else 0.0, 0.0])
            rec.len[:] = t + 1
            rec.pool_step(sc, sc > 0, torch.zeros(3, 3), torch.zeros(3), torch.zeros(3))
        rec.work[:] = 100.0
        rec.state[:] = 2
        n = rec.flush(rep)
        assert n > 0 and _route_qs(rep, 2) and len(rep.tile_eps[0]) == 2
        q = {rep.eps[e][1] for e in rep.tile_eps[0]}
        assert max(q) - min(q) >= 7.5                                    # the walk with the wall hit (score 2) ranks behind
        assert float(rep.tw[rep.used].float().min()) == 0.25               # targets near the event weigh 0.25
        assert int(rec.plog[0]) == 3
    finally:
        POOL.Q_ON = os.environ.get("ACP_POOL_Q", "0") == "1"


def test_recorder_flush_pool_pad_admitted():
    """2026-11-30 GPU smoke: replay_pad_added stayed 0 with the pool on. Pad-tagged successful walks pushed through Recorder.flush ->
    QTileReplay into a fresh buffer were all dropped by the 25 % cap (share taken after the add); the first must enter, the cap holds
    after that, and a failed pad walk (state 0) never enters."""
    POOL.Q_ON = True
    P.Recorder.MAXT = 100
    try:
        rec = P.Recorder(4, HD, DEV)
        rep = _rep(cap=2000, keep=50)
        rec.start(torch.arange(4), torch.tensor([0, 0, 2, 3]), torch.full((4,), 2.0))
        rec.pad = torch.tensor([True, False, True, True])
        for t in range(80):
            rec.c[:, t, 0] = (t // 20) % 2 == 1; rec.c[:, t, 1] = (t // 20) % 2 == 0
            rec.pts[:, t, :, 0] = 0.01 * t; rec.root[:, t, 0] = 0.01 * t
            rec.len[:] = t + 1
            sc = torch.zeros(4); rec.pool_step(sc, sc > 0, torch.zeros(4, 3), torch.zeros(4), torch.zeros(4))
        rec.work[:] = 100.0
        done = torch.ones(4, dtype=torch.bool)
        rec.end(done, torch.tensor([True, True, True, False]))          # pad walk 3 failed: never recorded
        assert rec.pad_ep == 3 and rec.pad_succ == 2
        rec.flush(rep)
        assert rep.stats.get("pad_added", 0) >= 1, rep.stats             # was 0 (pad_dropped 2) before the fix
        assert rep.stats["added"] == rep.stats["pad_added"] + 1
        # the cap: many more pad walks into a buffer of non-pad walks keep the pad share near 25 %
        for r in range(30):
            _push_pad(rep, [(r % 4, 1.0 + r, 40, r % 3 != 0) for _ in range(3)])
        assert 0.0 < rep.stats["pad_share"] <= 0.25 + 40 / max(rep.size, 1), rep.stats
        assert rep.pad_cnt == sum(len(rep.eps[e][2]) for e in rep.eps if rep.eps_pad.get(e))
    finally:
        POOL.Q_ON = os.environ.get("ACP_POOL_Q", "0") == "1"


def test_pad_off_path_unchanged():
    """Without pad tags (ACP_PAD_ROUTES off) push_episodes never touches the pad bookkeeping or the stats keys."""
    rep = _rep()
    _push(rep, [(0, 1.0, 30), (2, 2.0, 30)])
    assert "pad_added" not in rep.stats and "pad_share" not in rep.stats and rep.pad_cnt == 0 and not rep.eps_pad


def _push_pad(rep, walks):
    """walks: list of (clip, q, n, pad)."""
    rep.pad_next = torch.tensor([w[3] for w in walks])
    _push(rep, [w[:3] for w in walks])


class _FakeData:
    def __init__(self):
        self.goal_pool = torch.full((2, 3, 100), -1, dtype=torch.long)
        self.goal_pool_n = torch.tensor([[100, 40, 2], [60, 60, 0]])
        r = 0
        for f in range(2):
            for lv in range(3):
                n = int(self.goal_pool_n[f, lv]); self.goal_pool[f, lv, :n] = torch.arange(r, r + n); r += n


class _FakeEnv:
    def __init__(self, N=1000):
        self.data = _FakeData()
        self.goal_env = torch.ones(N, dtype=torch.bool)
        self.g_fam = torch.randint(0, 2, (N,), generator=torch.Generator().manual_seed(1))
        self.g_level = torch.randint(0, 2, (N,), generator=torch.Generator().manual_seed(2))
        self.rt_fail = torch.full((400,), 0.5)


def test_rotation_schedule_and_random_share():
    assert POOL.ROTATE == 250
    due = [it for it in range(1000, 2001) if POOL.rotation_due(it, 1000)]
    assert due == [1000, 1250, 1500, 1750, 2000]
    due = [it for it in range(1100, 1600) if POOL.rotation_due(it, 1100)]
    assert due == [1100, 1250, 1500]                                     # restart mid-batch: same batch again at it0
    env = _FakeEnv()
    rb = POOL.RouteBatch(env, seed=3, rank=0)
    nb = rb.rotate(4)
    cell = env.g_fam * 3 + env.g_level
    n_cell = torch.bincount(cell, minlength=6).view(2, 3).float()
    exp = torch.minimum(torch.ceil(n_cell * 0.7 / 15).long().clamp(min=POOL.MIN_ROUTES), env.data.goal_pool_n)
    exp = torch.where(n_cell > 0, exp, torch.zeros_like(exp))
    assert torch.equal(nb, exp) and int(nb[1, 2]) == 0 and int(nb[0, 2]) == 0   # level 2: no envs, no batch
    b1 = rb.bpool.clone()
    rb.rotate(4); assert torch.equal(rb.bpool, b1)                       # deterministic per rotation id (restarts)
    rb.rotate(5); assert not torch.equal(rb.bpool[0, 0, :int(nb[0, 0])], b1[0, 0, :int(nb[0, 0])])
    rb2 = POOL.RouteBatch(env, seed=3, rank=1); rb2.rotate(5)
    assert not torch.equal(rb2.bpool[0, 0, :int(nb[0, 0])], rb.bpool[0, 0, :int(nb[0, 0])])   # ranks draw different batches
    n = 20000
    fam = torch.zeros(n, dtype=torch.long); lvl = torch.zeros(n, dtype=torch.long)
    old = torch.full((n,), -7, dtype=torch.long)
    out = rb.pick(fam, lvl, old, torch.Generator().manual_seed(0))
    share_random = float((out == -7).float().mean())
    assert abs(share_random - 0.3) < 0.015
    batch = set(rb.bpool[0, 0, :int(rb.bpool_n[0, 0])].tolist())
    assert set(out[out != -7].tolist()) <= batch                         # batch picks only from the batch routes
    vals, cnt = torch.unique(out[out != -7], return_counts=True)
    assert len(vals) == len(batch)
    rec = torch.zeros(n, dtype=torch.bool); rec[:1000] = True             # recorder envs: always on batch routes
    out2 = rb.pick(fam, lvl, old, torch.Generator().manual_seed(1), rec=rec)
    assert bool((out2[:1000] != -7).all()) and abs(float((out2[1000:] == -7).float().mean()) - 0.3) < 0.015
    out3 = rb.pick(fam, torch.full((n,), 2, dtype=torch.long), old, torch.Generator().manual_seed(2), rec=rec)
    assert bool((out3 == -7).all())                                      # a cell without a batch keeps the old pick


def _filled_replay():
    rep = _rep(cap=2000, keep=5)
    _push(rep, [(0, 1.0, 10), (0, 2.0, 10), (0, 3.0, 10), (0, 4.0, 10), (2, 7.0, 12), (3, 0.5, 8)])
    return rep


def test_archive_merge_save_load_restart():
    with tempfile.TemporaryDirectory() as d:
        rep = _filled_replay()
        ar = POOL.RouteArchive(d, 0, 1, rep.clip_set, DEV)
        assert ar.merge(rep) == 5                                        # best 3 of route 0, route 2, route 3
        assert sorted(q for q, *_ in ar.table[0]) == [1.0, 2.0, 3.0] and ar.size == 30 + 12 + 8
        assert ar.merge(rep) == 0                                        # no double merge of the same replay walks
        _push(rep, [(0, 1.5, 10), (2, 9.0, 10)])                          # route 0 gets a better walk; route 2 a worse one
        ar.merge(rep)
        assert sorted(q for q, *_ in ar.table[0]) == [1.0, 1.5, 2.0]
        assert sorted(q for q, *_ in ar.table[2]) == [7.0, 9.0]          # under 3 walks: the worse walk is kept as well
        # sample: shapes, archive weights (types -> routes -> rank) and data integrity
        h, g, s, pos, occ, tw = ar.sample(4000, torch.Generator().manual_seed(0))
        assert h.shape == (4000, HD) and pos.shape == (4000, P.NB, 3) and occ.dtype == torch.bool and tw.shape == (4000, P.NB)
        w = np.diff(np.concatenate(([0.0], ar.cdf.numpy())))
        cl = ar.data["clip"].numpy()
        np.testing.assert_allclose([w[cl == 0].sum(), w[cl == 2].sum(), w[cl == 3].sum()], [0.5, 0.25, 0.25], rtol=1e-6)
        ar.save()
        ar2 = POOL.RouteArchive(d, 0, 1, rep.clip_set, DEV)
        assert ar2.load() == ar.stats["arch_walks"]
        for k in ar.table:
            assert [t[0] for t in ar.table[k]] == [t[0] for t in ar2.table[k]]
        for f in POOL.FIELDS:
            assert torch.equal(ar.data[f], ar2.data[f])
        # restart: a new replay (episode ids from 0 again) still merges (loaded walks carry uid -1)
        rep3 = _rep(cap=2000); _push(rep3, [(0, 0.1, 10)])
        ar2.merge(rep3); np.testing.assert_allclose(sorted(q for q, *_ in ar2.table[0]), [0.1, 1.0, 1.5], rtol=1e-6)


def test_archive_ram_cap():
    old = POOL.ARCH_MAX
    POOL.ARCH_MAX = 45
    try:
        with tempfile.TemporaryDirectory() as d:
            rep = _filled_replay()
            ar = POOL.RouteArchive(d, 0, 1, rep.clip_set, DEV)
            ar.merge(rep)
            assert ar.size <= 45 and sorted(q for q, *_ in ar.table[0]) == [1.0, 2.0]   # the largest route gives its worst walk
            assert 2 in ar.table and 3 in ar.table
    finally:
        POOL.ARCH_MAX = old


def test_planner_batch_mix_and_weighted_loss():
    with tempfile.TemporaryDirectory() as d:
        rep = _filled_replay()
        ar = POOL.RouteArchive(d, 0, 1, rep.clip_set, DEV); ar.merge(rep)
        b = POOL.planner_batch(rep, ar, rep.indices(1000))
        assert b[0].shape[0] == 1000 and b[5].shape == (1000, P.NB)
        b = POOL.planner_batch(rep, None, rep.indices(1000))
        assert b[0].shape[0] == 1000
        net = P.build("mlp", HD)
        l0 = P.planner_loss(net, *b[:5])[0]
        l1 = P.planner_loss_w(net, *b[:5], torch.ones_like(b[5]))[0]
        assert torch.allclose(l0, l1, atol=1e-5)                          # unit weights = the paper's loss


def _dist_worker(rank, world, d, port, q):
    import torch.distributed as dist
    os.environ.update(MASTER_ADDR="<public-ip>", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    rep = _rep(cap=2000)
    _push(rep, [(rank, 1.0 + rank, 10), (rank, 2.0, 10), (2 + rank, 3.0, 10)])
    ar = POOL.RouteArchive(d, rank, world, rep.clip_set, DEV)
    ar.merge(rep); ar.save()                                             # rank-local: no collective inside
    t = torch.tensor([float(ar.size)]); dist.all_reduce(t)               # the loop's next collective still lines up
    q.put((rank, float(t), sorted(ar.table)))
    dist.destroy_process_group()


def test_dist_two_ranks_rank_local_archive():
    import torch.multiprocessing as mp
    with tempfile.TemporaryDirectory() as d:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = 29500 + (os.getpid() % 1000)
        ps = [ctx.Process(target=_dist_worker, args=(r, 2, d, port, q)) for r in range(2)]
        [p.start() for p in ps]
        [p.join(120) for p in ps]
        assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
        res = sorted(q.get(timeout=5) for _ in range(2))
        assert res[0][1] == res[1][1] == 60.0 and res[0][2] == [0, 2] and res[1][2] == [1, 3]
        assert sorted(os.listdir(d)) == ["rank0.pt", "rank1.pt"]
        one = POOL.RouteArchive(d, 0, 1, torch.tensor([0, 0, 1, 1]), DEV)   # restart on 1 rank: loads both files
        one.load()
        assert sorted(one.table) == [0, 1, 2, 3] and one.size == 60


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f(); print("ok  ", k)
            except Exception as e:                                       # noqa: BLE001
                fails += 1; print("FAIL", k, repr(e))
    sys.exit(1 if fails else 0)
