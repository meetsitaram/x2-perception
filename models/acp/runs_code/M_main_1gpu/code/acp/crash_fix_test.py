"""CPU tests of the two s3_ft1 trainer crash fixes of 2026-12-01 (docs/FINDINGS.md "s3_ft1 trainer crashes").

1. 11:35 crash (rank 3, CUDA device-side assert "index out of bounds" in IndexKernel, reported at env.py observe): the planner
   Recorder kept MAXT // every history slots; with ACP_REC_MAXT=auto MAXT = the longest goal episode (3371 on v5u, odd), so a recorded
   episode reaching step MAXT - 1 wrote slot (MAXT - 1) // 2 = 1685 of 1685. On CPU the same write raises IndexError, which this test
   reproduces with the old slot count and shows gone with the fix.
2. 05:39 crash (ranks 1 and 7, torch.load of the label cache: "failed finding central directory" / legacy-format error): all ranks
   wrote labels_<cfg>.pt at once after a data switch and two read it half-written. The cache is now written atomically and an
   unreadable or stale cache is relabelled instead of crashing.

    python -m acp.crash_fix_test
"""
import os
import tempfile
import threading
import types

import torch

from acp import planner as P
from acp.data import load_label_cache, save_label_cache


def _fake_env(n, hd):
    nb = P.NB
    return types.SimpleNamespace(c_prev=torch.zeros(n, nb, dtype=torch.bool),
                                 data=types.SimpleNamespace(body_points=lambda S: (torch.zeros(S[0].shape[0], nb, 3),)),
                                 hist=torch.zeros(n, 5, hd // 5))


def _drive(rec, n, hd, steps):
    env = _fake_env(n, hd)
    S = (torch.zeros(n, 3), torch.eye(3).expand(n, 3, 3).clone()) + tuple(torch.zeros(n, 3) for _ in range(4))
    goal, scan = torch.zeros(n, 3), torch.zeros(n, P.NP)
    rec.start(torch.arange(n), clip=torch.zeros(n, dtype=torch.long), d0=torch.ones(n))
    for _ in range(steps):
        rec.observe(env, S, goal, scan)
    return rec


def test_recorder_odd_maxt():
    old = P.Recorder.MAXT
    try:
        P.Recorder.MAXT = 11                                     # odd, as 3371 in s3_ft1
        n, hd = 3, 10
        rec = P.Recorder(n, hd, torch.device("cpu"))
        assert rec.hist.shape[1] == 6, rec.hist.shape            # ceil(11 / 2): steps 0, 2, ..., 10
        _drive(rec, n, hd, 15)                                   # past MAXT: recording stops at len == MAXT
        assert int(rec.len.max()) == 11, rec.len
        # the old slot count (MAXT // every = 5) with the old write fails exactly at step MAXT - 1 = 10
        rec2 = P.Recorder(n, hd, torch.device("cpu"))
        rec2.hist, rec2.scan, rec2.goal = rec2.hist[:, :5].clone(), rec2.scan[:, :5].clone(), rec2.goal[:, :5].clone()
        rec2.K = 10 ** 9                                         # disable the guard: old behaviour
        try:
            _drive(rec2, n, hd, 15)
            raise AssertionError("old slot count did not overflow: the test no longer reproduces the crash")
        except IndexError:
            pass
        # the guard alone (old slot count, K = 5) also prevents the write
        rec3 = P.Recorder(n, hd, torch.device("cpu"))
        rec3.hist, rec3.scan, rec3.goal = rec3.hist[:, :5].clone(), rec3.scan[:, :5].clone(), rec3.goal[:, :5].clone()
        rec3.K = 5
        _drive(rec3, n, hd, 15)
        # even MAXT: unchanged slot count (500 -> 250)
        P.Recorder.MAXT = 500
        assert P.Recorder(1, hd, torch.device("cpu")).hist.shape[1] == 250
        # the run's value
        P.Recorder.MAXT = 3371
        r = P.Recorder(1, hd, torch.device("cpu"))
        assert r.hist.shape[1] == 1686 and (3371 - 1) // 2 < r.hist.shape[1]
    finally:
        P.Recorder.MAXT = old
    print("recorder odd MAXT ok (old slot count reproduces the IndexError; fixed count and guard do not)")


def test_label_cache():
    d = tempfile.mkdtemp()
    c = os.path.join(d, "labels_x.json.pt")
    lab = dict(contact=torch.ones(100, 9, dtype=torch.bool), occ=torch.zeros(100, 9, dtype=torch.bool), next=torch.zeros(100, 9, 3))
    assert load_label_cache(c, "cpu", 100) is None               # missing
    save_label_cache(lab, c)
    assert load_label_cache(c, "cpu", 100)["contact"].shape == (100, 9)
    assert load_label_cache(c, "cpu", 101) is None               # stale (other clip sets): relabel, no assert
    open(c, "wb").write(open(c, "rb").read()[:1000])             # half-written, as rank 1 / 7 saw it
    assert load_label_cache(c, "cpu", 100) is None
    # 8 writers and 8 readers at once: no reader ever raises, the final file is whole, no temporary files left
    big = dict(contact=torch.ones(200000, 9, dtype=torch.bool), occ=torch.zeros(200000, 9, dtype=torch.bool), next=torch.zeros(200000, 9, 3))
    errs = []

    def rd():
        for _ in range(20):
            try:
                x = load_label_cache(c, "cpu", 200000)
                assert x is None or x["next"].shape == (200000, 9, 3)
            except Exception as e:                               # noqa: BLE001
                errs.append(e)

    def wr():
        try:
            save_label_cache(big, c)
        except Exception as e:                                   # noqa: BLE001
            errs.append(e)
    th = [threading.Thread(target=wr) for _ in range(8)] + [threading.Thread(target=rd) for _ in range(8)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not errs, errs
    assert load_label_cache(c, "cpu", 200000) is not None
    assert [f for f in os.listdir(d) if ".tmp." in f] == [], os.listdir(d)
    print("label cache ok (missing / stale / half-written relabel; concurrent atomic writes)")


if __name__ == "__main__":
    test_recorder_odd_maxt()
    test_label_cache()
    print("crash_fix_test ok")
