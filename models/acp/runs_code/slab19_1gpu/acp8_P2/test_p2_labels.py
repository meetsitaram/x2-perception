"""slab19P2 label-path unit test (CPU). PYTHONPATH=<code> python test_p2_labels.py [DUMP]
Synthetic episode (always): a bad landing's contact onset gets planner-target weight 0, a clean one keeps 1, a grade whose landing is
not a label onset (stance < MIN_SEG) zeroes nothing; through planner.label_weights the observation steps whose next target is the bad
landing get weight 0, those aimed at the clean landing 1, and label_core still gives both targets (occupancy unchanged).
Recorded episode (DUMP = ACP_P2_DUMP of a smoke: contacts, grades and weights of one flushed batch of successful walks): the weights
are recomputed from the recorded grades and equal the trainer's; every bad grade's landing is weight 0 at every observation step aimed
at it; every clean grade's landing (no bad grade, not zeroed by pq3) keeps weight 1."""
import sys

import torch

from acp import phase2 as P2
from acp.planner import NB, label_core, label_weights


def onsets_of(c, valid):
    from acp.planner import MIN_SEG
    T, N = valid.shape
    cf = (c & valid.unsqueeze(-1)).float()
    cs = torch.cat((torch.zeros(1, N, NB), cf.cumsum(0)), 0)
    run = torch.zeros(T, N, NB)
    run[: T - MIN_SEG + 1] = cs[MIN_SEG:] - cs[: T - MIN_SEG + 1]
    on = torch.zeros(T, N, NB, dtype=torch.bool)
    on[1:] = c[1:] & ~c[:-1] & (run[1:] >= MIN_SEG) & valid[1:].unsqueeze(-1)
    return on


def aimed(on, t_on, e, f, T, every):
    """observation steps (k) whose next onset of (e, f) is t_on (label_core: onset at t + 1 or later, nearest)."""
    ks = []
    for t in range(0, T - 1, every):
        nx = [u for u in range(t + 1, T) if on[u, e, f]]
        if nx and nx[0] == t_on:
            ks.append(t // every)
    return ks


def synthetic():
    T, N, every = 100, 2, 2
    c = torch.zeros(T, N, NB, dtype=torch.bool)
    c[0:20, 0, 0] = True; c[30:60, 0, 0] = True; c[70:100, 0, 0] = True        # foot 0: onsets 30 and 70
    c[0:40, 0, 1] = True; c[50:55, 0, 1] = True; c[65:100, 0, 1] = True        # foot 1: 50-54 too short (no onset), onset 65
    c[:, 1, 0] = True; c[:, 1, 1] = True; c[10:20, 1, 1] = False                                  # env 1: foot 1 onset 20
    valid = torch.ones(T, N, dtype=torch.bool)
    ev = torch.zeros(T, N, 2, dtype=torch.int8)
    ev[34, 0, 0] = 1                 # bad: judges onset 30 (t + 1 - 30 = 5)
    ev[74, 0, 0] = 2                 # clean: onset 70
    ev[58, 0, 1] = 1                 # bad, but the short contact at 50 is no label onset; last onset of foot 1 is none -> unmatched
    ev[24, 1, 1] = 1                 # bad: env 1 foot 1 onset 20
    ow, cnt = P2.p2_onset_w(c, valid, ev, every)
    assert ow[30, 0, 0] == 0 and ow[70, 0, 0] == 1 and ow[20, 1, 1] == 0, "onset weights"
    assert int((ow == 0).sum()) == 2, "exactly the two matched bad onsets are zeroed"
    assert [int(x) for x in cnt] == [4, 3, 2], cnt
    lw = label_weights(c, valid, torch.zeros(T, N, dtype=torch.bool), every, ow=ow)
    pos, occ = label_core(c, torch.randn(T, N, NB, 3) * 0.1, torch.zeros(T, N, 4), valid, every)
    on = onsets_of(c, valid)
    for t_on, w_exp in ((30, 0.0), (70, 1.0)):
        ks = aimed(on, t_on, 0, 0, T, every)
        assert ks and all(float(lw[k, 0, 0]) == w_exp for k in ks), (t_on, [float(lw[k, 0, 0]) for k in ks])
        assert all(bool(occ[k, 0, 0]) for k in ks), "label_core keeps the target (occupancy)"
    ks = aimed(on, 20, 1, 1, T, every)
    assert ks and all(float(lw[k, 1, 1]) == 0.0 for k in ks)
    assert float(lw[:, :, 2:].min()) == 1.0, "non-foot bodies untouched"
    print("synthetic: bad onset 30 -> weight 0 on %d obs steps, clean onset 70 -> 1, short-stance grade unmatched; counts %s" %
          (len(aimed(on, 30, 0, 0, T, every)), [int(x) for x in cnt]))


def recorded(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    c, valid, ev, every = d["c"].transpose(0, 1), d["valid"], d["ev"].transpose(0, 1), d["every"]   # (T, n, ...)
    T, N = valid.shape
    ow, cnt = P2.p2_onset_w(c, valid, ev, every)
    assert torch.equal(ow, d["owp"]), "recomputed weights != the trainer's"
    lw = label_weights(c, valid, torch.zeros(T, N, dtype=torch.bool), every, ow=d["ow"])
    on = onsets_of(c, valid)
    tt = torch.arange(T).view(T, 1, 1)
    last = torch.where(on[..., :2], tt, torch.full_like(tt, -1).expand(T, N, 2)).cummax(0).values
    nb = ng = nb_k = ng_k = 0
    badset = set()
    for (t, e, f) in (ev == 1).nonzero().tolist():
        te = min(t + 1, T - 1); land = int(last[te, e, f])
        if land < 0 or te - land > P2.SETTLE_MAX:
            continue
        badset.add((land, e, f))
        assert float(ow[land, e, f]) == 0.0
        ks = aimed(on, land, e, f, T, every)
        assert all(float(lw[k, e, f]) == 0.0 for k in ks), ("bad landing still a target", t, e, f)
        nb += 1; nb_k += len(ks)
    for (t, e, f) in (ev == 2).nonzero().tolist():
        te = min(t + 1, T - 1); land = int(last[te, e, f])
        if land < 0 or te - land > P2.SETTLE_MAX or (land, e, f) in badset or float(d["ow"][land, e, f]) != 1.0:
            continue
        ks = aimed(on, land, e, f, T, every)
        assert all(float(lw[k, e, f]) == 1.0 for k in ks), ("clean landing lost weight", t, e, f)
        ng += 1; ng_k += len(ks)
    assert nb > 0 and ng > 0, ("need both bad and clean matched landings in the dump", nb, ng)
    print("recorded: %d walks, %d steps; bad landings %d (-> weight 0 on %d obs steps), clean landings %d (weight 1 on %d obs steps); "
          "grades %s" % (N, T, nb, nb_k, ng, ng_k, [int(x) for x in cnt]))


if __name__ == "__main__":
    synthetic()
    if len(sys.argv) > 1:
        recorded(sys.argv[1])
    print("LABEL TEST PASS")
