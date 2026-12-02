"""Timing breakdown of training (user, 2026-11-28: "what part of our training pipeline is taking the most time ... mainly
differentiate planner vs tracker"). ACP_PROFILE=K times every K-th iteration with the GPU synchronised around each section
(0 = off, no cost). Sections nest; a section's time is exclusive of the sections inside it. train.py logs prof/<section> as the
share of the profiled iteration's wall time, and prof/iter_s."""
import os, time
import torch

EVERY = int(os.environ.get("ACP_PROFILE", "0"))
on = False
acc, _stack = {}, []


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        try:
            import warp as wp
            wp.synchronize()
        except Exception:
            pass


class sec:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        if on:
            _sync(); _stack.append([self.name, time.perf_counter(), 0.0])

    def __exit__(self, *a):
        if on:
            _sync(); name, t0, child = _stack.pop(); dt = time.perf_counter() - t0
            acc[name] = acc.get(name, 0.0) + dt - child
            if _stack:
                _stack[-1][2] += dt


def begin(it):
    global on
    on = EVERY > 0 and it % EVERY == 0
    acc.clear(); _stack.clear(); _open.clear()
    if on:
        _sync()
    return time.perf_counter()


def end(t0):
    """-> dict of prof/* metrics for the iteration (empty when not profiled)"""
    global on
    if not on:
        return {}
    _sync(); tot = time.perf_counter() - t0; on = False
    out = {"prof/iter_s": round(tot, 3)}
    for k, v in acc.items():
        out["prof/" + k] = round(v / tot, 4)
    out["prof/unaccounted"] = round(1.0 - sum(acc.values()) / tot, 4)
    return out


_open = []


def push(name):
    s = sec(name); s.__enter__(); _open.append(s)


def pop():
    _open.pop().__exit__()
