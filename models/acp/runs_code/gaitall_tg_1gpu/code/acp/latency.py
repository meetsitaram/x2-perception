"""Height maps delivered late (coordinator brief, 2026-11-29; stays OFF until the coordinator says otherwise).

Real X2: about 90-120 ms from the world to the policy's maps (docs/FINDINGS.md, 2026-11-29); in sim, clean 4x4 crossings turned into
strikes with the maps 60-100 ms late. Humanoid Parkour Learning randomises depth latency 60-120 ms. With ACP_MAP_DELAY=1 both the
tracker's and the planner's scans are the ones computed ACP_MAP_DELAY_STEPS (default 3-6 control steps of 20 ms = 60-120 ms) earlier,
drawn per environment at every reset, in the robot frame of that time (as an uncompensated late map). Critic scans stay current.
"""
from __future__ import annotations

import os

import torch

ON = os.environ.get("ACP_MAP_DELAY", "0") == "1"
LO, HI = (int(v) for v in os.environ.get("ACP_MAP_DELAY_STEPS", "3-6").split("-"))


class MapDelay:
    def __init__(self, N, dev, gen):
        self.N, self.dev, self.gen = N, dev, gen
        self.k = torch.randint(LO, HI + 1, (N,), device=dev, generator=gen)
        self.buf, self.fresh = {}, {}
        self.ar = torch.arange(N, device=dev)

    def reset(self, ids):
        if len(ids):
            self.k[ids] = torch.randint(LO, HI + 1, (len(ids),), device=self.dev, generator=self.gen)
            for name in self.fresh:
                self.fresh[name][ids] = True

    def __call__(self, name, scan):
        """Push this step's scan (N, M); return each environment's scan from k steps ago. Called once per step per name."""
        b = self.buf.get(name)
        if b is None:
            b = scan.unsqueeze(1).repeat(1, HI + 1, 1)
            self.fresh[name] = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        else:
            b = torch.cat((b[:, 1:], scan.unsqueeze(1)), 1)
            fr = self.fresh[name]
            if bool(fr.any()):                                    # a new episode starts with a buffer full of its first scan
                b[fr] = scan[fr].unsqueeze(1).expand(-1, HI + 1, -1)
                fr.zero_()
        self.buf[name] = b
        return b[self.ar, HI - self.k]
