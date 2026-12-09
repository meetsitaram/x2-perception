"""G0 on recorded NIST r3 stairs clips (kit_S/clip, teacher on true maps, not in the training data): students' tracker edge band and edge
position, restricted to stair-like steps (3-25 cm between cells; walls and tall boxes excluded, unlike the training val metric).
Samples drawn as in training (D435 noise, delay 1-3 frames, hidden mount error), same seed for every student.
    python g0_clip.py CLIP_DATA NAME=STATE.pt [NAME=STATE.pt ...]
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_fine as TF  # noqa: E402
from fine_student import FineStudent  # noqa: E402

TF.STEP_UP = 0.05


def band_small(y, cells):
    d = torch.zeros_like(y, dtype=torch.bool)
    dx = (y[:, 1:] - y[:, :-1]).abs(); dy = (y[:, :, 1:] - y[:, :, :-1]).abs()
    ex = (dx > 0.03) & (dx < 0.25); ey = (dy > 0.03) & (dy < 0.25)
    d[:, 1:] |= ex; d[:, :-1] |= ex; d[:, :, 1:] |= ey; d[:, :, :-1] |= ey
    return torch.nn.functional.max_pool2d(d.float()[:, None], 2 * cells + 1, 1, cells)[:, 0] > 0


def main():
    d = sys.argv[1]
    import glob, os
    files = sorted(glob.glob(os.path.join(d, "*.npz")))
    TF.CFG.update(delay=((1, 2, 3), (0.2, 0.4, 0.4)), dr=(1.0, 1.5, 1.0), window=None, over=1.0)
    eps, _ = TF.load(files, 10)
    for spec in sys.argv[2:]:
        name, st = spec.split("=", 1)
        m = FineStudent(eps[0]["prop"].shape[1], *eps[0]["depth"].shape[1:])
        m.load_state_dict(torch.load(st, map_location="cpu")); m.eval()
        rng = np.random.default_rng(7)
        E, P, U = [], [], []
        with torch.no_grad():
            for _ in range(25):
                dd, c, p, y, yp, yt = TF.batch(eps, 32, rng, stair_only=True)
                fine, plan, track = TF.run(m, dd, c, p)
                band = TF.at_track(m, band_small(y, 1))
                e = (track - yt)[band].numpy(); E.append(e)
                P += TF.edge_positions(fine.numpy(), y.numpy())
        e = np.concatenate(E); pp = np.array(P)
        print("%s: tracker edge band (3-25 cm steps) n %d |err| p50 %.2f p90 %.2f cm, bias %+.2f cm, under-read > 2 cm %.1f %% | edge position |shift| p50 %.2f p90 %.2f cm, signed p50 %+.2f, never-crossed %.1f %% (n %d)" % (
            name, len(e), 100 * np.median(np.abs(e)), 100 * np.percentile(np.abs(e), 90), 100 * np.median(e), 100 * (e < -0.02).mean(),
            100 * np.median(np.abs(pp)), 100 * np.percentile(np.abs(pp), 90), 100 * np.median(pp), 100 * (np.abs(pp) >= 0.1).mean(), len(pp)), flush=True)


if __name__ == "__main__":
    main()
