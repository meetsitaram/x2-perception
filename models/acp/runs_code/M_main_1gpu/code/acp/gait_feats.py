"""Gait summaries of a 1.2 s window (13 frames, 0.1 s apart) of compact frames. Shared by the Phase A comparison, the unit tests and
acp/gait_style.py (2026-12-03). No reference posture enters: only gait measurements.
Compact frame (19): g xyz (gravity direction, pelvis frame), v xyz (pelvis frame), w_z, knee L/R, hip pitch L/R, shoulder pitch L/R
(joint angle minus default), ankle L xyz, ankle R xyz (pelvis frame)."""
import math
import torch

NF, DT_F, CD = 13, 0.1, 19
# index of the compact features inside the 67-feature AMP frame (acp/amp.py order)
_LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
A67 = [0, 1, 2, 3, 4, 5, 8, 9 + 3, 9 + 6 + 3, 9 + 0, 9 + 6 + 0, 24 + 0, 24 + 4, 61, 62, 63, 64, 65, 66]
SN = ["v_fwd", "spread", "cadence", "knee_rng", "hip_rng", "feet_gap", "clear", "arm_swing", "roll_mean", "roll_sd", "pitch_mean",
      "pitch_sd", "dsup", "asym_lead", "asym_knee", "yaw_rate", "v_lat"]
_FREQ = torch.arange(0.40, 2.61, 0.05)            # stride frequency grid (Hz); steps / s = 2 f
_T = torch.arange(NF) * DT_F


def from67(w):
    """(K, 13 * 67) or (K, 13, 67) AMP windows -> (K, 13, 19) compact."""
    w = w.reshape(len(w), NF, 67)
    return w[..., A67]


def summaries(c):
    """c (K, 13, 19) -> (K, 17) in the order of SN."""
    g, v, wz = c[..., 0:3], c[..., 3:6], c[..., 6]
    kL, kR, hL, hR, sL, sR = (c[..., i] for i in range(7, 13))
    aL, aR = c[..., 13:16], c[..., 16:19]
    dx = aL[..., 0] - aR[..., 0]
    spread = dx.amax(1) - dx.amin(1)                                   # fore-aft foot spread, peak to peak = two step lengths
    d0 = dx - dx.mean(1, keepdim=True)
    ph = 2 * math.pi * _FREQ.to(c.device)[:, None] * _T.to(c.device)[None]
    pw = (d0 @ ph.sin().T) ** 2 + (d0 @ ph.cos().T) ** 2
    cad = 2 * _FREQ.to(c.device)[pw.argmax(1)]
    rng = lambda x: x.amax(1) - x.amin(1)
    knee, hip = 0.5 * (rng(kL) + rng(kR)), 0.5 * (rng(hL) + rng(hR))
    gap = (aL[..., 1] - aR[..., 1]).mean(1)
    dz = aL[..., 2] - aR[..., 2]
    clear = dz.abs().amax(1)                                           # swing ankle above the stance ankle, window max
    arm = 0.5 * (rng(sL) + rng(sR))
    roll = torch.atan2(g[..., 1], -g[..., 2]); pitch = torch.atan2(-g[..., 0], -g[..., 2])
    dsup = (dz.abs() < 0.02).float().mean(1)                           # proxy: both ankles within 2 cm in height
    asym_lead = (dx.amax(1) + dx.amin(1)).abs() / spread.clamp(min=1e-3)
    asym_knee = (rng(kL) - rng(kR)).abs() / (rng(kL) + rng(kR)).clamp(min=1e-3)
    return torch.stack([v[..., 0].mean(1), spread, cad, knee, hip, gap, clear, arm, roll.mean(1), roll.std(1), pitch.mean(1),
                        pitch.std(1), dsup, asym_lead, asym_knee, wz.mean(1), v[..., 1].mean(1)], 1)
