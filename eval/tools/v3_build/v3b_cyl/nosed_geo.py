"""nosed_stairs tile geometry helpers (eval monitor 2026-12-05): stair extent, half width, nosing guide line."""
import numpy as np


def stair(z, i):
    labs = z["labels"]
    B = []
    for k in range(int(z["box_start"][i]), int(z["box_start"][i + 1])):
        L = str(labs[z["box_label"][k]])
        if L in ("stair_step", "stair_body"):
            c, h = z["box_center"][k].astype(float), z["box_half"][k].astype(float)
            B.append((L, c[0] - h[0], c[0] + h[0], c[1] - h[1], c[1] + h[1], c[2] + h[2]))
    x0 = min(b[1] for b in B); x1 = max(b[2] for b in B)
    y0 = min(b[3] for b in B); y1 = max(b[4] for b in B)
    boards = sorted([b for b in B if b[0] == "stair_step"], key=lambda b: b[1])
    if not boards:
        boards = sorted(B, key=lambda b: b[1])
    pts = []
    for j, b in enumerate(boards):
        zp = boards[j - 1][5] if j else 0.0
        zn = boards[j + 1][5] if j + 1 < len(boards) else 0.0
        if b[5] > zp + 0.02 or j == 0:
            pts.append((b[1], b[5]))
        if b[5] > zn + 0.02 or j + 1 == len(boards):
            pts.append((b[2], b[5]))
    # merge nearly collinear segments
    P = [pts[0]]
    for q in pts[1:]:
        if len(P) >= 2:
            s0 = (P[-1][1] - P[-2][1]) / max(P[-1][0] - P[-2][0], 1e-6)
            s1 = (q[1] - P[-1][1]) / max(q[0] - P[-1][0], 1e-6)
            if abs(np.arctan(s0) - np.arctan(s1)) < 0.06:
                P[-1] = q
                continue
        P.append(q)
    return dict(x0=x0, x1=x1, y0=y0, y1=y1, top=max(b[5] for b in B), guide=P)
