# smpf r4 (ACP_PQ3_CLOSE_W0): lift-off toe-to-face 3 cm, no contact -> the crossing is BAD (stance clause, code 1) -> weight 0 on the
# touchdown the crossing foot lifted from (foot 0 onset 40, lift-off at 60), its landing 70 and the other foot's stance 55; foot 1's
# earlier touchdown 25 untouched. 8 cm clean -> code 2 -> weight 1. Latch per swing: set at the toe crossing, reset at the next lift-off.
def _grade(df):
    latch = torch.zeros(1, 2, dtype=torch.bool); dfl = torch.full((1, 2), float("inf"))
    code = 0
    for t in range(60, 70):
        lift = torch.tensor([[t == 60, False]]); ct = torch.tensor([[t == 63, False]])
        if t == 60:
            dfl[0, 0] = df
        latch = PQ3.close_latch(latch, lift, ct, dfl)
        if t == 69:                                          # landing step: g_bad = ... | close_, w0_ = ... | close_ (no contact, no hit)
            code = 1 if bool(latch[0, 0]) else 2
    return code, latch
g3, l3 = _grade(0.03); g8, l8 = _grade(0.08)
check("CLOSE latch: 3 cm -> BAD code 1, 8 cm -> clean code 2", g3 == 1 and g8 == 2, f"{g3} {g8}")
lr = PQ3.close_latch(l3, torch.tensor([[True, False]]), torch.tensor([[False, False]]), torch.full((1, 2), 0.08))
check("CLOSE latch reset at the next lift-off", not bool(lr[0, 0]))
evc = torch.zeros(T, N, 2, dtype=torch.int8); gapc = torch.full((T, N, 2), float("inf"))
evc[69, 0, 0] = g3; gapc[69, 0, 0] = 0.03
evc[69, 1, 0] = g8; gapc[69, 1, 0] = 0.08
owc, _, outc = PQ3.onset_weights(c, valid, evc, gapc, kind)
check("CLOSE 3 cm: pre-crossing touchdown of the SAME foot (foot 0, onset 40) weight 0",
      float(owc[40, 0, 0]) == 0.0 and int(outc[0][0]) == 40 and int(outc[2][0]) == 0, f"{float(owc[40, 0, 0])} pre={outc[0].tolist()} foot={outc[2].tolist()}")
check("CLOSE 3 cm: landing 70 and other foot's stance 55 weight 0, other foot's earlier touchdown 25 kept 1",
      float(owc[70, 0, 0]) == 0.0 and float(owc[55, 0, 1]) == 0.0 and float(owc[25, 0, 1]) == 1.0)
check("CLOSE 8 cm clean: all weight 1", float(owc[40, 1, 0]) == 1.0 and float(owc[70, 1, 0]) == 1.0 and float(owc[55, 1, 1]) == 1.0)
lwc = P.label_weights(c, valid, evn, 2, ow=owc)
check("CLOSE: planner targets of the 3 cm stance foothold are 0, of the 8 cm one 1",
      bool((lwc[15:20, 0, 0] == 0).all()) and bool((lwc[15:20, 1, 0] == 1).all()))
# smpf r4 per-source rows
Ls = PQ3.Log(); Ls.add("tgt_n_goal", 10); Ls.add("tgt_w0_goal", 1); Ls.add("tgt_n_ref", 50); Ls.add("tgt_w0_ref", 5)
PQ3.ARCH[0], PQ3.ARCH[1] = 2.0, 8.0
rs = Ls.rows()
check("per-source weight-0 rows", rs.get("pq3/tgt_w0_share_goal") == 0.1 and rs.get("pq3/tgt_w0_share_ref") == 0.1
      and "pq3/tgt_w0_share_harvest" not in rs and rs.get("pq3/tgt_w0_share_archive") == 0.25, str(rs))
PQ3.ARCH[0], PQ3.ARCH[1] = 0.0, 0.0
