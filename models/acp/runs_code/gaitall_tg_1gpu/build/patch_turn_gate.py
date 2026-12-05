"""Apply the turn gate (acp/turn_gate.py, ACP_TURN_GATE, default off) to acp/env.py of a code folder. Usage: python patch_turn_gate.py CODE
Insert-only: every hunk is a '# POOL>' ... '# <POOL' block placed after (or before) an exact unique line of C's env.py (gaitall_1gpu,
2026-12-03), so pad_routes_test's 'env.py without its PAD / POOL blocks == the file before' check still holds. Refuses if an anchor is
missing or the patch is already there."""
import sys

p = sys.argv[1].rstrip("/") + "/acp/env.py"
s = open(p).read()
assert "TURN_GATE" not in s, "already patched"


def blk(ind, lines):
    sp = " " * ind
    return sp + "# POOL>\n" + "".join(sp + l + "\n" for l in lines) + sp + "# <POOL\n"


H = [  # (anchor line, "after" | "before", block)
    ("import warp as wp\n", "after", blk(0, [
        "from acp import turn_gate as TG                               # TURN_GATE: turn-station heading gate (ACP_TURN_GATE, default off)"])),
    ("        self.g_stand = torch.zeros(N, dtype=torch.long, device=dev)\n", "after", blk(8, [
        "self.g_tst = torch.zeros(N, dtype=torch.long, device=dev)          # TURN_GATE: steps since entering the current turn station's disc",
        "self.tg_tmo, self.tg_tmo_last = None, None"])),
    ("        self.g_wp[ids], self.g_stand[ids], self.g_reached[ids], self.g_best[ids] = 0, 0, False, 1e3\n", "after", blk(8, [
        "self.g_tst[ids] = 0                                                # TURN_GATE"])),
    ("                                           \"dof_vel_limits\", \"contact_acc\")})\n", "after", blk(12, [
        "tst_ = torch.zeros_like(gm)                               # TURN_GATE: at a turn station the at-station pay needs the heading",
        "if TG.ON:                                                 # within the gate (else standing short of the turn pays as facing)",
        "    tst_ = TG.turn_station(gm, station, last, pad_.active() if pad_ is not None else None)",
        "    hok_ = TG.heading_ok(wpt[:, 3], psi)",
        "    pay_h = TG.pay_gate(tst_, hok_)",
        "    tg[\"move2goal\"] = ((1 - g_xy) * g_v + g_xy * pay * pay_h) * mult",
        "    tg[\"standatgoal\"] = sag * pay_h * pay * mult"])),
    ("            self.g_stand = torch.where(gm & inside, self.g_stand + 1, torch.zeros_like(self.g_stand))\n", "before", blk(12, [
        "tmo_ = torch.zeros_like(gm)                               # TURN_GATE: a turn station's 1 s hold counts only while faced;",
        "if TG.ON:                                                 # time-out TMAX s after entering its disc",
        "    self.g_tst, tmo_ = TG.timer(self.g_tst, gm, tst_, inside, int(round(TG.TMAX_S * STATION_STEPS)))",
        "    inside = TG.hold_inside(inside, tst_, hok_)"])),
    ("            self.g_stand = torch.where(nxt, torch.zeros_like(self.g_stand), self.g_stand)\n", "after", blk(12, [
        "if TG.ON:                                                 # TURN_GATE",
        "    self.g_tst = torch.where(nxt, torch.zeros_like(self.g_tst), self.g_tst)",
        "    self.tg_tmo = tmo_ & ~nxt"])),
    ("        term = term_pos | term_rot                                    # simulator faults (bad) are truncations, below\n", "after", blk(8, [
        "self.tg_tmo_last = None                                       # TURN_GATE: a turn station never faced ends the episode as a",
        "if TG.ON and self.tg_tmo is not None:                         # failure (eval: \"stalled\"); termination, no bootstrap",
        "    self.tg_tmo_last = self.tg_tmo & ~bad",
        "    term = term | self.tg_tmo_last",
        "    self.tg_tmo = None"])),
    ("                \"goal_fall\": (term & gm).float().sum(), \"goal_level\": self.g_level, \"goal_wp\": (self.g_wp.float() * gmf).sum() / gn}\n",
     "after", blk(8, [
        "if TG.ON and self.tg_tmo_last is not None:                    # TURN_GATE: time-outs are failures, not falls",
        "    info[\"goal_fall\"] = info[\"goal_fall\"] - (self.tg_tmo_last & gm).float().sum()",
        "    info[\"goal_turn_tmo\"] = (self.tg_tmo_last & gm).float().sum()"])),
]
for anchor, where, b in H:
    assert s.count(anchor) == 1, ("anchor count %d" % s.count(anchor), anchor[:100])
    s = s.replace(anchor, anchor + b if where == "after" else b + anchor)
# per-family falls: the fs line, followed by a block that takes the time-outs back out
a = "            fs[:, 2].index_add_(0, self.g_fam[dg], term[dg].float()); fs[:, 3].index_add_(0, self.g_fam[dg], prog[dg])\n"
assert s.count(a) == 1, "fs anchor"
s = s.replace(a, a + blk(12, [
    "if TG.ON and self.tg_tmo_last is not None:                # TURN_GATE: time-outs are not falls",
    "    fs[:, 2].index_add_(0, self.g_fam[dg], -self.tg_tmo_last[dg].float())"]))
open(p, "w").write(s)
print("PATCHED", p)
