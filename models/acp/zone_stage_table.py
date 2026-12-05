"""Stage-by-stage tables for the buffer-zone / strike experiments, from the runs' stage_reports.txt (written on the node by
the zone controller's watcher at every advance / hold / step-back). Prints Markdown for docs/EXPERIMENTS_4X4_LIFT.md.

    python3 models/acp/zone_stage_table.py RUN_DIR [RUN_DIR ...]      (run folders as seen on the machine it runs on)

The window summarised by an entry is the stage that just ended (e.g. the entry "at 34650: advance" covers stage 0).
"""
import re
import sys

FAMS = ["ext_single_beams", "ext_beam_fields", "ext_beam_pile", "ext_log_corridors", "logs",
        "stairs_up", "ext_stairs", "ext_nosed_stairs", "ALL"]
COLS = [("lift_p50", "lift-off toe-face p50 cm", 100), ("lift_p10", "p10", 100), ("m_toe", "toe over top mean cm", 100),
        ("m_toe_p10", "p10", 100), ("strike/x", "strikes / crossing", 1), ("trip/x", "trips / crossing", 1),
        ("clean", "clean %", 100), ("low", "low quality %", 100), ("fail", "failed %", 100), ("on_top", "land on top %", 100)]


def parse(path):
    out, cur = [], None
    for ln in open(path):
        m = re.match(r"=== (\S+) history entry (\d+) at iteration (\d+): (\S+)", ln)
        if m:
            cur = dict(time=m.group(1), it=int(m.group(3)), action=m.group(4), fams={}, header=None)
            out.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"iterations (\d+)-(\d+) \((\d+)\), stage \[(\d+), (\d+)\]", ln)
        if m:
            cur.update(window=(int(m.group(1)), int(m.group(2))), stage_from=int(m.group(4)), stage_to=int(m.group(5)))
        m = re.match(r"goal success ([\d.]+) over (\d+) episodes", ln)
        if m:
            cur.update(goal=float(m.group(1)), episodes=int(m.group(2)))
        if ln.startswith("family "):
            cur["header"] = ln.split()
        elif cur.get("header") and ln.split() and ln.split()[0] in FAMS:
            v = ln.split()
            cur["fams"][v[0]] = dict(zip(cur["header"][1:], v[1:]))
    return out


def cell(d, k, scale):
    try:
        x = float(d[k]) * scale
    except (KeyError, ValueError):
        return "-"
    return ("%.1f" % x) if scale == 100 else ("%.2f" % x)


def table(entries):
    lines = []
    for e in entries:
        if "window" not in e:
            continue
        lines.append("\n**Stage %d, iterations %d-%d** (controller at %d: %s; goal success %.3f over %d episodes)\n"
                     % (e.get("stage_from", -1), e["window"][0], e["window"][1], e["it"], e["action"], e.get("goal", float("nan")), e.get("episodes", 0)))
        lines.append("| family | " + " | ".join(c[1] for c in COLS) + " | crossings |")
        lines.append("|---" * (len(COLS) + 2) + "|")
        for f in FAMS:
            d = e["fams"].get(f)
            if d:
                lines.append("| %s | %s | %s |" % (f, " | ".join(cell(d, k, s) for k, _, s in COLS), d.get("cross", "-")))
    return "\n".join(lines)


if __name__ == "__main__":
    for run in sys.argv[1:]:
        print("\n### %s\n" % run.rstrip("/").split("/")[-1])
        print(table(parse(run.rstrip("/") + "/stage_reports.txt")))
