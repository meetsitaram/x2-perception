"""Training trend of a run's metrics.jsonl in windows (next1 smoke / checkpoint reports): goal success / falls, stairs and 4x4 family
falls, descent rates, approach rates, stall / in-place, turn terms, multipliers, s/it.   python3 train_trend.py RUN [WIN=100] [REF_RUN]"""
import datetime
import json
import sys

FAMS4 = ("ext_single_beams", "ext_beam_fields", "logs", "ext_log_corridors")
FAMST = ("stairs_up", "stairs_down", "ext_stairs", "ext_nosed_stairs", "ext_real_stairs")
KEYS = ("goal/success", "goal/fall", "descent/rate_desc_far", "descent/rate_desc_short", "descent/rate_desc_nose", "descent/heel_gap_mean",
        "approach/rate_stance_gap", "approach/rate_face_before_lift", "approach/stall_rate", "approach/inplace_rate",
        "weighted/goal/turn_head", "weighted/goal/turn_prog", "weighted/goal/turn_alt", "weighted/goal/move2goal",
        "approach/lambda_desc_far", "approach/lambda_desc_short", "approach/lambda_stance_gap")


def rows(run):
    return [json.loads(l) for l in open(run + "/metrics.jsonl")]


def win(R, a, b):
    S = [r for r in R if a <= r["it"] < b]
    out = {"n": len(S)}
    for k in KEYS:
        v = [r[k] for r in S if k in r]
        out[k] = round(sum(v) / len(v), 4) if v else None
    for nm, fs in (("fall4x4", FAMS4), ("fallstairs", FAMST)):
        v = [r["goal/fall_rate/" + f] for r in S for f in fs if "goal/fall_rate/" + f in r]
        out[nm] = round(sum(v) / len(v), 3) if v else None
    ts = [datetime.datetime.fromisoformat(r["time"]) for r in S if "time" in r]
    out["s_per_it"] = round((ts[-1] - ts[0]).total_seconds() / max(len(ts) - 1, 1), 2) if len(ts) > 1 else None
    return out


def main():
    run = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    R = rows(run); it0, it1 = R[0]["it"], R[-1]["it"]
    print("run", run, "it", it0, "-", it1)
    for a in range(it0 - it0 % W, it1 + 1, W):
        o = win(R, a, a + W)
        if o["n"]:
            print(a, json.dumps({k: v for k, v in o.items() if v is not None}))
    if len(sys.argv) > 3:
        Rr = rows(sys.argv[3])
        print("ref", sys.argv[3])
        for a in range(it0 - it0 % W, it1 + 1, W):
            o = win(Rr, a, a + W)
            if o["n"]:
                print(a, json.dumps({k: v for k, v in o.items() if v is not None and k in ("goal/success", "goal/fall", "fall4x4", "fallstairs", "n")}))


if __name__ == "__main__":
    main()
