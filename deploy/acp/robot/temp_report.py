"""Motor health report for one black-box run (desktop or PC2, numpy only, reads files, starts nothing).

    python3 temp_report.py <run_YYYYmmdd_HHMMSS folder> [--limits limits.json] [--csv out.csv]

Per joint: coil and motor temperature max / p95 (deg C), the coil's rise per minute while walking (straight-line fit over the
WALK rows with a non-zero command), measured torque |max| / p95 / rms (N m). Power board: 48 V bus and battery current max / p95
(A) and the bus current against the summed |joint torque| (A per N m, correlation).

What the X2 bus carries (aimdk_msgs, checked 2026-12-04): JointState.coil_temp, motor_temp (uint8, deg C), motor_vol (uint8, V)
on /aima/hal/joint/<group>/state; NO per-joint current in any message. The only currents are the power board's
(/aima/hal/pmu/state, PmuState.bus_48v_current, battery_current ..., A). Measured torque (joint_effort.csv) is the nearest
per-joint stand-in for motor current; with a vendor torque constant it converts (see LIMITS below).

VENDOR LIMITS PLUG IN HERE. Until the user has AgiBot's numbers nothing is judged, only reported. --limits takes a JSON file:
    {"default": {"coil_max_c": ..., "motor_max_c": ..., "torque_peak_nm": ..., "torque_cont_nm": ..., "kt_nm_per_a": ...},
     "left_ankle_pitch_joint": {...}, "waist_pitch_joint": {...}}        (a joint's entry overrides "default", key by key)
With it the table adds: margin to coil_max_c / motor_max_c, share of rows over torque_peak_nm and torque_cont_nm, minutes of
walking until coil_max_c at the measured rise, and an estimated motor current = |torque| / kt_nm_per_a (marked "est").
For reference only, NOT vendor limits: the agibot-x2-monitor defaults are warn / critical 55 / 70 C motor, 60 / 80 C coil.
"""
import argparse
import csv
import json
import os

import numpy as np


def load(run, name):
    p = os.path.join(run, name + ".csv")
    if not os.path.exists(p):
        return None, None
    with open(p) as f:
        r = list(csv.reader(f))
    hdr, body = r[0], [x for x in r[1:] if len(x) == len(r[0])]      # a cut-off last row (power pulled) is dropped
    return hdr, body


def num(body, cols=slice(None)):
    return np.array([[float(v) for v in x[cols]] for x in body]) if body else np.zeros((0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--limits", default="")
    ap.add_argument("--csv", default="", help="also write the per-joint table here")
    a = ap.parse_args()
    lim = json.load(open(a.limits)) if a.limits else {}
    L = lambda j, k: {**lim.get("default", {}), **lim.get(j, {})}.get(k)

    h_t, b_t = load(a.run, "tick")
    tick_t = np.array([float(x[0]) for x in b_t])
    walking = np.array([x[1] == "WALK" and (abs(float(x[4])) + abs(float(x[5])) + abs(float(x[6]))) > 1e-3 for x in b_t])
    policy = np.array([x[1] in ("STAND", "WALK") for x in b_t])
    print("%s: %.0f s logged, policy on %.0f s, walking %.0f s" % (os.path.basename(a.run.rstrip("/")), tick_t[-1] - tick_t[0],
                                                              policy.sum() * 0.02, walking.sum() * 0.02))
    at = lambda t, mask: np.interp(t, tick_t, mask.astype(float)) > 0.5      # a 50 Hz mask on another stream's clock

    h_e, b_e = load(a.run, "joint_effort")
    joints = h_e[1:]
    eff = num(b_e)
    te, tau = eff[:, 0], np.abs(eff[:, 1:])
    tau = tau[at(te, policy)] if at(te, policy).any() else tau

    temps = {}
    for key in ("coil", "motor"):
        h, b = load(a.run, "joint_temp_" + key)
        if h is None:
            continue
        assert h[1:] == joints, "joint_temp_%s.csv is not in joint_effort.csv's joint order" % key
        temps[key] = num(b)
    if not temps:
        print("NO TEMPERATURE in this recording (made before the health log of 2026-12-04): torque only.")
    elif all(np.isnan(v[:, 1:]).all() for v in temps.values()):
        print("Temperature files are there but every value is NaN: the bus sent none (the sim sends 0).")

    def stats(v):
        v = v[~np.isnan(v)]
        return (v.max(), np.percentile(v, 95)) if len(v) else (np.nan, np.nan)

    rows = []
    for i, j in enumerate(joints):
        r = dict(joint=j.replace("_joint", ""))
        for key in ("coil", "motor"):
            if key in temps:
                r[key + "_max_c"], r[key + "_p95_c"] = stats(temps[key][:, 1 + i])
        if "coil" in temps:
            t, v = temps["coil"][:, 0], temps["coil"][:, 1 + i]
            m = at(t, walking) & ~np.isnan(v)
            # the uint8 reading moves in 1 C steps: a fit over less than a minute of walking is noise
            r["coil_rise_c_per_min"] = 60.0 * np.polyfit(t[m], v[m], 1)[0] if m.sum() * 0.1 >= 60.0 else np.nan
            if L(j, "coil_max_c") is not None:
                r["coil_margin_c"] = L(j, "coil_max_c") - r["coil_max_c"]
                if r["coil_rise_c_per_min"] > 0.05:
                    r["min_to_coil_max"] = r["coil_margin_c"] / r["coil_rise_c_per_min"]
        if "motor" in temps and L(j, "motor_max_c") is not None:
            r["motor_margin_c"] = L(j, "motor_max_c") - r["motor_max_c"]
        r["torque_max_nm"], r["torque_p95_nm"] = stats(tau[:, i])
        r["torque_rms_nm"] = float(np.sqrt(np.nanmean(tau[:, i] ** 2)))
        for k, name in (("torque_peak_nm", "over_peak_%"), ("torque_cont_nm", "over_cont_%")):
            if L(j, k) is not None:
                r[name] = 100.0 * float(np.mean(tau[:, i] > L(j, k)))
        if L(j, "kt_nm_per_a") is not None:
            r["est_current_max_a"] = r["torque_max_nm"] / L(j, "kt_nm_per_a")
            r["est_current_rms_a"] = r["torque_rms_nm"] / L(j, "kt_nm_per_a")
        rows.append(r)

    cols = [c for c in ("joint", "coil_max_c", "coil_p95_c", "coil_rise_c_per_min", "coil_margin_c", "min_to_coil_max", "motor_max_c",
                        "motor_p95_c", "motor_margin_c", "torque_max_nm", "torque_p95_nm", "torque_rms_nm", "over_peak_%", "over_cont_%",
                        "est_current_max_a", "est_current_rms_a") if any(c in r for r in rows)]
    order = sorted(rows, key=lambda r: -(r.get("coil_max_c", np.nan) if r.get("coil_max_c", np.nan) == r.get("coil_max_c", np.nan)
                                         else r["torque_max_nm"] - 1e6))
    print("  ".join("%-20s" % c if c == "joint" else "%12s" % c[:12] for c in cols))
    for r in order:
        print("  ".join("%-20s" % r[c] if c == "joint" else "%12s" % ("%.1f" % r[c] if c in r and r[c] == r[c] else "-") for c in cols))
    if a.csv:
        with open(a.csv, "w") as f:
            w = csv.DictWriter(f, cols)
            w.writeheader()
            w.writerows([{c: r.get(c, "") for c in cols} for r in rows])

    print("Per-joint motor current: NOT on the X2 bus (no field in JointState); use torque above, or est_current with a vendor kt.")
    h_p, b_p = load(a.run, "power")
    if h_p is None:
        print("No power.csv (48 V bus / battery current) in this recording.")
        return
    p = num(b_p)
    for k in ("bus_48v_current", "battery_current", "battery_temperature", "battery_voltage"):
        v = np.abs(p[:, h_p.index(k)])
        v = v[~np.isnan(v)]
        print("%-20s %s" % (k, "max %.1f  p95 %.1f  mean %.1f" % (v.max(), np.percentile(v, 95), v.mean()) if len(v) else "not sent by the bus"))
    bus = p[:, h_p.index("bus_48v_current")]
    ok = ~np.isnan(bus)
    if ok.sum() > 50:
        s = np.interp(p[ok, 0], te, np.abs(eff[:, 1:]).sum(1))
        if np.std(s) > 1e-6 and np.std(bus[ok]) > 1e-6:
            k, c = np.polyfit(s, np.abs(bus[ok]), 1)
            print("bus current against summed |joint torque|: %.3f A per N m + %.1f A, correlation %.2f" % (k, c, np.corrcoef(s, np.abs(bus[ok]))[0, 1]))


if __name__ == "__main__":
    main()
