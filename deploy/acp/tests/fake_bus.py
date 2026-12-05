"""Test stand-in for the X2 joint bus (no physics): the four JointStateArray groups at 500 Hz in a fixed stand pose, the torso
IMU, and with --mode real motor temperatures (a slow ramp, hottest = left ankle pitch), driver voltage and the power board.
--mode sim sends 0 in the temperature fields and no power board, exactly as the MuJoCo bridge does. For health_dry_run.sh.
"""
import argparse
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from aimdk_msgs.msg import JointState, JointStateArray, PmuState


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--header", required=True, help="a black-box joint_pos.csv: joint names and a pose (row --row)")
    ap.add_argument("--row", type=int, default=3000)
    ap.add_argument("--mode", choices=("sim", "real"), default="sim")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--pitch", default="", help="torso pitch profile 't:deg,t:deg,...' (linear between points; 2026-12-04 assist test)")
    a = ap.parse_args()
    with open(a.header) as f:
        lines = [next(f) for _ in range(a.row + 1)]
    names = lines[0].strip().split(",")[1:]
    pose = dict(zip(names, map(float, lines[-1].strip().split(",")[1:])))
    grp = lambda n: ("waist" if n.startswith("waist") else "head" if n.startswith("head") else
                     "leg" if any(k in n for k in ("hip", "knee", "ankle")) else "arm")
    rclpy.init()
    node = Node("fake_bus")
    pubs = {g: node.create_publisher(JointStateArray, "/aima/hal/joint/%s/state" % g, qos_profile_sensor_data)
            for g in ("leg", "waist", "arm", "head")}
    imu_pub = node.create_publisher(Imu, "/aima/hal/imu/torso/state", qos_profile_sensor_data)
    pmu_pub = node.create_publisher(PmuState, "/aima/hal/pmu/state", qos_profile_sensor_data)
    prof = [tuple(float(v) for v in kv.split(":")) for kv in a.pitch.split(",") if kv.strip()]
    t0, k = time.monotonic(), 0
    while time.monotonic() - t0 < a.seconds:
        t = time.monotonic() - t0
        for g, pub in pubs.items():
            m = JointStateArray()
            for i, n in enumerate(x for x in names if grp(x) == g):
                j = JointState(name=n, position=pose[n], velocity=0.0, effort=float(i))
                if a.mode == "real":
                    j.coil_temp = int(40 + t / 4 + (20 if n == "left_ankle_pitch_joint" else i))
                    j.motor_temp, j.motor_vol = int(35 + t / 8 + i), 48
                m.joints.append(j)
            pub.publish(m)
        imu = Imu()
        imu.orientation.w = 1.0
        if prof:
            import math
            ts = [p[0] for p in prof]
            deg = prof[-1][1] if t >= ts[-1] else next(p0[1] + (p1[1] - p0[1]) * (t - p0[0]) / (p1[0] - p0[0])
                                                       for p0, p1 in zip(prof, prof[1:]) if p0[0] <= t < p1[0]) if t >= ts[0] else prof[0][1]
            h = math.radians(deg) / 2
            imu.orientation.w, imu.orientation.y = math.cos(h), math.sin(h)
        imu_pub.publish(imu)
        if a.mode == "real" and k % 50 == 0:
            pmu_pub.publish(PmuState(bus_48v_current=12.5 + t / 10, battery_current=-13.0, battery_voltage=52.1, battery_temperature=31.0))
        k += 1
        time.sleep(max(0.0, t0 + k * 0.002 - time.monotonic()))


if __name__ == "__main__":
    main()
