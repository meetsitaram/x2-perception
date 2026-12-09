"""PC2: the D435's depth (waist mount since 2026-11-27, chest before) as ACP's depth student expects it, on /x2_acp/depth (sensor_msgs/Image 32FC1, 80 x 45
z-depth in metres, 0 = no return). librealsense fails on PC2's kernel, so the depth comes straight from V4L2 (v4l2-ctl,
Z16 in millimetres), the same way deploy/hiking/tools/d435_live.py streams it.

    python3 d435_pub.py [--dev /dev/video11] [--size 480x270] [--fps 30] [--topic /x2_acp/depth]

Resampling: the value at each of the 80 x 45 pixel centres (the student was trained on rays through pixel centres, with
holes kept as holes; no filling). A stall (no frame for 0.5 s) reopens the capture in this process at once; exits only if the
camera does not come back within ~10 s, so the launch script's check sees it.
"""
from __future__ import annotations

import argparse
import os
import select
import subprocess
import sys
import tempfile
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

W_OUT, H_OUT = 80, 45


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="/dev/video11")
    ap.add_argument("--size", default="480x270")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--topic", default="/x2_acp/depth")
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.split("x"))
    iu = ((np.arange(W_OUT) + 0.5) * W / W_OUT).astype(int)
    iv = ((np.arange(H_OUT) + 0.5) * H / H_OUT).astype(int)
    rclpy.init()
    node = Node("x2_acp_d435")
    pub = node.create_publisher(Image, a.topic, qos_profile_sensor_data)
    tmp = tempfile.mkdtemp()

    def open_capture(tries, wait_first_s, gap_s, why):
        """start v4l2-ctl into a fresh fifo; -> (proc, fd, attempt) once the first bytes arrive, or (None, None, n).
        The camera may not be ready just after boot (2026-11-19: v4l2-ctl died at once and a blocking open waited forever):
        the fifo is opened without blocking and every try is bounded."""
        for attempt in range(1, tries + 1):
            fifo = os.path.join(tmp, "z16_%d_%d" % (int(time.monotonic() * 1e3), attempt))   # fresh fifo: a dead writer leaves EOF
            os.mkfifo(fifo)
            fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
            cmd = ["v4l2-ctl", "-d", a.dev, "--set-fmt-video=width=%d,height=%d,pixelformat=Z16 " % (W, H),
                   "--set-parm=%d" % a.fps, "--stream-mmap", "--stream-to=%s" % fifo]
            # v4l2-ctl prints ~41 bytes/s of progress ("<<<... 30.00 fps") to stderr. It used to go to a pipe nobody read:
            # the 64 KiB pipe filled after 65536 / 41 = ~1600 s, v4l2-ctl blocked on the write and the depth stream stopped
            # every ~26.7 min (2026-12-08: 1601 s between stalls, no USB error; over half of all past restarts). It now goes
            # to a file, read only when an attempt fails; the file is replaced at every (re)open.
            errf = os.path.join(tmp, "v4l2ctl_stderr.txt")
            with open(errf, "wb") as ef:
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=ef)
            t_try = time.monotonic()
            while proc.poll() is None and time.monotonic() - t_try < wait_first_s and not select.select([fd], [], [], 0.05)[0]:
                pass
            if proc.poll() is None and select.select([fd], [], [], 0)[0]:
                os.unlink(fifo)
                node.get_logger().info("%s %dx%d @ %d fps -> %s %dx%d (capture attempt %d%s, %.2f s)" % (
                    a.dev, W, H, a.fps, a.topic, W_OUT, H_OUT, attempt, why, time.monotonic() - t_try))
                return proc, fd, attempt
            err = open(errf, "rb").read()[-400:].decode(errors="replace").strip()[-200:] if proc.poll() is not None else \
                "no frames in %.1f s" % wait_first_s
            node.get_logger().warning("capture attempt %d failed (%s); retrying in %.1f s" % (attempt, err, gap_s))
            stop(proc)
            os.close(fd)
            os.unlink(fifo)
            time.sleep(gap_s)
        return None, None, tries

    def stop(proc):
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:            # stuck in the driver: do not wait for it
                proc.kill()

    cap, fd, attempt = open_capture(10, 5.0, 2.0, "")
    if cap is None:
        node.get_logger().error("%s never streamed: exiting" % a.dev)
        rclpy.try_shutdown()
        sys.exit(1)
    # 2026-12-08 stairs session: 7 stalls, each ~3.3 s blind (1 s to notice, the process exited, the start script waited 2 s,
    # Python + ROS restarted). Now: a stall is noticed after STALL_S and only the capture is reopened, at once, in this process
    # (user: "fix that to get faster recovery"). Logged gaps across all robot logs: 0.3-0.5 s blips 3 (recover by themselves),
    # 0.5-1 s 0, 1-2 s 1, > 2 s 12 (never recover): 0.5 s catches every real stall and almost no blips.
    STALL_S = float(os.environ.get("X2P_D435_STALL_S", "0.5"))
    nbytes, n, t0 = W * H * 2, 0, time.monotonic()
    f = os.fdopen(fd, "rb", buffering=0)
    os.set_blocking(fd, True)
    buf = bytearray()
    try:
        while rclpy.ok():
            r, _, _ = select.select([f], [], [], STALL_S)
            chunk = f.read(nbytes - len(buf)) if r else None
            if not chunk:
                t_gap = time.monotonic()
                node.get_logger().error("no depth for %.1f s (capture %s); reopening" % (
                    STALL_S, "exited" if cap.poll() is not None else "stalled" if not r else "ended"))
                stop(cap)
                f.close()
                buf = bytearray()
                cap, fd, attempt = open_capture(30, 1.5, 0.3, ", reopened")      # ~10 s of quick tries, then exit
                if cap is None:
                    node.get_logger().error("%s did not come back: exiting" % a.dev)
                    break
                node.get_logger().info("depth back after %.2f s" % (time.monotonic() - t_gap))
                f = os.fdopen(fd, "rb", buffering=0)
                os.set_blocking(fd, True)
                continue
            buf += chunk
            if len(buf) < nbytes:
                continue
            z = np.frombuffer(bytes(buf), np.uint16).reshape(H, W)[iv][:, iu].astype(np.float32) * 1e-3
            buf = bytearray()
            img = Image(height=H_OUT, width=W_OUT, encoding="32FC1", is_bigendian=0, step=4 * W_OUT, data=z.tobytes())
            img.header.stamp = node.get_clock().now().to_msg()
            img.header.frame_id = "depth_cam"
            pub.publish(img)
            n += 1
            if time.monotonic() - t0 > 5.0:
                node.get_logger().info("%.1f Hz, valid %.0f%%" % (n / (time.monotonic() - t0), 100 * float((z > 0).mean())))
                n, t0 = 0, time.monotonic()
    finally:
        stop(cap)
        rclpy.try_shutdown()
    sys.exit(1)


if __name__ == "__main__":
    main()
