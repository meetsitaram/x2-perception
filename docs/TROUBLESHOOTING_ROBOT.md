# Real-robot faults: what went wrong, how it was found, what to check first

Companion of `docs/TROUBLESHOOTING_SIM.md`, for the real X2 (user, 2026-11-29: "that's some serious shit. add that finding to our
troubleshoot docs"). Each entry: symptom, cause, evidence, fix, and the check that would have caught it. Detail and numbers are in
`docs/FINDINGS.md` under the same date.

## 1. The robot goes limp for a second or two, then snaps back to the pose (2026-11-29)

**Symptom.** After the soft stand-up the robot "damped to the floor" while the user held it, then "suddenly jumped to the default
model pose again". Twice in 80 s; the battery was pulled. Ankle speed 11.8 rad/s, tilt 16 deg, knee 92 Nm at the snap.

**Cause.** The computer's time-of-day clock (CLOCK_REALTIME) was stepped BACKWARD by 0.5-2.4 s about every 64 s, and our
50 Hz control loop was timed off that clock.
- Two vendor time services on PC2 fight: `chronyd` (NTP from the internet; 64 s is its poll interval) steps the clock back
  ("System clock was stepped by -1.164268 seconds"), and `phc2sys -s /dev/ptp2 -c CLOCK_REALTIME` (the robot's internal PTP
  time) pulls it forward again ("clockcheck: clock jumped backward"). The robot's internal time runs 1-2 s ahead of internet
  time. It needs an internet connection (the home Wi-Fi has one).
- `hiking_deploy/node.py` made its loop with `self.create_timer(DT, self.step)`. An rclpy timer uses the node's clock, which is
  the system (wall) clock unless told otherwise. A backward step of 2 s makes the next tick 2 s late.
  SONIC's C++ deploy is immune: it uses rclcpp `create_wall_timer`, which runs on the steady clock (checked in
  `x2_deploy_onnx_ref.cpp`, 2026-11-29). The same-looking one-liner is safe in C++ and unsafe in Python.
- The C++ relay (std::chrono::steady_clock, correct) saw no command for 0.2 s and went limp, as designed. When the loop
  resumed it was still in STAND and sent full-stiffness targets at once: the snap.
- The slow-step guard did not help: it needs five slow steps in a row, and a late tick is no step at all.

**Evidence.** Black box `tick.csv`: gaps of 2.37 s and 1.35 s with normal step compute either side. `journalctl` on PC2 at the
same seconds: the chronyd and phc2sys lines above. A plain `vmstat 1` lost the same seconds. Dry run (`--no-publish`, MC holding
the robot) reproduced it: nine stalls in 6.5 min while the node only idled. The runs of 2026-11-20 show the same thing with
steps of 0.2-0.3 s, short enough to go unnoticed (the relay log of that day has five "limp" lines).

**What it was not** (each cost time): the policy or student compute, the black-box writer, the face-screen colouring, memory,
the vendor's atop recorder, the depth camera.

**Fix.**
1. Control timing never uses the wall clock: timers get `clock=rclpy.clock.Clock(clock_type=ClockType.STEADY_TIME)`, sleeps and
   stamps for timing use `time.monotonic()`. The wall clock is only for log file names and message stamps the vendor requires.
2. Once limp, stay limp (user, 2026-11-29: "once limp, we shouldn't do this"): after any limp the node waits for a new start
   sequence and comes back through the soft assist, never straight to full gains.
3. The clock fight itself is the vendor's configuration; not changed by us. Off the internet chronyd has no source (not
   verified).

**Verified (2026-11-29).** Dry run on PC2 with the fix (run_20261129_093534, 112 s): the clock was stepped twice (-1.30 s,
-1.29 s) and the largest control tick gap was 59 ms. Live run (run_20261129_094107, 269 s, 104 s of walking, ended by the
operator's e-stop): largest tick gap 75 ms, no relay limp; the user: "didn't see any drop outs this time. so the time fix is
working perfect". The stay-limp latch was tested in sim (node frozen 1.07 s: limp, and it stays limp); not yet exercised live.

**Checks that would have caught it.**
- Before a live start, run the dry-run mode for 3 minutes and look at `tick.csv`: any gap over 40 ms is a fault to explain.
- `journalctl --since -10min | grep -i "clock\|stepped"` on PC2: any "stepped" or "jumped" line means the clock is not stable.
- `grep -rn "create_timer\|time.time()" deploy/`: every hit must be justified as not being control timing.
- Read `relay.log` after every session: a "limp (stiffness 0)" line is never normal.

## Checklist before any live launch
- [ ] Dry run 3 min: no tick gap over 40 ms; relay log has no "limp" line.
- [ ] No "stepped" / "jumped" clock lines in the last 10 minutes of the journal.
- [ ] The operator knows the stop action and the robot is on the gantry or held.
- [ ] Changes since the last good run are listed (model, mount, scripts) and each was run in sim first.
