"""Pad -> Hiking deploy node over UDP JSON (50 Hz, 127.0.0.1:5690). Runs on the host in sim and on PC2 on the robot.
The node answers each pad with its state line, which the pad prints.

    python3 pad.py [--source gamepad|terminal|script] [--script FILE] [--port 5690]

gamepad, SONIC's layout (gwbc-x2 docs/x2/gamepad_cheatsheet.md; Xbox names, DualSense works via SDL):
  stand: hold L1+L2+R1+R2 ~3 s (rumble), then Y. Drive: hold L2 (deadman); left stick up = forward (0..vmax, forward only),
  turn: left stick sideways, or right stick sideways while R2 is held (then the left stick does not turn; default since 2026-12-06,
  PAD_TURN_STICK=r2); earlier layouts: right stick sideways (2026-12-05; PAD_TURN_STICK=left = left stick sideways, the old layout) (yaw rate +-1.0); no sidestep (user, 2026-11-15: "side walk is not that good yet"); release L2 =
  stop (the policy keeps it standing). Right stick: the sim viewer's camera (orbits the robot, still following it).
  L1 / R1 while driving: vmax -/+ 0.1 m/s (0.1..0.8, starts at 0.5). E-stop: hold A+X and pump both triggers 3 times
  (damps; latched; one long strong buzz, then a light tick every 4 s while latched); clear: release, wait 5 s or more, repeat the
  gesture (two short strong buzzes = cleared; three light ticks = too early, try again), then stand again.
  Quick one-hand e-stop: hold D-pad left, double-tap L2 (within 0.6 s): same buzz and latch; clear with the A+X gesture.
  Recording (robot): D-pad down = off (closes the walk's video, stops the cameras' decoding; said "Recording off"), D-pad up =
  on again (said "Recording on"); the choice survives a restart (flag file log/rec_off).
  Sim only: View / Back held 1 s = reset the robot to the spawn (then stand again).
  Sim viewer cameras (PAD_SIM_CAMS=1, set only by sim/run_sim.sh; off on the robot): L1 tap = next camera, R1 tap = previous
  (tap: pressed alone < 0.25 s, no right-stick movement; an R1 hold still orbits); the speed nudges move to D-pad up / down.
terminal (keys typed into this terminal; deadman always on, sim only): Enter = stand / walk, Up / Down = speed +-0.1 m/s,
  Left / Right = turn +-0.25 rad/s, , / . = sideways +-0.1 m/s, Space = stop, b = damp, e = e-stop on / off, r = reset (sim), q = quit.
script: lines "t_seconds key=value ..." (keys vx vy wz deadman y b estop); values hold until changed; y / b fire once.
Commands are rate-limited (0.5 m/s^2, 2 rad/s^2) and dead-zoned (0.15) as in the plan.
"""
from __future__ import annotations

import argparse
import json
import os
import select
import socket
import sys
import time

DEADZONE, VY_MAX, WZ_MAX = 0.15, 0.3, 1.0
# turn stick (user, 2026-12-05: "using the left stick for both direction and walking forward speed... it is hard to keep it going
# straight"): default "right" = left stick up/down is speed only, right stick sideways is turn (the sim camera then follows the
# robot without the right-stick orbit); PAD_TURN_STICK=left restores the old one-stick layout.
# 2026-12-06 (user: "i still like to have the left stick for direction control as well when i have to hold the robot with the other
# hand ... turns with right stick - only if r2 is also pressed along with the right stick. when r2 is pressed, do not send turn
# commands from left stick. if r2 is not pressed, let the left stick also be used for the turn signals"): default "r2" = R2 held ->
# the right stick sideways turns and the left stick's sideways is ignored; R2 released -> the left stick sideways turns (one-hand).
# Driving (L2 deadman) works with or without R2 in this mode. "right" / "left" keep the earlier fixed layouts.
TURN_STICK = os.environ.get("PAD_TURN_STICK", "r2")
# sim viewer camera presets (user, 2026-12-06: "i can use l1/r1 to go next/previous cam along the way"): sim only, never set on the
# robot. A tap of L1 / R1 counts the hud's "cam" field +1 / -1 (mirror_view.py switches its camera preset); the L1 / R1 speed
# nudges then move to D-pad up / down. A hold of R1 (or a tap with the right stick moved) stays the camera orbit.
SIM_CAMS = os.environ.get("PAD_SIM_CAMS", "0") == "1"
CAM_TAP_S = 0.25
PRESETS = (0.3, 0.5, 0.8)                         # [-1] = top speed
ACC_V, ACC_W = 0.5, 2.0
HZ = 50.0


def dz(v):
    return 0.0 if abs(v) < DEADZONE else (v - DEADZONE * (1 if v > 0 else -1)) / (1 - DEADZONE)


RESET_FLAG = "/tmp/x2_sim_pad_reset.flag"      # touched by the spawn page: the pad then sends a reset as View / Back does
# voice notes (user, 2026-12-08: "audio note for every command that comes from gamepad, other than the two sticks that make it
# walk"): one UDP datagram per note to deploy/acp/robot/x2p_voice.py, which speaks it on the head speaker. Never blocks or raises;
# nothing listening = nothing said. X2P_VOICE=0 turns it off.
VOICE_ON = os.environ.get("X2P_VOICE", "1") != "0"
_VOICE_SOCK = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_VOICE_SOCK.setblocking(False)


def say(text, prio=6):
    if VOICE_ON:
        try:
            _VOICE_SOCK.sendto(json.dumps(dict(text=text, prio=prio)).encode(), ("127.0.0.1", 5695))
        except OSError:
            pass


def limit(cur, tgt, rate, dt):
    return cur + max(-rate * dt, min(rate * dt, tgt - cur))


class Script:
    def __init__(self, path):
        self.rows = []
        for ln in open(path):
            ln = ln.split("#")[0].split()
            if ln:
                self.rows.append((float(ln[0]), dict((kv.split("=") + ["1"])[:2] for kv in ln[1:])))
        self.i, self.t0 = 0, time.monotonic()
        self.cur = dict(vx=0.0, vy=0.0, wz=0.0, deadman=False, estop=False)

    def poll(self, fire):
        t = time.monotonic() - self.t0
        while self.i < len(self.rows) and self.rows[self.i][0] <= t:
            for k, v in self.rows[self.i][1].items():
                if k in ("y", "b", "reset"):
                    fire.add(k)
                elif k in ("deadman", "estop"):
                    self.cur[k] = v in ("1", "true", "on")
                else:
                    self.cur[k] = float(v)
            self.i += 1
        return self.cur

    def done(self):
        return self.i >= len(self.rows) and time.monotonic() - self.t0 > self.rows[-1][0] + 1.0


class Terminal:
    """Raw keys from this terminal (cbreak, no echo)."""

    def __init__(self):
        import termios
        import tty
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        self.cur = dict(vx=0.0, vy=0.0, wz=0.0, deadman=True, estop=False)
        self.quit = False

    def restore(self):
        import termios
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def poll(self, fire):
        c = self.cur
        while select.select([self.fd], [], [], 0)[0]:
            ch = os.read(self.fd, 64).decode(errors="ignore")
            for seq in ("\x1b[A", "\x1b[B", "\x1b[C", "\x1b[D", "\x1bOA", "\x1bOB", "\x1bOC", "\x1bOD"):
                while seq in ch:
                    ch = ch.replace(seq, "", 1)
                    k = seq[-1]
                    if k == "A": c["vx"] = round(min(c["vx"] + 0.1, PRESETS[-1]), 2)
                    elif k == "B": c["vx"] = round(max(c["vx"] - 0.1, 0.0), 2)
                    elif k == "D": c["wz"] = round(min(c["wz"] + 0.25, WZ_MAX), 2)
                    elif k == "C": c["wz"] = round(max(c["wz"] - 0.25, -WZ_MAX), 2)
            for k in ch:
                if k in "\r\n": fire.add("y")
                elif k == "b": fire.add("b")
                elif k == ",": c["vy"] = round(min(c["vy"] + 0.1, VY_MAX), 2)
                elif k == ".": c["vy"] = round(max(c["vy"] - 0.1, -VY_MAX), 2)
                elif k == " ": c.update(vx=0.0, vy=0.0, wz=0.0)
                elif k == "e": c["estop"] = not c["estop"]
                elif k == "r": fire.add("reset")
                elif k == "q": self.quit = True
        return c


class Gamepad:
    """SONIC's X2 pad layout (gwbc-x2 docs/x2/gamepad_cheatsheet.md), without its clips and dances."""
    QUICK_ESTOP_S = 0.6               # quick e-stop: the two L2 taps (with D-pad left held) within this many seconds
    IGNITE_S, ARMED_S = 3.0, 8.0     # as SONIC's start ritual (gwbc-x2 gear_sonic/scripts/pc2_pad_daemon.py)

    def __init__(self):
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        from pygame._sdl2 import controller
        self.pg = pygame
        pygame.init()
        controller.init()
        if controller.get_count() == 0:
            sys.exit("no gamepad found (plug one in, or use --source terminal)")
        self.c = controller.Controller(0)
        print("gamepad:", self.c.name, flush=True)
        self.prev, self.estop, self.estop_t = {}, False, -1e9
        self.vmax, self.hold_t, self.armed_until, self.pumps, self.chord = 0.5, None, 0.0, 0, False
        self.hold_pulses, self.need_release = 0, False
        self.back_t, self.back_fired = None, False

    def rumble(self, lo, hi, ms):
        try:
            self.c.rumble(lo, hi, ms)
        except Exception:
            pass

    def pattern(self, now, pulses):
        """queue rumble pulses [(delay_s, lo, hi, ms), ...] from now; sent by poll() when due (2026-12-04, user: haptic feedback so the
        operator, who may be holding the robot, can feel whether an e-stop / clear took)"""
        q = getattr(self, "rq", None)
        if q is None:
            q = self.rq = []
        q.extend((now + d, lo, hi, ms) for d, lo, hi, ms in pulses)

    def _send_due(self, now):
        q = getattr(self, "rq", None)
        while q and min(q)[0] <= now:
            t, lo, hi, ms = min(q)
            q.remove((t, lo, hi, ms))
            self.rumble(lo, hi, ms)

    ritual = True                    # the start ritual runs here (False when SONIC's pad daemon owns it: ZmqPad)

    def read(self):
        """-> (buttons by name, axis(name) in -1..1, triggers 0..1)."""
        pg, c = self.pg, self.c
        pg.event.pump()
        btn = {k: c.get_button(getattr(pg, "CONTROLLER_BUTTON_" + k))
               for k in ("A", "B", "X", "Y", "BACK", "LEFTSHOULDER", "RIGHTSHOULDER", "DPAD_LEFT", "DPAD_UP", "DPAD_DOWN")}
        return btn, (lambda n: c.get_axis(getattr(pg, "CONTROLLER_AXIS_" + n)) / 32767.0)

    def poll(self, fire):
        now = time.monotonic()
        self._send_due(now)
        if self.estop and now - getattr(self, "estop_remind_t", -1e9) >= 4.0 and now - self.estop_t >= 2.0:
            self.estop_remind_t = now
            self.pattern(now, [(0.0, 0.25, 0.25, 120)])      # latched reminder: a light tick every 4 s while e-stopped
        btn, ax = self.read()
        if btn is None:                  # no fresh pad data: all neutral, no deadman
            return dict(vx=0.0, vy=0.0, wz=0.0, deadman=False, estop=self.estop)
        edge = lambda k: btn[k] and not self.prev.get(k)  # noqa: E731
        l2, r2 = ax("TRIGGERLEFT") > 0.5, ax("TRIGGERRIGHT") > 0.5
        # start ritual, as SONIC's: hold L1+R1+L2+R2 -> one pulse per held second (3); the 3rd = ARMED (8 s window);
        # Y in the window = long strong buzz + start; A / B / X in the window = weak blip, disarmed; early release resets
        if not self.ritual:              # the robot: SONIC's daemon runs the start ritual; we only say that the gesture was seen
            four = btn["LEFTSHOULDER"] and btn["RIGHTSHOULDER"] and l2 and r2
            if four and not getattr(self, "four_said", False):
                say("Start gesture. Keep holding, then press Y.")
            self.four_said = bool(four) or (getattr(self, "four_said", False) and (btn["LEFTSHOULDER"] or btn["RIGHTSHOULDER"] or l2 or r2))
        elif now < self.armed_until:
            if edge("Y"):
                fire.add("y")
                say("Start.")
                self.armed_until = 0.0
                self.rumble(1.0, 1.0, 800)
                self.need_release = True         # a new ritual only after the four are let go (no re-arm while held)
            elif any(edge(k) for k in ("A", "B", "X")):
                self.armed_until = 0.0
                self.rumble(0.3, 0.3, 100)
                print("start ritual: disarmed", flush=True)
                say("Start disarmed.")
        elif btn["LEFTSHOULDER"] and btn["RIGHTSHOULDER"] and l2 and r2 and not self.need_release:
            if self.hold_t is None:
                self.hold_t, self.hold_pulses = now, 0
            el = now - self.hold_t
            if self.hold_pulses < int(el) and self.hold_pulses < self.IGNITE_S:
                self.hold_pulses += 1
                self.rumble(0.6, 0.6, 150)
            if el >= self.IGNITE_S:
                self.armed_until = now + self.ARMED_S
                self.hold_t = None
                print("start ritual armed: press Y", flush=True)
                say("Armed. Press Y to start.")
        elif not (btn["LEFTSHOULDER"] or btn["RIGHTSHOULDER"] or l2 or r2):
            self.hold_t, self.hold_pulses, self.need_release = None, 0, False
        else:
            self.hold_t, self.hold_pulses = None, 0
        # reset (sim only): View / Back held 1 s
        if btn["BACK"]:
            self.back_t = self.back_t or now
            if now - self.back_t >= 1.0 and not self.back_fired:
                fire.add("reset")
                say("Reset to the start.")
                self.back_fired = True
                self.rumble(0.3, 0.3, 200)
        else:
            self.back_t, self.back_fired = None, False
        # e-stop: A+X chord, then pump both triggers (3 pumps); clear = the same gesture 5 s or more later
        if btn["A"] and btn["X"]:
            if not self.chord:
                self.chord, self.pumps = True, 0
            if l2 and r2 and not self.prev.get("both"):
                self.pumps += 1
                if self.pumps == 3:
                    if not self.estop:
                        self.estop, self.estop_t = True, now
                        self.rumble(1.0, 1.0, 600)                       # e-stop: one long strong buzz
                        print("E-STOP", flush=True)
                        say("Emergency stop.", 10)
                    elif now - self.estop_t >= 5.0:
                        self.estop = False
                        self.pattern(now, [(0.0, 1.0, 1.0, 150), (0.3, 1.0, 1.0, 150)])     # cleared: two short strong buzzes
                        print("E-STOP CLEARED", flush=True)
                        say("Emergency stop cleared. Do the start gesture to stand.", 8)
                    else:
                        self.pattern(now, [(0.0, 0.3, 0.3, 80), (0.2, 0.3, 0.3, 80), (0.4, 0.3, 0.3, 80)])  # too early: three light ticks
                        print("E-STOP clear refused: %.1f s since the e-stop, wait 5 s" % (now - self.estop_t), flush=True)
                        say("Too early. Release everything, wait five seconds, then try again.", 8)
        else:
            self.chord = False
        # quick one-hand e-stop (user, 2026-12-05: "left pad button plus l2 double click as an additional e-stop option", so the left
        # hand alone can stop the robot while the right hand holds it; then "why not the d-pad left and l2 double press?" - L1 + L2 was
        # too easy to hit by accident): hold D-pad LEFT, then tap L2 twice within QUICK_ESTOP_S. Sets the e-stop only; clearing stays
        # the A+X gesture. An L2 press that starts while D-pad left is held never drives (no deadman), so the taps cannot move the robot.
        l2_edge = l2 and not self.prev.get("l2")
        if btn.get("DPAD_LEFT") and not r2:
            if l2_edge:
                self.l1_first = True
                if now - getattr(self, "l2_tap_t", -1e9) <= self.QUICK_ESTOP_S and not self.estop:
                    self.estop, self.estop_t = True, now
                    self.rumble(1.0, 1.0, 600)                           # same long strong buzz as the A+X e-stop
                    print("E-STOP (D-pad left + L2 double tap)", flush=True)
                    say("Emergency stop.", 10)
                self.l2_tap_t = now
        else:
            self.l2_tap_t = -1e9
        if not l2:
            self.l1_first = False
        # speed nudges while driving (L1 / R1 alone, deadman held)
        drive = l2 and (TURN_STICK == "r2" or not r2) and not (btn["A"] and btn["X"]) and not getattr(self, "l1_first", False)
        dn, up = ("DPAD_DOWN", "DPAD_UP") if SIM_CAMS else ("LEFTSHOULDER", "RIGHTSHOULDER")
        if drive and btn.get(dn) and not self.prev.get(dn) and not btn.get(up):
            self.vmax = round(max(self.vmax - 0.1, 0.1), 2)
            say("Slower. Speed %.1f." % self.vmax)
        if drive and btn.get(up) and not self.prev.get(up) and not btn.get(dn):
            self.vmax = round(min(self.vmax + 0.1, PRESETS[-1]), 2)
            say("Faster. Speed %.1f." % self.vmax)
        # recording on / off (user, 2026-12-08: "d-pad up to enable recording, d-pad down to disable recording - if the compute is
        # tight"): a flag file the recorder (cam_record.py) reads; not in the sim-camera layout, where the D-pad nudges the speed
        if not SIM_CAMS:
            if btn.get("DPAD_DOWN") and not self.prev.get("DPAD_DOWN") and not btn.get("DPAD_UP"):
                set_recording(False)
            if btn.get("DPAD_UP") and not self.prev.get("DPAD_UP") and not btn.get("DPAD_DOWN"):
                set_recording(True)
        if SIM_CAMS:
            self._cam_taps(btn, now, r2, ax)
        btn["both"] = l2 and r2
        btn["l2"] = l2
        self.prev = btn
        names = dict(A="A", B="B", X="X", Y="Y", BACK="View", LEFTSHOULDER="L1", RIGHTSHOULDER="R1", DPAD_LEFT="Dleft")
        # raw inputs for the viewer's pad HUD (screen axes: x right, y up)
        right_turn = TURN_STICK == "right" or (TURN_STICK == "r2" and r2)
        turn_ax = "RIGHTX" if right_turn else "LEFTX"
        # sim camera (user, 2026-12-05: with turning on the right stick "i dont have any option to set the camera view"): hold R1 and
        # move the right stick = orbit the camera; while R1 is held the right stick does not turn the robot
        cam = not right_turn or bool(btn["RIGHTSHOULDER"])
        if right_turn and btn["RIGHTSHOULDER"]:
            turn_ax = None
        self.hud = dict(lx=round(ax("LEFTX"), 2), ly=round(-ax("LEFTY"), 2), rx=round(ax("RIGHTX"), 2) if cam else 0.0,
                        ry=round(-ax("RIGHTY"), 2) if cam else 0.0, turn=round(-dz(ax(turn_ax)), 2) if turn_ax else 0.0,
                        l2=round(ax("TRIGGERLEFT"), 2), r2=round(ax("TRIGGERRIGHT"), 2),
                        held=[names[k] for k in names if btn[k]], vmax=self.vmax, estop=self.estop,
                        ign="armed" if now < self.armed_until else ("%.1f" % (now - self.hold_t) if self.hold_t else ""))
        if SIM_CAMS:
            self.hud["cam"] = self.cam_n
        return dict(vx=max(0.0, -dz(ax("LEFTY"))) * self.vmax, vy=0.0,           # sidestep off (user, 2026-11-15)
                    wz=(-dz(ax(turn_ax)) * WZ_MAX) if turn_ax else 0.0, deadman=drive and not (btn["LEFTSHOULDER"] and btn["RIGHTSHOULDER"]),
                    estop=self.estop)

    def _cam_taps(self, btn, now, r2, ax):
        """sim only (SIM_CAMS): L1 tap -> cam_n + 1, R1 tap -> cam_n - 1. A tap is the shoulder pressed and released within CAM_TAP_S
        with nothing else of the chords involved (other shoulder, R2, A+X, D-pad left) and, for R1, the right stick left alone."""
        if not hasattr(self, "cam_n"):
            self.cam_n, self.cam_tap = 0, {}
        for k, other, step in (("LEFTSHOULDER", "RIGHTSHOULDER", 1), ("RIGHTSHOULDER", "LEFTSHOULDER", -1)):
            if btn[k] and not self.prev.get(k):
                self.cam_tap[k] = [now, True]
            t0 = self.cam_tap.get(k)
            if t0 is None:
                continue
            if btn[k]:
                if (btn[other] or r2 or (btn["A"] and btn["X"]) or btn.get("DPAD_LEFT") or now - t0[0] > CAM_TAP_S
                        or (k == "RIGHTSHOULDER" and (abs(ax("RIGHTX")) > DEADZONE or abs(ax("RIGHTY")) > DEADZONE))):
                    t0[1] = False
            else:
                if t0[1] and now - t0[0] <= CAM_TAP_S:
                    self.cam_n += step
                self.cam_tap.pop(k)



class ZmqPad(Gamepad):
    """The robot's pad as SONIC's PC2 pad daemon publishes it (ZMQ pad_state on :5569, raw SDL joystick indices; vibration
    requests to its PULL :5570), with our layout and e-stop on top. The daemon keeps the Bluetooth pairing and owns the start
    ritual (it launched us), so the ritual is off here."""
    ritual = False
    AX = dict(LEFTX=0, LEFTY=1, TRIGGERLEFT=2, RIGHTX=3, RIGHTY=4, TRIGGERRIGHT=5)
    BTN = dict(A=0, B=1, X=2, Y=3, LEFTSHOULDER=4, RIGHTSHOULDER=5, BACK=6)

    def __init__(self, host="127.0.0.1", port=5569, rumble_port=5570):
        import zmq
        ctx = zmq.Context.instance()
        self.sub = ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"pad_state")
        self.sub.connect("tcp://%s:%d" % (host, port))
        self.push = ctx.socket(zmq.PUSH)
        self.push.setsockopt(zmq.SNDTIMEO, 0)
        self.push.connect("tcp://%s:%d" % (host, rumble_port))
        self.zmq, self.last, self.last_t = zmq, None, 0.0
        print("pad: SONIC pad daemon at tcp://%s:%d" % (host, port), flush=True)
        self.prev, self.estop, self.estop_t = {}, False, -1e9
        self.vmax, self.hold_t, self.armed_until, self.pumps, self.chord = 0.5, None, 0.0, 0, False
        self.hold_pulses, self.need_release = 0, False
        self.back_t, self.back_fired = None, False

    def rumble(self, lo, hi, ms):
        try:
            self.push.send_string(json.dumps(dict(strength=max(lo, hi), ms=int(ms))))
        except Exception:
            pass

    def read(self):
        try:
            while True:
                parts = self.sub.recv_multipart(self.zmq.NOBLOCK)
                self.last, self.last_t = json.loads(parts[-1]), time.monotonic()
        except self.zmq.Again:
            pass
        if self.last is None or time.monotonic() - self.last_t > 0.5:      # the daemon publishes at >= 5 Hz
            return None, None
        b, a = self.last["buttons"], self.last["axes"]
        btn = {k: (b[i] if i < len(b) else 0) for k, i in self.BTN.items()}
        hats = self.last.get("hats") or []                                # the daemon publishes the D-pad as hat 0 (x, y)
        btn["DPAD_LEFT"] = int(bool(hats) and hats[0][0] < 0)
        btn["DPAD_UP"] = int(bool(hats) and hats[0][1] > 0)                # SDL hat y: +1 = up
        btn["DPAD_DOWN"] = int(bool(hats) and hats[0][1] < 0)

        def ax(n):
            v = a[self.AX[n]] if self.AX[n] < len(a) else 0.0
            return (v + 1.0) / 2.0 if n.startswith("TRIGGER") else v      # triggers rest at -1 on the raw joystick
        return btn, ax


class Burst(Script):
    """SIM EXPERIMENT (user, 2026-11-30: "game pad stick off and on for a short burst to make the robot slow down before the
    obstacles ... don't make it fully stop, just make it slow down"): the script's stick, but each time the ground-truth pelvis
    (bridge ZMQ robot_pose, :5570) first comes within DIST m of a beam (x positions BEAMS), the stick goes to 0 for T s and back.
    The pad's ramp (ACC_V) means the stick passes the walk threshold only near the end of T: a short slow-down, not a stop."""

    def __init__(self, path, dist, T, beams, port=5570):
        super().__init__(path)
        import zmq
        self.s = zmq.Context.instance().socket(zmq.SUB)
        self.s.setsockopt(zmq.CONFLATE, 1); self.s.setsockopt(zmq.SUBSCRIBE, b"robot_pose")
        self.s.connect("tcp://127.0.0.1:%d" % port)
        self.dist, self.T, self.beams, self.done_b, self.until, self.x = dist, T, list(beams), set(), 0.0, None
        self.log = []

    def poll(self, fire):
        cur = dict(super().poll(fire))
        if self.s.poll(0):
            p = json.loads(self.s.recv().split(b" ", 1)[1]); self.x = float(p["pelvis_qpos_wxyz"][0])
        now = time.monotonic()
        if self.x is not None:
            for k, bx in enumerate(self.beams):
                if k not in self.done_b and bx - self.dist <= self.x < bx:
                    self.done_b.add(k); self.until = now + self.T
                    self.log.append("burst at beam %d (pelvis x %.2f, %.2f m before)" % (k + 1, self.x, bx - self.x))
                    print(self.log[-1], flush=True)
        if now < self.until:
            cur["vx"] = 0.0
        return cur

REC_OFF = os.environ.get("X2P_REC_OFF", os.path.expanduser("~/x2-perception/log/rec_off"))


def set_recording(on):
    """D-pad up / down: remove / create the recorder's off flag, and say so"""
    try:
        if on:
            if os.path.exists(REC_OFF):
                os.remove(REC_OFF)
        else:
            os.makedirs(os.path.dirname(REC_OFF), exist_ok=True)
            with open(REC_OFF, "w") as f:
                f.write(time.strftime("%F %T") + " D-pad down\n")
        print("RECORDING %s (D-pad %s)" % (("ON", "up") if on else ("OFF", "down")), flush=True)
        say("Recording on." if on else "Recording off. Video stops.")
    except OSError as e:
        print("recording flag failed: %r" % (e,), flush=True)
        say("Recording switch failed.", 8)


_MODE = dict(prev=None, t_answer=None, lost_said=False)
MODE_TEXT = dict(DAMP="All joints in damping mode.", SAFE="Safe hold.", STAND="Standing.", ASSIST="Standing up.", RAMP="Policy taking over.",
                 IDLE="Idle.", WAIT="Waiting for joint data.")


def mode_note(node_state, estop):
    """say the control node's mode changes (limp, standing, safe hold, ...). Not WALK and not WALK -> STAND: those follow the
    walking sticks / deadman, which the user left out ("other than the two sticks that make it walk")."""
    now = time.monotonic()
    # the node's line is "STATE|hint|cmd ...|pad ..." (2026-12-08 fix: split()[0] gave "DAMP|limp:" and no mode note ever fired)
    m = node_state.replace("|", " ").split()[0] if node_state and node_state[0].isupper() else None
    if m is None or not m.isalpha() or not m.isupper():
        if _MODE["t_answer"] is not None and now - _MODE["t_answer"] > 3.0 and not _MODE["lost_said"]:
            say("No answer from the control node.", 8)
            _MODE["lost_said"] = True
        return
    _MODE["t_answer"], _MODE["lost_said"] = now, False
    prev, _MODE["prev"] = _MODE["prev"], m
    if m == prev or m == "WALK" or (m == "STAND" and prev == "WALK"):
        return
    if m == "STAND" and prev in ("ASSIST", "RAMP", "DAMP"):
        # user 2026-12-08: "one more voice once the model is active - 'perceptive locomotion engaged'": the policy holds the
        # robot on its own (assist ended)
        say("Perceptive locomotion engaged.", 8)
        return
    say(MODE_TEXT.get(m, m.capitalize() + "."), 8 if m == "SAFE" else 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("gamepad", "terminal", "script", "zmq", "burst"), default="gamepad",
                    help="zmq: the robot's pad via SONIC's PC2 pad daemon (it keeps the Bluetooth pairing and the ritual)")
    ap.add_argument("--script")
    ap.add_argument("--burst", default="0.8,1.0", help="burst source: DIST,T (m before a beam, s of stick off)")
    ap.add_argument("--burst-beams", default=",".join("%.1f" % (1.0 + 1.5 * k) for k in range(10)), help="beam x positions (m)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5690)
    a = ap.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    src = (Burst(a.script, *[float(v) for v in a.burst.split(",")], [float(v) for v in a.burst_beams.split(",")]) if a.source == "burst"
           else Script(a.script) if a.source == "script" else Terminal() if a.source == "terminal"
           else ZmqPad() if a.source == "zmq" else Gamepad())
    tty = a.source == "terminal"
    if tty:
        print(" ".join(__doc__.split("terminal (")[1].split("script:")[0].split()))
    ev, out, node_state = {"y": 0, "b": 0, "reset": 0}, dict(vx=0.0, vy=0.0, wz=0.0), "no answer from the deploy node yet"
    t_next, n = time.monotonic(), 0
    try:
        while True:
            fire = set()
            cur = src.poll(fire)
            if os.path.exists(RESET_FLAG):               # the spawn page (deploy/hiking/sim/spawn_page.py) asks for a reset (sim only)
                try: os.remove(RESET_FLAG)
                except OSError: pass
                fire.add("reset")
            if (a.source in ("script", "burst") and src.done()) or getattr(src, "quit", False):
                break
            tgt = dict(vx=cur["vx"], vy=cur["vy"], wz=cur["wz"])
            if not cur["deadman"] or cur["estop"]:
                tgt = dict(vx=0.0, vy=0.0, wz=0.0)
            dt = 1.0 / HZ
            out = dict(vx=limit(out["vx"], tgt["vx"], ACC_V, dt), vy=limit(out["vy"], tgt["vy"], ACC_V, dt),
                       wz=limit(out["wz"], tgt["wz"], ACC_W, dt))
            for k in fire:
                ev[k] += 1
            sock.sendto(json.dumps(dict(out, deadman=bool(cur["deadman"]), estop=bool(cur["estop"]), ev=ev, seq=n,
                                        hud=getattr(src, "hud", "%s target vx %.1f vy %+.1f wz %+.2f" % (a.source, tgt["vx"], tgt["vy"], tgt["wz"])))).encode(),
                        (a.host, a.port))
            try:
                while True:
                    node_state = sock.recv(4096).decode()
            except (BlockingIOError, ConnectionRefusedError):
                pass
            mode_note(node_state, cur["estop"])
            line = "%s | target vx %.1f vy %+.1f wz %+.2f%s" % (node_state.replace("|", "  "), tgt["vx"], tgt["vy"], tgt["wz"],
                                                               " E-STOP" if cur["estop"] else "")
            if tty:
                if n % 5 == 0 or fire:
                    sys.stdout.write("\r\x1b[K" + line[:200])
                    sys.stdout.flush()
            elif fire or n % 50 == 0:
                print("%s %s" % ("".join(sorted(fire)) or "-", line), flush=True)
            n += 1
            t_next += dt
            time.sleep(max(0.0, t_next - time.monotonic()))
    finally:
        if tty:
            src.restore()
            print()


if __name__ == "__main__":
    main()
