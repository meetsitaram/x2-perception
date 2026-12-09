"""x2p_voice: the robot says what just happened, through its own head speaker (user, 2026-12-08: "audio messages using the head
speaker for any state changes - start, e-stop, release, etc"; "audio note for every command that comes from gamepad, other than the
two sticks that make it walk"; "including confirmation like - realsense depth cam detected/connected, or recording started, recording
stopped, etc").

Listens only; it commands nothing and never blocks the control loop:
  * UDP 127.0.0.1:5695, JSON {"text": ..., "prio": 0..10}: notes from pad.py (gamepad commands, deploy-node mode changes)
  * tails the start script's log (ritual_fired.log), the depth publisher's log (depth.log) and the recorder's log (cam_record.log)

Backends:  tts    the robot's own voice: aimdk PlayTts on /aimdk_5Fmsgs/srv/PlayTts (PC3 owns the speaker; tested 2026-12-08:
                  "Started. Walking enabled." came out in clear English)
           print  print only (desktop tests, log replays)
           gtts   desktop gamepad sim: gTTS clips cached in ~/.cache/x2p_voice, played with paplay

    python3 x2p_voice.py --backend tts --log-dir ~/x2-perception/log --hello "Voice on."
    python3 x2p_voice.py --backend print --replay DIR        # speak a recorded log folder's events (ritual/depth/rec logs), no waits
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time

PORT = 5695
SAFETY, WARN, INFO = 10, 8, 6

# (regex on one log line, text, priority); first match wins; None text = ignore
RITUAL = [
    (r"RITUAL START \(DRY RUN", "Dry run starting.", INFO),
    (r"RITUAL START", "Starting.", INFO),
    (r"GATE FAILED", "Start refused. Checks failed. Look at the depth camera.", WARN),
    (r"GATE PASSED", "Checks passed.", INFO),
    (r"MC stopped", "Robot controller handed over.", INFO),
    (r"LIVE: node started", "Started.", INFO),                 # the mode notes follow: damp, standing up, engaged
    (r"RE-START", "Restart. Standing up.", INFO),
    (r"DRY RUN: MC left running", "Dry run. Watching only.", INFO),
    (r"d435_pub exited", "Depth camera lost. Restarting it.", WARN),
    (r"x2p_deploy: EXITED", "Control node stopped.", WARN),
    (r"x2p_rec: EXITED", "Recorder stopped.", INFO),
    (r"x2p_pad: EXITED", "Gamepad bridge stopped.", WARN),
    (r"x2p_relay: EXITED", "Command relay stopped.", WARN),
    (r"x2p_depth: EXITED", "Depth publisher stopped.", WARN),
    (r"x2p_rec: STARTED", "Recorder on.", INFO),
    (r"ended \(start refused\)", None, 0),
]
DEPTH = [
    (r"-> /x2_acp/\w+ .*\(capture attempt", "Depth camera connected.", INFO),
    (r"capture stalled", "Depth camera stalled.", WARN),
    (r"never streamed", "Depth camera not streaming.", WARN),
    (r"Cannot open device", "Depth camera not found.", WARN),
]
REC = [
    (r"^segment \d+ -> ", "Recording started.", INFO),
    (r"^segment \d+ closed", "Recording saved.", INFO),
    (r"^recording OFF at start", "Recording is off. D-pad up turns it on.", WARN),
]
LOGS = (("ritual_fired.log", RITUAL), ("depth.log", DEPTH), ("cam_record.log", REC))
# the same text again within this many seconds is dropped (the depth publisher retries every few seconds; one walk closes
# two segment files)
REPEAT_S = {"Depth camera not found.": 30.0, "Depth camera lost. Restarting it.": 20.0, "Recording saved.": 3.0}
REPEAT_DEFAULT_S = 2.0
SAY_S_PER_WORD, SAY_GAP_S = 0.45, 0.7     # robot TTS pace + pause between notes
STALE_S = 8.0                              # an info note still queued after this long is dropped (start bursts); warnings are kept


class Speaker:
    def __init__(self, backend):
        self.backend, self.last = backend, {}
        self.q, self.cv = [], threading.Condition()
        if backend == "tts":
            import rclpy
            from aimdk_msgs.srv import PlayTts
            rclpy.init()
            self.rclpy, self.PlayTts = rclpy, PlayTts
            self.node = rclpy.create_node("x2p_voice")
            self.cli = self.node.create_client(PlayTts, "/aimdk_5Fmsgs/srv/PlayTts")
            threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text, prio=INFO):
        now = time.monotonic()
        if now - self.last.get(text, -1e9) < REPEAT_S.get(text, REPEAT_DEFAULT_S):
            return
        self.last[text] = now
        print("%s say [%d] %s" % (time.strftime("%H:%M:%S"), prio, text), flush=True)
        with self.cv:
            if prio >= SAFETY:
                self.q.clear()                      # an e-stop is said now, not after a queue of older notes
            self.q.append((text, prio, now))
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                while not self.q:
                    self.cv.wait()
                text, prio, t_in = self.q.pop(0)
            if prio < WARN and time.monotonic() - t_in > STALE_S:
                print("  dropped (stale): %s" % text, flush=True)
                continue
            try:
                self._play(text, prio)
            except Exception as e:                  # a speaker fault must never take the voice process down
                print("speak failed: %r" % (e,), flush=True)

    def _play(self, text, prio):
        if self.backend == "tts":
            r = self.PlayTts.Request()
            r.header.header.stamp = self.node.get_clock().now().to_msg()
            r.tts_req.text = text
            # 2026-12-08 first robot test: only the e-stop (priority 10, interrupting) was heard; the priority-6 notes were
            # accepted but not heard. Every note now goes at SYSTEM_L7 or above and interrupts (notes are short and spaced).
            r.tts_req.priority_level.value = max(prio, 7)
            r.tts_req.domain = "x2p"
            r.tts_req.trace_id = "x2p_%d" % int(time.time() * 1000)
            r.tts_req.is_interrupted = True
            if not self.cli.wait_for_service(timeout_sec=5.0):    # at start the service may not be discovered yet
                print("  TTS service not found: %s" % text, flush=True)
                return
            f = self.cli.call_async(r)
            f.add_done_callback(lambda f_, t=text: print("  tts %s: %s" % (
                "ok" if f_.result() is not None and f_.result().tts_resp.is_success else "FAILED",
                (f_.result().tts_resp.error_message if f_.result() is not None else f_.exception()) or t), flush=True))
            # every note interrupts (see above), so wait until this one is said before sending the next. 2026-12-08 robot test:
            # 0.12 s/word cut notes off ("a lot of voices overlap and replace the others"); the robot speaks ~0.4 s/word.
            time.sleep(SAY_S_PER_WORD * len(text.split()) + SAY_GAP_S)
        elif self.backend == "gtts":
            d = os.path.expanduser("~/.cache/x2p_voice")
            os.makedirs(d, exist_ok=True)
            f = os.path.join(d, re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:80] + ".mp3")
            if not os.path.exists(f):
                subprocess.run(["gtts-cli", text, "--lang", "en", "--tld", "us", "-o", f], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", f])


def match(rules, line):
    for rx, text, prio in rules:
        if re.search(rx, line):
            return text, prio
    return None, 0


class Tail:
    """follows a log from its current end (lines written before the start are not said); survives truncation and late creation"""

    def __init__(self, path, rules, from_start=False):
        self.path, self.rules, self.buf = path, rules, b""
        # an existing log: from its end; a log that does not exist yet: from its first line once it appears
        self.pos = 0 if from_start or not os.path.exists(path) else os.path.getsize(path)

    def poll(self, say):
        try:
            size = os.path.getsize(self.path)
        except OSError:
            return
        if size < self.pos:                         # truncated or replaced: read the new file from its start
            self.pos, self.buf = 0, b""
        if size == self.pos:
            return
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read(size - self.pos)
        self.pos = size
        self.buf += data
        *lines, self.buf = self.buf.split(b"\n")
        for raw in lines:
            line = raw.decode("utf-8", "replace").split("\r")[-1]
            if "RTPS_" in line or "[Warning]" in line:
                continue
            text, prio = match(self.rules, line)
            if text:
                say(text, prio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("tts", "print", "gtts"), default="tts")
    ap.add_argument("--log-dir", default=os.path.expanduser("~/x2-perception/log"))
    ap.add_argument("--hello", default="", help="said once at start (the start script passes 'Voice on.')")
    ap.add_argument("--replay", help="say the events in a recorded log folder from the start, then exit (tests)")
    a = ap.parse_args()
    sp = Speaker(a.backend)
    if a.replay:
        for name, rules in LOGS:
            p = os.path.join(a.replay, name)
            if os.path.exists(p):
                print("== %s" % name, flush=True)
                sp.last.clear()
                Tail(p, rules, from_start=True).poll(lambda t, p_: print("   %s [%d]" % (t, p_)))
        return
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", PORT))
    sock.settimeout(0.2)
    tails = [Tail(os.path.join(a.log_dir, n), r) for n, r in LOGS]
    print("x2p_voice: backend %s, UDP 127.0.0.1:%d, logs in %s" % (a.backend, PORT, a.log_dir), flush=True)
    if a.hello:
        sp.say(a.hello)
    while True:
        try:
            msg = json.loads(sock.recv(2048).decode())
            if msg.get("text"):
                sp.say(str(msg["text"])[:200], int(msg.get("prio", INFO)))
        except socket.timeout:
            pass
        except (ValueError, OSError):
            pass
        for t in tails:
            t.poll(sp.say)


if __name__ == "__main__":
    sys.exit(main())
