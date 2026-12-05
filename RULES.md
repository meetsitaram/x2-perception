# RULES: read before doing anything in this repo

Loaded into every session and subagent through the `@RULES.md` import in the root `CLAUDE.md` (Claude Code loads CLAUDE.md and its
imports at launch and re-reads them after compaction). Keep this file short: under 60 lines. It is context, not enforcement:
hooks and deny rules in `.claude/settings.json` are what block an action.

These are the user's safety and data rules that must hold even if nothing else is read. The history and the user's words are in
`agentic/docs/USER_RULES.md`.

1. **The real robot is moved only by the operator at the robot, with the gamepad.** Never trigger anything from the desktop or
   from an agent that makes the robot move, stand up, stiffen or start a policy: no start file, no start request, no gamepad
   message, no live launch. Do not offer it as an option. (User, 2026-11-29: "never do that.. do not even think about it..
   serious safety hazard".)
2. **On the robot's computers, nothing is started or stopped without the user's word for that action.** Allowed without asking:
   reading and copying files. With the user's word each time: installing files, dry runs that send no joint commands, stopping
   our own sessions.
3. **Once the robot has gone limp it stays limp** until the operator's start sequence; code must never bring it back by itself.
4. **No live launch after a change** to the deploy code until the change has run in sim and in a dry run on the robot.
5. **Control timing never uses the wall clock** (docs/TROUBLESHOOTING_ROBOT.md 1).
6. **During a robot incident:** answer in a few lines first; every statement is read from a log or the code that turn, or is
   marked as a guess.
7. **Never `pkill -f`**; never a second GPU job on a node; never touch the user's local G1 run.
8. **No third-party motion data or its file names in public repos;** commits and pushes only when the user asks.
