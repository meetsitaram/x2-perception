# Gantry chain pull on the NIST course (2026-12-09, competition morning)

User at the venue, with photos: the safety gantry is a trolley on an overhead beam along the course with a heavy chain, a
spring and a strap to the robot's back; "it could give us strong pull to the center".

## Sim test

`eval/harness.py` with `EVAL_TETHER` (off by default): a force on the robot's upper back (torso_link, (-0.10, 0, 0.30) m):
horizontal pull towards the trolley (k N/m x horizontal distance, capped), plus a downward load (the chain weight carried).
The trolley stays on the course centre line (y = 1.2 m, the door's line) and follows the robot along x (lag 0 or 1 s).
Model `nist_challenge` (38k pair), perfect maps, NIST course `ours_v4`, randomised protocol, seeds 2000-2029 (30 runs each).

| Scenario | Sideways pull applied (mean / p95 / max) | Down | Success |
|---|---|---|---|
| no chain | - | - | **30 / 30** |
| weight only | 0 | 30 N | 28 / 30 |
| weight only | 0 | 60 N | 27 / 30 |
| k 20 N/m, cap 30 N | 8.7 / 14.4 / 20 N | 30 N | 24 / 30 |
| k 30 N/m, cap 40 N | 11.8 / 19.7 / 28 N | 30 N | 24 / 30 |
| k 50 N/m, cap 60 N | 16.3 / 29.3 / 54 N | 30 N | **2 / 30** |
| k 50 N/m, trolley 1 s behind | 18.3 / 29.4 / 54 N | 30 N | 1 / 30 |
| k 100 N/m, cap 100 N | 25.7 / 41.1 / 70 N | 40 N | 0 / 30 |

Where it fails: the stations farthest from the centre line: the button area right of the door (y 0.42, 0.8 m off centre:
most k 50 falls), past the back 4x4 (y 1.83), the ramps' front side (y 0.6-0.7), the stairs (y 0.46).

## Verdict

The model was trained with short shoves only (0.2-0.6 m/s velocity kicks every 5-10 s), never a steady pull. A steady
**sideways pull of ~15 N or more (a taut strap 0.6-0.8 m off the robot) makes it fall in most runs**; ~10 N costs about
one run in five; the chain's weight straight down is mostly fine (27-28 / 30 at 30-60 N).

## What to do at the venue

- Keep the strap / chain **slack at every station**: the stairs, the button areas and the ramps' front are 0.7-0.8 m off the
  centre line. With the trolley on the centre line and the back attachment about 1.5 m below the beam, the chain + strap must
  be at least ~0.25 m longer than the straight drop (sqrt(1.5^2 + 0.8^2) = 1.70 m) so it never goes taut sideways.
- Ask the gantry operator to keep the trolley **above the robot**, not ahead or behind (a 1 s lag with a taut strap: 1 / 30).
- If the strap must be short, measure the real pull: a luggage scale on the strap with the robot standing 0.8 m off centre.
  Under ~10 N is what the sim tolerates.
- No retraining is possible before the run (it needs the GPU nodes and hours of training); steady-pull training is the fix
  for later.
