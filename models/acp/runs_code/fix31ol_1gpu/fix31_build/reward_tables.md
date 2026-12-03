**Per-event net reward (tracker, per crossing, stance 0.6 s before lift-off, lambda 2, strike = 0.1 s full face force):**

| lift-off | OLD D 15 cm: step-over = top | OLD strike | NEW: clean step-over | stable top | edge top | strike |
|---|---|---|---|---|---|---|
| 1 cm | -57.1 | -76.7 | -2.9 | -14.9 | -18.9 | -34.5 |
| 2 cm | -48.9 | -68.5 | 14.0 | 2.0 | -2.0 | -17.6 |
| 3 cm | -41.4 | -61.0 | 20.0 | 8.0 | 4.0 | -17.6 |
| 5 cm | -28.1 | -47.7 | 19.6 | 7.6 | 3.6 | -17.6 |
| 10 cm | -2.5 | -25.1 | 18.4 | 6.4 | 2.4 | -17.6 |
| 15 cm | 8.0 | -17.6 | 17.3 | 5.3 | 1.3 | -17.6 |
| 25 cm | 8.0 | -17.6 | 15.1 | 3.1 | -0.9 | -17.6 |

Order clean step-over > stable top > edge top > strike holds at every lift-off distance; closest-but-outside-2 cm pays most.
Stairs up per landing, no mask, D 2 cm, reshaped lift-off, stair_land 8 (0 below 80 % support): full support toe 3 cm +14.0, toe 2.5 cm
+11.0; heel overhang toe 10 cm (68 %) +4.4, toe 15 cm (45 %) +3.3; toe 1.5 cm (inside 2 cm) +3.8. Old (D 15 cm, no stair_land) full support
-47.1 vs overhang toe 15 cm 0: the sign flipped, full support now wins by 7-11 per landing. Stance-gap rate with stairs included = share of
all crossings with lift-off < 2 cm vs target 0.05: on 24-25 cm treads it may stay above 0.05, so lambda can stay at its 2.0 cap; at D 2 cm
that only charges toes inside 2 cm (88 / s per foot at 0 cm), which is the intended push; logged by the watcher (stance_gap_rate, lambda).
pace_near_obstacle fires on stairs (a riser is always within 1 m): r1 31,000-31,500 stairs_up speed near face 0.40 m/s, 47 % of steps over
0.40. Stairs-up failures are falls (success 0.39, fall 0.45), not timeouts, so the pace term is not what limits climbing; proposal: keep it
on stairs (not changed).

**Reward-hacking table (in progress.log of fix31_1gpu):**
| term | (a) stand / step in place at the obstacle | (b) attempt / climb | how it could be gamed | what blocks it |
|---|---|---|---|---|
| step_over +12 | 0 (needs a crossing landing); stall / in_place -50 / s | +12 per clean step-over | back-and-forth over one beam; giant step to land past; step onto top then off | progress latch on waypoint distance (zones `pay_ = ... dist < sod_ - SO_DMIN`), giant_ in g_bad, ~on_top, a drop is not a crossing |
| top_edge -4 | 0 | -4 per edge top landing | refuse to avoid it | -4 < 0.1 s of stall / in-place (50 / s); step-over pays +12 more |
| TOP_W planner | - | top landings taught at 0.5 / 0.25 | - | strike / toe-on-face / giant stay weight 0 |
| near-face 2 cm + lift-off 2/3/30 | stance free outside 2 cm; stall / in_place -50 / s unchanged | lift-off pays most at 3 cm | creep to 2-3 cm and strike more | face contact 88 / s x lambda, CAP_ON voids lift-off + clearance on toe contact, liftbin hit share watched (WARN > 0.30 at 2-4 cm), strikes/cross rollback rule |
| stair_land up 8 | 0 (latch: only a new, higher tread pays) | +8 per new tread at >= 90 % support | step in place, down-up, skip treads, fall and re-climb | per-episode height latch, one foot per env and step, skipping pays once for two treads, a fall ends the episode (critic value ~53 >> 8) |

