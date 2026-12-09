# Everything in flight (coordinator keeps this current at every refresh). Updated 2026-12-07 16:05 PT

## User's priorities (2026-12-07 17:55 PT)
1. Refusals / stalls (no back-stepping to recover): descent stall cost running (#4); nosed-stairs top-landing stall seen in the route check too
2. In-place turns on wedges (B2 falls/stalls)
3. 4x4 crossings still bump the beam (face-line, parked)
4. Stair alignment (stronger version = TODO)

## Training
| # | What | Where | State | Next result |
|---|---|---|---|---|
| 1 | Main run P2w2: P2b (phase 2 + stair alignment) + fair wedge share, from P2b 38,750 | acp8 (8 GPU) | map build done 16:15, Warp start; training imminent | first pair 39,000 ~17:15, then evals |
| 2 | Student S5 for P2b 38,500 | trained 18:20 (val track 1.48 cm vs S4 1.53) | robot-mode NIST 150 gate on desktop now; bundle -> gamepad sim; user drives before robot |
| 3 | Stair-start evals P2b 38,500 / P2 38,250 | DONE | near-rail refusal unchanged in all; NIST stairs falls P2b 9 / P2 4 / D 1 |

## Building / checking (no GPU training yet)
| # | What | State | Next |
|---|---|---|---|
| 4 | Descent support + stall costs: slab19SD_1gpu | acp2, launched 17:29 PT from P2b 38,750 (P2w2 flags + SD), END 40,500; map build 24 min then in-run smoke (~18:30) | pairs scored vs P2w2 (stair starts, NIST); item-6 check running |
| 5 | Walls/fences experiment slab19WALL (wall label/mask in maps, margin feet/pelvis/arms, arm force, launch gate) | built + tested; launching on node acp (free after S5) from P2b 38,750 with P2w2 flags | pass bar: 0/150 wall contacts, no stairs/slab regression |
| 6 | Real vs sim depth at the descent stalls (X30) | DONE: depth is not the cause; the hold is planner/tracker given proprio + goal | next: replay with varied proprio/goal (proposed) |
| 7 | Evals of P2b 38,500 / P2 38,250 (done: 126 / 106 of 150) + 306-route extended_v5 check (ETA ~16:20) + wedge panel + broad + P2 37,500 | node acp CPU | stair-start eval for P2b stopped to free the GPU for S5 (rerun later, ~45 min GPU) |
| 8 | Wall-contact rule: the two detectors disagree | eval agent | fix, then real wall numbers |
| 11 | Stair alignment in training (P2b) | acp8 | yaw err to desired ~22 deg, lateral ~12.5 cm, flat 38,250-38,795 (no visible effect yet); NIST gain is real (126) | watch in P2w2 |
| 10 | Planner-to-cleaner gap (phase 2, inside the main run) | acp8 | p90 5.6 cm overall at 38,795 (9 at start, flat since ~37,500); NIST stairs 3.0, 4x4s 10.8 | curve continues in P2w2 (eval/out/slab19P2b/p2_curve.png) |
| 9 | route_seen_maps cache | DONE: byte-identical, load 0.4 s vs 24 min; staged in dev/slab19P2r, cache file on the node | proven at the next restart ("cache hit" line) |

| 12 | Renders: P2b 38,500 slab falls (2) + extended_v5 route failures (18) | eval agents | sheets + mp4s for the user's review |

| 14 | Descent slips: cleaner on vs off (S4+36,000 robot mode; the robot runs raw) | eval agent, CPU | verdict + table + render |

| 15 | NIST harness bug: some vary/pad trials identical (D36000 13 dupes; P2w2 4x4 x3) | eval agent | cause + count + fix |
| 16 | New CPU node acpc (16 cores; shared FS linked) | env ready 18:55 | padall (all gamepad-driven) NIST 50: P2b, P2w2, D36000, M355, S4 robot, S5 robot |

## Later (USER_TODO)
- Stronger stair-alignment experiment (W x3.5, stairs ~40 % incl. stair-start routes)

## Waiting on the user
- Cleaner on the robot: the deploy node runs the RAW planner (foothold_clean is only in training labels and the sim scorer). Port it into the deploy node for demo day (test in the gamepad sim first)?
- Run s3_v2 23,000 on NIST r3 for its Hugging Face card?
- Student wall check (planner 10 cm sampling vs student smoothing)?
- B1 drift check (P2b vs P2 38,250 vs D 36,000)?

## Done today (for reference)
Robot logs pulled; slip = foot slid off the nose (X27); stair-start routes built (X29); student wall map (X28); P2b 38,500 = best NIST of the line (126/150); D's run had wedge weights at 0 (fixed in P2w2); 68 GB + 482 files cleaned (no further deletions).
