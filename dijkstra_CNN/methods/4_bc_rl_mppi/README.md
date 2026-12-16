# Method 4 (final) — Behaviour cloning + RL + MPPI

**Idea.** Both learned drivers propose, a planner-based optimiser combines them, and Dijkstra stays the safety
net: the floor/obstacle network classifies the image, Dijkstra plans on that map, RL and BC each propose a
move, MPPI blends them into a safe arc, and Dijkstra steers if no arc is safe.

- **RL** (`models/rl_policy_realft`) decides go / stop / reverse and proposes a steering angle.
- **BC** (`models/bc_rl2`) proposes its own angle from the camera image.
- **MPPI** aims for a 50/50 blend (`--bc-weight 0.5`) and samples around RL's, BC's and Dijkstra's angles and
  its last plan; every arc is checked against Dijkstra's map and the sonar.
- **Finish approach** (hand-written rule): when the map is blocked by a straight floor edge across at least 55%
  of the view and the sonar reads 120 cm or more straight ahead, drive straight for 1.5 s so the IR sensors
  can find the line. It needs no position or direction; the run still ends only on the IR sensors.

**Run** (after `../deploy.sh`):

```bash
./run.sh                      # add --dry-run for motors off; --bc-weight 0 = RL only, 1 = BC only
```

**Results (real arena, 16 December 2026, 10 runs).** Obstacles moved between runs; a coffee mug from run 4 and
a tinted water bottle in run 6, neither in any training set.

| Run | Unseen objects | Result | Time to line (s) | Stuck recoveries | Closest sonar, driving forward (cm) |
|---|---|---|---|---|---|
| 1 | none | Crossed | 51 | 1 | 31 |
| 2 | none | Crossed | 141 | 10 | 18 |
| 3 | none | Crossed | 65 | 0 | 19 |
| 4 | mug | Crossed | 42 | 1 | 26 |
| 5 | mug | Crossed | 89 | 4 | 24 |
| 6 | mug, bottle | Not crossed (56 s) | | 5 | 18 |
| 7 | mug | Not crossed (134 s) | | 13 | 19 |
| 8 | mug | Crossed | 22 | 2 | 20 |
| 9 | mug | Not crossed (139 s) | | 10 | 18 |
| 10 | mug | Not crossed (112 s) | | 8 | 19 |

**6 of 10 crossed (60%), median 58 s; no crash seen.** Failures: boxed in by the bottle next to a card and
the side boxes (run 6); wandering the open middle with no sense of where the finish is (runs 7, 9, 10). Ten
runs is a small sample: 6 of 10 is consistent with a true rate of roughly 30–85%.
