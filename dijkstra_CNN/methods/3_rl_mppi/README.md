# Method 3 — Reinforcement learning + MPPI

**Idea.** A policy trained by reinforcement learning in a MuJoCo copy of the arena decides go / stop / reverse
and proposes the steering; MPPI turns it into a safe arc and Dijkstra is the fallback.

- **Simulator** (`../../../rl/nav/`, needs the team's `sim/` from the `yolo` branch): the car sees 15 obstacle
  distances from the map plus sonar, obstacle memory and odometry, never pixels — so the same inputs exist on
  the car (built from `seg_r2` + Dijkstra's grid in `rl_driver.py`).
- **Training:** double dueling DQN, 3-step returns, random arenas with up to 4 extra obstacles, random start
  direction, map noise and servo delay. Reward: progress, new ground, reaching the line; penalties for
  collisions, time, steering jerk and passing close to people.
- **Steering changes** (delta actions, ±6.5° / ±13° per step) instead of absolute angles: no full-lock jumps.
- **Safety shield** (`shield.py`): forward moves blocked when memory or sonar shows something within ~25 cm.
- **Sim-to-real:** fine-tuned with implicit Q-learning on 61,589 real recorded transitions
  (`rl_real_dataset.py`, `rl/nav/iql_finetune.py`).
- **On the car:** a stall breaker hands over to the rule-based recovery after 1 s standing still; the policy may
  only stop or reverse when something is close or the map is blocked.

**Run** (after `../deploy.sh`):

```bash
./run.sh                               # fine-tuned policy; POLICY=rl_policy ./run.sh for the simulator-only one
```

**Results.** Simulator, 200 held-out arenas x 8 conditions: 63% success / 33% collisions (rule-based recovery
28% / 72%); fine-tuned on real data 59% / 37%. Real arena: 2 of 12 runs crossed (17%), median 68 s — it reached
the far end but turned back because the carpet beyond the line is labelled obstacle (fixed in method 4 by the
finish approach).
