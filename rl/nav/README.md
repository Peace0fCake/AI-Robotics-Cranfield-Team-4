# Reinforcement learning in MuJoCo (`rl/nav`)

Trains and evaluates the RL driver used by methods 3 and 4 (`dijkstra_CNN/methods/`). It builds on the team's
arena simulator in the `yolo` branch (`sim/arena.py`, `sim/layout.py`, `sim/randomize.py`, `configs/`,
`assets/`), which this branch does not carry. Get it with:

```bash
git checkout origin/yolo -- sim configs assets
```

| File | What it does |
|---|---|
| `car_env.py` | the environment: car model, 15 distance rays + sonar + memory + odometry, reward |
| `train_dqn.py` | double dueling DQN, 3-step returns, parallel simulators |
| `shield.py`, `ray_memory.py` | safety shield and obstacle memory (same code runs on the car) |
| `baseline.py` | simulated copy of the car's rule-based recovery, for comparison |
| `evaluate.py` | 200 held-out arenas x 8 conditions per controller |
| `iql_finetune.py`, `real_check.py` | offline fine-tuning on real recordings and the held-out real check |
| `watch.py` | live MuJoCo window or videos |

`policies/` holds the two trained policies (`dqn5_delta_shield.pt` = best simulator policy, `iql_delta_realft.pt`
= fine-tuned on real data); the car uses their numpy exports in `dijkstra_CNN/models/rl_policy*`.
`results/compare_final.json` is the final comparison; `videos/` shows the rule-based recovery and the RL policy
on the same 4 arenas.

```bash
python3 -m rl.nav.watch rl/nav/policies/dqn5_delta_shield.pt --mode delta+shield --live --episodes 5
python3 -m rl.nav.evaluate --policy rl=rl/nav/policies/dqn5_delta_shield.pt:delta+shield --out compare.json
```
