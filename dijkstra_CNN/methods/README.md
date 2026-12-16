# The four navigation methods

All four run the same perception and safety layers on the Raspberry Pi 5; they differ in **who decides the
steering**. Each folder has a README (idea, files, how to run, results) and a `run.sh`.

| # | Method | Who steers | Real arena: crossed the line | Median time to line |
|---|---|---|---|---|
| 1 | [Behaviour cloning + Dijkstra](1_bc_dijkstra/) | BC proposes, Dijkstra checks (gate / check / lock) | 8 of 32 (25%) | 55 s |
| 2 | [Behaviour cloning + Dijkstra + MPPI](2_bc_dijkstra_mppi/) | MPPI optimises an arc around BC's proposal on Dijkstra's map | 9 of 29 (31%) | 85 s |
| 3 | [Reinforcement learning + MPPI](3_rl_mppi/) | RL policy (trained in MuJoCo) proposes, MPPI refines | 2 of 12 (17%) | 68 s |
| 4 | [Behaviour cloning + RL + MPPI (final)](4_bc_rl_mppi/) | RL and BC both propose, MPPI blends 50/50, Dijkstra fallback, finish approach | **6 of 10 (60%)** | **58 s** |

Only crossings confirmed by the camera are counted (6 of 25 logged finishes were a hand lifting the car, a card
base or boxes). Methods 1–3 were recorded on 14–16 December 2026 while the code was still changing, and runs
ended whenever they were stopped, so they are a rough baseline; method 4 is a fixed 10-run trial with obstacles
moved between runs and two objects no network was trained on (a mug and a tinted water bottle).

## Shared by all four

- **Perception:** `seg_r2` floor/obstacle network (`models/seg_r2/model.onnx`, trained on the raw 160 x 60 view)
  -> Dijkstra grid, 40 x 32 cells of 5 cm (`dijkstra_planner.py`, `planner_common.py`, `footprint.py`),
  safety box 29 x 21 cm, 12 cm inflation.
- **Safety:** sonar stop at 10 cm and slow-down from 25 cm (`avoid_bridge.py`), the Pico's own forward guard
  (15 cm from the sensor), Pico motor stop if no command for 0.4 s.
- **Finish:** all three downward IR sensors on black for 3 readings in a row -> drive 1 s more and stop.
- **Recording:** `--record ~/car_dataset_raw1` writes frames, `labels.csv`, `decisions.csv` and V/X marks.

## Deploy once (laptop -> Pi)

```bash
cd dijkstra_CNN
./methods/deploy.sh            # copies the driver files and all four methods' models to ~/dijkstra_nav on the Pi
```

Then run one method, for example `./methods/4_bc_rl_mppi/run.sh` (add `--dry-run` for motors off). Open
`http://10.42.0.1:8080` and press **GO**.
