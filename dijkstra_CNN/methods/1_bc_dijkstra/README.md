# Method 1 — Behaviour cloning + Dijkstra

**Idea.** A behaviour-cloning network learns to steer from Hriday's manual driving; Dijkstra, running on the
floor/obstacle map, is the safety layer that checks or overrides it.

- **Behaviour cloning** (`models/bc_rl2`, MobileNetV2 trunk on the raw view): outputs left / straight / right +
  blocked. Trained with `training/train.py`; `bc_rl2` adds two self-learning rounds where V/X marks, stuck
  penalties and reaching the line weight the frames (`training/reward_scoring.py`). Held-out steering accuracy
  73%, blocked recall 80%.
- **Dijkstra** (`dijkstra_planner.py`): least-cost path over the 5 cm grid to the best reachable frontier;
  A* was dropped because there is no fixed goal cell.
- **Fusion** (`hybrid.py`, `--fusion`):
  - `gate` — BC picks the direction, Dijkstra vetoes it when that way is not reachable;
  - `check` — BC steers when Dijkstra finds its direction safe, otherwise Dijkstra's own path;
  - `lock` — BC chooses which of Dijkstra's left / straight / right paths to lock onto (at least 45 cm long),
    held for 1.8 s or until blocked.

**Run** (after `../deploy.sh`):

```bash
FUSION=gate ./run.sh          # or FUSION=check / FUSION=lock; add --dry-run for motors off
```

**Results (real arena).** 8 of 32 runs crossed the line (25%), median 55 s to the line. Main failures: circling
in open floor (Dijkstra re-picks its goal every frame, so the path switches sides), and false "blocked" near the
far end.
