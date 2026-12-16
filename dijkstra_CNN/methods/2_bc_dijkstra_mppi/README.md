# Method 2 — Behaviour cloning + Dijkstra + MPPI

**Idea.** Instead of switching between BC and Dijkstra, Model Predictive Path Integral control (`mppi.py`)
optimises one smooth, drivable arc that stays as close to BC's proposal as safety allows.

- Every frame MPPI simulates ~500 short steering plans (1 m ahead, car turning model with servo delay) centred
  on BC's angle, Dijkstra's angle and its own last plan, plus 240 fixed plans covering the whole steering range.
- Each plan is scored on obstacles hit (Dijkstra's inflated map), map cost, progress, a lookahead waypoint on
  Dijkstra's path, distance from BC's angle, steering rate, the sonar as a hard barrier, and floor already in
  the trail (`navigator.py`, a fading 10 cm grid of where the car has been).
- The best plans are averaged into the steering; if that arc would hit something, Dijkstra steers.
- On recorded test frames MPPI found a collision-free plan on every frame where one existed (258 frames,
  against an exhaustive search), at 1.4 ms per frame on the laptop.

**Run** (after `../deploy.sh`):

```bash
./run.sh                      # add --dry-run for motors off
```

**Results (real arena).** 9 of 29 runs crossed (31%), median 85 s. It got stuck against the arena walls in
early versions; the fixes (wait 0.4 s then reverse, turn until there is a way out, longer-view side) are in the
shared recovery code.
