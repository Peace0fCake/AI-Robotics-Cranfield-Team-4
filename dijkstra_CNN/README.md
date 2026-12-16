# Dijkstra + `robot_lab_v5` CNN Path Planning (`dijkstra_CNN`)

> **The four methods tried, how to run each and their results: [`methods/`](methods/README.md).** Final method: behaviour cloning + RL + MPPI, 6 of 10 real runs crossed the line.


Autonomous vision + sonar obstacle avoidance for the **Adeept Smart RC Car Kit** (Raspberry Pi 5 + Camera Module 3 + Raspberry Pi Pico + HC-SR04 servo-mounted ultrasonic sonar + 3 downward IR line sensors).

This folder builds on the `hriday` Dijkstra planner (`dijkstra_planner.py`) and upgrades it to consume **`robot_lab_v5`'s 10-bin obstacle/free-floor CNN** (`models/v5/encoder_heads.onnx` + `encoder_meta.json`, kept completely unmodified) with calibrated physical measurements from `adeept6`, physical gap-width filtering, balanced camera/sonar fusion, smooth stall-free Ackermann steering, and a `STANDBY` live stream (`:8080`).

---

## 1. New Physical Measurements (Measured on `adeept6`)

Early runs suffered from obstacle collisions because assumed dimensions and uncompensated sensor offsets did not match the actual hardware. All physical dimensions were re-measured directly on the robot with a ruler and verified live at a true **50 cm** obstacle distance:

| Parameter | Previous / Assumed | New Measured / Calibrated | Where Applied |
|---|---|---|---|
| **Robot length** | `26.0 cm` | **`26.0 cm`** | `footprint.py` (`ROBOT_LENGTH_CM`) |
| **Robot width** | `17.0 cm` | **`18.0 cm`** (`17 cm` chassis + `1 cm` front-wheel steer swing) | `footprint.py` (`ROBOT_WIDTH_CM`), safety box `29 × 21 cm` |
| **Wheelbase** | `15.0 cm` | **`15.0 cm`** | `dijkstra_planner.py`, `avoid_bridge.py` (`--wheelbase-cm`) |
| **Camera lens height** | `15.0 cm` | **`14.5 cm`** | `footprint.py` (`CAM_HEIGHT_CM`) |
| **Camera FOV & pitch** | `66° × 41°`, `0.0°` | **`64.2° × 38.9°`**, **`0.0°`** (mounted level; the earlier `-2.8°` is no longer used) | `footprint.py`, `avoid_bridge.py` (`--v5-pitch-deg`) |
| **Camera lens → front bumper** | `10.0 cm` (assumed) | **`14.0 cm`** | `planner_common.py`, `avoid_bridge.py` (`--v5-lens-offset-cm 14.0`) |
| **Camera lens → sonar face** | — | **`8.0 cm`** | Hardware layout reference |
| **Sonar face → front bumper** | `0.0 cm` (uncompensated) | **`5.5 cm`** | `avoid_bridge.py` (`--sonar-offset-cm 5.5`) |
| **Sonar height from floor** | — | **`4.5 cm`** (centre of sensor) | Hardware layout reference |
| **Obstacle inflation radius** | `10.0 cm` | **`12.0 cm`** (`9.0 cm` half-width + `3.0 cm` margin per side — keeps `>= 28–30 cm` two-obstacle gaps open & centered) | `dijkstra_planner.py`, `avoid_bridge.py` |
| **Minimum passable gap width** | Not checked | **`24.0 cm`** (`18 cm` robot + `3 cm/side` margin) | `planner_common.py` (`v5_narrow_gap_mask`), `--min-gap-cm 24.0` |
| **Sonar close-stop distance** | `15.0 cm` | **`22.0 cm`** (from front bumper; servo held steady at `0°` during `DRIVE` to prevent `0.2 s` settle dropouts) | `avoid_bridge.py` (`--stop-cm 22.0`, `--slow-cm 45.0`) |

### Live 50 cm Calibration Verification
With an obstacle card placed at an exact **50 cm** from the front bumper:
- **Sonar:** raw reading `~57 cm` − `5.5 cm` bumper offset = **`51.5 cm`**
- **`v5` CNN:** raw reading `62–66 cm` − `14.0 cm` lens-to-bumper offset = **`48–52 cm`** (card sits squarely on the `50 cm` radar grid line)

Both sensors now share the exact same **`0 cm = front bumper`** origin without either sensor overpowering the other.

---

## 2. Issues Identified & Fixes Applied

### A. Measurement & Perception Issues (Why the Robot Previously Hit Obstacles)

1. **Uncompensated sensor-to-bumper offsets:**
   - *Issue:* Neither the `5.5 cm` sonar setback nor the true `14.0 cm` camera-to-bumper distance was properly subtracted, causing both sensors to report obstacles farther away than the physical front bumper.
   - *Fix:* Subtracted `--v5-lens-offset-cm 14.0` in `v5_head_to_grid` and `--sonar-offset-cm 5.5` before `Controller.step` and `DijkstraPlanner`.
2. **Not comparing CNN opening widths and turning corner sweep against robot dimensions:**
   - *Issue:* Earlier planning used a `17 cm` width (`10–12.5 cm` inflation) and did not check whether gaps between two obstacles or between an obstacle and a wall were physically wider than the robot. In addition, when turning `±22°–26°`, the front bumper corners of the `26 cm`-long chassis sweep an extra `~3.1 cm` laterally beyond the straight `9 cm` half-width, causing corner clips.
   - *Fix:*
     - Updated robot width to **`18.0 cm`** and added row-by-row physical gap width filtering (`v5_narrow_gap_mask`) comparing every contiguous open `v5` bin run (`k_bins * bin_scale * (z + 14.0)`) against **`24.0 cm`**, sealing impassable obstacle-to-obstacle and obstacle-to-wall gaps all the way behind the obstacle plane so perspective fan-out never reopens them.
     - Calibrated exact Euclidean inflation to **`12.0 cm`** (`9.0 cm` half-width + `3.0 cm` margin per side) with strong proximity centering (`prox_weight = 6.0`): wider inflation (`14.5 cm` per side = `29 cm` combined) sealed passable `~30 cm` gaps between two cards, whereas `12.0 cm` keeps real gaps open while centering the car down the middle.
3. **Split-bin card misses in the 10-bin CNN:**
   - *Issue:* A narrow card sitting across the boundary of two `v5` bins could produce `p >= 0.50` in one bin and `0.25–0.45` in the adjacent bin, leaving half the card unmarked.
   - *Fix:* Added neighbor-bin hysteresis (`v5_present_mask`, `--v5-thresh 0.50`, `--v5-thresh-adj 0.25` within `±25 cm` of a strong bin) without modifying `robot_lab_v5`.
4. **Camera blind-zone handoff gap (`25–37 cm`) & memory wipe around the bumper:**
   - *Issue:* At `14.5 cm` height and `-2.8°` upward pitch, the camera cannot see floor closer than `~35–37 cm` ahead of the bumper. Previously, `v5` sonar grid injection stopped at `25 cm` (leaving a `25–37 cm` unguarded zone) and blind-spot obstacle memory erased a `40 × 20 cm` box around the start cell, forgetting obstacles sitting next to the left/right front bumper corners.
   - *Fix:* Extended `v5` sonar grid injection to **`36.0 cm`** (strictly inside the camera blind zone; still never overrides the camera at `>= 40 cm`), increased blind-spot memory decay to **`2.0 s`**, and tightened memory start-clearance to a minimal circular radius (`inflate_cm + 2.5 cm`) so obstacles near the side corners stay remembered without trapping the start cell.
5. **Domain mismatch with `seg_final` on white floor:**
   - *Issue:* `models/seg_final` (trained in a different arena) misclassified bright white arena floor as obstacle.
   - *Fix:* Switched the Dijkstra input pipeline to `robot_lab_v5` (`--v5-encoder ~/lab/models/v5`), keeping `robot_lab_v5` completely untouched (`~2.5–4 ms` planning, `15 FPS` on Pi 5).

### B. Steering, Turning & Recovery Issues

1. **Full-lock steering scrub stalls (`±35°`):**
   - *Issue:* Commanding full `±35°` Ackermann lock scrubbed the front tyres and stalled the TT drive motor even on open floor.
   - *Fix:* Capped `--drive-steer-max 26`, `--turn-steer-max 22`, and `--reverse-steer 20`; tuned Pure Pursuit (`--planner-steer-gain 1.25`, adaptive lookahead `26–42 cm` with chord-clearance guard, `--steer-smooth 0.4`); and applied `--turn-boost 6` from `|steer| >= 20°` (`--speed 36`, `--min-speed 33`, `--reverse-speed 38`). Later lowered to `--speed 30 --min-speed 30` for the BC + Dijkstra runs (the car ran over obstacles at 36); reversing stays at 38. If the car stalls at 30, use `--speed 33 --min-speed 33`.
2. **Over-sharp turnarounds & left/right steering oscillation:**
   - *Issue:* When turning around to find the exit or approaching a centered card, the robot snapped sharply or oscillated between passing left and right.
   - *Fix:* Added side-commitment hysteresis (`side_hysteresis = 2.5`), gentler turnaround durations (`--turn-s 0.7`, `--reverse-s 0.75`), and disabled mid-range `INSPECT/BACKOFF` (`--inspect-cm 0`).
3. **Wrong turns during sonar `CHECK` (missed-echo bug):**
   - *Issue:* Angled cards reflect ultrasonic pings away, returning `None`. The original `CHECK` routine substituted `300 cm` for `None` and picked `max()`, repeatedly turning toward angled obstacles.
   - *Fix:* `CHECK` now records only real numeric echoes, compares `np.median`, and only overrides the camera when both sides have real echoes differing by `>= 10 cm` or one side is `< 25 cm`.
4. **Late sonar stop (`15 cm`), servo-twitch sonar dropouts (`--`), & blind forward `TURN`:**
   - *Issue:* `--stop-cm 15` left too little braking margin (bumping down to `5–11 cm`), twitching the sonar servo `0° ↔ ±15°` during `DRIVE` repeatedly triggered the `0.2 s` settle lockout (leaving sonar blind as `--` for 4+ s), `CHECK` sometimes skipped reverse into a close obstacle, `TURN` ignored `v5` blocks, and `DRIVE` waited `6` frames before stopping.
   - *Fix:*
     - Raised **`--stop-cm` to `22.0 cm`** (`--slow-cm 45.0`), held the sonar servo steady at **`0°` during `DRIVE`** for continuous `10 Hz` forward pings (while keeping `±45°` sweeps in `CHECK` and `±30°` aiming in `TURN`), and disabled `skip_reverse` whenever `plan.blocked`.
     - `TURN` now aborts immediately if `v5+Dijkstra` reports a close block (`d <= 25 cm` for 2 frames), even when sonar misses an echo.
     - Added a **`0.35 s` post-`TURN` `SETTLE` pause** (`--turn-settle-s 0.35`, `v=0`, steering & sonar centered) so the camera captures a blur-free frame and the sonar gets a fresh centered ping before deciding whether to `DRIVE` or escape.
     - In `DRIVE`, close blocks (`d <= 25 cm`) trigger in **2 frames** (`--planner-close-block-frames 2`) and the car **brakes immediately (`v=0`)** during block confirmation instead of rolling forward.
5. **False `EXIT CROSSED` stops on obstacle cards:**
   - *Issue:* Grazing an obstacle card with black printed borders tripped the downward IR exit-line detector and halted the run prematurely.
   - *Fix:* Finish-line stop now requires all 3 IR sensors (`--ir-exit-count 3`), 2 consecutive frames, `2.0 s` startup grace (`--ir-exit-grace-s 2.0`), forward `DRIVE` state only, `not plan.blocked`, `patch_ok`, and `sonar >= 27 cm` (`stop_cm + 5 cm`).
   - *Later fix (BC + Dijkstra runs, speed 30):* the real exit line was never detected: black tape always makes the bumper patch look "not floor" (`patch_ok` false), the planner is often blocked near the exit wall, and the tape passes under the car in about 0.1 s (one or two IR readings at 10 Hz). Now: 2 of 3 sensors (`--ir-exit-count 2`), 1 reading (`--ir-exit-frames 1`), IR read 15 times a second (`--ping-hz 15`), any state except `REVERSE`; kept the `2.0 s` grace and the sonar `>= 27 cm` condition (the card case). If a card border stops a run again, use `--ir-exit-count 3`.

---

## 3. Quick Start (Raspberry Pi 5)

### Deploy & Run in `STANDBY` Mode (Recommended for Recording)
```bash
# 1. Copy runtime files to /tmp/dijkstra_nav on the Pi (does not modify ~/lab or /home/adeept)
ssh adeept@10.42.0.1 "mkdir -p /tmp/dijkstra_nav"
scp avoid_bridge.py collect_bridge.py dijkstra_planner.py planner_common.py hybrid.py \
    footprint.py test_dijkstra_planner.py \
    adeept@10.42.0.1:/tmp/dijkstra_nav/

# 2. Launch in STANDBY mode (motors off until you click GO on :8080)
ssh adeept@10.42.0.1 "cd /tmp/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py \
    --wait-go --v5-encoder ~/lab/models/v5"
```
(`--planner dijkstra` is the default now; the A* planner was removed.)

Open **`http://10.42.0.1:8080`** in your browser:
1. Refresh once, position the robot, and start screen recording.
2. Press the green **`GO`** button (triggers `/api/go` in the background with no page reload and zero missed frames).

### Live `:8080` Radar Overlay
- **Distance rings:** `50cm`, `100cm`, `150cm` (measured from the front bumper).
- **Header:** planner mode, latency (`ms`), active steering, max path depth (`D: XXcm`), widest CNN opening beside the nearest obstacle (`Gap: XXcm`), and IR sensor status.
- **Legend:** `Free Floor` (green) | `Blind / Unseen` (black) | `Obstacle` (red) | `Buffer` (purple `12.0 cm` inflation) | `Sonar` (orange close echoes `<= 36 cm`).

---

## 4. Key CLI Options (`avoid_bridge.py`)

| Option | Default | Purpose |
|---|---|---|
| `--wait-go` | off | Start in `STANDBY` (live view + motors off) until **`GO`** is clicked on `:8080` |
| `--planner` | `dijkstra` | Single-source Dijkstra local planner + Pure Pursuit (`none` = older modes without a planner; A* removed) |
| `--v5-encoder PATH` | `None` | Path to unmodified `robot_lab_v5` model folder (`encoder_heads.onnx` + `encoder_meta.json`) |
| `--v5-lens-offset-cm` | `14.0` | Measured camera lens → front bumper distance (cm) |
| `--sonar-offset-cm` | `5.5` | Measured sonar face → front bumper distance (cm) |
| `--v5-thresh` / `--v5-thresh-adj` | `0.50` / `0.25` | Strong bin threshold & neighbor-bin hysteresis threshold |
| `--min-gap-cm` | `24.0` | Minimum passable physical gap width (cm) from `v5` bins |
| `--stop-cm` / `--slow-cm` | `22.0` / `45.0` | Sonar front-bumper emergency stop & deceleration distances (cm) |
| `--drive-steer-max` / `--turn-steer-max` | `26` / `22` | Steering caps (deg) to prevent Ackermann scrub stalls |
| `--turn-settle-s` | `0.35` | Post-`TURN` pause (s) for blur-free camera + centered sonar check |
| `--planner-close-block-frames` | `2` | Fast close-obstacle (`d <= 25 cm`) block confirmation frames |
| `--ir-exit-count` | `2` | Downward IR sensors (of 3) required for black exit-line stop (`3` if card borders cause false stops) |

---

## 5. Unit Tests

All **19 unit tests** (Dijkstra correctness, safety-box clearance, `v5` obstacle bypass, passable two-obstacle gap routing, split-bin hysteresis, narrow obstacle-to-wall & obstacle-to-obstacle gap rejection, blind-zone sonar handoff, side-corner memory, and `Controller` `22 cm` sonar stop / steady `DRIVE` aim / brake / `TURN`-abort / `SETTLE` safety) run without hardware:

```bash
# Locally (runs 18 planner tests; skips Linux termios controller test on Windows)
python test_dijkstra_planner.py

# On Raspberry Pi 5 (runs all 19/19 planner + controller tests)
cd /tmp/dijkstra_nav && ~/venv-robot/bin/python test_dijkstra_planner.py
```

---

## 6. Key Files in `dijkstra_CNN`

| File | Role |
|---|---|
| `avoid_bridge.py` | Main Pi 5 autonomous controller (`DRIVE`/`CHECK`/`REVERSE`/`TURN`/`SETTLE`/`EXIT_RUN`/`STANDBY`), sonar fusion, `:8080` MJPEG stream |
| `dijkstra_planner.py` | Single-source 8-connected Dijkstra planner, Euclidean inflation (`12.0 cm`), blind-spot obstacle memory, side hysteresis, Pure Pursuit |
| `planner_common.py` | Shared planner pieces (was `path_planner.py`, A* removed): `PlannerConfig`/`PlanResult`, sonar injection, Pure Pursuit, `V5Encoder` ONNX wrapper, `v5_present_mask`, `v5_narrow_gap_mask`, `v5_head_to_grid`, and `:8080` radar overlay renderer |
| `hybrid.py` | Behaviour cloning + Dijkstra arbiter (section 7) |
| `footprint.py` | Measured physical robot geometry (`26 × 18 cm`, `14.5 cm` camera height, `64.2° × 38.9°` FOV, level camera, 0° pitch) & corridor projection |
| `collect_bridge.py` | Pi 5 camera (`picamera2`) + USB serial bridge to the Pico |
| `test_dijkstra_planner.py` | Self-contained 19-test planner + controller verification suite |
| `models/v5/` | Local backup copy of `robot_lab_v5` ONNX encoder (`encoder_heads.onnx`, `encoder_meta.json`, unmodified) |
| `models/seg_final/` | Legacy segmentation model from Hriday's branch (retained for reference; superseded by `models/v5/`) |

---

## 7. Behaviour cloning + Dijkstra (`hybrid.py`, `--model`)

Adds Hriday's behaviour-cloning steering network (`models/bc_r2`, trained on the team's manual
driving with reward weights, raw 16:9 view) on top of the Dijkstra planner above. **BC makes the
decision, Dijkstra checks it and is the fallback** (`--fusion gate`, the default):

| Situation | Who steers |
|---|---|
| Dijkstra has a safe path in BC's direction and BC's own heading is clear | **BC's own angle** (`BC`) |
| Dijkstra has a safe path in BC's direction, but not as sharp as BC asked | **BC's direction, along Dijkstra's path that way** (`BC dir+path`) |
| No safe path in BC's direction | **Dijkstra's own best path** (`override`, the fallback) |
| Planner finds no path | `blocked`: the existing stop / CHECK / REVERSE / TURN logic, unchanged |

Why not Dijkstra first: with no goal point, Dijkstra's own choice is just the cheapest open floor, so
in a cluster of obstacles it tends to circle back to the empty area the car came from. Letting BC
decide, and Dijkstra only veto unsafe choices, keeps the direction the human driving taught. On the
592 round-2 test frames BC's direction was kept on 50% of the frames where a path existed
(Dijkstra overrode 32% of all frames, 36% blocked); this also had the best clear-heading score of
the modes tried. The other modes are still available: `--fusion check` (stricter: BC's exact angle
must be clear, else Dijkstra; kept BC on only 19% of frames with a path) and `--fusion blend`
(75% Dijkstra + 25% BC, Dijkstra alone on open floor).

BC's "blocked" output is **not** used to stop or slow the car (on held-out frames it flags 30-47% of
normal driving frames), and its steering probabilities are softened by a fitted temperature (3.4, in
`meta.json`) because the raw network is over-confident (85% confidence at 55-74% accuracy). All
existing safety (sonar 22 cm stop, steering caps, TURN abort, SETTLE, IR rules) is untouched: the
arbiter only replaces the steering target inside the planner's `DRIVE` branch.

The `:8080` header's second line shows the three **decision columns**, e.g.
`BC left +30 | Dijkstra right -28 | final left +30 (BC)`, and the console adds running
shares (`BC 12% | BC dir+path 20% | override 32% | blocked 36%`).

```bash
# copy (adds hybrid.py and the BC model)
scp avoid_bridge.py collect_bridge.py dijkstra_planner.py planner_common.py footprint.py hybrid.py \
    adeept@10.42.0.1:/tmp/dijkstra_nav/
ssh adeept@10.42.0.1 "mkdir -p /tmp/dijkstra_nav/models"
scp -r ~/adeept_astar/Hriday/models/seg_r2 ~/adeept_astar/Hriday/models/bc_r2 adeept@10.42.0.1:/tmp/dijkstra_nav/models/

# run (STANDBY until GO)
ssh adeept@10.42.0.1 "cd /tmp/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py \
    --wait-go --seg-model models/seg_r2/model.onnx --model models/bc_r2/model.onnx"
```

| Option | Default | Purpose |
|---|---|---|
| `--model PATH` | off | BC network; with `--planner dijkstra` turns on BC + Dijkstra (without it: v5+Dijkstra alone, as before) |
| `--fusion` | `gate` | `gate` as above; `check` (stricter); `blend` (weighted) |
| `--match` | `safe` | `check` only: `direction` also requires BC's right/straight/left to equal Dijkstra's |
| `--dijkstra-weight` | `0.75` | `blend` only: Dijkstra's share of the steering |
| `--free-space-frac` | `0.5` | `blend` only: open-floor share above which Dijkstra steers alone (`> 1` = off) |

Tests: `python -m pytest test_hybrid_v5.py` (7 tests on synthetic `v5` grids: blend open floor,
never turns into cards BC points at, exact 75:25 blend, blocked, gate mode, check mode fallback and
check mode on open floor).

---

## 8. A* removed

The bird's-eye A* planner (`--planner astar`, in `path_planner.py`) is gone: A* needs a goal point
and the arena has none, so the team uses Dijkstra (`dijkstra_planner.py`) only, and it is now the
default `--planner`. The parts of `path_planner.py` that Dijkstra and the live view also use were
kept in **`planner_common.py`**; the A* search, its costmap and goal selection, the colour black-line
detector, the homography presets (`homography_default.json`), the A* tests (`test_path_planner.py`)
and the A*-only options (`--inflate-cm`, `--homography`, `--black-l-max`, `--black-chroma-max`) were
removed. `--planner none` still runs the older modes without a planner.

---

## 9. Self-learning runs (reward-weighted, Dijkstra as the base)

The car drives itself (BC decides, Dijkstra checks and falls back) and records what it does; the
person watching gives the rewards. The steering network is then retrained on its own runs,
weighted by those rewards, and the next round drives with the new network.

**On the car** (`--record`): every frame is saved in the same session format as manual recording
(whole raw view, `labels.csv` with the command the car actually sent), plus `decisions.csv` (BC's,
Dijkstra's and the final decision, who steered, state). On the `:8080` page press **V** (good move)
or **X** (bad move), or click the buttons; each mark covers the last 2 s. Recording starts at GO
and the session is saved when you stop the program (Ctrl-C), with `exit_crossed` in `meta.json`.

```bash
ssh adeept@10.42.0.1 "cd /tmp/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py --wait-go \
    --seg-model models/seg_r2/model.onnx --model models/bc_r2/model.onnx --record ~/car_dataset_raw1"
```
One run per start: place the car, GO, mark moves, Ctrl-C after the line (or when it gives up).

**Rewards** (`reward_scoring.py`, per frame): run reached the line ×1, else
×0.5; X: the 2 s before dropped; V: ×2; sonar near-miss (< 20 cm ahead): the 1.5 s before dropped;
turning away from something close that opens up: ×1.5; steering flip-flopping: ×0.5.

**On the laptop** (in `~/adeept_astar/Hriday`):
```bash
rsync -av --ignore-existing adeept@10.42.0.1:car_dataset_raw1/ ~/car_dataset_raw1/
python3 prepare_dataset.py --root ~/car_dataset_raw1 --seg-split
python3 reward_scoring.py --root ~/car_dataset_raw1
python3 train.py --root ~/car_dataset_raw1 --reward --init-from models/bc_r2 --epochs 10 --out models/bc_rl1
```
`--init-from` fine-tunes the current steering network on all sessions (manual + self-learning);
self-learning frames are labelled with the car's own command, without the 0.2 s human
reaction shift. Then copy `models/bc_rl1` to the Pi and use it for the next round.

### 9.1 Round 2 additions: anti-circling, exploration, advantage weighting

- **Anti-circling (course memory; OFF by default since round 2, `--course-weight 6` to turn on).** On the round-2 runs the dead-reckoned heading drifted by 1-2 full turns per run (full-lock turns at speed 30 scrub, so the car moves less than the model assumes); the heading now comes from the camera instead (`camera_heading.py`, `--heading camera`, default): the sideways image shift between frames of the upper part of the view. On 4 recorded runs that crossed it read -61..+66 deg at the line in three (believable) and +187 in a long circling run (possibly drift). Check on the car before turning the rule on: `--dry-run`, press GO, turn the car by hand 90 deg and 180 deg; the console `course` should read about +/-90 and 180. The planner tracks the car's heading relative
  to where it faced at GO by dead reckoning (`speed_scale_cm_s` 0.72 cm/s per motor %, wheelbase
  15 cm; shown as `course +NN` in the console). Beyond `--course-free-deg` (45) Dijkstra's goal
  choice prefers goals that turn the car back towards the course (`--course-weight` 6, full at
  135 deg), and its side commitment is dropped if it keeps turning the car away. When the car faces
  more than about 110 deg away (`--course-override` 0.75) and BC would turn it further away,
  Dijkstra steers (`back to course`). Check once: turn the car by hand ~90 deg during a dry run;
  `course` should read about +/-90 (if not, the dead-reckoning speed scale needs adjusting).
- **Exploration (`--explore 0.05`, recording runs only).** Occasionally adds a +/-12 deg steering
  offset for ~1 s, only where that heading is clear on the map, so V/X marks can show whether a
  different move would have been better. Logged in `decisions.csv` (`explore_deg`), with the
  heading (`heading_deg`).
- **Advantage weighting** (`reward_scoring.py --advantage`): per-second rewards (V +1, X -1,
  near-miss -1, stall -0.5, dithering -0.25, good avoidance +0.5) plus +3 / -1 for reaching / not
  reaching the line; discounted return with a 3 s half-life; weight = exp(advantage) clipped to
  0.25..3; X / near-miss / stall frames stay dropped.

```bash
# car (round 2)
ssh adeept@10.42.0.1 "cd ~/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py --wait-go \
    --seg-model models/seg_r2/model.onnx --model models/bc_rl1/model.onnx --record ~/car_dataset_raw1 --explore 0.05"
# laptop
python3 reward_scoring.py --root ~/car_dataset_raw1 --advantage
python3 train.py --root ~/car_dataset_raw1 --reward --init-from models/bc_rl1 --epochs 10 --out models/bc_rl2
```

### 9.2 Lock mode (`--fusion lock`)

BC picks **which** Dijkstra path to take; once a path at least `--lock-min-cm` (45 cm, measured
along the path) is chosen, the car follows it instead of re-picking every frame:

1. No lock: BC's left / straight / right picks the side; Dijkstra's best path on that side is locked
   if it is >= 45 cm (`BC pick, locked`). If BC's side has none, Dijkstra's own best path is locked
   if it is >= 45 cm (`Dijkstra pick, locked`). No path that long: gate mode decides.
2. Locked: the path's direction is kept relative to the course (camera heading) and re-found each
   frame within +/-20 deg (`locked path`).
3. Released when that path is gone or shorter than 45 cm, after `--lock-s` (1.8 s), after the car has
   turned `--lock-turn-deg` (60) since locking, or when the car stops / reverses.

`decisions.csv` logs `lock` (who picked + side) and `lock_release`. Train with
`train.py --lock-labels`: frames of a locked path are labelled with the locked side (which path to
pick), weighted by the rewards as before.

Offline (1,540 test frames, bc_rl2 + seg_r2): left<->right flips between consecutive frames 62 -> 40
(gate -> lock); BC chose 70 % of the locks; the straight-line "heading clear" check drops (48 % -> 33 %,
the same level as Dijkstra alone) because locked paths curve; they run through free cells of the map.

```bash
ssh adeept@10.42.0.1 "cd ~/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py --wait-go --fusion lock \
    --seg-model models/seg_r2/model.onnx --model models/bc_rl2/model.onnx --record ~/car_dataset_raw1"
python3 train.py --root ~/car_dataset_raw1 --reward --lock-labels --init-from models/bc_rl2 --epochs 10 --out models/bc_rl3
```

### 9.3 BC's predicted path on the live view

Every frame, BC's steering angle is drawn as the path the car would take if it kept that steering
(blue on the camera view and the top-down map; red from where it would enter an obstacle's safety
buffer), next to Dijkstra's path (yellow). The HUD's second line shows `BC <side> <angle> path clear
<N>cm`, and `decisions.csv` logs `bc_path_clear_cm`. The path uses an EFFECTIVE wheelbase of 45 cm
(`--bc-path-wheelbase-cm`): measured with the camera heading on four runs, steering +/-22 deg turned the
car on a ~120-130 cm radius, about 3x wider than its 15 cm geometric wheelbase gives (the wheels scrub).
Cells the camera cannot see (the ~38 cm blind zone) count as clear.

### 9.4 MPPI (`--fusion mppi`)

Model predictive path integral control (`mppi.py`) optimises the steering every frame, starting from
BC's predicted path: 256 steering plans of 25 x 4 cm (1 m), sampled around last frame's solution,
BC's angle and Dijkstra's angle, rolled out with the measured turning (45 cm effective wheelbase) on
Dijkstra's map and scored on collisions, map cost (unseen floor capped at 1 per step), forward
progress, Dijkstra's goal, distance from BC's steering (w_bc 20) and smoothness. The cost-weighted
average is the new plan; the car steers with its first step. If even that plan hits an obstacle,
Dijkstra's own decision is used (`Dijkstra, MPPI unsafe`). Live view: BC's path blue, MPPI's green,
Dijkstra's yellow; `decisions.csv` logs `mppi_fit_deg` (how far MPPI moved from BC). ~1 ms per frame
on the laptop.

Offline (1,540 test frames, bc_rl2 + seg_r2), when moving:

| | agrees with the action taken | arc at that steering clear for 60 cm | left<->right flips |
|---|---|---|---|
| BC alone | 74 % | 48 % | 3 % |
| Dijkstra alone | 53 % | 64 % | 6 % |
| gate | 56 % | 67 % | 5 % |
| lock | 54 % | 64 % | 3 % |
| **MPPI** | **62 %** | **80 %** | 4 % |

MPPI is scored on the same map it optimises on, so its arc-clear figure is partly by construction.
Training: self-learning runs label frames with the car's own command, which in this mode is MPPI's
steering, so `train.py --reward` already teaches BC the optimised steering.

### 9.5 Trail memory (`navigator.py`, on by default with the camera heading) and 30 % speed

- **No finish direction is assumed**: the car may start facing any way; the run ends when the IR sees the
  black line (drive 1 s more, then stop). (`--start-heading-deg` / `--course-progress` were removed.)
- **Position** is dead-reckoned from GO (camera heading + motor speed, 0.72 cm/s per %, not verified;
  likely off at 20 %). Console `pos x,y cm`; `decisions.csv` `pos_x_cm`, `pos_y_cm`.
- **Trail**: 10 cm cells the car drove over, fading over 60 s; grey-blue squares on the map.
  MPPI pays `--trail-weight` (1.5) per step on recent trail; after a block, when the sonar shows room
  on both sides, the car turns away from its trail (`chose by trail`). `--no-navigator` turns it off.
- **Sonar**: stops at `--stop-cm 10` from the bumper (was 22) and slows from `--slow-cm 25` (was 45). The Pico's own
  15 cm guard (from the sonar face, about 9.5 cm from the bumper) stays as the backstop.
- **Speed**: `--speed 30 --min-speed 30 --reverse-speed 30 --turn-boost 0` by default (was 30/30/38/+6; briefly 20 %).
  For gentler runs use `--speed 20 --min-speed 20 --reverse-speed 20`.

### 9.6 Stuck: wait 0.4 s, then reverse, with an automatic penalty

Every time the car has to back off (blocked while turning, sonar check says reverse, or the picture froze
while driving), it now stands still for `--stuck-wait-s` (0.4 s, state `WAIT`) before reversing. Each one is
logged as `STUCK #n` and, when recording, written to `marks.csv` as kind `stuck` (no key press needed).
`reward_scoring.py` treats it like a softer X: the 2 s before it count x0.25 and, with `--advantage`, -1 per
second. `--stuck-wait-s 0` turns the pause off (the penalty stays).

### 9.7 Recovery turns until there is a way out (from the 2026-11-14 stuck analysis)

The stuck runs showed 116 of 138 stucks facing an arena wall / boxes 50-60 cm away, each recovery turning
only ~22 deg (73 of 138 got stuck again before driving). Now:

- **One recovery = one stuck** (one penalty). After the 0.4 s wait + reverse, the TURN keeps going past
  `--turn-s` until the camera map shows `--way-out-cm` (80) of clear floor ahead (and the sonar agrees) or
  the camera heading has turned `--recover-turn-deg` (90) since the stuck, at most `--recover-turn-max-s`
  (3 s) extra. If the wall comes close while turning, it does another reverse + turn leg the same way
  (a 3-point turn, up to `--recover-legs` 4) instead of a fresh sonar check. Log: `recovery leg n/4`,
  `recovery done: ...`.
- **Side = the longer open view**: after the sonar check, the side with the deeper echo (more than 5 cm
  deeper; no echo counts as 150 cm); the trail only breaks ties.
- `--turn-boost 6` again (36 % on |steer| >= 20): full-lock turns stalled at 30 % (15 stucks in one run).
- **IR finish needs all 3 sensors** (`--ir-exit-count 3`): a card's base / tape marks gave 1-2 sensors and
  ended a run early; the real line crossing gave 3. Kept at 1 reading (`--ir-exit-frames 1`): at 30 % the
  line passes under the car in about one IR reading, so 3 readings in a row would miss it.

## 10. Reinforcement learning driver (`--driver rl` / `--driver rl-mppi`)

The brief asks for reinforcement learning "implemented separately for decision-making". The RL policy is
trained in **MuJoCo on the team's arena** (simulator code: `yolo` branch `sim/` for the arena; RL code in
`rl/nav/` of that branch's working copy, see 10.6) and runs on the car with **numpy only** (no torch on the Pi).

### 10.1 What the policy sees and does

It does **not** see camera pixels. It sees what the car's own pipeline produces, so the simulator and the car
give it the same kind of input:

| Input (75 numbers, 76 in delta mode) | On the car | In the simulator |
|---|---|---|
| 15 depths across the 64.2 deg view (+ previous frame) | rays marched through Dijkstra's obstacle grid from `seg_r2` + sonar cells; nothing closer than the 38 cm blind zone | MuJoCo ray casts, same blind zone, map noise matched to the real car (10 % + 6 cm, 5 % missed, 4 % ghost obstacles) |
| 15 "human" flags | every obstacle counts as a person (`--rl-human all`, no person detector on the car) | true class of the printed picture (person / car / building) |
| obstacle memory, 13 directions -90..+90 deg (`ray_memory.py`) | ray hits stored with the navigator's position and camera heading, kept 3 s | same code, odometry with scale error + drift |
| sonar, odometry (back-to-start vector, heading), time, previous action, reverse counter, steering angle (delta) | Pico sonar, navigator, camera heading | simulated |

Actions (one decision every 0.2 s, held in between): **delta mode** (default policy) = drive forward while
changing the steering by -13 / -6.5 / 0 / +6.5 / +13 deg (the Pi keeps the running angle, clamped to +-26),
reverse while steering +-13, or stop. A full turn from straight takes 0.8 s, so the wheels can no longer flip
lock-to-lock between two frames (the "zig-zag" of the absolute-angle policy, ~22 such jumps per run).

### 10.2 Reward (simulator)

| Term | Value | Why |
|---|---|---|
| progress | +10 per metre of NEW ground towards the finish | only new ground: no reward for driving back and forth |
| finish (black line) | +20 | the task |
| collision (padded 30 x 20 cm box touches anything) | -20, episode ends | safety |
| clearance | person pictures: penalty inside 35 cm (weight 0.6); other obstacles inside 15 cm (0.3) | class-dependent behaviour (brief) |
| time / stop / reverse / direction change | -0.02 / -0.02 / -0.03 / -0.02 per step | finish quickly and smoothly |
| steering jerk (delta mode) | -0.05 x (change of the steering rate / 13 deg)^2 | smooth steering |

### 10.3 Safety layers

1. **Safety shield** (`shield.py`, same file in the simulator and on the car): before each decision, forward
   actions are removed if a remembered obstacle is within 35 cm anywhere the nose sweeps through (from straight
   ahead to the turn direction), or the sonar is under 18 cm for the straighter actions; reversing is removed
   after ~1 s in a row or when the memory has something within 15 cm behind. The policy picks the best
   *allowed* action. (In the simulator the shield cut forward collisions at full lock and blind reversing,
   the two causes of most crashes.)
2. **Sonar veto**: forward becomes stop under `--stop-cm` (10 cm).
3. **Pico guard** (15 cm, firmware) and the 0.4 s motor watchdog.
4. **IR finish**: all 3 IR sensors on black -> drive 1 s, stop for good.
5. `--driver rl-mppi`: MPPI turns the policy's steering into a drivable arc checked against the map and the
   sonar barrier; if no arc is safe, Dijkstra steers; if there is no path, the car stops.

### 10.4 Sim-to-real

- **Real data in the policy's format** (`rl_real_dataset.py`): 61,589 transitions from 72 recorded sessions
  (manual and autonomous), each frame run through `seg_r2` -> Dijkstra grid -> the same rays/memory/odometry as
  on the car; reward from what can be measured on the car (contacts = sonar < 6 cm or a stuck/X mark, sonar
  clearance, V marks, IR black line). `to_delta()` converts it to the delta-steering format.
- **Offline RL on the real data** (`rl/nav/iql_finetune.py`, implicit Q-learning): starts from the simulator
  policy, mixes real and simulator transitions 50/50, 15 of the 72 sessions held out for testing.
- **Lighting**: `seg_r2` was trained with random brightness/contrast/colour and blur; stress test on 692
  held-out frames in 10.5.

### 10.5 Results

Simulator: the same **200 held-out arenas** (seeds never used in training) for every controller, in 8
conditions (standard = 1-2 pictures per class + 0-4 random extra obstacles, any start direction; arena_start
= facing down the arena; pictures_only; dense = up to 8 extra obstacles; real_noise; car turning wide / tight;
servo lag 0.05-0.2 s). "Rules" is a simulated copy of the car's rule-based recovery (`rl/nav/baseline.py`).
Pooled over all 8 conditions (1,600 runs per controller):

| Controller | Success | Collisions | Timeouts | Lock-to-lock jumps / run | Mean steering change / step |
|---|---|---|---|---|---|
| Rules (current recovery) | 28 % | 72 % | 1 % | 7.9 | 6.4 deg |
| RL, absolute steering | 56 % | 43 % | 0 % | 22.5 | 15.6 deg |
| RL, delta steering | 53 % | 46 % | 2 % | **0** | 5.7 deg |
| **RL, delta + safety shield** | **63 %** | **33 %** | 4 % | **0** | 4.9 deg |
| RL, delta + shield, fine-tuned on real data | 59 % | 37 % | 4 % | **0** | 4.4 deg |
| RL, delta + shield, trained with servo lag | 59 % | 35 % | 6 % | **0** | 4.9 deg |

Per condition, success / collisions of the shielded policy vs rules: standard 66/32 vs 20/80; arena start
72/24 vs 44/56; pictures only 83/15 vs 36/64; dense 45/48 vs 16/84; real noise 61/33 vs 41/52; wide turns
64/33 vs 19/81; tight turns 57/41 vs 28/72; servo lag 58/36 vs 17/83. With 200 runs a rate is +-3-4 points
(one standard error), so differences under ~7 points are not meaningful. All 200 standard arenas (and 196/200
dense) are passable for the padded car (checked with a grid search), so failures are the controller's.

- **Class-dependent behaviour**: the RL policies keep a median closest distance of ~0.15 m from person pictures
  vs ~0.04 m from other obstacles (the reward's 35 cm / 15 cm zones).
- **Smoothness**: delta steering removed the lock-to-lock jumps entirely (22.5 -> 0 per run).
- **Shield**: cut collisions from 46 % to 33 % (it removed most forward crashes at full lock and blind reversing,
  the two largest causes in the crash analysis).
- **Training curves**: `rl/nav/runs/dqn*/log.csv` (evaluation every 250k steps on 100 arenas); the memory-less
  first run plateaued at ~27-30 % success, obstacle memory raised it to ~50 %, the shield to ~57-63 %.

Sim-to-real on **real recorded data** (15 sessions held out of the fine-tuning, 13,223 frames, 218 contacts):

| Policy | Same steering direction as the human/car | Forward in the 1 s before a real contact | Forward where the human drove forward |
|---|---|---|---|
| Simulator policy (delta + shield) | 20 % | 62 % | 73 % |
| Fine-tuned on real data (IQL) | **60 %** | **36 %** | 72 % |

(absolute-steering version: 40 % -> 66 % same side, 60 % -> 42 % forward before a contact.) The fine-tuned
policy is more cautious exactly where the real car got into trouble without becoming hesitant elsewhere. Its
critic does not yet predict real contacts (AUC 0.50): the real contact labels (sonar < 6 cm, stuck/X marks) are
noisy.

Lighting stress test of `seg_r2` (692 held-out frames): obstacle IoU 0.95-0.99 and < 1 % of obstacle pixels
missed under +-50 % brightness, very dim (x0.35), warm/cool light, low contrast, hard shadow, glare and sensor
noise; floor IoU 0.85-0.88 except a dark shadow band across the floor (0.49 - shadowed floor read as obstacle:
safe, but can cause false "blocked").

Videos (top-down + onboard camera, same 4 arenas): `rl/nav/videos/rules.mp4`, `rl/nav/videos/rl_delta_shield.mp4`.

### 10.6 Files and commands

Car side (this folder): `rl_driver.py` (policy on the Pi), `ray_memory.py`, `shield.py`, `rl_real_dataset.py`,
`test_rl_driver.py`; `avoid_bridge.py --driver rl|rl-mppi --rl-policy models/rl_policy/policy.npz`.

Simulator side (`rl/nav/` at the repository root; needs `sim/` from the `yolo` branch): `car_env.py` (environment), `train_dqn.py` (double
dueling DQN, 3-step returns, 14 parallel simulators), `baseline.py` (simulated copy of the rule-based
recovery), `shield.py`, `ray_memory.py`, `evaluate.py` (comparison on 200 held-out arenas per condition),
`iql_finetune.py`, `real_check.py` (held-out real sessions), `watch.py` (live viewer / videos).

```bash
# train (about 25 min per 2M steps on 16 cores)
python3 -m rl.nav.train_dqn --steps 2000000 --out rl/nav/runs/myrun --noise real --steer-mode delta --shield --servo-delay
# compare with the rule-based controller on the same 200 arenas x 8 conditions
python3 -m rl.nav.evaluate --policy rl=rl/nav/runs/myrun/best.pt:delta+shield --out compare.json
# watch it (live window) or record videos
python3 -m rl.nav.watch rl/nav/policies/dqn5_delta_shield.pt --mode delta+shield --live
MUJOCO_GL=glfw python3 -m rl.nav.watch rl/nav/runs/myrun/best.pt --mode delta+shield --video rl.mp4 --episodes 4
```

### 10.7 Running it on the car

Copy (once; `models/rl_policy` = best simulator policy, `models/rl_policy_realft` = fine-tuned on real data):

```bash
cd ~/team4_cnn_dijkstra/dijkstra_CNN
scp avoid_bridge.py collect_bridge.py rl_driver.py ray_memory.py shield.py mppi.py hybrid.py navigator.py \
    planner_common.py dijkstra_planner.py camera_heading.py footprint.py adeept@10.42.0.1:~/dijkstra_nav/
scp -r models/rl_policy models/rl_policy_realft adeept@10.42.0.1:~/dijkstra_nav/models/
```

Dry run first (motors off, watch :8080), then a real run (RL proposes, MPPI checks, Dijkstra as fallback):

```bash
ssh adeept@10.42.0.1 "cd ~/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py --wait-go --dry-run \
    --driver rl-mppi --seg-model models/seg_r2/model.onnx --rl-policy models/rl_policy_realft/policy.npz"
ssh adeept@10.42.0.1 "cd ~/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py --wait-go \
    --driver rl-mppi --seg-model models/seg_r2/model.onnx --rl-policy models/rl_policy_realft/policy.npz \
    --record ~/car_dataset_raw1"
```

`--driver rl` runs the policy alone (no MPPI); `--rl-policy models/rl_policy/policy.npz` uses the simulator
policy. The startup log shows `RL DRIVER ON` (and `MPPI-RL hybrid`); the live view's second line shows the
action, Q-values and what MPPI did (`MPPI +12 (RL +13)`, `MPPI unsafe -> Dijkstra`, `no safe arc: stop`).
