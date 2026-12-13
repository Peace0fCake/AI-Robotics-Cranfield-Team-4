# Dijkstra + `robot_lab_v5` CNN Path Planning (`dijkstra_CNN`)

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
| **Camera FOV & pitch** | `66° × 41°`, `0.0°` | **`64.2° × 38.9°`**, **`-2.8°`** (tilted up) | `footprint.py`, `avoid_bridge.py` (`--v5-pitch-deg`) |
| **Camera lens → front bumper** | `10.0 cm` (assumed) | **`14.0 cm`** | `path_planner.py`, `avoid_bridge.py` (`--v5-lens-offset-cm 14.0`) |
| **Camera lens → sonar face** | — | **`8.0 cm`** | Hardware layout reference |
| **Sonar face → front bumper** | `0.0 cm` (uncompensated) | **`5.5 cm`** | `avoid_bridge.py` (`--sonar-offset-cm 5.5`) |
| **Sonar height from floor** | — | **`4.5 cm`** (centre of sensor) | Hardware layout reference |
| **Obstacle inflation radius** | `10.0 cm` | **`12.0 cm`** (`9.0 cm` half-width + `3.0 cm` margin per side — keeps `>= 28–30 cm` two-obstacle gaps open & centered) | `dijkstra_planner.py`, `avoid_bridge.py` |
| **Minimum passable gap width** | Not checked | **`24.0 cm`** (`18 cm` robot + `3 cm/side` margin) | `path_planner.py` (`v5_narrow_gap_mask`), `--min-gap-cm 24.0` |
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
   - *Fix:* Capped `--drive-steer-max 26`, `--turn-steer-max 22`, and `--reverse-steer 20`; tuned Pure Pursuit (`--planner-steer-gain 1.25`, adaptive lookahead `26–42 cm` with chord-clearance guard, `--steer-smooth 0.4`); and applied `--turn-boost 6` from `|steer| >= 20°` (`--speed 36`, `--min-speed 33`, `--reverse-speed 38`).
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

---

## 3. Quick Start (Raspberry Pi 5)

### Deploy & Run in `STANDBY` Mode (Recommended for Recording)
```bash
# 1. Copy runtime files to /tmp/dijkstra_nav on the Pi (does not modify ~/lab or /home/adeept)
ssh adeept@10.42.0.1 "mkdir -p /tmp/dijkstra_nav"
scp avoid_bridge.py collect_bridge.py dijkstra_planner.py path_planner.py \
    footprint.py homography_default.json test_dijkstra_planner.py \
    adeept@10.42.0.1:/tmp/dijkstra_nav/

# 2. Launch in STANDBY mode (motors off until you click GO on :8080)
ssh adeept@10.42.0.1 "cd /tmp/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py \
    --wait-go --planner dijkstra --v5-encoder ~/lab/models/v5"
```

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
| `--planner dijkstra` | `none` | Enable single-source Dijkstra local planner + Pure Pursuit |
| `--v5-encoder PATH` | `None` | Path to unmodified `robot_lab_v5` model folder (`encoder_heads.onnx` + `encoder_meta.json`) |
| `--v5-lens-offset-cm` | `14.0` | Measured camera lens → front bumper distance (cm) |
| `--sonar-offset-cm` | `5.5` | Measured sonar face → front bumper distance (cm) |
| `--v5-thresh` / `--v5-thresh-adj` | `0.50` / `0.25` | Strong bin threshold & neighbor-bin hysteresis threshold |
| `--min-gap-cm` | `24.0` | Minimum passable physical gap width (cm) from `v5` bins |
| `--stop-cm` / `--slow-cm` | `22.0` / `45.0` | Sonar front-bumper emergency stop & deceleration distances (cm) |
| `--drive-steer-max` / `--turn-steer-max` | `26` / `22` | Steering caps (deg) to prevent Ackermann scrub stalls |
| `--turn-settle-s` | `0.35` | Post-`TURN` pause (s) for blur-free camera + centered sonar check |
| `--planner-close-block-frames` | `2` | Fast close-obstacle (`d <= 25 cm`) block confirmation frames |
| `--ir-exit-count` | `3` | Downward IR sensors (of 3) required for black exit-line stop |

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
| `path_planner.py` | `V5Encoder` ONNX wrapper, `v5_present_mask`, `v5_narrow_gap_mask`, `v5_head_to_grid`, and `:8080` radar overlay renderer |
| `footprint.py` | Measured physical robot geometry (`26 × 18 cm`, `14.5 cm` camera height, `64.2° × 38.9°` FOV, `-2.8°` pitch) & corridor projection |
| `collect_bridge.py` | Pi 5 camera (`picamera2`) + USB serial bridge to the Pico |
| `test_dijkstra_planner.py` | Self-contained 19-test planner + controller verification suite |
| `models/v5/` | Local backup copy of `robot_lab_v5` ONNX encoder (`encoder_heads.onnx`, `encoder_meta.json`, unmodified) |
| `models/seg_final/` | Legacy segmentation model from Hriday's branch (retained for reference; superseded by `models/v5/`) |
