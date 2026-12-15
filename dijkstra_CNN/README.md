# Dijkstra + `robot_lab_v5` Path Planning (`dijkstra_CNN`)

Autonomous vision + sonar obstacle avoidance for the **Adeept Smart RC Car Kit** (Raspberry Pi 5 + Camera Module 3 + Raspberry Pi Pico + HC-SR04 servo-mounted ultrasonic sonar + 3 downward IR line sensors).

This folder builds on `dijkstra_planner.py` and feeds it **`robot_lab_v5`'s 10-bin obstacle/free-floor CNN** (`models/v5/encoder_heads.onnx` + `encoder_meta.json`, kept unmodified) with measured hardware offsets from `adeept6`, physical gap-width filtering, balanced camera/sonar fusion, smooth stall-free Ackermann steering, and a `STANDBY` live stream (`:8080`).

---

## 1. Physical Measurements (Measured on `adeept6`)

Early runs hit obstacles because assumed dimensions and sensor offsets did not match the hardware. All dimensions were re-measured on the robot and verified live at **50 cm** from the front bumper:

| Parameter | Previous / Assumed | Measured / Calibrated | Where Applied |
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
| **Obstacle inflation radius** | `10.0 cm` | **`11.5 cm`** (`9.0 cm` half-width + `2.5 cm/side` margin — keeps `~26–35 cm` gaps open) | `dijkstra_planner.py`, `avoid_bridge.py` |
| **Minimum passable gap width** | Not checked | **`21.0 cm`** (`18 cm` robot + `3 cm` total clearance) | `path_planner.py` (`v5_narrow_gap_mask`), `--min-gap-cm 21.0` |
| **Sonar close-stop distance** | `15.0 cm` | **`22.0 cm`** (from front bumper; servo held steady at `0°` during `DRIVE`) | `avoid_bridge.py` (`--stop-cm 22.0`, `--slow-cm 45.0`) |

### Live 50 cm Verification
With an obstacle card placed **50 cm** ahead of the front bumper:
- **Sonar:** raw `~57 cm` − `5.5 cm` offset = **`51.5 cm`**
- **`v5` CNN:** raw `62–66 cm` − `14.0 cm` offset = **`48–52 cm`**

Both sensors share the exact same **`0 cm = front bumper`** origin.

---

## 2. Issues Identified & Fixes Applied

### A. Perception & Path Planning
1. **Uncompensated sensor-to-bumper offsets:** Subtracted `--v5-lens-offset-cm 14.0` in `v5_head_to_grid` and `--sonar-offset-cm 5.5` before `Controller.step` and `DijkstraPlanner`.
2. **Gap width & obstacle clearance vs. robot width:** Updated width to **`18.0 cm`**, added row-by-row physical gap-width filtering (`v5_narrow_gap_mask` against **`21.0 cm`**), tuned Euclidean inflation to **`11.5 cm`**, and set `--v5-thresh-adj 0.40` so cards don't steal adjacent bins and seal passable `~26–35 cm` gaps.
3. **Blind-zone sonar injection sealing open gaps:** Tightened `v5` sonar grid injection to **`<= 26 cm`** with a compact `4–8 cm` half-width (`10 cm` at `<= stop_cm`) so single echoes don't wall off open side gaps, while `2.0 s` dead-reckoned memory keeps near obstacles remembered in the camera blind spot.
4. **Path jumping while driving:** Added motion-tracked goal continuity (`_goal_xy` advances and rotates with car motion), distance-aware `v5` smoothing (damps jitter when straight/still, drops lag during sharp turns), and an `18`-frame (`~1.2 s`) side-commitment hold so the yellow path stays steady.
5. **False `floor_m` walls & crossing the black exit line:** When forward sonar confirms open space (`>= 60 cm`) with no CNN obstacle card, false `floor_m` dips on glare/seams are lifted. Wide horizontal black exit tape (`>= 55 px` span, no CNN card, open sonar) becomes the `black_line` Dijkstra goal and is remembered across the blind zone so the car drives over it until IR stops.

### B. Steering, Turning & Recovery
1. **Steering scrub stalls:** Capped `--drive-steer-max 26`, `--turn-steer-max 22`, `--reverse-steer 20`; tuned Pure Pursuit (`--planner-steer-gain 1.25`, lookahead `26–42 cm`, `--steer-smooth 0.4`); set `--speed 35`, `--min-speed 34`, `--reverse-speed 36`, `--turn-boost 4` (`|steer| >= 15°`).
2. **Wrong turns in `CHECK`:** `CHECK` records only real numeric echoes (no `300 cm` substitution for missed echoes), compares `np.median` with `--check-diff-cm 5`, and avoids any side `<= 22 cm` if the opposite side is farther.
3. **Late sonar stops & blind `TURN`:** Raised `--stop-cm 22.0`, held sonar steady at `0°` during `DRIVE` (preventing `0.2 s` servo-settle dropouts), kept auto-exposure ON in `--v5-encoder` mode, shortened `--turn-s 0.55`, added a `0.35 s` post-`TURN` `SETTLE` pause, and enabled `2`-frame immediate braking on close blocks (`d <= 25 cm`).
4. **False `EXIT CROSSED` stops:** Finish-line stop requires all 3 downward IR sensors (`--ir-exit-count 3`), 2 consecutive frames, `2.0 s` startup grace (`--ir-exit-grace-s 2.0`), forward `DRIVE` state, and clear sonar (`>= 27 cm`).

---

## 3. Quick Start (Step-by-Step)

Run **one step at a time** — do not paste `[Laptop]` and `[Pi SSH]` commands together.

### Requirements
- Laptop connected to the Raspberry Pi 5's Wi-Fi hotspot (`10.42.0.1`).
- Raspberry Pi Pico flashed with `pico_main_avoid.py` and plugged into the Pi via USB.
- Unmodified `robot_lab_v5` model on the Pi at `~/lab/models/v5/` (`encoder_heads.onnx` + `encoder_meta.json`) and `~/venv-robot/bin/python`.

### Step 1 — `[Laptop]` Open a terminal inside `dijkstra_CNN/` and create the Pi folder
```bash
ssh adeept@10.42.0.1 "mkdir -p /tmp/dijkstra_cnn_run"
```
*(Uses `/tmp/dijkstra_cnn_run` so `~/lab` and permanent files on the Pi are never overwritten.)*

### Step 2 — `[Laptop]` Copy the files to the Pi
```bash
scp avoid_bridge.py collect_bridge.py dijkstra_planner.py path_planner.py footprint.py homography_default.json test_dijkstra_planner.py adeept@10.42.0.1:/tmp/dijkstra_cnn_run/
```

### Step 3 — `[Laptop]` Log in to the Pi
```bash
ssh adeept@10.42.0.1
```

### Step 4 — `[Pi SSH]` Stop any old camera script
Only one script can use the Pi camera and port `8080` at a time:
```bash
pkill -INT -f '[a]void_bridge.py'; pkill -INT -f '[c]ollect_bridge.py'
```

### Step 5 — `[Pi SSH]` Move into `/tmp/dijkstra_cnn_run`
```bash
cd /tmp/dijkstra_cnn_run
```

### Step 6 — `[Pi SSH]` Start `avoid_bridge.py` (pick ONE option)

**Option A — `STANDBY` mode with browser `GO` button (recommended):**
```bash
~/venv-robot/bin/python -u avoid_bridge.py --wait-go --planner dijkstra --v5-encoder ~/lab/models/v5
```

**Option B — Start driving immediately (no `GO` button needed):**
```bash
~/venv-robot/bin/python -u avoid_bridge.py --planner dijkstra --v5-encoder ~/lab/models/v5
```

**Option C — Dry run (motors off, camera + Dijkstra radar only):**
```bash
~/venv-robot/bin/python -u avoid_bridge.py --dry-run --planner dijkstra --v5-encoder ~/lab/models/v5
```

### Step 7 — `[Browser]` View live & press `GO` (for Option A)
1. Open **`http://10.42.0.1:8080`** (press **`F5`** if the tab was already open).
2. Place the robot on the white arena floor.
3. Click the green **`GO`** button to start driving.

### Step 8 — `[Pi SSH]` Stop the robot
- **Automatic stop:** When all 3 downward IR sensors cross the black exit line, the car drives straight for `1.0 s` and stops (`EXIT_DONE`).
- **Manual stop:** Press **`Ctrl+C`** in the `[Pi SSH]` terminal (motors stop and servos center).

### Live `:8080` Radar Overlay
- **Distance rings:** `50cm`, `100cm`, `150cm` (from the front bumper).
- **Header:** planner mode, latency (`ms`), steering, max path depth (`D: XXcm`), widest CNN gap (`Gap: XXcm`), and IR status.
- **Legend:** `Free Floor` (green) | `Blind / Unseen` (black) | `Obstacle` (red) | `Buffer` (purple `11.5 cm` inflation) | `Sonar` (orange close echoes `<= 26 cm`).

---

## 4. Key CLI Options (`avoid_bridge.py`)

| Option | Default | Purpose |
|---|---|---|
| `--wait-go` | off | Start in `STANDBY` (live view + motors off) until **`GO`** is clicked on `:8080` |
| `--planner dijkstra` | `none` | Enable single-source Dijkstra local planner + Pure Pursuit |
| `--v5-encoder PATH` | `None` | Path to unmodified `robot_lab_v5` model folder (`encoder_heads.onnx` + `encoder_meta.json`) |
| `--v5-lens-offset-cm` | `14.0` | Measured camera lens → front bumper distance (cm) |
| `--sonar-offset-cm` | `5.5` | Measured sonar face → front bumper distance (cm) |
| `--v5-thresh` / `--v5-thresh-adj` | `0.50` / `0.40` | Strong bin threshold & neighbor-bin hysteresis threshold |
| `--min-gap-cm` | `21.0` | Minimum passable physical gap width (cm) from `v5` bins |
| `--stop-cm` / `--slow-cm` | `22.0` / `45.0` | Sonar front-bumper emergency stop & deceleration distances (cm) |
| `--speed` / `--min-speed` | `35` / `34` | Cruise & minimum drive motor `%` (`--reverse-speed 36`, `--turn-boost 4`) |
| `--drive-steer-max` / `--turn-steer-max` | `26` / `22` | Steering caps (deg) to prevent Ackermann scrub stalls |
| `--turn-s` / `--turn-settle-s` | `0.55` / `0.35` | Turn recovery duration (s) & post-`TURN` pause (s) |
| `--planner-close-block-frames` | `2` | Fast close-obstacle (`d <= 25 cm`) block confirmation frames |
| `--ir-exit-count` | `3` | Downward IR sensors (of 3) required for black exit-line stop |

---

## 5. Unit Tests

All **34 unit tests** run without hardware:

```bash
# [Laptop] (skips Linux-only controller tests on Windows)
python test_dijkstra_planner.py
```

```bash
# [Pi SSH] (runs all 34/34 planner + controller tests)
cd /tmp/dijkstra_cnn_run && ~/venv-robot/bin/python test_dijkstra_planner.py
```

---

## 6. Key Files in `dijkstra_CNN`

| File | Role |
|---|---|
| `avoid_bridge.py` | Main Pi 5 autonomous controller (`DRIVE`/`CHECK`/`REVERSE`/`TURN`/`SETTLE`/`EXIT_RUN`/`STANDBY`), sonar fusion, `:8080` MJPEG stream |
| `dijkstra_planner.py` | Single-source 8-connected Dijkstra planner, Euclidean inflation (`11.5 cm`), blind-spot memory, path commitment, exit-tape goal, Pure Pursuit |
| `path_planner.py` | `V5Encoder` ONNX wrapper, `v5_present_mask`, `v5_narrow_gap_mask`, `v5_head_to_grid`, and `:8080` radar overlay renderer |
| `footprint.py` | Measured physical robot geometry (`26 × 18 cm`, `14.5 cm` camera height, `64.2° × 38.9°` FOV, `-2.8°` pitch) & corridor projection |
| `collect_bridge.py` | Pi 5 camera (`picamera2`) + USB serial bridge to the Pico |
| `test_dijkstra_planner.py` | Self-contained 34-test planner + controller verification suite |
| `models/v5/` | Local backup copy of `robot_lab_v5` ONNX encoder (`encoder_heads.onnx`, `encoder_meta.json`, unmodified) |
| `models/seg_final/` | Legacy segmentation model retained for reference |
