# Project Guide: Autonomous A-to-B Navigation Robot

**Module:** Cranfield MSc Robotics, N-RBT-AIR AI for Robotics (group assignment)
**Deadline:** 12:00, 18 December 2026 (full-time)
**Status:** Week 1, planning and setup. Last updated 2026-11-12.

This is the living plan. Read it cold and you should know what we are building,
why, and what happens next. Anything not yet confirmed is marked **[OPEN]** and
is listed in §11. Every significant decision is recorded in the decision log (§12).

---

## 1. Requirements

### 1.1 Task
Navigate from **Point A** to **Point B** in a test arena with **static obstacles**
that represent buildings or other road users.

The system must demonstrate:
- optimised A-to-B navigation
- detection and avoidance of static obstacles
- safe operation in safety-critical situations
- robust, repeatable performance shown by systematic testing

### 1.2 AI requirements
- **ML classification** of objects or environment states from sensor data.
  *Confirmed with the lecturer:* classification may be implicit, fused into one
  model, **as long as behaviour differs by obstacle type** (e.g. steering wider
  around the human picture than around the car or building picture).
- **Reinforcement learning**, implemented separately, for decision-making
  (navigation / obstacle avoidance).
- **Safety, ethics, responsible AI** (10% of the mark): bias, reliability,
  robustness, and behaviour in novel situations.

### 1.3 Deliverables
| Deliverable | Notes |
|---|---|
| Narrated MP4 demo video (group) | architecture, detection, RL, navigation, challenges and fixes, safety/ethics, evidence of task completion |
| Technical report (group), max 3,000 words | Intro & Lit Review; System Design & Methodology; AI Development & Implementation; Results & Critical Discussion; Safety, Ethics & Responsible AI; Conclusion & Future Work; References; Appendices |
| Individual reflection, 600 words ±10% | contribution, decisions & trade-offs, challenges, learning, limitations. Analytical, not a diary |
| ZIP via Canvas | data prep scripts, prepared datasets, AI source code, docs, **failure scenarios and test cases** |
| Originality statement | in **both** the report and the source code |
| GenAI declaration | what was used and to what extent; declared in the report |

### 1.4 Marking weights
Literature & problem definition 20% · System design & justification 20% ·
AI development & implementation 25% · Evaluation & critical analysis 25% ·
Safety, ethics & responsible AI 10%.

Implication: evaluation (25%) is worth as much as implementation. A working robot
with weak metrics scores worse than a slightly worse robot with rigorous,
honest evaluation. Budget the time accordingly (see §10).

### 1.5 Suggested metrics (from the brief)
Classification accuracy · precision/recall/F1 · navigation success rate ·
collision rate · task completion time · RL convergence · repeatability.

---

## 2. Hardware

| Item | Status |
|---|---|
| Raspberry Pi single-board computer | **Pi 5** (the team's driving code, 2026-12-09) |
| Raspberry Pi Pico | Drives the motors and both servos, reads the ultrasonic and the line sensors. The team's firmware (`pico_main_avoid.py`, kept outside this repo) takes JSON commands over USB serial: `drive` (motor power −100..100 %, steering −35..35° servo, + = left, trim −5°), `front` (one ping), `look` (aim the sonar servo). It stops the motors 0.4 s after the last command, and refuses a forward command if its own ping reads under 15 cm |
| Camera | First assumed to be a Pi Camera Module 3 with the standard lens (53° × 41° at 4:3). The December robot frames (2000 × 1500, 4:3) measure about **70° horizontal × 56° vertical** (f ≈ 1420 px), so the sim now uses 55.7° vertical (D-020). Camera model and capture mode to confirm (Q4). A figure of 66° × 41° was given on 2026-12-09; that is the Camera Module 3 standard-lens datasheet value for the full 16:9 sensor, and does not fit the 4:3 frames (Q4). Lens 0.145 m above the floor and 0.13 m behind the front bumper (measured). **2026-12-09: the standard lens (not Wide), seen on the robot.** The team's capture code (Picamera2, 320×240) uses by default a sensor mode that sees only the centre of the sensor: about **36° × 28°** with the standard lens, floor visible only from about 0.58 m ahead of the lens. Its `--full-fov` option uses the whole sensor: 52° × 41° at 4:3, or 66° × 41° if kept 16:9. The sim's 55.7° vertical cannot be reached with this lens (Q4). Fixed mount that cannot be pitched; the frames show the horizon 0–4° above level |
| Ultrasonic sensor | **HC-SR04** on a servo (pivot 8 cm behind the bumper, 11.5 cm high). The firmware accepts 2–300 cm, otherwise "no echo"; beam about 15° (datasheet). The driving code aims it along the steering: servo = steering × 1, in 15° steps, within ±30°, moved at most every 0.25 s; pinged 10 times a second |
| Infrared sensor | 3 downward line sensors under the front. The firmware detects the black finish tape with them (2 of 3 sensors black in 2 readings in a row) |
| Mobile robot platform | Car-like: front-wheel steering, rear-wheel drive. 0.28 m long × 0.17 m wide, wheelbase 0.15 m (measured ±1 cm). Cannot turn on the spot. Minimum turning radius 0.214 m (given 2026-12-09), so about 35° maximum steering in the bicycle model. Servo calibration and motor driver **[OPEN]** (Q2, Q20) |
| IMU | not in the kit. Adding one (gyro yaw rate) is **[OPEN]** |

Compute:
- **Laptop (dev):** Linux, Python 3.11 venv, MuJoCo 4.0.1, AMD Vega iGPU, no CUDA.
  Headless rendering through Mesa EGL. Used for coding and small checks.
- **Team machines:** a mix of Linux and Windows (D-012). On a Windows 11 dev PC
  the offscreen-render probe (one box on a floor) gave about 2,000 fps at
  640×480 and 2,700 fps at 160×48 with MuJoCo 4.0.1.
- **Desktop (proposed main training machine):** Ryzen 7 9800X3D (8C/16T) +
  Radeon RX 9070 XT. GPU training needs PyTorch on ROCm. The desktop's OS is
  **[OPEN]** (Q18); ROCm is far more reliable on Linux.
- **Google Colab:** secondary / team-shared option (D-010).

Workload note: in this project the bottleneck is probably **env stepping and
rendering**, not network training. The policy is a small MLP and the encoder is
small and frozen during RL, so CPU core count matters more than the GPU for the
RL stage. The GPU mainly helps encoder pretraining and batched rendering.
Confirm with the FPS benchmark from the headless-render check.

---

## 3. Arena

- Inner size **2.41 m × 1.11 m**, measured 2026-12-08 (first assumed to be
  3.0 m × 1.5 m). Units in metres, **z up, origin at arena centre**.
  Encoder runs v1–v3 were trained on the assumed 3.0 × 1.5 m arena.
  - *Proposed convention:* **x along the 3 m length, y across the 1.5 m width**,
    so the inner arena spans x ∈ [−1.5, 1.5], y ∈ [−0.75, 0.75]. **[OPEN]**: confirm.
- **Floor:** 3 white plaques, each 1.5 m × 1.0 m, laid along the 3 m length (seams
  every 1 m). Each plaque gets its own photo texture (placeholders first).
- **Walls:** each of the 4 sides is either
  - (A) a flat textured wall, or
  - (B) a row of cardboard boxes, measured **0.36 m long × 0.12 m thick ×
    0.26 m tall**, standing on the 0.36 × 0.12 face. A 3 m side takes 8⅓ boxes
    and a 1.5 m side 4⅙, so rows overhang the corners or leave gaps.
  The wall type can be chosen per side.
- **Obstacles:** printed pictures on paper, upright on small stands, modelled as
  thin 2D panes. Three classes with **one fixed image each**: **human, car,
  building**. Printed in **black and white**, and each class is a different
  size (Q19). The picture sits on a larger white sheet with a wide margin, the
  sheet bends forward or backward on its stand, and the back shows the same
  picture, not mirrored, so a pane looks the same from either side.
  Positions are random. Sim model: D-015.
- **Start (Point A):** on the first plaque (the box end wall, x = −1 m), at a
  random spot around the plaque centre, facing down the arena towards +x.
- **Obstacles:** only on the middle and last plaques; the first plaque is clear.
- **Finish (Point B):** crossing the **black line** on the last plaque, about
  5 cm in from its outer edge (x ≈ 1.45 m, estimated). The goal is a line, not
  a point, which changes what the policy needs as its goal input (Q12, D-007).
- **Observed in the first arena photo (2026-11-12, temporary location; all to
  be confirmed by measurement):**
  - one long side is the building wall: cream trunking with sockets at arena
    height, floor-to-ceiling windows directly above it
  - the other long side and one short side are rows of cardboard boxes; the
    boxes look much deeper than the 0.1 m assumed above, some carry a red/white
    sticker, and they sit unevenly with gaps and small rotations
  - the remaining short end has a black line sticker on the last plaque and
    carpet beyond it; whether that end is closed during runs is **[OPEN]** (Q21)
  - the obstacle picture on its stand looks far smaller than A4 (Q19)
  - the arena will move to the lab; the final wall is not photographed yet
- **Observed in the lab photos (`samples/`, taken 2026-12-05 at robot height;
  143 photos, 36 distinct views after removing near-duplicates; all to be
  confirmed by measurement):**
  - north long side: the room wall itself, cream paint with a wooden skirting
    board about 0.09 m tall (estimated)
  - east end: black tape finish line (about 5 cm wide), a few cm of white board,
    then grey carpet for about 1.5 m (estimated) up to the room wall, with a
    second skirting wall behind it
  - south side and west end: RS PRO boxes standing 0.36 wide × 0.26 tall, plus
    long plain brown boxes about 0.30 m tall (size unmeasured)
  - beyond the box walls: office furniture, doors, windows and ceiling lights.
    With a level camera at 0.15 m none of it reaches the CNN's bottom-half crop
    except over the open east end
  - the inner width looks narrower than 1.5 m: from photo 090 the south wall is
    about 1.05 m from a lens that is 0.13 m from the north wall, so about
    1.2 m inside (rough, Q10)
  - obstacle sheets stand on taped bases, some with a cardboard brace behind,
    most leaning back. Seen edge-on, a human sheet looks like a thin stick (Q22)
  - lighting: even overhead fluorescent light, with no window glare in these photos
  - the photos are frames from the robot's own camera; its field of view is
    wider than assumed (§5.5, D-020)
- **Environment risk:** the real arena is next to a large window. Strong glare on
  the glossy white floor and changing daylight are the main perception risks.

---

## 4. System architecture

### 4.1 Design A (primary): pixel features + PPO

```
Pi Camera ──► crop band ──► downsample ~160×48 RGB ──► CNN encoder ──► z (~128)
                                                            │
                                                            ├──► [aux] obstacle head: 8 bearing bins × (presence, class, distance)
                                                            └──► [aux] floor head: free-floor distance in ~8 image columns
Ultrasonic (dist + validity flag) ───────┐
Goal bearing/distance (ArUco) ───────────┤
Previous action ─────────────────────────┼──► Policy MLP (PPO) ──► drive command ──► Pico ──► motors
(gyro yaw rate, if IMU added) ───────────┘                                            ▲
z ───────────────────────────────────────┘                     ultrasonic/IR e-stop ──┘ (overrides Pi)
```

- **Camera preprocessing:** crop the frame to 4:3, downsample to 256×192,
  keep the **bottom half** (256×96), keep colour (D-014).
  With the lens at 0.145 m and no tilt, the horizon is the middle image row:
  the whole floor and anything shorter than 0.145 m lie in the bottom half.
  Consequences to design around:
  - the nearest visible floor is about 0.28 m ahead of the lens, which is
    0.15 m ahead of the front bumper, at the measured 56° vertical view
    (was 0.39 m at the assumed 41°, D-020); closer than that, only
    the part of an object above the bottom edge of the view is seen, so the
    ultrasonic and IR cover the near field
  - anything above 0.145 m is cut, including the upper part of the boxes and of
    any pane taller than that (Q19)
  - the far wall base sits only about 14 rows below the horizon, so a small
    pitch error moves distant objects out of the band. Whether to keep a few
    rows above the horizon as margin is **[OPEN]** (Q11)
  - ArUco detection runs on the uncropped frame, not on the CNN input
- **Encoder:** small CNN, frame → feature vector (~128).
- **Policy:** MLP trained with PPO. Inputs: encoder features, forward ultrasonic
  distance + validity flag, goal bearing/distance, previous action (+ gyro yaw
  rate if an IMU is added). Output: drive command. **Discrete vs continuous is
  [OPEN]** (§11).
- **Auxiliary heads** stay attached for evaluation (classification metrics) and
  for the confidence-based slowdown (§7), even though the policy does not read them.
- **How class-dependent behaviour arises:** the class information sits in z
  (forced there by the obstacle head's class loss). The policy learns to use it
  because the reward has a class-dependent clearance penalty (§6.3). We must
  *show* this by measuring minimum clearance per class (§8).

### 4.2 Design B (fallback): YOLO bounding boxes + PPO
- Detector: an Ultralytics YOLO model trained on rendered frames with
  automatic labels, then real robot frames (D-018). Developed in parallel
  with Design A, not only after a switch.
- Policy input = the detected boxes turned into a fixed-size vector (e.g. the
  N nearest boxes as class, centre, width, height, or bearing bins) +
  ultrasonic + goal.
- Policy trained in a **fast 2D numpy simulator** with detector-like noise and
  dropouts (no rendering).
- Shares the arena, sample generator, reward and evaluation with Design A;
  only the perception model and the policy input differ.
- **Decision point: end of week 3 (2 Dec).** If pixel-feature RL is not
  converging, switch to B. Convergence criteria **[OPEN]**: agree them before
  week 3, e.g. sim success rate ≥ X% after N steps.

### 4.3 Compute split on the robot **[OPEN]**
- Pi: camera capture, encoder + policy (ONNX Runtime) at 10 Hz, ArUco detection,
  logging.
- Pico: e-stop (ultrasonic/IR), command watchdog, possibly motor PWM.
- Still to decide: which board reads the ultrasonic and the motors, and the
  Pi↔Pico link (UART / USB serial). The ultrasonic is needed by **both** the
  policy (Pi) and the e-stop (Pico).

---

## 5. Simulation

### 5.1 Engine and scene
- **MuJoCo**, all-mesh arena (no Gaussian splats): floor planes, box cuboids,
  pane planes, and background photo planes behind the walls.
- Textures come from our own photos:
  - floor, shot straight down without glare
  - box sides
  - pane images (human / car / building)
  - background at robot height
- Render **RGB + segmentation** (geom IDs). Labels for the aux heads are generated
  automatically from segmentation and known poses.
- Must run **headless** (EGL; OSMesa as the fallback) on Linux and Colab, and
  offscreen through MuJoCo's default backend on Windows. `import sim` selects
  the backend and must come before `import mujoco` (D-012).
- The arena is built in code with `mujoco.MjSpec` from `configs/arena.yaml`
  (`sim/arena.py`), not from a hand-written XML file (D-013).

### 5.2 Environment API: Gymnasium vs RLGym v2
**Recommendation: Gymnasium** (proposed, see D-009), with the code *organised*
into RLGym-style components (state mutators, obs builder, action parser,
reward, done conditions) as plain modules.
- **For Gymnasium:** standard API. Works with Stable-Baselines3 / CleanRL,
  vectorised envs, `gymnasium.utils.env_checker`, and TensorBoard logging with no
  glue code. The Design B 2D sim drops in behind the same interface.
  Teammates and markers recognise it.
- **For RLGym v2:** a clean separation of concerns and a good fit for multi-agent
  or game-style setups. But its ecosystem (rlgym-ppo etc.) is built around
  Rocket League-style use. We would write adapter code for a single-agent robot
  and get fewer reference examples when debugging under deadline.
- Splitting the code into components gives us RLGym's main benefit: ablations
  such as swapping the reward or replacing the ultrasonic with noise become a
  one-line config change.

### 5.3 Domain randomisation (per episode)
- wall layout: fixed, as in the lab (D-028, replaces the D-021 random
  layouts). Facing the finish, the room wall is on the left, straight off the
  boards; the start end and the right-hand side are box walls; the finish end
  is open to the room floor. Not randomised: it doesn't change
- boxes: stood end to end with small joints (0–2 cm), a little out of line
  (up to 3 cm back, ±5°), some turned end-on, and a varying share of long
  brown boxes of varying size; no empty slots
- furniture outside the arena (seen over the open end and above the box
  walls): 0–2 chairs, 0–1 table, 0–1 cabinet per layout
- panes: 1–2 of each class (3–6 in total) at random positions in the 2 m
  beyond the start zone; the first metre from the start is normally empty
- panes stand square across the arena, facing the start end: yaw 0–5° off
  and sideways tilt within ±3° (team, D-028)
- pane lean forward or backward (mostly back), margins around the printed
  picture, cardboard (a brace strip, or a backing that usually shows on one
  side only), tape, and brightness. Sheets are hand-cut and taped down, so
  they vary sheet to sheet (D-027, D-028)
- light direction and intensity
- floor tint and shininess (glare)
- background distractor images
- camera mounting: height, tilt, yaw, roll. The fixture is not fully rigid and
  shifts when the robot is handled (the December frames show the horizon 0–4°
  above level). So tilt is randomised per episode over about −5° to +1° (up to
  slightly down), with a small per-step jitter for flex while driving
  (`camera.tilt_range_deg`, `tilt_jitter_deg`). This also bears on the crop band (Q11)
- the ultrasonic sensor in the bottom of the view, turning with the steering
  (§5.4) and blurred as it is out of focus
- camera image augmentation on every frame: sensor noise, JPEG compression,
  slight blur or sharpening, brightness, contrast and white-balance jitter
  (needed to match real frames, §5.5)
- floor detail, all labelled as free floor so that marks and shadows are not taken for obstacles:
  - pen lines, curved pencil arcs like wheel tracks, fine scratches, tape residue
  - soft shadow patches
  - contact shadows along the bases of boxes, walls and sheets
  Training batches also get random soft shadow blotches (`augment.shadow_prob`).
  Added 2026-12-07 after the v1 floor output appeared to stop at marks and shadows in the robot frames
- small robot dynamics noise and action delay
- measured real end-to-end latency, added once known (§9)

### 5.4 Sensor models
- **Ultrasonic:** planned to turn on its servo with the steering, to look into
  the zone the robot is turning towards (`robot.ultrasonic.yaw_follows_steering`;
  the gain is still to decide, Q13). Two consequences for the sim:
  - the ray cone turns with it
  - the sensor is visible as a blurred blob at the bottom of the camera image,
    and the blob moves with the steering, so the rendered sensor must turn the
    same way
  Several rays across a ~15–30° cone, take the minimum.
  Per-episode offset and gain; per-step noise; dropouts (more likely at steep
  pane angles, because paper reflects sound away); 0–2 step latency. Outputs a
  distance + validity flag.
- **Goal bearing/distance:** in the real robot it comes from ArUco detection, so
  the sim must model marker-not-visible cases (out of field of view, occluded).
  **[OPEN]**: what the policy receives when the marker is not seen (last-seen value
  + age, odometry / dead reckoning, or a validity flag).
- **IR:** model only if it feeds the policy. Otherwise it is e-stop only (Pico).

### 5.5 Sim-to-real check against the robot frames (2026-12-06)
- **The robot camera's field of view is wider than assumed** (D-020). The
  frames are 2000 × 1500 (4:3), and their focal length is about 1420 px. That was
  measured from the vanishing points of two perpendicular corners (photos 105
  and 125; the two estimates agree within 1%, so allow about ±5%). It gives
  about **70° × 56°** (82° diagonal), not the 53° × 41° assumed for a Pi Camera
  Module 3 standard lens cropped to 4:3. Neither Camera Module 3 lens matches
  (standard: 41° vertical; wide: 67°), so the exact camera model and capture
  mode need checking (Q4).
- Lens height is about 0.15 m, from the 0.26 m RS PRO boxes, which matches the
  measured 0.145 m. Reprojecting the floor top-down makes the 5 cm finish tape
  come out straight and 5 cm wide, which checks the height and pitch. The horizon
  sits 0–4° above level between frames: either the mount tilts up slightly or
  the robot pitches on its suspension (Q4, Q11).
- The dark blur at the bottom of many frames is the ultrasonic sensor on its
  servo, a few cm from the lens and far out of focus. It moves sideways, and
  leaves the view when the servo turns far. The sim models it: the sensor turns
  about its pivot and its pixels are blurred. Its rendered position sits a
  little higher than the real blob, so it still needs tuning.
- Textures from the frames (`scripts/make_lab_textures.py`):
  - room wall with skirting
  - long brown box
  - carpet, reprojected top-down
  - RS PRO box and floor textures recoloured to match the frames
  The sim lighting is kept nearly flat (ambient 0.95) because the frames' own
  lighting is already in the textures. Rendered floor colour now matches the
  frames row by row (median RGB about 200/199/196 just ahead of the robot).
- `scripts/compare_sim_real.py` puts both sets through the CNN preprocessing
  (whole frame, 256 × 192, bottom half) and compares them. Results, sim renders
  at the measured field of view vs the 36 distinct frames:

  | | plain renders | renders + camera augmentation |
  |---|---|---|
  | floor colour by row | matches | matches |
  | edge strength (real 8.5) | 4.7 | 8.4–8.6 |
  | colour-histogram distance (0 = same) | 0.35 | 0.18 |
  | sim-vs-real classifier accuracy (50% = can't tell) | 100% | 97–99% |

  Camera augmentation here means noise, JPEG compression, blur or sharpening,
  and brightness, contrast and white-balance jitter. It matches the edge
  statistics and halves the histogram distance, so **training must use it**.
- The classifier still separates the sets. With 36 real frames and about 340
  features it picks up any consistent difference. The ones found:
  - composition: the frames were taken around obstacles, so 71% of each frame
    is floor, against 61% for random sim poses
  - the shape of the sensor blob
  - floor scuffs and tape residue, which the sim lacks
  It is a strict check that does not say whether the encoder will transfer. The
  real test is the encoder trained on sim and scored on labelled real frames.
- Matched views: photos 090 and 003 rebuilt in the sim at the same camera pose
  line up closely at the CNN input (wall, skirting, tape, carpet, pane positions).
  See `scripts/out/sim_real/matched_side_by_side.png`, generated locally.

---

## 6. Training plan

### 6.1 Stage 1: supervised encoder pretraining
- Dataset rendered from the randomised sim, labels from segmentation and poses.
- Obstacle head: 8 bearing bins × (presence, class, distance).
- Floor head: free-floor distance in ~8 image columns.
- Validate on synthetic held-out data **and** the real test set (§8.1) to measure
  the sim-to-real gap early.
- **Implemented (2026-12-07, D-022):**
  - Data: `perception/dataset/generate.py` renders 30,000 frames from random
    layouts, 20 camera poses per layout, in about 1 minute on 8 cores. Labels
    come from `perception/dataset/labels.py`:
    - per bin: presence, class (or −1 when the picture is not visible) and
      distance of the nearest sheet
    - free-floor distance per bin
    - whole-sheet boxes for YOLO
  - Model: `perception/model.py`, about 231k parameters.
    - depthwise-separable CNN on the 3 × 96 × 256 crop
    - keeps 16 columns of width, averages over height, then a 128-feature
      projection
    - linear heads on the features
  - Training: `perception/train.py`, AdamW with cosine decay, 40 epochs.
    - augmentation per batch: flip with mirrored bins, colour, blur or
      sharpening, noise, softening
    - checkpoints and resume; ONNX export
    - a prediction sheet on the robot frames
  - Speed: about 90 s per epoch on the 9800X3D CPU, so about 1 hour in total.
  - First result after one epoch, on held-out sim frames:
    - presence F1 0.91
    - class accuracy 0.79 (human 0.61, car 0.87, building 0.85)
    - distance error 0.25 m
    - free-floor error 0.28 m
  - On the robot frames, with no real labels, it already picks out most cars
    and nearby buildings. Edge-on human sheets are often called cars.
  - The ONNX encoder takes about 0.2 ms per frame on the PC CPU. Pi 5 timing is
    still to measure.

### 6.2 Stage 2: RL with the encoder frozen
- PPO on the policy MLP, encoder frozen.
- Log convergence (return, success rate, collision rate, episode length) to TensorBoard.
- **Implemented (2026-12-09, D-025):** package `rl/`, launcher `train_policy.py`,
  configs `configs/train_policy*.yaml`.
  - Environment (`rl/env.py`): kinematic bicycle model at 10 Hz, robot camera
    render → frozen encoder (ONNX) → 48 `head_obs` values, ultrasonic ray cone
    on the steering servo, collision tests on the floor plane (0.30 × 0.20 m
    envelope against box and sheet footprints), reward from §6.3.
  - Robustness: per-episode speed and steering gain, servo trim, an extra step
    of latency, camera tilt and roll; an encoder-error model on `head_obs`
    (distances read up to 1.45× long, misses, phantom obstacles, class swaps),
    sized from the robot-frame results.
  - Observation (`rl/obs.py`, written to `obs_spec.json` with each run for the
    robot code): `head_obs`, ultrasonic distance + valid flag, previous action,
    dead-reckoned heading (since the robot was put down, D-029); the last 4
    frames stacked.
  - Starts (D-029): a quarter as in the test (first plaque, any heading except
    towards the exit), the rest anywhere the robot fits, mostly facing the
    finish; evaluation uses test-like starts only.
  - PPO (`rl/ppo.py`): clipped objective, GAE, asymmetric critic (true pose and
    a 15-ray scan with the class of each hit), checkpoint/resume, TensorBoard,
    ONNX export of the actor.
  - Evaluation (`rl/evaluate.py`): the exported ONNX actor on 200 held-out
    layouts, with and without the encoder-error model; success, collisions per
    class, closest approach per class, top-down trajectory sheets and
    animations. `rl/compare.py` compares runs.
  - Speed: about 830 environment steps per second with 12 worker processes on
    the 9800X3D desktop, so 3 M steps take about an hour.
  - Check run (400k steps, baseline, 8 minutes): training-episode success rose
    from 5% to about 50%, collisions fell from 79% to about 40%.
  - Curriculum (D-032, 2026-12-12): sheets per episode grow from 0 to 6 as the
    success rate rises. Logged as `curriculum/level` and `level_success_rate`
    in TensorBoard and `log.csv`.

### 6.3 Reward (initial idea, to iterate)
- **+** progress towards the goal (change in distance)
- **−** time penalty per step
- **−** collision penalty (and episode end). This is the baseline. A variant
  where hitting a pane is penalised by class but does not end the episode, so
  the robot can drive over one when the way is blocked, is a stretch
  experiment once the baseline converges (D-016)
- **+** success bonus on reaching B
- **−** class-dependent clearance penalty: **human > car > building**
Weights and clearance radii are **[OPEN]**. Record each reward change in the
decision log (the report must justify the reward design).

### 6.4 Stage 3 (optional): fine-tune
- Unfreeze the encoder at ~10× lower learning rate.
- Keep the result **only if real-test-set head scores do not drop**.

---

## 7. Safety, ethics and responsible AI

### 7.1 Safety architecture (defence in depth)
1. **Independent e-stop on the Pico** using ultrasonic/IR. (2026-12-09: the team's firmware already refuses forward commands under 15 cm on its own ping; the sim models it, `guard_cm`.) It overrides the Pi's
   commands, so it still works if the vision pipeline or the policy crashes.
2. **Watchdog:** the Pico stops the motors if the Pi stops sending commands
   (timeout **[OPEN]**).
3. **Confidence-based slowdown:** reduce speed when detections are uncertain
   (e.g. low obstacle-head confidence or high entropy). Implemented as a
   runtime layer between policy and motors.
4. Class-aware clearance learned through the reward (human gets the widest margin).

### 7.2 Topics for the report
- **Bias:** lighting (window glare, time of day), class imbalance in the
  generated data, and having one image per class. The model may learn
  "this picture" rather than "human".
- **Reliability and robustness:** sim-to-real gap, ultrasonic dropouts on
  angled paper, glossy-floor glare.
- **Novel situations:** unseen object types, a moving person, a missing ArUco
  marker. What does the system do, and how does it fail safe?
- **Responsible AI:** honest reporting of failure cases, the limits of a
  picture-on-paper proxy for real road users, and the GenAI declaration.

---

## 8. Evaluation plan

### 8.1 Perception (aux heads)
- **Real test set:** 50–100 frames from the robot camera. Ground truth from ArUco
  markers on the pane stands (hidden or cropped from the scored images).
- Metrics: precision/recall/F1 for presence, class accuracy + confusion matrix,
  bearing and distance error, floor-distance error.
- Report **synthetic vs real** for every metric (the sim-to-real gap).

### 8.2 RL
- Convergence curves (TensorBoard), several seeds if compute allows.
- Sim success / collision rate on held-out randomisation seeds.

### 8.3 Real trials
- Success rate, collision rate, completion time.
- **Minimum clearance per obstacle class**, the evidence for class-dependent behaviour.
- Repeatability across many runs (number of trials and layouts **[OPEN]**).
- Log conditions per trial (time of day / lighting) for the bias discussion.

### 8.4 Ablations
- Ultrasonic input replaced by noise.
- (Optional) frozen vs fine-tuned encoder; Design A vs B if both exist.

### 8.5 Failure scenarios and test cases
Maintained in `docs/FAILURE_SCENARIOS.md` (required deliverable).

---

## 9. Deployment
- Export encoder + policy to **ONNX** and run them with **ONNX Runtime** on the Pi at **10 Hz**.
- **Lock the camera's exposure and white balance** (Picamera2) so the input
  distribution is stable.
- **Measure real end-to-end latency early** (capture → inference → motor
  command) and add it to the sim's action delay.

---

## 10. Timeline and milestones

| Week | Dates | Milestones |
|---|---|---|
| 1 | 12–18 Nov | Repo + docs; MuJoCo arena with headless rendering; arena measurements and texture photos; hardware bring-up (motors, camera, ultrasonic, Pico e-stop) |
| 2 | 19–25 Nov | Panes + randomisation + dataset generation; encoder pretraining; real test set captured and labelled |
| 3 | 26 Nov–2 Dec | RL training. **Decision A vs B on 2 Dec** |
| 4 | 3–9 Dec | Deployment on the robot; sim-to-real fixes; first real trials |
| 5 | 10–18 Dec | Evaluation trials; video; report; reflections; ZIP. **Submit by 12:00, 18 Dec** |

Risk notes:
- Week 4 is the only slot for sim-to-real fixes. Hardware bring-up and latency
  measurement in week 1 protect it.
- CPU-only training: test PPO throughput early (steps/s with rendering) and decide
  on Colab before week 3.
- Write the report alongside the work (lit review in weeks 1–2), not all in week 5.

### 10.1 Suggested workstreams (team size **[OPEN]**)
| Stream | Scope |
|---|---|
| S1 Simulation | MuJoCo arena, textures, randomisation, sensor models, Gymnasium env |
| S2 Perception | dataset generation, encoder + heads, real test set, perception metrics |
| S3 RL | reward design, PPO training, Design B 2D sim, convergence analysis |
| S4 Hardware & safety | motors, camera, Pico e-stop + watchdog, ONNX deployment, latency |
| S5 Evaluation & report | trial protocol, logging, failure scenarios, lit review, video |

- 3 people: S1+S2 / S3+S5 / S4
- 4 people: S1 / S2 / S3 / S4, with S5 shared
- 5 people: one stream each

Everyone owns at least one clearly attributable technical piece, which the
individual reflection needs.

---

## 11. Open questions

| # | Question | Blocks |
|---|---|---|
| Q1 | ~~Raspberry Pi model?~~ Answered 2026-12-09: Pi 5 | ONNX speed, camera stack |
| Q2 | ~~Drive type?~~ Answered 2026-11-13: car-like, front-wheel steering on a servo, rear-wheel drive. Minimum turning radius **0.214 m** (given 2026-12-09; first estimated at about 0.50 m), giving about 35° maximum steering in the bicycle model if measured at the rear-axle centre (37.7° if measured at the robot's centre). The encoder data so far (v1–v3b) turned the ultrasonic sensor only ±16.7° with the steering; the next dataset uses ±35°. Still open: which point that radius was measured to, left/right symmetry, the servo-command-to-curvature curve, top speed, and whether motor control runs on the Pi or the Pico | action space, sim dynamics, safety design |
| Q3 | Add an IMU (gyro yaw rate)? | policy input, odometry |
| Q4 | Camera: height 0.145 m (corrected 2026-11-13 from 0.16 m), 0.13 m behind the front bumper, level, fixed mount (answered). Still open: the December robot frames measure about 70° × 56° (f ≈ 1420 px at 2000 × 1500), which matches neither Camera Module 3 lens at 4:3 (standard 53° × 41°, wide about 83° × 67°). Confirmed 2026-12-06: a Camera Module 3 on the Adeept kit. A 56° vertical view is more than the standard lens can see at all (41° is its full sensor height), so either it is the **Wide** version, whose full height is 67°, cropped about 20% by the Adeept code's camera settings (a cropped sensor mode or ScalerCrop), or the measurement is off. To settle it: (1) `rpicam-hello --list-cameras` (older images: `libcamera-hello --list-cameras`) shows `imx708` or `imx708_wide`; (2) find the Picamera2 configuration (size, sensor mode, ScalerCrop) in the robot code; (3) a quick tape-measure test: robot facing a wall at a known distance, mark where the image's left and right edges fall, hfov = 2·atan(half-width / distance). The deployment must use the same settings as the frames the sim is matched to. 2026-12-09: a field of view of 66° × 41° was given. That is the datasheet figure of the **standard** Camera Module 3 lens at its native 16:9 (4608 × 2592). Cropped to 4:3 the standard lens gives about 52° × 41°, narrower than the frames in both directions: the vanishing-point measurement gives 70° × 56°, and the standard lens cannot see 70° horizontally at 4:3 at all. The matched sim/real pairs (`scripts/match_real_frames.py`) line up at 55.7° vertical across near and far features, and a 41° camera would make the encoder read distances about 30% short at every range, whereas the real-frame errors are overestimates at mid range only. So either the robot has the Wide lens (cropped), or the frames in `samples/` were taken with different settings from the ones quoted. The sim keeps 55.7° vertical until checked. **2026-12-09: the robot has the standard lens (seen), so 56° vertical is impossible on the robot (41° is the whole sensor).** The `samples/` frames are WhatsApp copies (2000 × 1500, no metadata), and their geometry, 70° × 56° (82° diagonal), matches a phone main camera such as the Pixel 8 Pro's (82° diagonal) almost exactly. To confirm with whoever took them. If they came from a phone, the sim camera and encoders v1–v3b were matched to the phone, not to the robot. The robot camera view must then be chosen (default 36° × 28°, whole sensor 52° × 41° at 4:3 or 66° × 41° at 16:9), the sim set to it, and real frames for checks captured with the robot's own capture code. Tilt: the fixture is not rigid, so tilt is randomised rather than calibrated (§5.3) | sim camera, crop band |
| Q5 | ~~Exact box dimensions?~~ Answered 2026-11-13: 36 × 26 × 12 cm. 2026-12-07: box walls are rearranged by people and the test-day layout is unknown, so corners, gaps and the long brown boxes are randomised rather than measured (D-021). Closed | wall model |
| Q6 | ~~Action space: discrete or continuous?~~ Proposed 2026-12-09 (D-025): continuous [steer, speed] in [−1, 1], speed always forward within a range. Still open: the robot's real top and minimum speed, and the servo command → wheel angle curve **2026-12-15 (D-041): third round uses three speed states (forward 35–38 %, stop, reverse 36 %) at the measured ~0.25 m/s; the car does not move under 28 %.** | PPO setup, deployment |
| Q7 | Team size and roles? | workstreams |
| Q8 | ~~Where are Point A and Point B?~~ Answered 2026-11-13: start around the centre of the first plaque (box end), facing +x; finish = crossing the black line on the last plaque. Still open: the real spread of start positions and headings, and whether the far end is open or walled in the lab **2026-12-11 (team): in the test the robot is put down on the first plaque at a random heading: towards the room wall, the start box wall or the side box wall, and rarely if ever towards the exit. So it must turn round and find the exit itself.** The far end is open (Q21). **Decided 2026-12-11 (team, D-029): the robot is not told which way it faces; it finds the exit by sight. Training starts at random places wherever the robot fits, mostly facing the finish, plus 25% test-like starts; evaluation uses test-like starts only.** **2026-12-15 (D-039): 40% test-like starts in the third round; 31–55% of them need reversing or a 3-point turn.** Still a guess: how far from "towards the exit" a test start can be (60° assumed) and how close to a wall the robot may be put down (8 cm assumed) | env reset, evaluation |
| Q9 | Any arena rules for the demo (time limits, allowed markers, number of obstacles)? Partly answered (team, 2026-12-16): 3–6 sheets, ideally handle 6. Time limits and markers still open. | ArUco use, evaluation |
| Q10 | ~~Arena size?~~ Answered 2026-12-08: 2.41 m long × 1.11 m wide (inner), consistent with the ≈ 1.2 m estimated from photo 090. x runs along the 2.41 m length. Still open: the size of each floor board, and the exact finish-tape position (5 cm in from the east end is estimated) | sim, labels |
| Q11 | Crop band: exactly the bottom half (rows 96–192), or start a few rows above the horizon as margin for pitch error? | encoder input |
| Q12 | Goal input. The finish is a line across the arena, so the robot mainly needs its heading relative to +x and its progress along x, not a bearing to a point. Options: an ArUco marker beyond the line; heading from an IMU or wheel odometry; seeing the line itself. And what does the policy get when that source is lost? 2026-12-09 (D-025): the policy gets a heading estimate from dead reckoning on its own commands (no new hardware), and the sim models its drift (unknown speed and steering gain, servo trim, latency, start heading error). An IMU or a marker can replace it later through the same input **2026-12-11 (D-029): the start heading is unknown in the test (Q8), so the heading input is now how far the robot has turned since it was put down (`obs.heading: since_start`), dead-reckoned the same way; the exit direction comes from the camera.** | obs design, sim, D-007 |
| Q13 | Ultrasonic and IR models, mounting, and which board reads them? Ultrasonic mounting known: servo pivot 8 cm behind the bumper, sensor 2 cm in front of it, 11.5 cm high. Plan (2026-12-06): turn it with the steering. 2026-12-09: HC-SR04; the team's driving code aims it along the steering (×1, 15° steps, ±30°, at most every 0.25 s), as the sim now does. A gain of 1 points it at the spot about 2 × wheelbase = 0.3 m ahead along the curved path. Still open: the servo's speed | sensor model, e-stop |
| Q14 | ~~Pi↔Pico link and watchdog timeout?~~ Answered 2026-12-09 by the team's code: JSON over USB serial, motors stop 0.4 s after the last command | safety |
| Q15 | Convergence criteria for the week-3 A/B decision? | D-001 |
| Q16 | Reward weights and per-class clearance radii? Proposal to decide: two tiers instead of three (human gets a wider soft margin; car and building share one), with an unreadable pane treated as human. The classifier stays three-class either way | RL |
| Q17 | Number of real trials and layouts for evaluation? | evaluation |
| Q18 | Desktop OS (Linux / Windows / dual boot)? Does PyTorch ROCm work on the 9070 XT there? | D-010 |
| Q19 | Pane sizes. Sheet heights compared with a Pixel 8 Pro: building = phone height (16.3 cm), human ≈ bottom of the camera bar (≈13 cm, estimate), car ≈ bottom of the power button (≈10.5 cm, estimate). The sheet is a white card with a wide margin. 2026-12-07: sheets are cut out by hand and taped to the floor, so sizes, margins and lean are randomised around these heights rather than measured (D-021). Still worth knowing for D-014: roughly how big the **picture** is on a typical human sheet, since it sets how many pixels the human gets. At the measured 70° × 56° view (D-020) the human drawing gets about 25% fewer pixels than estimated earlier. **2026-12-11 (D-027): the pictures are printed, so the picture size is the same on every sheet of a class (team); only the hand-cut sheet around it varies.** Picture heights estimated from robot frames with the measured camera: human ≈ 0.112 m, car ≈ 0.088 m (two frames agree within 3%), building ≈ 0.135 m. To do: measure the three printed pictures with a ruler (height of the drawing's bounding box) and put the values in `configs/arena.yaml` `panes.classes.*.picture_height` | pane model, labels, D-014 |
| Q21 | Which sides are closed during runs? (The black line is the finish line, answered 2026-11-13.) Lab layout read from the December photos and now in `configs/arena.yaml`: north = room wall with skirting, east = finish tape, then about 1.5 m of carpet, then the room wall, south and west = boxes. 2026-12-07: the box walls get moved and the test-day layout is unknown, so this layout is one of the randomised options, not the only one (D-021). **Answered 2026-12-11 (team): this is the arena, and it won't change.** Facing the finish, the room wall is on the left, straight off the boards. The start end (first plaque, always empty) and the right-hand side are box walls, boxes end to end. The finish end is open: black tape, then the room's normal floor. The sim uses only this layout (D-028). Still worth measuring once, as they don't move: the skirting height (estimated 0.09 m), the floor boards' size and the finish tape position | wall model, A/B positions, background |
| Q22 | What clearance applies to a pane whose class cannot be read (seen edge-on, or too far away)? The back is not an issue: it shows the same picture as the front | reward, safety |
| Q23 | Running over panes (D-016): does the brief or the demo allow it, and how is it scored? Should hitting the human end the run? What does the Pico e-stop do when the policy chooses to drive over a pane? What happens when the robot hits a box wall? | reward, e-stop design, evaluation |
| Q24 | Real labelled frames (`data/real_lab_1211/labels.yaml`, from the 2026-12-11 lab runs): 220 frames from four runs, all 640 × 360 full-sensor 16:9, labelled for presence and class only (159 with sheets, 61 without; 20 dropped because the camera was lifted, the robot was on a table, a leg or hand covered the view, or another robot was in the way). Unreadable sheets were checked by the team on 2026-12-11, and only one is left as presence-only: an edge-on building sheet whose brown tape and cardboard backing show before the picture. The red and white RS component boxes, the other teams' robots, chairs, shoes and legs are labelled as **not obstacles**, so the encoder learns to ignore them. ~~Is that right?~~ **Answered 2026-12-11 (team): boxes are only ever the arena walls, never obstacles inside the arena.** The labels stand. Boxes stay out of the obstacle head and are handled by the free-floor head as walls, as in the sim. Every frame mentioning them has "RS box" in its note, in case this ever changes | real-label training, encoder |
| Q25 | No real distance ground truth yet: the labelled robot frames have presence and class only, and the earlier distance checks were on phone photos (D-027). **Tilt, 2026-12-11, from the lab frames themselves:** the RS boxes are 0.26 m tall and the lens (0.145 m) sits between their bottom and top edges, so at any image column, horizon row = bottom − (0.145 / 0.26) × (bottom − top). This needs no focal length. Over 33 frames with box walls from two runs, the horizon is at rows 199–208 of 360, i.e. the camera points **2.2–3.2° up** (median 2.6° and 2.8°; 2.9° and 3.2° with the box-to-lens ratio from `fov_check`), the same in both runs, with no downward tilt. The sim's 1–5.5° up range covers this. Side findings: that ratio comes out at 0.535 rather than 0.558, which suggests a lens height of about 0.139 m. That doesn't change floor-row distances (they depend only on f × lens height, measured as 73.9), but sheets would look about 4% larger than in the sim, within its ±8% size range. The long plain boxes come out about 0.31–0.32 m tall. **Still open:** the encoder's distance error on real frames. Option 1: distances from these frames (each sheet's base row with its frame's horizon), about ±7% at 1 m and ±15% at 2 m, enough to catch a bias. Option 2, exact: tape marks at 0.5, 1.0, 1.5 and 2.0 m with a sheet on each, captured with the robot's own code **2026-12-11, free-floor output of encoder v5 measured on the real frames** (`scripts/real_floor_check.py`): the RS boxes are 0.26 m tall, so in each image column the distance to a box wall is f × 0.26 / (box height in pixels), whatever the tilt. 55 bins from 29 frames, walls 0.7–1.8 m away: at 0.6–1.0 m the output is right (×1.02, error +0.02 m); at 1.0–1.5 m it reads 20% short (−0.23 m); at 1.5–2.2 m 27% short (−0.46 m). On sim validation the same encoder is unbiased at every distance and tilt, so this is a sim-to-real gap. Possible causes, not yet tested: the glossy boards reflect the box walls (the sim floor reflects nothing); for walls closer than about 2.4 m the box tops fall above the 320 × 90 crop, so the encoder has to judge the pitch from other cues. The review sheets drew the free floor for a level camera, about 12 px (at 180 rows) above where it belongs on the real frames; they now use the measured pitch (`camera.real_tilt_deg`, 2.8° up). Consequence for the policy: its encoder-noise model assumed the floor reads long (`floor_scale` 0.95–1.35); v5 reads short at range. Obstacle (sheet) distances on real frames are still unmeasured | encoder distance, camera tilt range, reward |
| Q20 | ~~Robot footprint?~~ Answered 2026-11-13 (±1 cm): 0.28 × 0.17 m, wheelbase 0.15 m; camera 0.13 m and ultrasonic pivot 0.08 m behind the bumper (sensor on a 2 cm radius, 0.115 m high); line sensor 5 cm ahead of the front axle. An earlier rounded figure of 0.30 × 0.20 m is kept as the padded collision envelope (D-017). Front axle 0.08 m behind the bumper (2026-11-13), so the rear axle is 0.23 m behind it. Still open: whether the ultrasonic sweeps during runs or stays forward | collision checks, dynamics, sensor model |

---

## 12. Decision log

Format: **ID · date · decision**. Why, alternatives, status.
Status: *accepted*, *proposed* (pending team agreement) or *superseded by D-xxx*.

**D-001 · 2026-11-12 · Design A (pixel features → PPO) primary, Design B (detector outputs → PPO in 2D sim) fallback**
- Why: A is a richer, more original use of learned features and is end-to-end
  learnable. B de-risks RL convergence because it trains quickly without
  rendering. Sharing the encoder and heads means the fallback costs little.
- Alternatives: B only (lower risk, less original); end-to-end pixel RL without
  pretraining (very sample-hungry on CPU).
- Status: accepted. Switch decision at the end of week 3.

**D-002 · 2026-11-12 · Classification fused into the model (implicit), shown through class-dependent behaviour**
- Why: confirmed with the lecturer as acceptable. Avoids a separate detector
  pipeline. The aux obstacle head still gives explicit class metrics.
- Alternatives: separate explicit classifier feeding a rule-based or RL planner.
- Status: accepted.

**D-003 · 2026-11-12 · MuJoCo with an all-mesh arena (no Gaussian splats)**
- Why: fast headless rendering, built-in segmentation for automatic labels, and
  full control of randomisation.
- Alternatives: Gaussian-splat scene reconstruction (rejected: harder to randomise
  and to get labels from).
- Status: accepted.

**D-004 · 2026-11-12 · Staged training: supervised encoder pretraining with aux heads → RL with frozen encoder → optional fine-tune**
- Why: supervised labels from the sim are cheap and make RL far more
  sample-efficient. The aux heads provide classification metrics.
  Fine-tuning is kept only if real-test scores hold.
- Alternatives: end-to-end RL from pixels; RL from raw sensors only.
- Status: accepted.

**D-005 · 2026-11-12 · Independent Pico e-stop + watchdog overriding the Pi**
- Why: safety must not depend on the ML stack. Hardware-level separation of
  safety from autonomy.
- Alternatives: software-only stop on the Pi.
- Status: accepted.

**D-006 · 2026-11-12 · ONNX Runtime on the Pi at 10 Hz; camera exposure and white balance locked**
- Why: portable, efficient CPU inference. Locked camera settings reduce
  input-distribution shift under changing daylight.
- Alternatives: PyTorch on the Pi; TFLite. **[to evaluate if ONNX causes problems]**
- Status: accepted.

**D-007 · 2026-11-12 · Goal (Point B) marked with an ArUco marker**
- Why: gives bearing and distance to the goal from the camera alone.
- Alternatives: odometry only; fixed known goal + dead reckoning.
- Status: proposed, under review. The goal turned out to be a finish line,
  not a point (§3), so a marker is no longer the obvious choice (Q12).
  Depends on demo rules (Q9).

**D-008 · 2026-11-12 · Real test-set ground truth from ArUco markers on pane stands**
- Why: objective bearing/distance labels without manual measurement. Markers are
  hidden or cropped from scored images to avoid leaking the answer.
- Status: accepted.

**D-009 · 2026-11-12 · Environment API: Gymnasium, code organised in RLGym-style components**
- Why: see §5.2. Standard tooling (SB3/CleanRL, vector envs, checker) and a
  lower integration risk under deadline.
- Alternatives: RLGym v2 TransitionEngine.
- Status: proposed, awaiting team agreement.

**D-010 · 2026-11-12 · Train on the 9800X3D/9070 XT desktop; keep the code Colab-portable**
- Why: 16 threads run many parallel MuJoCo envs. The free Colab tier offers few
  CPU cores, session time limits and idle disconnects, which suits CPU-bound RL
  poorly. Portability (requirements file, `MUJOCO_GL=egl`, relative paths,
  config files, checkpoint/resume) still lets teammates and extra seeds or
  ablations run on Colab.
- Alternatives: Colab as the main trainer (weak CPU, session limits); laptop CPU
  only (slow).
- Status: proposed. Depends on Q18 (desktop OS / ROCm).

**D-011 · 2026-11-12 · Training stays in Python; no C++ port. Speed comes from profiling and parallelism**
- Why: the heavy compute already runs in C/C++ under Python (MuJoCo physics and
  rendering, PyTorch kernels, ONNX Runtime). Python is only the glue. A port
  would cost weeks for, at best, a few-times speed-up on the per-step glue code,
  and the deadline is 18 Dec.
- How to speed up instead: profile first; run envs in parallel processes;
  vectorise per-step Python logic with numpy; keep rendering resolution small.
- Alternatives: C++ training loop (LibTorch + MuJoCo C API). Rejected for time
  and risk; revisit only if profiling shows Python glue dominates *and* the
  fixes above are exhausted.
- Status: proposed.

**D-012 · 2026-11-12 · The code runs on both Linux and Windows; GL backend chosen per OS in `sim/__init__.py`**
- Why: team members use different operating systems. `MUJOCO_GL=egl` is
  Linux-only; on Windows it makes `import mujoco` raise, so the backend cannot
  be hard-coded in each script. Virtual environments are created per machine
  from `requirements.txt` and never copied.
- Alternatives: Linux only (excludes teammates); WSL2 or Docker for Windows
  users (extra setup, GPU/GL passthrough problems, no gain for a pip-only stack).
- Status: accepted.

**D-013 · 2026-11-12 · Arena built programmatically with `mujoco.MjSpec` from a YAML config; panes and robot pre-allocated as mocap bodies**
- Why: wall type per side, box count and pane count are loops over config
  values, which is awkward in hand-written XML. Pre-allocating the maximum
  number of panes and moving them through `data.mocap_pos` lets each episode be
  randomised without recompiling the model. Unconfirmed dimensions live in one
  config file.
- Alternatives: hand-written MJCF file (simple, but every layout change is an
  edit); XML string templating (works, harder to read and validate);
  recompiling a new model per episode (simplest randomisation, slower resets).
- Status: proposed.

**D-014 · 2026-11-13 · Camera pipeline: 2304×1296 sensor mode → central 4:3 crop (1728×1296) → 256×192 → keep the bottom half (256×96)**
- Why 4:3 (team decision, 2026-11-13): it lightens the encoder for Pi 5
  inference and for training. Because the crop keeps the full sensor height,
  the vertical FOV stays 41° and the same pixels cover a narrower 53°
  horizontal view, so each obstacle gets as many pixels as before from a
  smaller image. Measured in the sim (human picture estimated 12 × 4 cm):

  | Render | CNN input | Pixels | Human at 1 m | Human at 2 m | Car at 2 m |
  |---|---|---|---|---|---|
  | 384×216 (16:9) | 384×108 | 41,472 | 13 × 34 | 6 × 17 | 23 × 16 |
  | 320×240 (4:3) | 320×120 | 38,400 | 14 × 38 | 7 × 20 | 26 × 18 |
  | 256×192 (4:3) | 256×96 | 24,576 | 11 × 31 | 6 × 16 | 21 × 15 |

  256×192 matches the 16:9 384×216 at 2 m with 41% fewer pixels.
  Note (2026-11-13): this table assumed a 12 × 4 cm human picture. The sheet
  heights given later (Q19) suggest the drawing is nearer 8 × 3 cm, which
  scales every human figure above by about two-thirds. Revisit once the
  pictures are measured; 320×240 is the first step up if needed.
- Cost: the horizontal view narrows from 66° to 53°. At 1 m ahead the camera
  sees a band about 1.0 m wide instead of 1.3 m, so obstacles beside the
  robot leave the view sooner while it turns past them.
- Why 2304×1296: it is the binned mode that keeps the full field of view;
  smaller sensor modes crop the sensor further, which would not match the sim
  camera. The 4:3 crop must be set explicitly on the robot (Picamera2
  ScalerCrop, central region of the sensor) and checked against a sim render. The camera is level at 0.145 m (first given as 0.16 m; the pixel figures above
  used 0.16 m and change only slightly) and the
  mount cannot be pitched, so the floor and any object shorter than 0.145 m
  project below the image centre; the top half holds mostly box tops and
  window, the main glare source.
- Alternatives: 16:9 at 384×216 (wider view, 1.7× the pixels; the earlier
  choice); 4:3 at 320×240 (slightly larger obstacles, 1.6× the pixels);
  16:9 at 256×144 (human only 3 px wide at 1.85 m); pitch the camera down
  (mount does not allow it); full frame instead of the bottom half (twice the
  pixels, mostly window).
- Status: accepted (4:3). Exact size depends on the real pane sizes (Q19) and
  on encoder speed on the Pi 5, which is unmeasured; exact rows on Q11.
- Checked 2026-11-13 against the turning radius (about 0.5 m, D-017): the
  robot only drives forward and turns gently, so what it can reach in the
  next 0.5–1 m lies mostly inside the 53° view; the 13° lost from 66° matters
  little. Neither view sees beside the robot, so a pane being passed leaves
  the view in both cases; the ultrasonic, or a short memory of past frames,
  covers that. The pixel saving of 4:3 over 16:9 at the same detail per
  degree is only about 15%; the real gain is detail on the human picture.

**D-015 · 2026-11-12 · Pane model: white paper sheet + picture layer on one body, randomised margins and lean; true curvature deferred**
- What: each pane is a white box geom (the sheet) with a thin textured box
  geom (the picture) on each face. The back copy is turned 180° about the
  vertical axis so it reads un-mirrored, as on the real prints. Per episode the sheet size, the
  picture's size and position on the sheet, and the pane's pitch, roll and yaw
  are randomised by editing model and mocap arrays, with no recompile. The
  body origin is on the sheet's bottom edge, so pitch leans it about the floor.
- Why: the real prints have a wide white margin of unknown and varying size,
  so the margin cannot be baked into the texture. Two geoms also give separate
  segmentation IDs for "paper" and for the class picture, which makes the
  labels cleaner. Bending is approximated by leaning the flat sheet: it
  reproduces most of the foreshortening, and MuJoCo primitives cannot curve.
- Alternatives: margin baked into the texture (fixed margin, or one texture
  per variant); curved mesh sheets with several fixed curvatures (closest to
  reality, more work, curvature fixed at compile time); recomposing and
  re-uploading the texture each episode (flexible, untested on 4.0.1).
- Status: proposed. Revisit curvature if the real perception test set shows a
  gap on bent panes. Ranges in `configs/arena.yaml` are placeholders (Q19).
- Blind case: a pane seen edge-on shows no picture from either side, so the
  class cannot be read at that angle.

**D-016 · 2026-11-12 · Baseline: any collision ends the episode. Stretch: pane collisions penalised by class without ending it**
- Baseline: every collision is penalised and ends the episode. It is the
  simplest rule to train and gives an unambiguous collision rate. Termination
  is a switch in the reward/done config, so the stretch variant is a config
  change, not a rewrite.
- Stretch variant, what: a pane collision costs a class-weighted penalty (human far above car
  and building) and the episode continues. The penalty for a car or building
  must exceed the cost of the longest detour, so driving over one only pays
  when no free path exists.
- Why: the obstacles are paper, and layouts can block every free path. A
  policy that can only stop or fail there is less useful than one that picks
  the least harmful option, and choosing a car or building over a human is
  direct evidence of class-dependent behaviour.
- Alternatives within the stretch: non-terminal for car and building,
  terminal for human (the safer variant, Q23).
- Why it is not the baseline: it adds four pieces of work on top of the
  riskiest part of the project (RL convergence by 2 Dec). Training must include blocked layouts, or the behaviour is
  never learned; evaluation must report avoidable and forced collisions
  separately; the sim needs a rule for what a hit pane does (proposed: it is
  counted once and then lies flat); the Pico e-stop in §7.1 would stop the
  robot before any pane, so it conflicts with this as currently designed.
- Status: baseline proposed; stretch attempted only if the baseline has
  converged before the 2 Dec decision point. Open points in Q23.

**D-017 · 2026-11-13 · Robot model: car-like kinematics on a mocap body, padded collision box**
- What: the sim robot is a mocap body moved each step by a kinematic bicycle
  model (speed and steering angle in; pose out, turning about the rear axle,
  wheelbase 0.15 m). Collisions are checked against a 0.30 × 0.20 m box, the
  measured 0.28 × 0.17 m body plus about 1–1.5 cm on each side. The camera is
  mounted 0.13 m behind the bumper at 0.145 m.
- Why: the robot steers like a car and cannot turn on the spot, so the action
  space is (speed, steering) and the turning radius limits which layouts are
  passable. A kinematic model is fast, needs no wheel or friction tuning, and
  keeps episodes on mocap with no recompile (D-013). The padding absorbs the
  ±1 cm measurement error and gives a small safety margin.
- Alternatives: simulated wheels with actuators and friction (closer to the
  real dynamics, much more tuning and slower); differential-drive kinematics
  (wrong for this robot).
- Inputs so far: front axle 0.08 m behind the bumper, rear axle 0.23 m;
  minimum turning radius about 0.50 m, so about 16.7° maximum steering.
  Wheel positions beyond the wheelbase are not needed: the bicycle model
  merges the two front wheels into one. Still needed: a calibration of servo
  command to turning radius at a few settings each side (Q2). Speed and steering noise are added later as domain
  randomisation, tuned against logged runs on the real robot.
- Status: proposed.

**D-018 · 2026-11-13 · Design B uses a YOLO detector, developed in parallel; one shared sample generator**
- What: Design B's perception is an Ultralytics YOLO detector (boxes for
  human, car, building) instead of the shared encoder's heads. A teammate
  develops it alongside Design A. Rendered samples and their labels come
  from one generator on main that writes a neutral per-image record (class,
  box, distance, bearing per pane, from the segmentation render and the
  scene geometry). Small exporters turn it into the YOLO format and into the
  encoder's auxiliary-head labels.
- Why: running both designs at once removes the wait for the week-3 switch.
  One generator means both designs train on the same scenes and the same
  label rules, so the comparison in the report is fair, and arena fixes reach
  both.
- Repo layout: shared code (arena, generator, reward, evaluation) on main;
  YOLO-specific training code in `perception/yolo/`, also on main. Branches
  are kept short-lived and merged often, rather than one long-lived YOLO
  branch that drifts from arena changes.
- Alternatives: B as originally planned (the encoder's own heads, switched to
  only at week 3); a separate generator per design (duplicated work and
  labels that can disagree).
- Open: YOLO model size and frames per second on the Pi 5; whether the box is
  the whole sheet or only the picture (proposed: whole sheet, since that is
  what the robot must avoid).
- Status: proposed.

**D-019 · 2026-12-06 · Sim arena updated to the lab photos; colours calibrated to them; camera augmentation required**
- What:
  - The arena config now follows the lab layout seen in the December photos:
    - north side: room wall with skirting
    - east end: carpet, then the room wall
    - south side and west end: RS PRO boxes plus long brown boxes
  - New textures from those photos: wall with skirting, long box, carpet.
  - The floor and RS PRO box textures are recoloured to the photos (`*_lab.png`).
  - The sim lighting is kept nearly flat, because the photo lighting is already
    in the textures.
  - `scripts/compare_sim_real.py` measures the gap at the CNN input.
  - Training adds camera augmentation (§5.3).
- Why: the comparison (§5.5) showed plain renders differ from the robot frames
  in colour and lack camera effects. The recolouring makes the floor colour
  match row by row, and the augmentation matches the edge statistics and halves
  the colour-histogram distance. The old trunking-wall location is no longer
  where the arena stands.
- Alternatives:
  - Keep the old textures and rely on heavy colour randomisation only. That is
    simpler, but it wastes model capacity on colours the lab never shows.
  - Physically based lighting tuned to the room. That is more realistic, but
    costs much more time for a crop that only shows the floor and wall bases.
- Limits: a simple sim-vs-real classifier still tells the sets apart, mostly
  through composition and the sensor blob, so transfer has to be confirmed with
  the trained encoder on labelled real frames. The layout, inner width,
  skirting height and long-box size are estimates (Q5, Q10, Q21).
- Status: proposed.

**D-020 · 2026-12-06 · Sim camera field of view set to the measured robot camera: 55.7° vertical (about 70° × 56°)** (superseded by D-026)
- What: `camera.fovy_deg` goes from 41° to 55.7°, measured from the December
  robot frames (f ≈ 1420 px at 2000 × 1500). The 4:3 aspect, 256 × 192 render
  and bottom-half crop of D-014 stay. The sim also models the ultrasonic sensor,
  which this wider view takes in at its bottom edge (blurred, moving with the servo).
- Why: the encoder must be trained on the view the robot actually has. At 41°
  the sim would show a narrower, more zoomed-in scene than the real camera.
- Consequences:
  - Each degree gets about 25% fewer pixels: 256 px over 70° is 3.7 px per
    degree, against 4.8 at 53°. The human picture shrinks accordingly, so the
    D-014 fallback of 320 × 240 becomes more attractive (Q19).
  - The robot sees the floor from about 0.28 m ahead of the lens (was 0.39 m),
    which narrows the near-field blind zone.
  - The wider view also takes in more of the side walls while turning.
- Alternatives: keep 41° and crop the real frames to it on the robot. That
  gives more pixels per degree on the same input size, but throws away
  peripheral view that a robot with a 0.5 m turning radius needs.
- Open: the camera model and capture mode behind 70° × 56° (Q4). Confirm with a
  frame captured by the deployment code path, at the deployment resolution.
- Status: proposed.

**D-021 · 2026-12-07 · Wall layout and obstacle sheets randomised, not measured**
- What:
  - Box walls: a share of episodes use the layout from the December frames. The
    rest draw each side's type and its distance from the floor edge at random.
  - Each box gets larger placement errors, and some boxes are turned or missing.
  - The long brown boxes vary in size and number.
  - Obstacle sheets vary in height (0.85–1.1 × the class height the team gave),
    margins and lean, and some have a cardboard brace behind them.
  - Obstacle positions stay random as before.
- Why: people move the boxes, and nobody knows how the arena will look on test
  day. The sheets are cut out quickly by hand and taped down, so no single
  measurement describes them. Training over the range of plausible layouts and
  sheets is more robust than fitting one measured snapshot.
- Kept fixed or measured: things that do not move, namely the floor boards,
  the finish tape, the room walls and their skirting, the RS PRO box size, and
  the camera and robot geometry.
- Alternatives: model the exact photo layout only. That gives the best match to
  the December frames, but the policy may over-fit to wall positions that change.
- Status: proposed. 2026-12-11: the wall layout part is replaced by D-028 (the lab layout is fixed and known); the box and sheet randomisation continues in D-027 and D-028.

**D-022 · 2026-12-07 · Stage-1 pipeline: on-the-fly random layouts, sharded dataset, small CNN trained on the CPU**
- What:
  - `sim/arena.py` builds a fresh random layout for each scene.
    - the robot camera and the ultrasonic sensor are mocap bodies, so 20 poses
      render per layout without recompiling
    - the sensor is blurred in the render
  - The dataset is stored as compressed shards (images plus label arrays, JSON
    sidecars with boxes and layouts). It is shared by Design A and the YOLO
    exporter (D-018).
  - The encoder and heads are as in §6.1. Training runs on the CPU by default,
    or on CUDA/ROCm when present (Colab, Linux), with torch-directml as an option.
- Why:
  - Rebuilding the scene per layout is simpler than parking pre-allocated
    obstacle sheets and editing sizes at run time, as the first stub planned,
    and compile time is small next to rendering 20 poses.
  - The CPU path works today on every team machine. PyTorch on AMD GPUs under
    Windows is not dependable, and a 231k-parameter model trains in about an
    hour on the CPU.
  - Shards make the generator resumable and the data easy to copy to Colab.
- Alternatives:
  - Pre-allocated mocap sheets: faster per episode for RL, but more code. It can
    be added for stage 2 if rebuilding per episode turns out too slow.
  - Images as PNG folders: easier to browse, but about 30,000 files.
  - Training on the GPU through ROCm on Linux or DirectML: worth trying for
    bigger models.
- Note: the builder and training code were written in one go so the training
  could run on 2026-12-08. Review them before the report.
- Status: proposed.

**D-023 · 2026-12-07 · Encoder v2: floor label split, shared per-bin head, LayerNorm features, calibrated outputs**
- Context: v1 results are in `docs/results/encoder_v1.md`. On held-out sim:
  class accuracy 0.981, human recall 0.970, distance error 0.064 m, floor error
  0.073 m. On robot frames, the floor output did not follow the scene, and
  edge-on human sheets were called cars.
- What (config `configs/train_encoder.yaml`, data `data/sim_v2`):
  - **Floor label:** the free distance now runs to walls and boxes only. Sheets
    are hidden in a second render (geom group 1) and left to the obstacle
    output. It is the 20th percentile over the bin, not the minimum.
  - **Floor appearance:** arcs, scratches, soft shadow patches and contact
    shadows in the sim floor, all labelled as floor. Random shadow augmentation
    in training.
  - **Output network:** one network shared by all 8 bins. Each bin reads its own
    column features, its neighbours' (1D convolution across bins) and the 128
    whole-image features.
  - **Features and activation:** LayerNorm on the 128 features. Hardswish in the
    encoder blocks, selectable (relu / hardswish / silu) so it can be ablated.
  - **Human bias and calibration:** human class weight 1.5. A temperature for
    presence and one for class, fitted on held-out sim and stored with the
    model.
  - **ONNX export:** adds `head_obs`, 48 calibrated per-bin values, for the
    policy next to the 128 features.
- Why: each change answers a v1 observation (table in the v1 results, section 6).
  - Splitting the floor label removes the overlap with the obstacle distance.
  - The shared per-bin output gives each bin its neighbours and the whole image
    explicitly.
  - The policy and the safety layer get honest class probabilities, so the
    asymmetric cost of humans can be handled where decisions are made (reward,
    safety rule) without distorting the classifier.
- Alternatives: keep v1 and add more data (does not fix the label definition);
  heads that read only the column map (the 128 features would no longer be
  trained by them).
- Status: proposed; v2 training run started 2026-12-07.
- Result: on the same held-out sets v1 and v2 score nearly the same on obstacles
  (`perception/compare_runs.py`; class accuracy within 0.2 points, human recall
  up 0.1–0.5 points with the 1.5 weight). v2's lower headline accuracy comes
  from its harder test set (floor marks and shadows). On the robot frames
  (hand-measured), v2 overestimates obstacle distance by 0.2–1.0 m. Causes:
  - The camera also tilts **down** about 3.7° in some frames, which the
    sim's tilt range barely covered.
  - Some real sheets are smaller than assumed.
  Both are fixed in the config for the next dataset: tilt randomised over
  ±5°, sheet height over 0.65–1.15 × the class height.

**D-024 · 2026-12-07 · Encoder v3: same model as v2, updated environment; human weight chosen by ablation**
- What: dataset `data/sim_v3` from the updated environment:
  - camera tilt randomised over ±5°
  - sheet height 0.65–1.15 × the class height
  - carpet texture taken from a room photo (`lab_carpet_room.jpg`)
  - floor tint as brightness with ±2% colour, so the boards stay white
  - furniture on the carpet outside the arena: black chairs, pedestal tables,
    cabinets
  - white trunking around the room walls
  The model and training are those of v2. The human class weight is 1.25 or
  1.5, whichever wins the ablation (`configs/train_encoder_v2_hw125.yaml`,
  same data as v2, only the weight changed).
- Why: the hand-measured distances on robot frames showed overestimates caused
  by downward camera tilt and by sheets smaller than assumed. The room photos
  showed carpet, furniture and trunking that the sim lacked. Keeping the model
  fixed means the v2 → v3 difference measures the environment alone.
- Ablation result (human weight 1.25 vs 1.5, same v2 data):
  - On sim_v2, 1.5 gives human recall 0.982 vs 0.975. Overall class accuracy is
    0.976 vs 0.977, and distance error 0.062 vs 0.067 m.
  - On sim_v1, human recall is 0.975 vs 0.974 and overall accuracy 0.979 vs 0.983.
  - The human-recall gain (about 1.5 standard errors) is small but points the
    safety-relevant way, so **v3 keeps 1.5**.
- Next (v4): a camera-tilt output, and 16 floor bins.
- Status: in progress.
- Result (v3b = v3 retrained on the measured 2.41 × 1.11 m arena, 2026-12-08):
  held-out sim presence F1 0.994, class accuracy 0.967, distance error
  0.058 m, floor error 0.10 m. On the matched robot frames
  (`scripts/match_real_frames.py`) obstacles under 0.5 m are read within a few
  cm, but 0.6–1.6 m obstacles read up to about 1.5–1.8× too far, and edge-on
  human sheets are still called cars. The floor check on 52 robot frames
  favours v3 (median 0.20 m vs 0.33 m; a heuristic reference, not measured).

**D-025 · 2026-12-09 · Stage 2 pipeline: PPO with the encoder in the loop, `head_obs` as the image input, three actor architectures**
- What:
  - The policy reads the encoder's 48 calibrated per-bin values (`head_obs`),
    not the 128 features. Their meaning does not change when the encoder is
    retrained (v4), so a new encoder can be swapped in with at most a short
    fine-tune of the policy.
  - Continuous actions [steer, speed] (Q6); speed always forward.
  - Heading input from dead reckoning on the commands (Q12).
  - Encoder-error model on `head_obs` during training, sized from the robot
    frames, so the policy does not rely on exact mid-range distances.
  - Asymmetric actor-critic: the critic also sees the true state.
  - Three actor architectures compared on the same environment:
    - A `mlp1`: MLP 128-128 (tanh) on the current frame only, ~24k parameters
    - B `mlp4` (baseline): the same MLP on the last 4 frames, ~45k parameters.
      Memory matters because the camera sees only about ±35°, and an obstacle
      leaves the view while the robot turns past it
    - C `binconv4`: a 1D convolution shared across the 8 bearing bins (4
      frames as channels), then an MLP with the other inputs, ~42k parameters.
      It treats every bearing the same way and keeps left/right order
  - A recurrent actor (GRU) is the natural next variant if memory turns out to
    matter more than 4 frames. Not implemented: it needs sequence batching in
    PPO.
  - Own PPO in one file (CleanRL style) instead of Stable-Baselines3: the
    asymmetric critic and the frame-stacked conv actor need custom networks
    anyway, and one file is easier to explain in the report.
- Why: train the policy now, on the encoder as it is (v3b). The real-frame
  errors are mostly at mid range, the near range is accurate, and the
  ultrasonic and the e-stop cover the last metre.
- Alternatives: the 128 features as input (tied to one encoder version);
  ground-truth labels with added noise instead of rendering (faster, but drops
  the real encoder's own failure modes); Stable-Baselines3 (custom asymmetric
  policies take more glue code).
- Assumptions to check on the robot: speed range 0.08–0.30 m/s, servo speed
  300°/s, 10 Hz control, ultrasonic cone ±10°.
- Status: proposed.
- Changes 2026-12-09, from the team's driving code and the robot:
  - Speed action = motor power (Pico `drive` v): power = action × 60 %, + forward,
    − reverse, 0 stop; below 28 % the car does not move. The power → m/s table is
    a guess until timed.
  - Control at 15 Hz, the rate of the team's driving loop.
  - Sonar aimed along the steering as their code does (15° steps, ±30°, at most
    every 0.25 s), single ray, pinged at 10 Hz and held in between; the Pico's
    15 cm forward guard is modelled.
  - The robot usually starts facing the west end wall and must turn round on the
    first board (80% of starts, a guess). The heading estimate starts from the
    direction it was put down.

**D-026 · 2026-12-09 · Sim camera set to the robot's camera: Camera Module 3 standard lens, whole sensor cut to 4:3, 41° vertical (supersedes D-020)**
- What: `camera.fovy_deg` 41 (about 52° horizontal at 4:3, square pixels). The
  driving code now captures the whole sensor (2304 × 1296 mode), which the Pi's
  camera stack cuts to 4:3 and scales to 320 × 240 (`fov_check.py` labels this
  view "whole sensor cut to 4:3"). The encoder input stays the bottom half,
  resized to 256 × 96.
- Why: the lens is the standard one (seen on the robot), and its whole-sensor
  height is 41° (datasheet). The 55.7° of D-020 came from the `samples/` photos,
  which are WhatsApp copies whose geometry (82° diagonal) matches a phone main
  camera, so they most likely do not show the robot camera (to confirm, Q4).
- Consequences:
  - Encoders v1–v3b were trained at 55.7° and do not match the robot; the
    encoder must be retrained at 41° before the policy is trained on it.
  - The comparisons against `samples/` (D-019, D-020, the matched pairs, the
    floor check) measured the sim against phone photos. They need repeating on
    frames from the robot's own capture code.
  - With a level camera at 0.145 m the floor is visible from 0.39 m ahead of
    the lens (0.26 m ahead of the bumper). The team's code notes the car's own
    body in the bottom ~12% of the whole-sensor view; the sim does not model it
    yet (needs a robot frame to match).
  - The ultrasonic sensor's rendered position was tuned to the blob in the
    phone photos (`visual_centre_z`); to re-check on robot frames.
- To confirm on the Pi: the `ScalerCrop` metadata (expected width 3456 of
  4608 sensor pixels), and one frame with tape marks on the floor at known
  distances (field of view, lens height and tilt at once).
- Status: proposed.
- Result (encoder v4 = v3b's model and training settings, new 30,000-frame
  dataset at 41°, 2026-12-09; the tilt output and 16 floor bins planned
  earlier are not in it): held-out sim presence precision 0.994, recall
  0.988, class accuracy 0.973, distance error 0.063 m, floor error 0.108 m,
  so about the same as v3b at 55.7° (recall under 0.5 m 0.984 vs 0.995,
  likely because near sheets are cut off more often by the narrower view).
  As stand-in real frames, the `samples/` photos were cut centrally to 41°
  vertical at 4:3 (`scripts/crop_samples.py`, `data/real_cam41`). By eye on the
  review sheets, classes are mostly right; edge-on sheets are still called
  cars, a box sticker was read as a human twice, and one car about 1 m ahead
  in the centre was missed. There is no distance ground truth for these
  photos, and they are probably from a phone, so this is not a robot-camera
  result. `configs/train_policy.yaml` now uses v4; v3b's config is kept as
  `configs/train_encoder_v3b.yaml`.

**D-027 · 2026-12-11 · Encoder v5 environment: the robot's real 16:9 view, sensor mask, 10 bins, sheets as printed, real frames in training (supersedes the camera part of D-026)**
- What changed in the sim and labels (`configs/arena.yaml`):
  - Camera: the whole 16:9 sensor, as in the lab frames (640 × 360).
    - Rendered at 320 × 180; the CNN input is the bottom half, 320 × 90.
    - 38.9° vertical (about 64° horizontal), measured on the robot. `fov_check`
      used boxes at 0.55, 0.92 and 1.29 m and gave f × lens height =
      73.9 px·m at 360 rows.
    - Tilt randomised over 1–5.5° **up**, around the measured 3.3° up.
  - Sensor mask: the ultrasonic sensor shows as a blurred blob at the bottom of
    every frame (rows 322–360, x 19–75%). The rectangle x 15–85%, bottom 13% of
    the frame is set to flat grey inside the encoder. This happens the same way
    in sim, real frames, the policy and the Pi. Sheet pixels under it don't
    count for presence.
  - 10 bearing bins of 32 px (6.4°), instead of 8.
  - Sheets as printed:
    - The picture has one fixed size per class (estimated from robot frames:
      human 0.112 m, car 0.088 m, building 0.135 m high), ±8% per layout for
      the estimate's uncertainty. Before, the sheet height was randomised over
      0.65–1.15×.
    - Margins are drawn separately per side, and a third of the sheets have
      one wide side, so the picture is often off-centre.
    - 25% have a cardboard backing: brown edges show, and the back shows no
      picture.
    - Brown or clear tape across the base (half the sheets) and over an edge
      (30%).
    - Wider lean, including 12% leaning far back (25–50°). Sheets never lean
      against the walls in the runs (team).
    - Placed across the width, facing the start end: yaw drawn from a
      normal distribution around square (σ 7°), clipped at ±20° (team). Was
      ±15°, with ±60° for one in ten.
    - A quarter of the sheets show a picture cut from a robot frame
      (`scripts/make_real_pane_textures.py`, six cutouts, training runs only).
- What changed in training (`configs/train_encoder.yaml`):
  - The 220 labelled robot frames (Q24) are mixed into every batch: 16 frames
    per 128 sim frames, weight 0.5, presence and class only. Run
    `20261113_233453_capture169` (50 frames) is held out. Its metrics are
    logged every epoch, including how often a non-car is called "car".
  - Horizontal motion blur on 30% of sim frames (up to 1.5% of the width),
    and a fixed white-balance gain on sim frames towards the real camera
    (×0.97 / 1.05 / 0.975).
  - The encoder writes `encoder_meta.json`: resize, crop, mask, bins and the
    `head_obs` layout.
- Why:
  - Distance is read from the row where a sheet meets the floor, so any error
    in the horizon row or the focal length grows with the square of the
    distance. At the encoder's resolution, 1° of pitch error is about 0.12 m
    at 1 m and 0.5 m at 2 m. That is the "fine near, wrong far" pattern seen
    before. Those checks (D-023) were run on the `samples/` phone photos with
    a sim matched to the phone, and the sim had no size cue.
  - The robot camera is now measured directly. The datasheet 41° would make
    every distance about 6% short.
  - Fixed picture sizes give a second distance cue. It matters most where the
    sensor mask hides a near sheet's base (closer than about 0.7 m in the
    central columns).
  - The real frames show sheets that the v4 sim never produced: off-centre
    pictures, cardboard edges, tape feet, sheets leaning far back.
  - Training on real frames is the most direct way to close the sim-to-real
    gap in presence and class. Holding one run out keeps an honest real
    measure.
- Alternatives considered:
  - Keep the 4:3 cut: it doesn't match the frames the robot now captures.
  - Paint the sensor into the sim instead of masking it: the blob's look
    varies with servo angle and focus, and a mask removes the problem on both
    sides.
  - Keep 8 bins: 10 bins give a finer bearing at the same cost (two encoder
    columns per bin).
  - Train only on sim and use the real frames for testing: that wastes the
    only real labels and leaves the gap unmeasured during training.
  - More real cutouts: the six available are the sharp, unoccluded,
    near-frontal views in the training runs.
- Consequences:
  - The policy and the Pi must move to v5's input: 16:9 frame, 320 × 180,
    bottom half, 10 bins (`rl/obs.py`, `rl/env.py`, `deploy/pi/lab_capture.py`).
    Until then they use the frozen `configs/arena_v4.yaml`
    (`configs/train_policy.yaml` points to it). The v4 encoder config is
    `configs/train_encoder_v4.yaml`.
  - Training needs `data/real_lab_1211` (labels.yaml and frames/) on the
    training machine. It isn't in git; without it, remove the `real:`
    section.
- Status: implemented and smoke-tested (600 frames, one epoch, export and
  review). The full dataset (30,000 frames, about 5 min on 3 workers here) and
  training have not been run yet.

**D-028 · 2026-12-11 · Arena and sheets as set up for the test: fixed wall layout, boxes end to end, square sheets, one-sided cardboard (replaces the D-021 wall layouts)**
- What changed (`configs/arena.yaml`, `sim/arena.py`,
  `perception/dataset/generate.py`):
  - Wall layout: fixed. Facing the finish, the room wall is on the left
    (north), straight off the boards; the start end (west) and the right-hand
    side (south) are box walls; the finish end (east) is open to the room
    floor. `walls.layout_random` was removed from the config. Before, 60% of
    episodes drew every side at random, so many had room walls on both long
    sides and no boxes.
  - Box rows: boxes are placed end to end with a 0–2 cm joint, the row
    starts at a random point so the joints move, up to 3 cm back and ±5°.
    Before, each box had its own ±5 cm shift along the wall, up to 10 cm
    back, ±10°, and 8% of slots were left empty, which opened gaps of 10 cm
    up to a whole box.
  - Furniture: up to 2 chairs and 1 table per layout (was up to 6 chairs and
    2 tables).
  - Sheet pose: yaw 0–5° off square (normal, σ 2.5°, clipped at 5°; was σ 7°
    clipped at 20° in D-027), sideways tilt ±3° (was ±8°). Lean forwards and
    backwards unchanged.
  - Cardboard backing: 60% of backed sheets have it offset so it shows on one
    side only (left 40%, right 40%, top 20%), by 0.8–3.5 cm. The others show a
    thin edge all round as before. The picture now also shows from behind on
    backed sheets: a second printed layer sits behind the cardboard. In D-027
    the back showed bare cardboard.
  - Encoder camera poses: any heading on the first plaque (where the robot is
    put down and turns round). Past it: 75% within ±35° of the finish
    direction, 20% within ±90°, 5% any. Before, 15% faced back and 25% were
    any heading anywhere, so many frames looked at the backs of sheets.
- Why: the team confirmed the setup (2026-12-11), and the robot frames show
  it:
  - The boards run straight to the skirting on one side, and the box walls
    have no gaps.
  - The sheets are placed carefully, square to the arena.
  - The cardboard behind the sheets usually sticks out on one side
    (001334_000000 on the left, 001334_001165 on the right, 001334_001270).
  - The robot drives towards the exit, so it rarely sees a sheet from behind.
  - Sim samples showed room walls where boxes should be, wide gaps between
    boxes, and several large chairs in one view. The robot sees none of that.
    Fewer box walls in training also meant the encoder saw fewer of the walls
    it has to treat as walls.
- Alternatives considered:
  - Keep randomising the layout for an unknown test day (D-021): the layout
    is now known and fixed. A mirrored arena would still be covered by the
    encoder's horizontal flip.
  - Remove furniture entirely: chairs with people on them show over the open
    end and above the box walls in the real frames, so a few stay. The team
    can also clear the chair at the far end of the room before runs.
  - Drop back views from the encoder data entirely: the robot can still turn
    round past a sheet, so 5% stay.
- Consequences:
  - The v5 dataset must be generated with this config. Nothing has been
    generated at full size yet.
  - The frozen `configs/arena_v4.yaml` keeps the old walls and sheets. The
    new box `joint` and `row_start` settings default to 0, so v4 builds as
    before. The pose change in `generate.py` applies to any regenerated
    dataset, v4 included.
  - RL start poses: the test puts the robot down at a random heading, not
    towards the exit (Q8). `rl/env.py` still draws 0° or 180° and tells the
    policy its start heading. Changing it waits for the heading decision (Q8,
    Q12) and comes with the v5 migration of the RL code.
- Status: implemented. Checked on a 120-frame preview (30 layouts) and on
  close-ups of backed sheets from the front and from behind.

**D-029 · 2026-12-11 · Policy on encoder v5: test-like and anywhere starts, heading since the start**
- What changed (`rl/`, `configs/train_policy*.yaml`, `configs/arena.yaml` `layout.start`):
  - The policy uses encoder v5 (`runs/encoder/v5`, `configs/arena.yaml`).
    The number of bins (10) and the distance range come from the encoder's
    `encoder_meta.json` when the config is loaded, so the env, the policy,
    the evaluation and `obs_spec.json` always match the encoder. An encoder
    trained on other crop rows than the arena config is refused. Actor frame:
    66 values (60 encoder, 2 ultrasonic, 2 previous action, 2 heading), 4
    frames stacked.
  - Starts (`env.start`):
    - 25% of training episodes start as in the test (Q8): anywhere on the
      first plaque, at a heading at least 60° away from the finish
      direction, at least 8 cm from the walls.
    - The rest start anywhere the robot fits (5 cm from walls, boxes and
      sheets), at least 0.35 m before the finish line, 70% of them within
      ±45° of the finish direction and the rest at any heading.
    - `rl/evaluate.py` uses test-like starts only, and training logs the
      success rate of the test-like episodes separately
      (`success_rate_test_start`).
  - Heading input: `since_start`, how far the robot has turned since it was
    put down (0 at the start, dead reckoning on its own commands as before).
    Before, it was told its start heading (0° or 180°).
  - The env draws sheet poses with the same code as the dataset (yaw 0–5°,
    sideways tilt ±3°, D-028). Before, it used the old v4 settings. Sheet
    footprints include cardboard sticking out at the sides.
  - New run folders `runs/policy/v5_*`. The v4 runs stay as they are, and a
    config without `env.start` keeps the old starts.
- Why: the team described the test (2026-12-11). The robot is put down on
  the first plaque facing a random direction, not towards the exit, and is
  not told which way it faces. The team asked for training from random
  places, mostly facing forwards, as ideally the robot always faces the
  finish.
  - Finding the exit by sight is possible: from the first plaque, the open
    end is the only direction with more than about 1 m of free floor, and
    the encoder's free-floor output measures that.
  - The turned-since-start heading keeps a memory of how far the robot has
    turned, beyond the 4 stacked frames.
  - Starts anywhere give easy episodes (already facing the finish, close to
    it) alongside the hard test-like ones, so the policy learns to drive
    past sheets early on.
- Alternatives considered:
  - Tell the robot its rough start heading at launch: it needs a person to
    tell the robot something during the test, which may not be allowed.
  - No heading input: no memory of turning beyond 0.27 s of stacked frames.
  - A curriculum that starts with many exit-facing starts and then reduces
    them (team idea): not yet. The anywhere starts already give the easy
    cases. Worth adding if the test-start success rate lags behind the rest.
- Consequences: the program on the Pi must build the same observation.
  - Whole 16:9 frame → 320 × 180 (box filter) → rows 90–180 → encoder.
  - 10 bins.
  - Heading set to 0 when the run starts.
  - Ultrasonic and previous action as in `obs_spec.json`.
  `deploy/pi/lab_capture.py` still uses the v4 crop and 8 bins, and there is
  no policy runner on the Pi yet (built in D-038: `deploy/pi/run_policy.py`).
- Status: implemented. Smoke-tested with the epoch-8 v5 encoder: env, 2 PPO
  updates for the MLP and bin-convolution actors, ONNX export, evaluation.
  Training of the three actors starts once both v5 encoders (D-030) are
  trained, on the better one.
- Status 2026-12-12: the no-mask comparison is not valid (D-030), so the
  policy is trained on v5 (masked). It is trained on Colab (D-031).

**D-030 · 2026-12-11 · Encoder v5 without the sensor mask, as a comparison run**
- What: a second v5 encoder, `runs/encoder/v5_nomask`
  (`configs/train_encoder_v5_nomask.yaml`, `configs/arena_v5_nomask.yaml`).
  Everything is as v5 except that `camera.sensor_mask` is removed:
  - the encoder sees the whole crop, ultrasonic sensor included;
  - the sim was meant to render the sensor turning with the steering and
    blurred, as for v1–v4 (but see the 2026-12-12 status below: it is out of
    view at the v5 field of view);
  - sheet pixels next to the sensor count for presence again.
  It has its own 30,000-frame dataset (`data/sim_v5_nomask`). The variant
  configs inherit from the v5 ones (`base:`, read by the new `sim/config.py`),
  so only the changed keys are listed.
- Why: the masked area covers x 15–85% of the bottom 13% of the frame, which
  is the floor just in front of the robot. Close to a wall or a sheet, its
  base often shows only there, so the mask may hide the most useful cue for
  the free-floor and distance outputs up close (team). D-027 masked the area
  because the blob's look varies with servo angle and focus. Which matters
  more is an empirical question.
- How it is decided: both encoders are trained on the same settings and
  compared on:
  - sim validation, especially close-range free-floor and distance error;
  - the held-out real run (presence, class, wrong "car" calls);
  - the review sheets.
  The policy is then trained on the better one.
- Alternatives: a smaller mask over the blob only (x 19–75%, rows 322–360);
  painting a sensor texture taken from the real frames into the sim.
- Status: queued to train after v5. `train_encoder.py` now passes the
  training config's arena config to the dataset generator (before, it always
  used `configs/arena.yaml`).
- Status 2026-12-12: **the comparison is not valid.** The sim's sensor never
  appears in the v5 frames:
  - Its modelled top edge is 24° below the lens axis (`robot.ultrasonic`,
    `visual_centre_z` 0.105, set for the older, wider fields of view).
  - The v5 view ends 19.4° below the axis (fovy 38.9°).
  - On the robot, the blob's top edge is about 13° below horizontal (rows
    ~325–360 of 360).

  So the no-mask model learned distance and free floor only from sim frames
  with a clear bottom strip. On the robot, that strip is partly covered by
  the sensor board. Its 169 real training frames (64 with the sonar at ±30°)
  carry presence and class labels only.

  On the real lab frames the blob stays inside the v5 mask at 0° and ±30°
  servo angle (median images of run 20261114_001334), so v5 (masked) is not
  affected.

  A fair comparison needs the sim sensor moved to the real blob's place and
  look, then a regenerated dataset.
- 2026-12-12: not rerun, because the expected gain is small. The mask's rows
  (313–360 of 360) show the floor 0.48–0.69 m ahead, using the measured
  geometry: f = 509.6 px, lens 0.145 m, pitch 2.8° up. On the robot, the
  sensor board itself already covers rows ~322–360 at x 19–75%, so removing
  the mask would only reveal:
  - a band 0.64–0.69 m ahead;
  - floor 0.48–0.69 m away at bearings 21–24° left and 17–24° right.

  Floor closer than 0.48 m is below the frame either way. Robot time goes to
  the policy instead.

**D-031 · 2026-12-12 · Policy training on Colab instead of the team PC**
- What: the stage-2 PPO runs (three actors, 3M env steps each) run on Google
  Colab.
  - `scripts/make_colab_bundle.py` zips the code, configs, textures,
    encoder v5 and the labelled robot frames.
  - `colab/train_on_colab.ipynb` unpacks the zip, sets up EGL on the T4 GPU,
    and runs `train_policy.py` per config.
  - The run folders live on Drive, with a checkpoint every update, so a
    disconnect only means running all cells again.
  - The worker count stays at 12, so batch and PPO settings match the PC.
- Why: training on the PC used all 16 threads for hours. It caused lag and
  audio/video drop-outs while the PC was in use (team, 2026-12-12). The
  deadline (18 Dec) leaves time for slower runs.
- Cost and speed:
  - Throughput depends mostly on the runtime's CPU count, since the GPU only
    renders the 320 × 180 images.
  - A 2-CPU runtime (free tier, T4) should be several times slower than the
    PC's 840 steps/s.
  - The team has a paid plan (L4, A100, G4 and TPU runtimes), with more CPUs.
  - With 30 or more CPUs, the notebook trains the three actors at the same
    time.
  - `colab/render_check.py` prints the CPU count and a time estimate. The
    first training lines show the real figure.
- Alternatives:
  - The PC at idle CPU priority with fewer workers: no lag, but the PC stays
    busy.
  - Colab Pro: more CPUs and longer sessions.
  - Fewer steps per run (`STEPS` in the notebook).
- Status: bundle tested locally from the unpacked zip (render check, 12 PPO
  updates with 2 workers, ONNX export). Not yet run on Colab itself.
- Status 2026-12-12: the first baseline run (`runs/policy/v5_mlp4`) ran on
  Colab. It is replaced by the curriculum runs (D-032).
- 2026-12-12: on a T4 runtime (EGL, 2 CPUs), MuJoCo's segmentation render
  returned out-of-range geom ids and `colab/render_check.py` crashed. The check
  now renders RGB only, as the policy environment does. Making encoder data on
  that runtime would hit the same problem.

**D-032 · 2026-12-12 · Curriculum on the number of sheets**
- What: the number of sheets per episode grows with the success rate
  (`curriculum:` in `configs/train_policy.yaml`).
  - Levels 0, 1, 2, 3, 4, 5, 6 sheets. Classes are picked at random, at most
    2 of each.
  - Move up one level when the success rate over the last 100 episodes at
    the current level reaches 0.7. Never move down.
  - 20% of episodes use a random lower level's count, so earlier skills are
    kept. These are not counted towards moving up.
  - Last level: 2–6 sheets per episode, with 6 in half the episodes, so the
    policy keeps handling fewer sheets as well.
  - New runs `v5c_mlp4`, `v5c_mlp1`, `v5c_binconv4`. The old `v5_mlp4` run is
    kept for comparison.
  - The evaluation always uses the last level's mix and reports the success
    rate per number of sheets.
  - `best.pt` / `policy_best.onnx`: the highest level reached, then the best
    success rate at that level.
- Why: the first v5 baseline run (D-031), 400k of 3M steps:
  - Success swung between 0.05 and 0.20 about every 90k steps, with no trend.
  - Collisions rose from 0.25 to 0.41 by 120k steps, almost all into sheets.
  - Episodes got shorter (from ~335 to ~230 steps) because of crashes, not
    faster finishes.
  - Out of bounds was 0.10–0.25 of episodes.

  Every episode had 3–6 sheets from the first step, so the policy rarely
  reached the finish and saw little of the success reward. With a curriculum
  it first learns to find the exit from a random heading and stay on the
  boards (no sheets), then to pass one sheet, and so on. Team idea,
  2026-12-12.
- How it works:
  - Each scene is built with 2 sheets per class. An episode uses some of
    them; the others are parked 50 m below the floor, which hides them from
    the camera. They are also left out of the collision, clearance, path and
    start checks, and the rays cannot reach them.
  - PPO sends the level to the worker processes. It applies from each
    worker's next episode, and each episode reports the level it started at.
  - The level is saved in `last.pt`, so a resumed run continues at its level.
- Alternatives considered:
  - Move up on a fixed step schedule: does not adapt. It can move up before
    a skill is learned, or waste steps after.
  - A curriculum on start difficulty (exit-facing starts first; D-029): the
    anywhere starts already give easy cases, and the failures are mostly
    sheet collisions.
  - More stacked frames or reward changes (e.g. a larger collision penalty):
    left for later, so the effect of the curriculum can be measured on its
    own.
- Open:
  - The thresholds (0.7 over 100 episodes, 20% easier episodes, the weights
    at the last level) are first choices. If the level stops rising, lower
    `promote_success`.
  - The number of sheets in the test is not known (Q9).
- Status: implemented and tested locally:
  - Sheet counts per level, at most 2 per class.
  - Parked sheets visible in 0 of 56 checked camera frames.
  - A short PPO run with forced promotion, resume at the saved level, the
    evaluation and the comparison.

  Not yet run on Colab.
- Status 2026-12-12: run on Colab (T4) to 2.04M steps; stalled at level 3.
  Changed in D-033.

**D-033 · 2026-12-12 · Training changes after the curriculum stalled at level 3**
- What: `configs/train_policy.yaml`, `rl/ppo.py`, `rl/policy.py`.

  | # | Change | Before → after |
  |---|---|---|
  | 1 | Collision penalty | −10 → −25 (human −37.5) |
  | 2 | Minimum exploration noise (`policy.min_action_std`) | none → action std at least 0.2 (training only; the robot uses the mean action) |
  | 3 | Learning rate | linear decay to 0 → constant 3e-4 |
  | 4 | Moving up a level | 0.7 → 0.6, plus `max_steps_per_level` 400k |
  | 5 | `path_clearance` (corridor half-width) | 0.11 → 0.15 m |
  | 6 | Start clearance for training starts | 0.05 → 0.15 m |
  | 7 | Steps per run | 3M → 5M |
  | 8 | Checkpoints | `last.pt` only → also a kept snapshot every 250k steps and at each resume, plus `--resume-from` (rl/ppo.py docstring) |

  The baseline `v5c_mlp4` continues from its 2.04M-step checkpoint with these
  settings. `v5c_mlp1` and `v5c_binconv4` use them from the start (both
  renamed `v5c2_*` before starting, D-035).
- Why: `log.csv` of `v5c_mlp4` up to 2.04M steps (Colab T4, about 125 steps/s):
  - Levels 0, 1 and 2 were passed at 68k, 184k and 414k steps.
  - Level 3 (3 sheets) lasted 1.6M steps. Success at the level rose from
    about 0.39 to about 0.57, peaking at 0.67 near 1.98M, but never reached
    0.7.
  - Failures over the last ~75k steps (all episodes):
    - sheet collisions about 0.27 (human 0.08, car 0.09, building 0.10);
    - off the boards about 0.05;
    - timeouts about 0.05.

    That is roughly a 10% chance of a collision per sheet. Off-the-boards
    and timeouts had fallen from 0.28 at level 0.
  - The policy's exploration noise (`action_std`) fell from 0.60 to 0.14
    (0.38 at the start of level 3), with no entropy bonus. The learning rate
    had decayed to 9.6e-5.
  - Driving 1.5 m and then crashing still earned about +5 (progress
    10/m − 10).
  - With 0.11 m, the path check passed gaps with 1 cm to spare per side.
    Measured over 300 layouts with 6 sheets: 3% had no 22 cm corridor, and
    35% had no 30 cm one. Training starts could also put the robot 5 cm in
    front of a sheet.
  - Classes: humans were hit slightly less (0.08 against 0.09–0.10), and the
    closest approach to humans was larger (~0.28 m against ~0.24 m), so the
    class-dependent reward has a small effect.
- Alternatives considered:
  - An entropy bonus instead of a noise floor: standard, but slow to raise
    the noise from 0.14.
  - Restarting the baseline from zero with all changes: a cleaner
    comparison, but about 5 more hours on the T4.
  - Only lowering the gate: the policy would then reach more sheets with
    the same 10% collision chance per sheet.
  - A longer memory: left for later.
- Consequences:
  - In the A/B/C comparison, the baseline had 2.04M steps with the old
    settings and the other two did not. The report must say so.
  - Returns are not comparable before and after 2.04M (new penalty).
- Status: implemented and tested locally with short runs:
  - the level valve;
  - snapshots;
  - the noise floor, lifting a loaded 0.1 back to 0.2;
  - the constant learning rate;
  - resuming an old checkpoint;
  - a branch from a snapshot, including moving the abandoned files aside;
  - a repeated branch request resuming normally.

  With 6 sheets, a start pose and corridor were found in 200 of 200 resets
  (1.6 tries on average). Not yet run on Colab.
- Status 2026-12-13: the baseline continued on Colab from 2.04M steps.
  - Level 3 → 4 at 2.058M steps, by the success gate: 0.62 on the first 100
    level-3 episodes after the resume, against about 0.56 over the previous
    65 updates.
  - After the resume the KL early stop (`target_kl` 0.03) ended 31 of 35
    updates, against 10 of the last 65 before it: the jump from 9.6e-5 to
    3e-4 was too large.
  - Level 4 → 5 at about 2.35M and 5 → 6 at about 2.85M (read from
    TensorBoard). The team saw each move as a one-off peak followed by a
    drop.
  - Followed by D-034 (gate) and D-035 (branch back to 2.04M, lr 1.5e-4).

**D-034 · 2026-12-13 · Stricter success gate: 0.7 over 500 episodes**
- What: `configs/train_policy.yaml` `curriculum.promote_success` 0.6 → 0.7,
  `curriculum.window` 100 → 500 episodes at the level. The 400k-step limit
  per level stays.
- Why:
  - The gate is checked after every update on a sliding window, and each
    update adds only about 18 counted episodes. A policy below the bar gets
    many chances for one lucky window.
  - Simulated chance of moving up within 400k steps (independent episodes
    at a fixed true success rate, 18 per update, 130 updates;
    `scripts/curriculum_gate_sim.py`):

    | Rule | Window full after | true 0.50 | 0.55 | 0.60 | 0.65 | 0.68 | 0.70 |
    |---|---|---|---|---|---|---|---|
    | 0.6 over 100 (D-033) | 18k steps | 82% | 100% | 100% | 100% | 100% | 100% |
    | 0.65 over 200 | 36k | 0% | 12% | 93% | 100% | 100% | 100% |
    | 0.7 over 300 | 52k | 0% | 0% | 1% | 62% | 99% | 100% |
    | **0.7 over 500** | 86k | 0% | 0% | 0% | 18% | 89% | 100% |
    | 0.7 over 1000 | 172k | 0% | 0% | 0% | 1% | 42% | 94% |

    0.6 over 100 behaved like a bar of about 0.5. On the baseline, level
    3 → 4 passed on one window of 0.62 when the level had averaged about
    0.56.
  - 0.7 over 500 moves up a policy that really succeeds about 0.68–0.70 of
    the time, and rarely one at 0.65.
- Alternatives considered:
  - 0.65 over 200 (briefly set on 2026-12-13, never run): the team wanted
    the original 0.7.
  - 0.7 over 1000: about the same protection, but no level can move up for
    its first 172k steps, even the empty level 0, and the rate lags
    behind the policy by that much.
  - Requiring the bar for several updates in a row: a similar effect, but
    needs a code change.
  - Raising `max_steps_per_level`: less time at the last level, which is
    the test mix.
- Consequences:
  - From level 3 up, the 400k limit will probably do most of the moving:
    level 3 never passed a true 0.6 under the old settings.
  - A fresh run reaches the last level by about 1.6M steps if levels 0–2
    go as fast as on the baseline (414k steps), 2.4M at the very latest.
- Status: config only. The repo simulation reproduces the table. First
  used by the D-035 branch.

**D-035 · 2026-12-13 · Baseline restarted from its 2.04M checkpoint as a new run, learning rate 1.5e-4**
- What:
  - New run `v5c2_mlp4`, started from `v5c_mlp4/ckpt/step_2039808.pt`
    (level 3, saved when `v5c_mlp4` was resumed at 2.04M) with the D-033
    settings, the D-034 gate and `ppo.lr` 3e-4 → 1.5e-4 (still constant).
  - `v5c_mlp4` is stopped and left as it is: 0 → 2.04M with the old
    settings, then levels 4–6 with D-033.
  - The two variants are renamed `v5c2_mlp1` and `v5c2_binconv4` (not yet
    started), so the three runs with the same settings share a prefix.
  - `colab/train_on_colab.ipynb` sets `RESUME_FROM` to that snapshot and
    stops if the file is missing.
  - `rl/ppo.py`:
    - `--resume-from` with another run folder's checkpoint starts a new run
      at that step, with its own `log.csv`, TensorBoard curves and
      `best.pt`; the other folder is not touched. With the run's own
      `ckpt/` it still branches in place.
    - A branch in place also keeps the abandoned `last.pt` in
      `ckpt/before_resume_<n>/`.
    - An unreadable `last.pt` (e.g. cut off when the runtime was deleted)
      no longer stops a `--resume-from`.
- Why:
  - Levels 3 → 4 → 5 → 6 passed on lucky windows (D-034); the team wanted
    levels 3–5 trained to the stricter gate.
  - The 3e-4 rate made most updates stop early (D-033 status). 1.5e-4 is
    still 1.5× the rate the run had before 2.04M.
  - A new run name instead of a branch in place: the old curves stay
    whole, and the new ones start at 2.04M in TensorBoard rather than
    overwriting the old ones.
- Alternatives considered:
  - Keep `v5c_mlp4` at level 6: the 400k limit alone would have started
    level 6 by about 2.86M, close to the actual 2.85M, so the stricter gate
    would mostly have moved time between levels 4 and 5. Kept as the
    fallback.
  - Branch in place inside `v5c_mlp4`: one folder, but its curves after
    2.04M are hidden and replaced.
  - Restart from zero: about 4.5 more hours on the T4 (2.04M steps).
- Consequences:
  - `v5c_mlp4` (from 2.04M to where it was stopped, about 2 hours on the T4
    per 1M steps) is not continued. Its `last.pt`, snapshots, `best.pt` and
    `log.csv` can be evaluated against `v5c2_mlp4`.
  - `v5c2_mlp4/log.csv` starts at 2.04M; the steps before are in
    `v5c_mlp4/log.csv`.
  - The valve clock restarts at 2.04M (that checkpoint has no
    `level_start`): levels 3, 4 and 5 last at most 400k steps each, so the
    last level starts by about 3.24M, leaving about 1.76M steps of the 5M.
  - In the A/B/C comparison, the baseline had 2.04M steps with the old
    settings; `v5c2_mlp1` and `v5c2_binconv4` use D-033 to D-035 from zero.
- Status: tested locally with short runs. An old-style level-3 checkpoint
  was run on to level 6, then a new run was started from it:
  - the old run's folder was unchanged (all files identical);
  - the new run started at level 3 with noise 0.2 and lr 1.5e-4, its
    `log.csv` and TensorBoard curves starting at the first update after the
    snapshot;
  - re-running with the same `RESUME_FROM`, or with it empty, resumed from
    the new run's `last.pt`.

  A branch in place (keeping the abandoned `last.pt`) and an unreadable
  `last.pt` were also tested. Not yet run on Colab.


**D-036 · 2026-12-13 · Second run from zero: 0.8 gate, no level limit, adaptive learning rate**

Changed by D-037 before its first start: the gate is 0.7 up to 3 sheets and 0.6
from 4 (still no level limit), with the mean-KL check.
- What:
  - `configs/train_policy_g8.yaml` → run `v5g8_mlp4`: the baseline (MLP over 4
    frames, masked v5 encoder) from zero, with:
    - `promote_success` 0.8 over 500 episodes, `max_steps_per_level` null
      (no limit);
    - `ppo.lr_schedule: kl_adaptive` from 3e-4 (`lr_kl_target` 0.015,
      within 2e-5 to 1e-3);
    - up to 15M steps.
  - `colab/train_on_colab_g8.ipynb`, for a second Colab instance: it trains
    only this config, from any Drive folder holding `colab_bundle.zip` (the
    team uses `MyDrive/air/air2`; the folder is found by the first cell, D-037).
    Console logs are now one file per run (`policy_console_<run>.log`).
  - Both notebooks unpack the code again when `colab_bundle.zip` on Drive has
    changed since the last unpack (not while a run is going), and stop with a
    clear message if a config is missing from the unpacked code. Before
    this, a runtime kept its first unpacked copy: the first g8 start ran on
    an older zip and failed with "No such file or directory:
    configs/train_policy_g8.yaml".
  - `rl/ppo.py`, for every run:
    - `by_sheets/success_<k>_sheets` (TensorBoard and `log.csv`): success over
      the last 100 episodes with k sheets, easier ones included, logged when
      the count had new episodes;
    - `lr_schedule` constant | linear | kl_adaptive (without it, `anneal_lr`
      decides as before);
    - files dropped into the run folder: `PROMOTE*` moves up one level,
      `STOP*` ends training normally, after which the run is evaluated;
    - a resumed `log.csv` keeps the columns it already has.
- Why:
  - The team wanted a tougher curriculum, with time to train longer than
    5M steps, and a way to see whether earlier skills are lost.
  - The adaptive rate: the team wanted a higher learning rate set by
    progress. It is steered by the KL of each update (how far the policy
    moved), the quantity the rate sets directly. Updates cut short by
    `target_kl` lower it ×1.5; updates that ran every epoch with a KL under
    0.0075 raise it ×1.5. On the baseline, 3e-4 late in training cut most
    updates short (D-033 status), while early on larger rates can be fine.
  - Simulated chance of moving up within 400k steps with 0.8 over 500
    (`scripts/curriculum_gate_sim.py` method): true 0.74 2%, 0.76 28%, 0.78
    84%, 0.80 100%.
- Alternatives considered:
  - A controller on the success rate (team idea): success drops at every
    level change by design, so it would raise the rate at the least stable
    moment. It is also noisy (about ±5 points over 100 episodes) and lags
    the rate's effect by hundreds of thousands of steps.
  - Keeping a 400k or 600k limit per level: the team chose none, with
    `PROMOTE` as a manual way past a stalled level.
  - Training this on the no-mask encoder (team request): not done, because
    that encoder never saw the sonar board, which covers the bottom of the
    real frames (D-030).
- Consequences:
  - Not part of the A/B/C comparison: gate, level limit, learning rate and
    length all differ from the `v5c2_*` runs.
  - Without a limit it may never reach the last level (6 sheets) unless the
    policy gets to 0.8 at each level or `PROMOTE` is used. Level 3 of the
    first curriculum run peaked around 0.67.
  - About 2 hours on the T4 per 1M steps, so 15M steps is about 30 hours;
    `STOP` ends it earlier.
- Status: tested locally with short runs:
  - the adaptive rate moving both ways and resuming from the checkpoint;
  - per-count success logging;
  - `PROMOTE.txt` moving up one level and being deleted;
  - `STOP` ending training, followed by the evaluation;
  - an older `log.csv` resumed with its columns kept, and the constant
    1.5e-4 of the `v5c2_*` configs unchanged.

  Not yet run on Colab. The first start failed: that notebook read the older
  zip in `MyDrive/air` while the new one was in `MyDrive/air/air2`.

**D-037 · 2026-12-13 · Training review: second run's gate per level, policy chosen by snapshot evaluation, smaller fixes**
- What:
  - `v5g8_mlp4` (D-036), before its first start:
    - `promote_success: [0.7, 0.7, 0.7, 0.7, 0.6, 0.6]`: 0.7 over 500
      episodes up to 3 sheets, 0.6 from 4 sheets, still no step limit
      (`promote_success` now takes one number or one per level);
    - `ppo.kl_mean: true`.
  - `rl/ppo.py`, for every run:
    - `best.pt` / `policy_best.onnx` are scored only once the window is full
      (500 episodes at the level; it was 50);
    - the level's recent episodes, the last 100 episodes and the per-count
      tracking are saved in `last.pt` and the snapshots, so a resume keeps
      them (the gate was blocked for about 86k steps after every resume);
    - `ppo.kl_mean`: an epoch's KL is the mean over its minibatches instead
      of the last one's, for `target_kl`, `kl_adaptive` and the log. It is off
      by default, so the `v5c2_*` runs train as before;
    - the console and `log.csv` show each level's gate
      (`level_promote_success`).
  - `rl/eval_snapshots.py`: evaluates a run's newest snapshots at its highest
    level on the same held-out layouts per sheet count (test starts, noisy
    encoder, deterministic actions). It writes `eval_snapshots/results.csv`,
    `summary.txt` and `policy_selected.onnx`.
  - Notebooks:
    - the first cell finds its Drive folder: a `colab_bundle.zip` holding this
      notebook's configs, preferring the folder that already holds its
      results, then the one holding the notebook, then the newest zip. Both
      notebooks can live in any folder;
    - the zip is unpacked again when it has changed (D-036).
- Why (a review of the training setup; each finding checked against the
  code, and measured where possible):
  - Window versus threshold:
    - the larger window (D-034) fixed the luck problem;
    - the threshold is a separate choice: how good the policy must be before
      more sheets are added.
  - Success roughly multiplies per sheet:
    - 0.7 needs about 0.89 per sheet at 3 sheets and 0.94 at 6; 0.8 at 6
      needs 0.96;
    - level 3 at about 0.56 means about 0.82 per sheet;
    - the drops after each promotion (0.17–0.48) match what that predicts
      (about 0.46, 0.38 and 0.31 at 4, 5 and 6 sheets), so they are not by
      themselves evidence of a wrong promotion. Falling `by_sheets` lines
      (forgetting) would be.
  - Layout density, measured on 500 training resets per count
    (`scripts/layout_density.py`):
    - every layout passed the corridor check; the fallback to an unchecked
      layout after 30 failures never happened;
    - the share whose only way through is 0.30–0.40 m wide (passes the 0.15 m
      half-width check, fails at 0.20 m):

      | sheets | 2 | 3 | 4 | 5 | 6 |
      |---|---|---|---|---|---|
      | share | 7% | 21% | 39% | 63% | 83% |

    - the check also treats the car as a disc that can move sideways (no
      turning radius);
    - with the 0.2 s actor memory, this likely caps success at 5–6 sheets,
      hence 0.6 from 4 sheets;
    - gate simulation for 0.6 over 500 within 400k steps: true 0.55 22%,
      0.58 90%, 0.60 100%.
  - Exploration noise is not the limit:
    - in a bicycle-model check (`scripts/steer_noise_drift.py`: closed-loop
      line tracking, 35° lock, 15 Hz, servo rate limit, random one-step
      delay), steering noise at std 0.2 of
      full lock left the 95th-percentile sideways drift at about 2.0 cm over
      1.5 m, the same as without noise;
    - so training success (sampled actions) is close to the deterministic
      policy's.
  - `best.pt`: with 50 episodes, the first noisy estimate after every
    promotion replaced it, and within a level it kept the luckiest early
    estimate. `rl/evaluate.py` uses that file by default.
  - KL: the early stop read only the last minibatch's KL, a noisy value, and
    `kl_adaptive` inherited it.
  - Training success includes 75% "anywhere" starts, so it overstates
    success from the test start; `rl/eval_snapshots.py` uses test starts
    only.
- Alternatives considered:
  - 0.8 with no limit (D-036 as set): likely stalls at 3–4 sheets for the
    whole run.
  - 0.7 at every level, no limit: likely stalls at 4–5 sheets.
  - A plateau rule (move up when the level stops improving) or a 600k
    limit: the team chose fixed per-level gates, with `PROMOTE` by hand.
  - Fewer PPO epochs: 10 is the usual setting, so the KL measurement is
    fixed first.
  - Longer actor memory (frames spaced out to about 1 s): needs retraining
    and Pi changes. Only worth it if evaluation shows mostly side or rear
    collisions after a sheet left the view.
- Consequences:
  - `v5g8_mlp4` may still stall at 4–5 sheets; `PROMOTE` remains the way
    past.
  - The `v5c2_*` runs keep their training settings (`kl_mean` off). If they
    resume on the new zip, they get the full-window `best.pt` rule and the
    saved window: that changes which policy `policy_best.onnx` holds, not
    training.
  - The policy for the robot is chosen with `rl/eval_snapshots.py`, not
    `best.pt`.
  - Training success rates are not test numbers (starts, sampled actions).
- Status: tested locally with short runs:
  - per-level gate messages and the new log column;
  - `best.pt` first written when the window filled;
  - the window restored after a resume (the count went on from 4 to 7);
  - `rl/eval_snapshots.py` on a test run (paired: the same weights gave the
    same results);
  - the Drive folder search on a fake Drive (7 cases) and the re-unpack
    (5 cases).

  Not yet run on Colab.

**D-038 · 2026-12-15 · Policy runner on the Pi, and a bundle script for any checkpoint**
- What:
  - `deploy/pi/run_policy.py` drives the car with a policy, at 15 Hz:
    - camera 640 × 360 → `encoder.py` (v5) → `head_obs`;
    - sonar through the Pico (`front`), aimed with `look` by the sim's rule
      (steering in 15° steps, within ±30°, at most every 0.25 s). A ping is
      due 0.1 s after the last one, which at 15 Hz is every second step, as
      in the sim. A reading counts if it came at least 0.06 s after a servo
      move and is at most 0.5 s old;
    - heading turned since the start, dead-reckoned from the commands with
      the sim's nominal model, over the measured time each command was in
      force;
    - previous action; 4 frames stacked, the first repeated at the start;
    - policy ONNX → steering `round(a0 × 35°)`, power `round(a1 × 60 %)`,
      sent as 0 under 28 % (the sim's car does not move there);
    - stops on:
      - the finish tape: IR 2 of 3 black, after first seeing all white, as
        the firmware does;
      - 30 s;
      - Enter or Ctrl-C;
      - a lost Pico link.

      It always sends `stop`;
    - `--check` (motors off), `--frames` (replay saved frames on any PC),
      `--power-cap`;
    - each run is recorded in `~/policy_runs/`: frames, a per-step log and
      a summary.
  - `scripts/make_policy_bundle.py`:
    - exports a checkpoint's actor to ONNX and checks it against PyTorch;
    - writes `policy_spec.json`: observation layout, action scaling, sonar
      aiming, and the source run, step and level;
    - zips both with the runner and the encoder as
      `dist/robot_policy_<run>_<k>k.zip`;
    - the config is the run folder's `config.yaml`.
  - `deploy/pi/POLICY_GUIDE.md`: steps for the team at the car.
- Why:
  - The team wants to see how its best current policy (`last.pt`, which
    turned out to be `v5c2_mlp4`) does on the real robot before the deadline.
  - The observation must be built exactly as in training. Any difference
    added by the code is a sim-to-real gap the policy never saw. So the
    runner copies the sim's rules: rounding, `power_min`, sonar aiming, the
    ping schedule and validity, and the heading integration. It does not do
    what might look better on the robot.
  - The settings travel in a spec file instead of constants in the runner,
    so a later policy is packaged by the same script.
  - `rl/` is not imported on the Pi: it needs MuJoCo and PyTorch. The runner
    repeats the two small functions it needs, and they are tested against
    the originals.
- Alternatives considered:
  - An autonomous mode in `dashboard.py`: it would give the browser view,
    but mixing hand and policy driving days before the test adds risk.
    Kept separate.
  - Pinging every step, to read the IR (finish) more often: the sonar would
    then differ from training. It would also put two HC-SR04 pings in every
    step, next to the Pico's own guard ping before each forward command,
    which risks echo crosstalk. Not done: the guide asks for finish tape
    at least 5 cm wide.
  - Sending power under 28 %: the real car may creep there, the sim's does
    not. Sent as 0.
- Consequences:
  - The policy's commands are scaled for the sim's GUESS speed and
    steering values. If the real car differs a lot, its moves will be too
    big or too small. `--power-cap` slows the car, but the heading estimate
    and the policy's expectations then no longer match its motion.
  - Every robot run gives frames and logs for comparison with the sim:
    encoder output, sonar validity, loop rate, guard stops. These can be
    replayed on a PC through the same pipeline.
- Status: tested on the PC with a stand-in checkpoint (the D-037 test run:
  same architecture, 3.5k steps):
  - the frame builder equals `rl.obs.actor_frame`: 500 random frames,
    difference 0;
  - the command model equals the env's: 6 episodes, 693 steps, steering
    and sonar angles identical, heading difference 0;
  - the ONNX export matches PyTorch to 3e-7;
  - a replay of 1,631 real lab frames ran end to end with recording;
  - the live loop against a fake camera (30 fps) and a fake Pico:
    - 14.9 Hz mean, 95 % of periods under 83 ms;
    - pings every second step;
    - the guard: 9 refused commands; the heading model's speed fell to 0
      and recovered;
    - it stopped on the tape;
    - it did not stop when stdin was closed.

  Not yet run on the Pi.
- Packaged 2026-12-15: `dist/robot_policy_v5c2_mlp4_2829k.zip`, from a
  `last.pt` downloaded without its `config.yaml` (config:
  `configs/train_policy.yaml`).
  - The checkpoint: step 2,829,312, level 4 since 2.44M, continued from
    `step_2039808.pt`, no saved window (pre-D-037 code).
  - Confirmed as `v5c2_mlp4` by its `log.csv`: same final update (921) and
    step, branch from 2.04M (learning rate 1.5e-4, action std 0.2).
  - Training state at that point (means over log rows):

    | Steps | Level | Success | Collision | Out of bounds | Timeout | Ep. length |
    |---|---|---|---|---|---|---|
    | 2.04–2.44M | 3 | 0.62 | 0.29 | 0.04 | 0.05 | 121 |
    | 2.44–2.75M | 4 | 0.49 | 0.28 | 0.08 | 0.16 | 178 |
    | 2.80–2.83M | 4 | 0.43 | 0.18 | 0.06 | 0.33 | 249 |

    Over the last ~50k steps collisions fell and timeouts rose to a third
    of episodes: the policy was getting more hesitant, not better. On the
    robot this may show as stopping or dithering near sheets, which would
    then run out the `--seconds` limit.
  - Replayed on 1,631 lab frames: forward 83 % of steps (mean 55 % power),
    stop 15 %, full steering range used.
- First robot try, 2026-12-15 (team): the runner ran but the car did not
  move. Cause not known yet; the run folder was asked for. Checked on the
  PC: the bundle's code sends a drive command every step (as the dashboard
  that drove the car on 11 December), and the Pico guard is not the cause
  in the lab log. Possible causes: commands of 28–34 % stalling the car
  (it needs about 35 %, 38 % in turns, D-041), the policy choosing to stop
  (replaying the lab frames with a constant valid sonar reading, it stops
  about half the time, against 11 % with none), or a power cap under 28 %.
  Added to `run_policy.py`: `--min-power` (nonzero commands at least that,
  e.g. 35) and a warning for a cap under 28 %; the bundle was rebuilt with
  it, and `POLICY_GUIDE.md` has a "car does not move" check list.
- Run logs of that try (8 runs, `policy_runs/`, Pi clock wrong: dated
  2026-11-14), read on the PC:
  - Tries 1–2 (car still): the policy chose to stop. Its speed action was
    about −0.23 every step (−14 %, under 28 % = no movement, as in
    training), with full left steering, for the whole 30 s. Not a code
    or hardware fault: this is the hesitant phase of v5c2 at 2.83M
    (above), which v5c3 avoids by starting from 2.25M.
  - From try 3 the power mapping on the Pi had been changed by hand: any
    command over about ±6 % drove at 34–38 % forward or 36–38 % reverse.
    The car then moved, but commands the policy was trained to mean
    "stop" (6–27 %) became driving, e.g. forward and reverse in turn
    every step (try 6). Try 3 reversed at full left lock for 25 s
    (about four circles by dead reckoning).
  - Steering at full left lock in 99 % of steps in tries 1–3 and
    80–94 % in tries 4–6 (27–59 % in tries 7–8). Cause not known.
  - Tries 6–7 ended on "finish tape", but their last frames show the car
    at the board edge (carpet ahead) and close to the side wall, turned
    76° and 233° from the start: probably the IR sensors seeing the edge,
    not the finish (`--finish-reads 1`). Not confirmed with the team.
  - The rest worked: 15 Hz, no guard stops, sonar valid 90–100 % of
    steps, the encoder found the humans (P_human up to 1.0).

**D-039 · 2026-12-15 · Third round: v5c2 continued from 2.25M with a reward against hesitation, and the same from zero**

- What:
  - `configs/train_policy_v5c3.yaml` → run `v5c3_mlp4`: `v5c2_mlp4`
    continued from its level-3 snapshot at 2.25M steps
    (`runs/policy/v5c_mlp4/ckpt/step_2251776.pt`: on Drive the v5c2 run is
    the branch from 2.04M inside the `v5c_mlp4` folder, the old branch is
    in `ckpt/before_resume_2039808/`), on the first Colab instance
    (`colab/train_on_colab_v5c3.ipynb`, Drive folder `air/`). Changed from `v5c2`:
    - time penalty −0.04 per step (was −0.02);
    - crash into a car or building −17.5 (`collision_scale` 0.7, was −25);
      human unchanged (−37.5);
    - soft margin for cars and buildings 6 cm (was 10 cm); human unchanged
      (25 cm, same weight);
    - path check corridor half-width 0.18 m (was 0.15), i.e. 8 cm each side
      of the padded body;
    - 40 % of episodes start as in the test (was 25 %).

    Kept from `v5c2`: constant learning rate 1.5e-4, the 0.7 gate over 500
    episodes, at most 400k steps per level, action-noise floor 0.2.
  - `configs/train_policy_v5z3.yaml` → run `v5z3_mlp4`: the same settings
    from zero, constant learning rate 3e-4 with the mean-KL check, on the
    second instance (`colab/train_on_colab_v5z3.ipynb`, also in `air/`).
  - Both notebooks use `colab_bundle_v5c3.zip`, so the `colab_bundle.zip`
    the earlier runs use is left as it is.
  - `scripts/path_feasibility.py`: checks whether the car can drive the
    generated layouts (below).
  - No code change to training; both configs were checked on the PC (the
    v5c3 config continues from a `v5c2_mlp4` checkpoint and trains).
- Why:
  - `v5c2_mlp4` was the best policy so far, but from about 2.8M steps it
    became hesitant (timeouts up to a third of episodes, see D-038).
    Continuing from 2.25M (level 3, success about 0.62, timeouts 0.05)
    starts before that phase. Training from zero is the backup and shows
    whether starting again does better.
  - Stopping was the safe choice under the old reward. With γ = 0.99,
    standing still forever costs −0.02 / (1 − 0.99) ≈ −2 in the value
    estimate, against −25 for a crash. A timeout itself costs nothing:
    PPO bootstraps the value at the time limit, so the episode is treated
    as going on. A timeout penalty was considered and dropped: with the
    bootstrap it is inconsistent, the critic does not see the time left,
    and from step 0 a penalty at step 450 is discounted to about 1 %.
    Now standing still costs about −4, and a crash into a car or building
    −17.5.
  - The team asked for lower closeness penalties except for humans, and a
    wider path check so the car has room to turn.
  - Measured with `scripts/path_feasibility.py` (300 layouts per sheet
    count, start/path clearance 0.15/0.15, 0.15/0.17, 0.15/0.19,
    0.25/0.19):
    - every layout could be driven to the finish **with reversing**, at
      every setting; forward only, 74–88 % (fewer with more sheets). The
      corridor width barely changed this, so it was never the cause of
      failures; 0.18 is kept as turning margin.
    - **test-like starts need reversing or a 3-point turn 31–55 % of the
      time** (even with one sheet), against 1–19 % for "anywhere" starts.
      The 1.11 m wide arena leaves little room to turn round on the first
      plaque. This fits the simulation videos of `v5c2_mlp4` 2.83M
      (`scripts/record_policy_video.py`): most failures from test starts
      are timeouts after turning round on the first plaque. Hence more
      test-like starts.
    - Narrow gaps (2–30 cm, which can look open but are not) per layout:
      sheet to sheet 0, 0.14, 0.4, 0.7, 1.7 at 1, 2, 3, 4, 6 sheets;
      sheet to its nearest wall or box 0.6, 1.1, 1.8, 2.4, 3.6–4.0.
  - The team's proposal to raise the learning rate when progress stalls:
    in `v5g8_mlp4` the adaptive rate was highest (6.75e-4) during a
    stall at level 1 and moved up the levels at 3–4.5e-4. It stalled at
    level 2 (about 0.62) with a constant 3e-4 as well. So the stalls are
    not caused by a low rate. A larger PPO step mainly makes updates end
    early on the KL limit (D-035). The random search in PPO is the action
    noise. Raising it on a stall was considered and dropped for now: the
    gate measures success with that noise on, so more noise would also
    make promotion harder. The 400k-step limit per level stays as the way
    out of a stalled level.
- Alternatives:
  - Fine-tune from `last.pt` (2.83M): starts in the hesitant phase.
  - Only from zero: about 2.8M steps to the last level with no promise of
    doing better; kept as the second run instead.
  - A rule that leaves sheet gaps either wide or closed, so narrow gaps
    don't look open: added the same day as D-040 (sheet to sheet only).
  - Telling the policy which way it faces at the start: decided against
    in D-029 (the test start heading is unknown).
- Status: configs and notebooks ready. Results to come.

**D-040 · 2026-12-15 · Third round: every gap between two sheets at least 30 cm, and a log of recent episodes**

- What, both in the D-039 runs before they start (`configs/train_policy_v5c3.yaml`,
  inherited by `v5z3`):
  - `env.sheet_gaps` (`rl/env.py`): sheets are placed one by one, each
    try checked against the sheets already placed with the real floor
    footprints (lean and cardboard included). Every gap between two sheets
    is at least `open` = 0.30 m: the padded 0.20 m body plus 5 cm each
    side. A sheet with no place in 100 tries restarts the layout, up to 20
    times, then the layout with the fewest bad gaps is used (counted in
    `gap_fallbacks`). Without the setting, placement is as before.
  - `episode_log` (`rl/ppo.py`): the last 100 failed and 20 successful
    training episodes, each with its sheets, boxes, path and outcome, in
    `<run>/episodes_latest.json.gz` every 20 updates (and at the end) and
    in `ckpt/episodes_step_<n>.json.gz` with each snapshot (about 100 KB
    each). `scripts/plot_episodes.py` draws them from above (25 per page)
    and writes a summary by outcome, start mode and sheet count.
- Why:
  - Narrow gaps between sheets (2–30 cm) can look open to the encoder, but
    the car cannot pass. Before: 0.4, 0.7 and 1.7 per layout at 3, 4 and 6
    sheets. The team asked for a wider minimum gap.
  - The team wants to see where training goes wrong, not only the rates
    in `log.csv`, and to compare snapshots.
- Measured (`scripts/path_feasibility.py`, 150 layouts per count, final
  settings): no narrow sheet-to-sheet gaps at any count; every layout
  still drivable with reversing; no fallbacks; sheets spread over the
  width as before (at 6 sheets, half the sheet centres 0.3 m or more off
  the centre line; 43 % before).
  Resets take up to about 46 ms at 6 sheets (21 ms before), small next to
  an episode.
- Alternatives:
  - The same rule between a sheet and the side walls (`walls: true`):
    6 sheets do not fit in the 1.11 m width with 30 cm everywhere. The
    sampler then pushed 82 % of sheets to within 15 cm of the centre line
    and stacked them (3.3 touching pairs per layout), which turns 6 sheets
    into about 3 wide obstacles. Off; narrow sheet-to-wall gaps stay (0.6
    to 4.3 per layout). The box wall next to the gap is in view.
  - Allowing sheets to touch (`closed` > 0, merged sheets): about one
    touching pair per layout at 6 sheets, i.e. fewer, wider obstacles.
    Off; whether the real course ever has touching sheets is Q9.
  - 0.25 m (the narrowest gap the path check lets the car through): about
    the same layouts; 0.30 leaves a margin for the turning radius.
  - Saving whole episodes (camera frames): far larger, and the layout and
    path are enough to see what went wrong.
- Status: checked on the PC (both settings in a short training run from a
  `v5c2_mlp4` checkpoint, the plots drawn). Results to come with the runs.

**D-041 · 2026-12-15 · Third round: three speed states at measured powers**

- What, in the D-039 runs before they start (`env.robot.speed_mode:
  three_state` in `configs/train_policy_v5c3.yaml`, inherited by `v5z3`):
  - The speed action picks one of three states:
    - forward if it is ≥ 0.467: power 35 % straight, rising linearly with
      the steering to 38 % at full lock;
    - reverse if it is ≤ −0.467: power −36 %;
    - stop otherwise.
  - The sim drives at 0.25 m/s either way, varied per episode by
    `speed_gain` 0.8–1.2 (was 0.85–1.15). Steering stays continuous.
  - 0.467 = 28 / 60 (`power_min` / `power_max`) is the stop/go boundary
    `v5c2` was trained with, so the continued policy keeps its meaning (in
    a short check from the 2.83M checkpoint it drove about as before).
  - `deploy/pi/run_policy.py` does the same from the policy spec
    (`action.speed_mode`, `action.three_state`; `rl/obs.py`,
    `scripts/make_policy_bundle.py`). Checked against the env: 1,748 random
    steps with identical steering and power, and the same dead-reckoned
    heading. Policies with the old spec run as before.
- Why:
  - Team, 2026-12-15: the car does not move under 28 % (as `power_min`
    already assumed), and about 0.25 m/s needs 35 % straight, 36 % in
    reverse and 38 % in turns. The sim's GUESS table gave 0.18 m/s at
    40 % and 0.30 m/s at 60 %, so the policies so far were trained on a
    car slower than the real one at the powers they use (mean 55 %).
  - The 11 December driving log (`adeept6_2026-12-11/lab_runs/20261114_001334`)
    has no speed, but the sonar range while reversing straight from a wall
    gives 0.09–0.16 m/s at 27 % (four segments, fit r² ≥ 0.83) and
    0.14–0.18 m/s at 27–30 % on full lock. There is no forward reading:
    the forward segments have no valid range. So speed climbs steeply just
    above the stall point, and anything above 38 % is unmeasured.
  - One measured speed replaces a curve of guesses. Reverse becomes a clear
    choice, which test starts need (D-039).
- Alternatives:
  - Keep continuous speed with a new table: needs more measured points
    (40–60 %) that there is no time to take.
  - A truly discrete speed output (a categorical head): changes the
    network, so `v5c2` could not be continued. The env maps the same
    continuous output to three states instead.

**D-042 · 2026-12-15 · Third-round notebooks: settings, background training, progress per sheet count**

- What:
  - `<run>/overrides.yaml` (`rl/ppo.py`): values on top of the config,
    read at every start. While training, the file is re-read when it
    changes. These apply from the next update:
    - `ppo`: `lr`, `target_kl`, `clip`, `epochs`, `ent_coef`, `vf_coef`,
      `max_grad_norm`, `total_steps`, `snapshot_every`;
    - `policy.min_action_std`;
    - `curriculum`: `promote_success`, `max_steps_per_level`.

    `env`, `reward` and `episode_log` apply at the next start. Other
    keys (e.g. `obs`, network size) are refused, as they would not match
    the checkpoint. Changes are printed, kept in `config.yaml` and noted in
    TensorBoard (`run/overrides`).
  - The v5c3 and v5z3 notebooks:
    - a SETTINGS cell that writes `overrides.yaml`;
    - training started in the background, never twice;
    - a PROGRESS cell: success by sheet count now and 50 and 200 updates
      ago, from test-like starts, and per level;
    - a CONTROL cell writing PROMOTE / STOP.
  - The console line shows success by sheet count and from test-like
    starts; `log.csv` has `success_rate_test_start`.
- Why: the team wants to change the learning rate and the other main
  values during the last days of training without editing the code, and
  to see success per number of sheets, which the overall rate mixes at
  the last levels. (It was in TensorBoard as `by_sheets/success_<k>_sheets`
  since D-036, but not in the notebook.)
- Alternatives: restarting with an edited config (loses the running
  process, and the zip would need rebuilding).

**D-043 · 2026-12-15 · Third round: 90 s episodes and a light timeout penalty**

- What (`configs/train_policy_v5c3.yaml`, inherited by `v5z3`):
  - `env.max_steps` 1350 (90 s at 15 Hz; was 450 = 30 s; 45 s, then
    60 s were set first, the team settled on 90 s; 2–3 min was
    considered, see Cost);
  - `reward.timeout` −5, once, when the time limit ends an episode (new,
    `rl/env.py`, default 0). −2 was considered so that human safety
    clearly outweighs finishing in time; the team kept −5, as it is
    already far below hitting a human (−37.5).
  - The per-step `reward.time` stays −0.04 (D-039): with gamma 0.99 its
    discounted sum is at most about −4, against −37.5 for hitting a
    human, and lowering it brought back the stopping seen in v5c2.
  - `deploy/pi/run_policy.py`: no time limit by default (the first robot
    try stopped at the old 30 s default); `--seconds N` sets one. The
    policy has no time input, so it acts the same after 90 s.
- Why: the team found 30 s too short. Test starts often need a turn round
  (D-039), and at about 0.25 m/s (D-041) a detour past the sheets can take
  more than 30 s.
  - A small penalty, because PPO still bootstraps the value at the time
    limit and the critic does not see the time left: the penalty mainly
    marks the states the car is in at the limit (mostly stuck or
    dithering) as worse. This replaces the "no timeout penalty" reasoning
    in D-039 for this small value. It is kept well below a crash (−17.5),
    so the car does not learn to crash rather than run out of time.
- Cost: stuck episodes now use up to 1350 steps of training before they
  end, so fewer episodes per update when the policy dithers, and the
  curriculum's 500-episode window fills more slowly. At 0.25 m/s, 90 s
  is over 20 m of driving, so an episode still running then is almost
  always stuck; 2–3 min would mostly add stuck-state data.
- Alternatives: telling the critic the time left (the critic's input
  would change, so `v5c2`'s critic could not be continued); a larger
  penalty (would make crashing look cheaper than waiting).

**D-044 · 2026-12-16 · Fourth round: short comparison runs on the desktop**

- What: v5z3 (Colab) is replaced. A copy at 1.05M steps is in
  `runs/policy/v5z3_mlp4`. Three setups are trained from zero on the
  desktop instead. Each run gets 2.5M steps, then it is
  evaluated; the best one continues to 10M.
  - `v5z4` (`configs/train_policy_v5z4.yaml`): v5z3 with `min_action_std`
    0.3 (was 0.2) and `max_steps_per_level` 800k (was 400k).
  - `v5r4`: as v5z4 but with no curriculum levels. Every episode has a
    random 0–6 sheets, each count equally likely, from the start.
  - `v5z4s`: as v5z4 with 30 s episodes (`max_steps` 450) instead of 90 s.
    The robot still runs with no time limit.
  - v5z4 uses 10 workers × 320 steps (batch 3200; it was 12 × 256 = 3072).
    v5r4 and v5z4s use 14 workers × 228 steps (batch 3192), for more speed
    with about the same batch. The runs use below-normal priority, so the
    PC can still be used.
- Why: v5z3 log up to 1.05M steps:
  - Only level 0 passed the 0.7 gate (at 129k). Levels 1 and 2 moved up at
    the 400k-step cap, with success about 0.50 and 0.30. At 3 sheets
    success was 0.15–0.2, collisions about 0.5 and human hits about 0.2.
  - Exploration collapsed: the action noise fell from 0.60 to 0.24 and the
    entropy to about 0 (`ent_coef` is 0), while 1 sheet was still at 0.58.
  - Timeouts were 0.2–0.3, with mean episodes of 370–570 steps, so the
    policy dithered.
  - v5c3 (continued from v5c2) had stalled at 4 sheets the same way, at
    0.45 falling to 0.35 (see SYSTEM_EVOLUTION).
  - Speed: about 1,300 steps/s on the desktop with 10 workers, against
    140–195 on the Colab T4 runtime (2 CPUs). A 2.5M-step run takes about
    30 minutes, so the setups can be compared directly.
- Alternatives:
  - Continuing v5z3 from 1.05M with the new settings. Starting from zero
    costs only about 15 minutes on the desktop, and avoids carrying over a
    policy that had stopped exploring.
  - An entropy bonus instead of a higher noise floor (not tried yet).
- Results, first round (2.5M steps each):
  - `v5z4`: passed the gate at 0, 1 and 2 sheets, then plateaued at about
    0.55 at 3 sheets and 0.35 at 4 sheets. Each of those levels moved up
    by the 800k cap. Held-out evaluation (200 layouts, mostly 6 sheets):
    success 0.22; by sheets 2: 0.60, 3: 0.38, 4: 0.31, 5: 0.12, 6: 0.11.
    Human hits 0.11–0.15, timeouts 0.04.
  - `v5r4`: timeouts 0.3–0.67 and episodes of about 900 steps; 0 sheets
    only 0.5–0.74, 4–6 sheets 0.03–0.07. Without the easy levels first,
    it does not learn to drive confidently. The curriculum stays.
  - `v5z4s` was not run. v5z4 had almost no timeouts (0.04), so episode
    length is not what limits it.
  - No earlier run did better. Training success was about 0.6 at 3 sheets
    and about 0.45 at 4 in v5c2, v5c3 and v5z4 alike, so tuning does not
    move this ceiling.
- Why the ceiling: a review of v5z4's 1,000 logged failed episodes found:
  - Only about 25% of collisions were with a sheet that was in view in the
    4 stacked frames (0.2 s). About 70% were with sheets last seen longer
    ago, or never. The typical crash: pass a sheet, it leaves the side of
    the ±32° view, then turn back to the finish and clip it.
  - About 15–20% of failures come from reversing blind.
  - Success falls by about the same factor per sheet (about 0.8): a fixed
    chance to fail at each sheet passed, rather than crowded layouts being
    infeasible.
- Second round: actor memory (2.5M steps each, from zero, against v5z4):
  - `v5m16`: 16 consecutive frames (1.07 s). Config only.
  - `v5m8s`: 8 frames, the last 4 steps plus 0.5, 1, 1.5 and 2 s back
    (`obs.frames_back: [30, 23, 15, 8, 3, 2, 1, 0]`). New option in
    `rl/obs.py` (`frames_back()`), used by `rl/env.py`, the policy spec,
    `scripts/make_policy_bundle.py` and `deploy/pi/run_policy.py`. Older
    bundles without `frames_back` work as before.
  - How far back is enough: for each of v5z4's 756 sheet collisions, how
    long before the crash the sheet's centre was last in the camera view:
    0–0.2 s 23%, 0.2–1 s 25%, 1–2 s 16%, more than 2 s 9%, never 27%.
    So 2 s covers almost everything memory can help with. The "never"
    share needs a change in behaviour instead.
- Results, second round (held-out evaluation, noisy encoder):

  | | v5z4 (4 frames) | v5m16 | v5m8s |
  |---|---|---|---|
  | Success | 0.225 | 0.210 | 0.210 |
  | 2 / 3 / 4 sheets | 0.60 / 0.38 / 0.31 | 0.44 / 0.43 / 0.19 | 0.60 / 0.29 / 0.23 |
  | 5 / 6 sheets | 0.12 / 0.11 | 0.16 / 0.13 | 0.16 / 0.11 |
  | Human hits | 0.11 | 0.15 | 0.12 |
  | Out of bounds | 0.17 | 0.24 | 0.12 |
  | Timeouts | 0.04 | 0.04 | 0.13 |

  - Neither memory setup did better by 2.5M steps, and both learned the
    early levels more slowly: level 2 by the gate at 300k (v5m16) and
    683k (v5m8s), against 253k for v5z4.
  - About 25 evaluation episodes per sheet count from 2 to 5 (100 at 6),
    so differences of ±0.1 there are noise.
  - Test starts are about half of the logged failures. 47% of those end
    on the start plaque, a median 48 steps (3 s) in: leaving the boards
    while turning round, or hitting the first sheet just past the plaque.
    Sheet centres are placed outside the clear zone, so a leaning or
    turned sheet can reach over the plaque edge. That applies to 3% of
    sheets, by about 2 cm typically (14 cm at most). Such sheets were in 30
    of 199 of those collisions, so these are mostly sheets standing right
    at the start of the middle plaque, which can happen in the lab too.
    Sheet footprints in the sim, typical / largest: human 8 / 15 cm,
    car 17 / 22 cm, building 11 / 19 cm across, and about 3 cm deep from
    the lean.
- Third round: on v5z4, since neither memory setup did better
  (`v5z4cr`; `v5m16cr` / `v5m8scr` were written but not run):
  - car and building clearance margins 0.12 m (were 0.06), with
    `clearance_weight` 0.5 (was 0.2);
  - `reward.reverse` −0.02 per step driven backwards (new in `rl/env.py`,
    default off). There is no rear sensor, and many never-seen collisions
    happen when reversing. Three-point turns stay possible.
- Results, third round (held-out evaluation, noisy encoder):

  | | v5z4 | v5z4cr (margins + reverse) | v5z4c (margins only) |
  |---|---|---|---|
  | Success | 0.225 | 0.115 | 0.05 |
  | Collisions | 0.57 | 0.40 | 0.27 |
  | Human hits | 0.11 | 0.12 | 0.075 |
  | Out of bounds | 0.17 | 0.24 | 0.15 |
  | Timeouts | 0.04 | 0.25 | 0.53 |

  - The wider margins with `clearance_weight` 0.5 make the policy avoid
    passing sheets at all, so it waits for the time limit. Gaps are at
    least 30 cm (D-040), which leaves 5–10 cm a side for the 20 cm car, so
    every pass is inside a 12 cm margin. The −5 timeout then costs less
    than the clearance penalties on the way.
  - The reverse cost made it worse at the start. 155 of 292 test-start
    failures on the start plaque left the boards (v5z4: 76 of 234), so the
    three-point turn it needs there was blocked.
  - Both reward changes are dropped. v5z4's rewards stay.
- Fourth round: v5m8s and v5z4 continued from 2.5M to 5M steps, to see
  whether memory pays off with more training. The 2.5M evaluations and
  policies are kept in each run's `eval_2500k/`.
  - v5m8s 2.5M → 5M got worse. The step cap moved it to 5 sheets at 3.09M
    and 6 at 3.89M. By 5M its training timeouts were 0.42–0.50, and success
    had fallen even at 2 sheets (0.52 → 0.30) and 3 sheets (0.45 → 0.20).
    It learned to wait for the time limit, and that spread to easier
    layouts. Held-out evaluation at 5M: success 0.035 (0.21 at 2.5M),
    timeouts 0.555, human hits 0.065.
  - v5z4's continuation was cancelled, since it would most likely do the
    same. The robot policy is instead chosen from the saved snapshots with
    `rl/eval_snapshots.py`: the same held-out layouts, 40 per count from
    2 to 6 sheets.

**D-045 · 2026-12-16 · Finishing worth more, waiting costs more**

- What (team decision, 2026-12-16): the test has 3–6 sheets, ideally 6
  (Q9). Finishing matters more, and the time penalty can be stronger.
  Two variants of v5z4, 2.5M steps each:
  - `v5z5`: `reward.success` 30 (was 10), `reward.time` −0.08 per step
    (was −0.04), `reward.timeout` −10 (was −5).
  - `v5z5g`: as v5z5 but `reward.time` stays −0.04, and `ppo.gamma` is
    0.995 (was 0.99), a longer horizon instead of a bigger time cost.
  - Crash penalties are unchanged: car and building −17.5, human −37.5.
    They stay the worst outcomes.
  - 16 workers × 200 steps (batch 3200, as v5z4), while the PC is not in
    use: about 1,500 steps/s.
  - `v5z5b`: v5z5 with architecture C (`binconv`: a 1D convolution shared
    across the 10 bearing bins, the frames as channels, then an MLP with
    the other inputs; 50k actor weights, like the MLP). It is the first
    binconv run on the v5 setup. The same filter handles an obstacle in
    every direction, which may raise per-sheet reliability. The ONNX
    export was checked against PyTorch.
- Why: at 5–6 sheets the policies learned to wait for the time limit
  (v5m8s above; v5c2 on 15 Dec). With gamma 0.99, waiting cost only about
  time / (1 − gamma) = −4. That is less than a crash, so once success is
  unlikely, waiting is the better choice. The one-off timeout penalty
  comes 90 s later and is discounted to almost nothing, so the per-step
  cost and the finish bonus are what change this.
  - v5z5: waiting costs about −8, and the finish bonus is three times as
    large.
  - v5z5g: waiting also costs about −8 (−0.04 / 0.005). A finish 100
    steps ahead counts 0.61 of its value instead of 0.37.
- Cost: the policy has more reason to take risks, so collisions may rise.
  Human hits are checked in every evaluation.
- Alternatives: a larger timeout penalty alone (discounted to almost
  nothing, see above); lowering the crash penalties (rejected: safety
  comes first); dropping 5–6 sheets from training (the test may have 6).
- Results (held-out evaluation, noisy encoder, 2.5M steps):
  - `v5z5`: success 0.21; by sheets 2: 0.40, 3: 0.43, 4: 0.27, 5: 0.16,
    6: 0.12; collisions 0.58, human hits 0.16, out of bounds 0.20,
    timeouts 0.01. That is level with v5z4 (0.225), with almost no waiting.
    It reached level 4 by the cap at 1.99M (training success at 4 sheets
    about 0.39), so it had not yet met the 5–6 sheet levels where waiting
    set in before.
  - `v5z5g`: success 0.21; by sheets 2: 0.48, 3: 0.43, 4: 0.42, 5: 0.12,
    6: 0.07; collisions 0.69, **human hits 0.255**, out of bounds 0.10,
    timeouts 0. It was the best at 4 sheets, but more than twice v5z4's
    human hits, so it is not used. The longer horizon makes it press on
    through.
  - Snapshot tests (`rl/eval_snapshots.py`: 40 held-out layouts per count,
    2–6 sheets, the same for every snapshot; noisy encoder):
    - v5z4 peaked at 1.5M (level 3): mean 0.395; 2: 0.75, 3: 0.35,
      4: 0.42, 5: 0.20, 6: 0.25. After the cap moved it to level 4 it
      fell to 0.21 by 2.5M, with timeouts 0.10–0.15: the waiting again.
    - v5z5 was still rising at 2.5M (0.215 → 0.265 → 0.37 over the last
      three snapshots, 2: 0.72, 3: 0.55, 4: 0.33), with timeouts 0–0.01.
    - v5z5g ended at 0.275 (last snapshot).
    - So v5z5 was continued first (to 5M). The 2.5M snapshot results are
      kept in `eval_snapshots_2500k/`.
  - v5z5 continued to 5M (the cap moved it to 5 sheets at 2.79M, then 6):
    it did not improve. Snapshots 3.5M–5M: mean 0.26, 0.28, **0.325
    (4.0M)**, 0.275, 0.255, 0.19, 0.20 (last); timeouts back up to 0.17–0.25
    in the last two. The stronger time cost delays the waiting but does not
    stop it once most episodes have 5–6 sheets. See D-046.
  - Every v5 setup so far ends near 0.21 held-out success. Next:
    - `v5z5b`: the binconv actor;
    - `v5p4` (diagnostic, `obs.actor_privileged`, new in `rl/env.py`):
      the actor also gets the critic's true pose and 180° class-labelled
      range scan. This tests whether perception (64° camera, 10 bins, no
      memory) is the limit or learning is. It cannot run on the robot.

### D-046 — Stop the curriculum at 4 sheets and let the learning rate decay (16 Dec 2026)
- What: `configs/train_policy_v5z6.yaml` (run `v5z6_ft4`) continues v5z5
  from its 2.5M checkpoint (`ckpt/step_2499200.pt`, level 4, snapshot mean
  0.37) to 4M with:
  - curriculum levels 0–4 only. The last level (4) draws 2, 3, 4, 5 or 6
    sheets with weights 1, 1, 2, 1, 1, so 5–6 sheets are still a third of
    the episodes (plus the usual 20% easier ones);
  - `ppo.lr_schedule: linear`, `lr` 4e-4: from 2.5M it starts at 1.5e-4 and
    reaches 0 at 4M (it was a constant 3e-4).
- Why: three runs show the same pattern in the snapshot tests. Held-out
  success peaks while training is at 3–4 sheets and then falls once the
  cap moves training to 5–6 sheets (v5z4 after 1.5M, v5z5 after 2.8M, v5m8s
  by 5M). The best snapshot so far, v5z4 at 1.5M, had only trained up to 3
  sheets and still scored 0.25 at 6 sheets, the best 6-sheet result. When
  most episodes fail, the updates mostly teach the policy to avoid failing
  (waiting, turning away), which it also does with fewer sheets. A
  constant learning rate keeps moving the policy, so the last snapshot
  is rarely the best; a decaying one should settle it.
- Alternatives: keep pushing to 6 sheets with stronger time costs
  (v5z5: delayed the decline, did not stop it); stop at 3 sheets (fewer
  6-sheet examples than the test may need); pick the best snapshot of an
  existing run without more training (kept as the fallback: v5z4 1.5M,
  mean 0.395).
- Results (v5z6, 2.5M → 4M):
  - Snapshot tests: no decline. Every snapshot from 2.75M to 4M scores
    0.355–0.41 (best 0.41 at 3.25M: 2: 0.62, 3: 0.60, 4: 0.40, 5: 0.23,
    6: 0.20). Timeouts 0–0.02, human hits 0.13–0.17.
  - Held-out evaluation (`rl/evaluate.py`, 200 layouts weighted to 6
    sheets, noisy encoder): **success 0.40** (best before: 0.225, v5z4);
    by sheets 2: 0.65, 3: 0.60, 4: 0.39, 5: 0.24, 6: 0.18; collisions 0.41,
    human hits 0.125, out of bounds 0.17, timeouts 0.02.
  - Candidates on fresh layouts (`runs/policy/final_cmp/`: 120 layouts
    per sheet count, `eval.seed` 500000, so not the layouts the snapshots
    were picked on; noisy encoder, test starts; ±0.02 standard error):

    | Policy | 2 | 3 | 4 | 5 | 6 | Mean | Collisions | Human hits | Timeouts |
    |---|---|---|---|---|---|---|---|---|---|
    | v5z4 1.5M | 0.62 | 0.48 | 0.29 | 0.17 | 0.06 | 0.325 | 0.58 | 0.14 | 0.01 |
    | v5z5 2.5M (v5z6's start) | 0.65 | 0.51 | 0.33 | 0.24 | 0.14 | 0.373 | 0.53 | 0.15 | 0.00 |
    | v5z5 4.0M (trained on 5–6) | 0.59 | 0.39 | 0.26 | 0.12 | 0.07 | 0.287 | 0.50 | 0.13 | 0.07 |
    | v5z6 3.0M | 0.69 | 0.50 | 0.34 | 0.25 | 0.14 | 0.385 | 0.52 | 0.15 | 0.00 |
    | v5z6 3.25M | 0.71 | 0.48 | 0.38 | 0.28 | 0.12 | 0.393 | 0.54 | 0.17 | 0.00 |
    | **v5z6 3.75M** | 0.72 | 0.52 | 0.38 | 0.27 | 0.19 | **0.417** | 0.46 | 0.13 | 0.01 |
    | v5z6 4.0M | 0.70 | 0.50 | 0.35 | 0.29 | 0.17 | 0.402 | 0.45 | 0.13 | 0.02 |

    - v5z4's 0.395 at 1.5M was partly the draw of layouts it was picked
      on: 0.325 here.
    - Same start, two continuations: v5z6 (capped, decaying) gained
      +0.04; v5z5 (pushed to 6 sheets, constant rate) lost −0.09.
  - Robot policy: **v5z6 at 3.75M**, packaged as
    `dist/robot_policy_v5z6_ft4_3750k.zip` (the first bundle with
    `frames_back` in its spec; ONNX matches PyTorch to 8e-7). Replaying
    1,047 saved robot frames through the bundled `run_policy.py`
    (`--frames`, no Pico) ran end to end. Not yet run on the car.
  - Still about 0.2 at 6 sheets and 0.27 at 5: well short of "4–5 sheets
    reliably".
  - Next, the same schedule from scratch to 3M (`v5z6s`, MLP).
  - Dropped (team, 2026-12-16): the binconv actor (v5z5b ran only a few
    minutes; no result). The MLP is kept because its choice is justified
    by the earlier comparisons, and there is no time to justify a new
    architecture properly. The diagnostic `v5p4` is on hold
    (`configs/train_policy_v5p4.yaml.hold`): it cannot drive the robot,
    and compute goes to the MLP that will.

### D-047 — More test starts: the turn-round is where most episodes fail (16 Dec 2026)
- Finding: v5z6 at 3.75M on 80 fresh test-start layouts per count.
  Failures counted by where the car was when the episode ended; the start
  plaque is x < −0.4 and the finish is at 1.155:

  | Sheets | Success | Failures | Never left the plaque | Never faced the exit | Ended at x −0.4 to 0 | Ended past x 0.4 |
  |---|---|---|---|---|---|---|
  | 2 | 0.65 | 28 | 18 | 11 | 7 | 0 |
  | 4 | 0.36 | 51 | 22 | 15 | 14 | 6 |
  | 6 | 0.28 | 58 | 32 | 18 | 18 | 0 |

  - Most failures happen while the car turns round from a heading away
    from the exit, or at the first sheets just off the plaque. Few happen
    in the second half of the arena.
  - The reasons mix out-of-bounds (the open board edge on the room side)
    and collisions of every class.
  - Successful episodes take a median 10–13 s; the car faces the exit
    after about 3–5 s.
  - Success hardly depends on how far the nearest sheet is from the car at
    the start (150 layouts per count; gap 0–0.3 / 0.3–0.5 / 0.5–0.7 m):
    - 4 sheets: 0.41 / 0.35 / 0.27;
    - 6 sheets: 0.23 / 0.23 / 0.22.

    With more room, out-of-bounds rises instead (4 sheets: 0.08 → 0.15).
    The start failures come from the turn-round itself, not from sheets
    crowding the plaque. In these layouts the nearest sheet edge is
    usually close to the plaque's end (median x −0.27 at 4 sheets, −0.35
    at 6; the plaque ends at −0.4). Gaps over 0.7 m are rare (12 of 300).
- What: `configs/train_policy_v5z7.yaml` (run `v5z7_ts`) continues v5z6
  from 4M to 5M with `env.start.test_like_prob` 0.75 (was 0.4).
  - The learning rate decays linearly from 1.5e-4 to 0.
  - Snapshots every 150k steps.
  - It uses 10 workers × 320 steps (batch 3200), alongside the from-scratch
    runs.
- Why: the test always starts this way (team, 2026-12-11: anywhere on the
  first plaque, facing a wall). Only 40% of training episodes did, and
  the other starts are mostly already facing the exit.
- Alternatives:
  - a scripted turn-round before the policy takes over. The car is not
    told which way it faces, so a script would need its own way to find
    the exit (rejected for now: new robot code two days before the test);
  - 100% test starts (risks losing the general driving the other starts
    teach).
- Results (v5z7, 4M → 5M):
  - Held-out evaluation (200 layouts weighted to 6 sheets, noisy encoder):
    **success 0.47** (v5z6: 0.40); by sheets 2: 0.73, 3: 0.64, 4: 0.485,
    5: 0.34, 6: 0.18; out of bounds 0.08 (v5z6: 0.17), collisions 0.44,
    human hits 0.115, timeouts 0.01.
  - The turn-round improved most (out of bounds halved). 6 sheets did not
    move.
  - Snapshot tests (40 layouts per count): it rose through the whole run,
    from 0.41 at 4.2M to 0.47 at 4.8M and 0.46 at 5M. Human hits stayed
    at 0.14.

### D-048 — One model to 10M (16 Dec 2026)
- What: `configs/train_policy_v5z8.yaml` (run `v5z8_10m`) continues v5z7
  from 5M to 10M with the same settings. The learning rate decays
  linearly from 1.5e-4 at 5M to 0 at 10M, with snapshots every 500k
  steps. The team asked for one model trained to 10M.
- Why v5z7 and not the from-scratch run (`v5z6s`, stopped at 2.0M): v5z6s
  learned at about v5z5's pace (training success at 2M: 3 sheets 0.49
  against 0.47; a level behind). It had 8M steps to go against 5M, and it
  lacked the test-start change. Its checkpoints up to 2M are kept.
- Throughput: 25 workers × 128 steps (batch 3200) at normal priority gives
  about 1,000–1,050 steps/s, no faster than 16 workers.
  - Training steps all workers in lockstep (`rl/vec_env.py`), so each round
    waits for the slowest worker. A step takes 5 ms at the median but
    16 ms at the 95th percentile, and resets take 16 ms with 60–245 ms
    spikes when the scene is rebuilt.
  - So each round takes about 21 ms, the workers are idle about 75% of the
    time, and total CPU use stays near 55%.
  - Asynchronous rollouts would fix this but change the core of the
    training loop; not done this close to the test.
- Change at 6.18M: training success at 4–6 sheets fell after the restart
  at 5M (250k-step means):

  | Steps | 4 sheets | 5 sheets | 6 sheets | Test starts | Learning rate |
  |---|---|---|---|---|---|
  | 4.5–5.0M (end of v5z7) | 0.44–0.47 | 0.37 | 0.22–0.25 | 0.44 | 6e-5 → 2e-5 |
  | 5.0–5.25M | 0.46 | 0.33 | 0.21 | 0.44 | 1.5e-4 |
  | 5.75–6.25M | 0.38 | 0.27 | 0.19–0.20 | 0.38 | 1.2e-4 |

  - v5z6 and v5z7 also improved mainly once their rate was under about
    6e-5. Raising it back to 1.5e-4 moved the policy away from where v5z7
    had settled.
  - So from 6.18M, `ppo.lr` is 1e-4 (linear: 3.8e-5 at 6.18M, 0 at 10M).
  - Rollouts are back to 16 × 200. 25 × 128 had no speed gain, and its
    shorter rollouts may have added noise.
  - Snapshots from 5.5M and 6.0M are kept. v5z7 at 5M remains the
    fallback.
  - The checkpoints were then tested without exploration noise
    (`runs/policy/cmp_5to6/`: 80 fresh layouts per count, ±0.025). Mean
    success: v5z7 5.0M 0.455, 5.5M 0.448, 6.0M 0.435, 6.18M 0.485. All are
    within noise, so the high-rate stretch did not harm the deterministic
    policy. The dip was in the training episodes, which include
    exploration noise. The run continues from 6.18M (no rewind).
  - With 0 and 1 sheets (100 fresh layouts each, test starts; the
    snapshot tests use 2–6 by default, as the test has 3–6): v5z7 5.0M
    and v5z8 6.18M both 0.95 and 0.87. Collisions 0.04, human hits 0.01,
    no timeouts.
  - The full curve for 6.18M: 0: 0.95, 1: 0.87, 2: 0.78, 3: 0.66,
    4: 0.42, 5: 0.35, 6: 0.21. That is about ×0.85 per added sheet
    (steeper from 3 to 4), so failures compound with the number of
    sheets.
  - With no sheets, the turn-round and drive succeed 95% of the time.

### D-049 — The final recipe from scratch (16 Dec 2026)
- What: `configs/train_policy_v5z9.yaml` (run `v5z9_final`, queued after
  v5z8) trains the final settings from step 0 to 10M:
  - v5z5's rewards;
  - curriculum up to 4 sheets, with 2–6 sheets mixed in at the last level;
  - 75% test starts;
  - learning rate decaying linearly from 4e-4 to 0.
- Why: the v5z8 model was reached in stages (v5z5 → v5z6 → v5z7 → v5z8),
  each started from the previous checkpoint with changed settings. The
  network, inputs, actions and rewards were the same throughout. One
  run from scratch shows whether the final recipe works on its own, and
  is simpler to describe in the report.
- Alternatives: report the staged chain as it is (it is a valid
  curriculum and fine-tuning schedule, and stays documented here either
  way).

### D-050 — A lean public repository, and the phantom-obstacle setting (16 Dec 2026)
- What: the repository tracks only what is needed to train both stages,
  evaluate, and drive the car. That is 65 files, 6.3 MB.
  - `.gitignore` is a whitelist: everything is ignored, and the needed
    files are listed.
  - Local only:
    - datasets, runs, robot recordings and lab photos (some show people);
    - earlier experiment configs, Colab notebooks, the dashboard;
    - one-off analysis and texture tools.

    44 previously tracked files were untracked (`git rm --cached`) and
    kept on disk.
  - `configs/train_policy.yaml` is now the final recipe in one file (equal
    to `train_policy_v5z9.yaml`, checked key by key). The previous base
    file is `configs/train_policy_v5c2.yaml`, and the configs that
    inherited from it point there. Every existing config resolves
    unchanged (checked on 23 configs).
  - `README.md` explains the simulator, the encoder and the policy (with
    memory), and gives setup and run steps.
  - `perception/train.py` trains on rendered frames only when the
    labelled robot frames are missing.
  - `requirements.txt` gains matplotlib (evaluation plots).
  - Robot setup moved into `deploy/pi/POLICY_GUIDE.md`.
  - The whole pipeline was run at a tiny scale from a copy of exactly the
    published files: render check, dataset, encoder (1 epoch), policy
    (6,400 steps), snapshot evaluation, robot bundle.
- Found on the way: `encoder_noise.false: 0.01` (phantom obstacles) is read
  by YAML as the boolean key `False`. The code asked for `"false"`, so it
  was never applied: every v5 policy trained with 0% phantom obstacles.
  - The code now reads `phantom:`. The old configs keep their boolean
    key, so they train exactly as before.
  - The new `train_policy.yaml` states `phantom: 0.0`, as trained.
  - Turning it on (0.01) is untested; it would make the policy face rare
    false detections in training.
- Why: the repository is for someone to clone and run, and it must not
  publish people's faces from the lab frames.
- Alternatives: a separate template folder (`scripts/make_template.py`,
  kept locally), which would drift from the working repository.

---

## 13. Repository structure

```
README.md                 how to install and run (later)
requirements.txt          PC / training dependencies
requirements-pi.txt       robot runtime dependencies (later)
configs/                  YAML configs (sim randomisation, training, reward);
                          lab_setups.yaml = lab measurement sheet (ground truth, calibration)
docs/
  PROJECT_GUIDE.md        this file
  FAILURE_SCENARIOS.md    failure scenarios and test cases
  measurements.md         arena, robot and camera measurements (to create)
assets/
  textures/{floor,boxes,panes,background}/
  placeholders/           generated placeholder textures
sim/                      MuJoCo arena builder, rendering, randomisation, sensors, Gymnasium env
perception/               dataset generation, encoder + heads, pretraining, head evaluation
  model.py, train.py      encoder + heads, stage-1 training (D-022)
  dataset/                generate.py, labels.py, to_yolo.py: shared generator + YOLO exporter (D-018)
  yolo/                   Design B detector training and evaluation (D-018)
rl/                       stage 2 (D-025): env.py, obs.py, policy.py, ppo.py, evaluate.py, compare.py
  sim2d/                  Design B numpy simulator (not started)
deploy/
  pi/                     camera capture, ONNX inference loop, ArUco, logging
                          lab_capture.py: encoder overlay video + logs on the robot camera, keyboard
                          driving, timed runs for speed/turning calibration (README.md there)
                          run_policy.py: drives the car with a policy (D-038); POLICY_GUIDE.md
  pico/                   MicroPython e-stop + watchdog
eval/                     real test set tools, trial logging, analysis
scripts/                  one-off checks and utilities
tests/                    unit tests (sensor models, labels, reward)
data/                     generated / captured data (large files git-ignored; curated subset goes in the ZIP)
runs/                     TensorBoard logs and checkpoints (git-ignored)
```
