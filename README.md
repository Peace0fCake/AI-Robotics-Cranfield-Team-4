# AI for Robotics: autonomous A-to-B navigation

Cranfield MSc Robotics, N-RBT-AIR group project. A small Raspberry Pi car (Adeept chassis, Raspberry Pi 5,
Camera Module 3, ultrasonic sensor on a servo, Pico for motors and safety stops) drives about 2 m from a
start area across a finish line. Printed sheets showing a **human**, a **car** or a **building** stand in its
way.

It uses two learned parts, both trained in a MuJoCo simulation of the lab arena:

1. **A CNN encoder (supervised classification):** camera frame → for 10 directions, is there an obstacle,
   which class, how far, and how much free floor.
2. **A PPO policy (reinforcement learning):** encoder output, sonar, last action and heading, over the last
   4 steps → steering and speed.

## Quick start

After [Setup](#setup), three commands cover everything. The trained encoder is included, so step 1 is
optional.

```
python train_encoder.py --out-dir runs/encoder/my_encoder     # 1. CNN encoder (optional)
python train_policy.py                                         # 2. driving policy -> runs/policy/final/
python scripts/make_policy_bundle.py                           # 3. zip for the car -> dist/
```

You only need the folders below to change how things work. Every setting is in the three files in
`configs/`.

Design decisions and their reasons are in [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) (section 12 is the
decision log, D-001 onwards). Failure scenarios and test cases are in
[docs/FAILURE_SCENARIOS.md](docs/FAILURE_SCENARIOS.md).

- [What is in this repository](#what-is-in-this-repository)
- [How it works](#how-it-works): [simulator](#1-the-simulator), [CNN encoder](#2-the-cnn-encoder),
  [RL policy](#3-the-rl-policy), [on the robot](#4-on-the-robot)
- [Setup](#setup) · [Train the encoder](#train-the-encoder) · [Train the policy](#train-the-policy) ·
  [Evaluate](#evaluate) · [Run on the robot](#run-on-the-robot)

---

## What is in this repository

| Path | Contents |
|---|---|
| `train_encoder.py`, `train_policy.py` | one-command entry points for the two training stages |
| `configs/` | `arena.yaml` (arena, camera, robot), `train_encoder.yaml`, `train_policy.yaml` |
| `sim/` | MuJoCo arena builder |
| `perception/` | encoder model, training, dataset renderer (`dataset/`) |
| `rl/` | environment, observations, networks, PPO trainer, evaluation |
| `runs/encoder/v5/` | the trained encoder (ONNX), which policy training needs |
| `assets/textures/` | textures made from photos of the lab |
| `deploy/pi/` | code that runs on the car: `run_policy.py` and its guide |
| `scripts/` | render check, arena viewer, robot bundle builder, frame labelling tool |
| `docs/` | project guide with the decision log; failure scenarios |
| `Hriday/` | a teammate's separate approach: floor/obstacle network, Dijkstra planner and robot code (see its own README) |

Not included:
- datasets: rendered again by the scripts;
- training runs and checkpoints;
- robot recordings and the labelled robot frames;
- the Pico firmware.

---

## How it works

```
camera frame ─► resize 320×180 ─► bottom half 320×90 ─► CNN ENCODER (frozen, 330k weights)
                                                            │
                                   10 bearing bins × 6 values = 60
                                                            │
  sonar (2) + previous action (2) + heading turned since start (2) ──► one frame = 66 values
                                                            │
                          memory: the last 4 frames, oldest first = 264 values
                                                            │
                         PPO ACTOR (MLP 264 → 128 → 128 → 2, 50,690 weights)
                                                            │
                         [steer, speed] ─► Pico: steering servo, motors,
                                           15 cm forward guard, 0.4 s watchdog
```

The two parts are trained separately:
1. The encoder learns from labelled frames (supervised).
2. It is then frozen.
3. The policy learns by trial and error in a simulator that renders the robot's camera and runs the real
   encoder on it at every step.

The same two ONNX models then run on the car.

### 1. The simulator

Code: `sim/arena.py` (scene), `rl/env.py` (episodes, robot, sensors, reward), `rl/geometry.py`
(collisions). Settings: `configs/arena.yaml`, and `env:` in `configs/train_policy.yaml`.

**MuJoCo for images, 2D for motion.** MuJoCo builds and renders a 3D model of the lab arena, and is used
only for what the camera sees. Motion and collisions are computed in 2D:
- a kinematic bicycle model about the rear axle;
- polygon overlap tests.

That is enough for a car at 0.25 m/s, and much faster.

**The arena** (measured in the lab):
- **Floor:** 2.41 × 1.11 m of boards in three plaques.
- **Walls:** the room wall on one side; cardboard box walls at the start end and the other side.
- **Open edges:** the board edge on the room side (driving off it is out of bounds) and the open finish
  end.
- **Finish:** a taped line at x = 1.155 m.
- **Start:** the first plaque, kept clear.
- **Obstacles:** printed sheets (8–22 cm wide) on the 2nd and 3rd plaques.

**Every scene randomises:**
- wall and box positions;
- sheet sizes, pictures (25% are cut from real robot frames), angles and positions;
- floor marks and lighting.

Textures come from lab photos. The scene is rebuilt every 8 episodes; in between, only the sheets move.

**Layout rules:**
- a corridor of 0.18 m half-width must reach the finish, or the layout is redrawn;
- gaps between sheets are at least 0.30 m, so no gap looks passable but isn't.

**The robot model:**

| Part | Model |
|---|---|
| Body | 0.30 × 0.20 m padded collision box (the car is 0.28 × 0.17 m) |
| Steering | ±35° at action ±1, rate-limited to 300°/s; wheelbase 0.15 m; minimum turn radius 0.21 m |
| Speed | three states, as measured on the car: speed action ≥ 0.467 → forward at 35–38% power (more in turns), ≤ −0.467 → reverse at 36%, otherwise stop. About 0.25 m/s |
| Motor | first-order lag, 0.15 s |
| Control rate | 15 Hz, as on the car. Episodes last at most 90 s |

**Domain randomisation** (per episode, hidden from the policy):
- speed gain ×0.8–1.2;
- steering gain ×0.9–1.1;
- steering trim ±2°;
- one extra step of latency in half the episodes;
- heading noise 0.3° per step.

**Sensors:**
- **Camera:** 0.145 m high; vertical field of view 38.9°, horizontal 64.2° (measured on the car).
  - Rendered at 320 × 180.
  - Pitch drawn per episode (−5.5 to −1°), roll ±2°, jitter 0.5° per step, light blur.
  - Turns with the steering, as on the car.
- **Ultrasonic (HC-SR04)** on a servo that follows the steering:
  - 15° steps within ±30°, moved at most every 0.25 s;
  - pings at 10 Hz and holds the last reading; a reading is invalid just after a servo move;
  - range 0.02–3 m, noise 1 cm + 1%, 3% dropouts;
  - 70% dropouts on paper hit at more than 45°.
- **Pico forward guard:** a forward command is refused when the sonar reads under 15 cm.

**Episodes:**
- **Starts:** 75% are test starts: anywhere on the first plaque, facing any way except towards the exit.
  The car is not told which way it faces, and must find the exit by sight.
- **Ends:**
  - success: front bumper over the finish line;
  - collision;
  - out of bounds;
  - 90 s timeout.

### 2. The CNN encoder

Code: `perception/model.py`, `perception/train.py`, `perception/dataset/`. Settings:
`configs/train_encoder.yaml`. Trained model: `runs/encoder/v5/encoder_heads.onnx`.

**Input:**
- the camera frame resized to 320 × 180;
- only the bottom half (320 × 90) is kept: the floor and what stands on it;
- the area where the ultrasonic sensor shows in the image is set to grey inside the model, so sim and
  robot see the same thing.

**Network** (330,150 weights, sized for the Pi 5):

```
3 × 90 × 320
 → 3×3 conv, stride 2, 24 channels
 → 6 depthwise-separable blocks (3×3 depthwise + 1×1 pointwise, BatchNorm, Hardswish, residual
   when the shape is kept): 32 → 64 → 96 channels, down to a 6 × 20 map
 → averaged over height: 20 image columns × 96 channels      (what is at each bearing)
 → linear + LayerNorm: 128 whole-image features              (context)
 → one head shared by the 10 bearing bins (1D convolutions across the bins): each bin reads its own
   columns, its neighbours and the 128 whole-image features
 → per bin: presence, 3 class scores, obstacle distance, free-floor distance
```

**Output:** 10 bins of 6.4° each, 6 values per bin:
- P(obstacle);
- P(human), P(car), P(building), temperature-calibrated;
- obstacle distance;
- free-floor distance (to a wall or box).

This is the classification component. The class is kept per direction, so the policy can treat humans
differently.

**Training (supervised):**
- **Data:** 30,000 rendered frames, labelled automatically from MuJoCo's segmentation and depth images.
- **Robot frames:** the included model also mixed 170 labelled robot frames into training (presence and
  class only; not included here). Without them, training uses rendered frames only.
- **Loss:** presence + class + distance + floor. A missed human counts 1.5×.
- **Augmentation:**
  - flips;
  - brightness, contrast, saturation and white balance;
  - noise;
  - motion blur, blur, sharpening, softening;
  - shadows.

**Results** (`runs/encoder/v5/summary.json`):

| | Rendered validation frames | Held-out robot run |
|---|---|---|
| Presence F1 | 0.98 | 0.89 |
| Class accuracy | 0.97 | 0.85 (human 1.00, car 1.00, building 0.75) |
| Distance error | 7 cm | not labelled |
| Free-floor error | 10.5 cm | not labelled |

**Errors seen by the policy.** The encoder is frozen during RL. An error model (`HeadNoise` in
`rl/obs.py`) corrupts its output in 80% of training episodes, sized from what was measured on robot
frames:
- per episode: distances read ×0.95–1.45 too far, free floor ×0.7–1.1;
- per step: noise, 3% missed obstacles, 4% class swaps.

### 3. The RL policy

Code: `rl/env.py`, `rl/obs.py`, `rl/policy.py`, `rl/ppo.py`, `rl/vec_env.py`. Settings:
`configs/train_policy.yaml`.

**One frame of input (66 values), all available on the robot:**

| Part | Size | Content |
|---|---|---|
| encoder | 60 | the 10 bins × 6 values above |
| sonar | 2 | distance / 3 m, and a valid flag |
| previous action | 2 | the last [steer, speed] sent |
| heading | 2 | cos and sin of how far the car has turned since it was put down, from its own commands |

**Memory.** The actor is a feed-forward network with no internal state. Its memory comes from its inputs:
1. **Frame stack.** It sees the last 4 frames: the current step and the 3 before it, 0.2 s at 15 Hz.
   - The window rolls: each step the oldest frame drops out and the newest comes in.
   - Comparing frames shows whether an obstacle is getting closer, and how it moves across the bins as
     the car turns.
   - An obstacle stays in the input for a few steps after it leaves the 64° view.
2. **Heading since start.** Roughly which way the car now faces compared with where it began. This
   matters because it starts facing away from the exit.
3. **Previous action.** Smooths steering and lets it carry a manoeuvre (a reverse or a 3-point turn)
   through.

Longer memories were tested at 2.5M steps (D-044) and did not help, so 4 frames were kept:

| Memory | Held-out success |
|---|---|
| 4 frames, 0.2 s | 0.225 |
| 16 frames, 1 s | 0.21 |
| 8 frames spread over 2 s | 0.21 |

Any spacing can be set with `obs.frames_back`, on the simulator and on the car.

**Networks (asymmetric actor-critic):**
- **Actor** (runs on the car): MLP 264 → 128 → 128 → 2, tanh, 50,690 weights.
  - It outputs the mean of a Gaussian over [steer, speed].
  - Training samples actions from it, with the noise kept at 0.3 or above. The car uses the mean.
- **Critic** (training only): MLP 351 → 256 → 256 → 1, 156,161 weights.
  - It sees the actor's inputs plus 87 values the robot does not have: true pose, speed and distance to
    the finish; a 15-ray 180° scan with the class of each hit; the episode's hidden randomisation.
  - Better value estimates give a better learning signal, and nothing privileged reaches the car.

**Reward:**

| Term | Value |
|---|---|
| Progress | +10 per metre towards the finish |
| Time | −0.08 per step (waiting costs about −8, so it keeps moving) |
| Success | +30 |
| Collision | −25 × class factor: human ×1.5 (−37.5), car and building ×0.7 (−17.5), box ×1.0 |
| Out of bounds, timeout | −10 each |
| Clearance | up to −0.2 per step inside 0.25 m of a human, 0.06 m of a car or building |
| Steering change | −0.05 × (change)² |

The class-dependent collision and clearance terms are how classification changes driving: the policy
keeps more distance from humans.

**Training: PPO with a curriculum.**
- **PPO:**
  - 16 simulators × 200 steps = 3,200 steps per update;
  - 10 epochs × 8 minibatches per update;
  - clip 0.2, γ 0.99, GAE λ 0.95;
  - an update stops early if KL > 0.03;
  - learning rate 4e-4, decaying linearly to 0. Most of the gain comes once it is low.
- **Curriculum** on the number of sheets:
  - levels 0 → 4 sheets;
  - moves up a level at 70% success over 500 episodes, or after 800k steps at the level;
  - at the last level, episodes draw 2–6 sheets (weights 1, 1, 2, 1, 1);
  - 20% of episodes use an easier count.
  - Training mostly on 5–6 sheets made every run worse (D-046).
- **Steps:** 10M (3,125 updates).

The model used on the car reached these settings in stages from earlier runs (D-045 to D-048). It used the
same network, inputs and rewards throughout.

**Results** (deterministic policy, test starts, encoder error model on, fresh layouts; checkpoint at 6.2M
steps):

| Sheets | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Success | 0.95 | 0.87 | 0.78 | 0.66 | 0.42 | 0.35 | 0.21 |

- About ×0.85 per added sheet: failures compound with the number of sheets.
- Human hits are about 0.15 per episode.
- Most failures happen while turning round on the start plaque (D-047).

### 4. On the robot

`scripts/make_policy_bundle.py` packages a checkpoint into one zip: the actor (ONNX), its
`policy_spec.json`, the encoder and `deploy/pi/run_policy.py`. On the Pi 5, at 15 Hz, `run_policy.py`:
1. reads the camera and applies the same resize and crop as the simulator;
2. runs the encoder;
3. builds the 66-value frame (the sonar aimed by the same rules, the heading dead-reckoned from the
   commands);
4. keeps the last 4 frames;
5. runs the actor;
6. sends [steer, speed] to the Pico.

The Pico keeps two safety layers independent of the AI:
- the 15 cm forward guard;
- a motor watchdog (0.4 s).

An IR sensor stops the car on the finish tape. Every run is recorded (frames and a per-step log).

---

## Setup

Python 3.11. Run everything from the repository root.

**Linux**

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA / ROCm build
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Check that offscreen rendering works:

```
python scripts/check_headless_render.py
python scripts/view_arena.py            # the arena with a random layout
```

Scripts `import sim` before `import mujoco`; that picks the rendering backend.

| OS | Backend | Notes |
|---|---|---|
| Linux, Colab | EGL (`MUJOCO_GL=egl`) | without EGL: install `libosmesa6` and set `MUJOCO_GL=osmesa` |
| Windows | MuJoCo default (GLFW) | do not set `MUJOCO_GL=egl` |

## Train the encoder

The trained encoder is included (`runs/encoder/v5`), so this step can be skipped. To train one:

```
python train_encoder.py --out-dir runs/encoder/my_encoder
```

- It renders the dataset first if it is missing: 30,000 frames into `data/sim_v5`. Finished parts are kept
  if it is stopped.
- Then it trains (40 epochs) and writes review sheets.
- TensorBoard opens at http://localhost:6006. Running it again resumes; `--fresh` starts over.
- Always give `--out-dir`. Without it, the run goes to `runs/encoder/v5` and replaces the included model.

To use the new encoder, set `encoder:` in `configs/train_policy.yaml` to its folder.

To add labelled robot frames:
1. Label them with `scripts/label_real_frames.py`.
2. Point `real.dir` in `configs/train_encoder.yaml` at them.

## Train the policy

```
python train_policy.py                      # configs/train_policy.yaml: 10M steps
python train_policy.py --steps 2000000      # a shorter run
```

- Each step renders the camera and runs the encoder, so this is CPU-bound. A 16-thread desktop does about
  1,000–1,500 steps per second, so 10M steps take 2–3 hours.
- TensorBoard opens at http://localhost:6007 (`--no-dashboard` to skip).
- Running it again resumes from the last update. At the end the policy is evaluated on 200 held-out
  layouts.

Results in `runs/policy/final/`:
- `log.csv`, `tb/`: success overall, per number of sheets and from test starts; collisions per class;
  closest approach to each class;
- `ckpt/step_<n>.pt`: a snapshot every 500k steps; `last.pt`: the latest;
- `policy_best.onnx`, `obs_spec.json`: the actor and its input layout;
- `eval/`: held-out metrics and top-down trajectory plots.

While it trains, in the run folder:
- `overrides.yaml` changes the learning rate and some other settings from the next update;
- an empty file named `STOP` ends training (it is then evaluated).

## Evaluate

```
python -m rl.evaluate --run runs/policy/final            # held-out evaluation (200 layouts)
python -m rl.eval_snapshots --run runs/policy/final      # compare the newest snapshots on the same layouts
```

`eval_snapshots` drives every snapshot deterministically, as the robot does, on the same 40 layouts per
sheet count (2–6 by default, `--counts 0 1 2 3 4 5 6` for all). It writes `eval_snapshots/summary.txt`
and `policy_selected.onnx`, the best snapshot by mean success.

## Run on the robot

```
python scripts/make_policy_bundle.py --ckpt runs/policy/final/ckpt/step_<n>.pt
```

This writes `dist/robot_policy_<run>_<k>k.zip`. Copy it to the car and follow `POLICY_GUIDE.md` inside it:
1. set up the environment;
2. check with the motors off (`--check`);
3. drive;
4. collect the recordings.

Test the bundle on a PC first by replaying saved camera frames:

```
python run_policy.py --frames <folder of frames>
```

The car's Pico must run firmware that accepts the `drive` command and applies the forward guard and the
watchdog. That firmware is not part of this repository.

## Keeping the code portable

- Paths are relative to the repository root (`pathlib`); no absolute paths.
- Settings live in the configs, not the code.
- Entry points with parallel workers sit under `if __name__ == "__main__":`, because Windows re-imports the
  script.
