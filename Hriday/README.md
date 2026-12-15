# Camera + sonar obstacle avoidance for the Adeept Pico car (Hriday)

Vision-based obstacle avoidance for the **Adeept Smart RC Car Kit for Raspberry Pi Pico**: a front
servo for steering, two TT drive motors and an HC-SR04 ultrasonic sensor on a servo. A
**Raspberry Pi 5 with a Camera Module 3** rides on the car and does the thinking. The Pico drives
the motors and servos.

What this folder contains:

1. **Floor / obstacle network on the whole camera view** (`seg_model.py`, `train_seg.py`). A
   MobileNetV2-based network marks every pixel of the camera image as floor or obstacle. It was
   trained on our arena from automatic labels plus about 200 frames corrected by hand.
2. **Dijkstra path planner** (`dijkstra_planner.py`). It corrects the network's map, projects it
   top-down, and plans the cheapest safe path for the robot's 29 × 20 cm safety box (26 × 17 cm robot
   + 1.5 cm on each side).
3. **Behaviour cloning + Dijkstra** (`train.py`, `hybrid.py`): **the main driving mode.** A steering
   network learned from our own driving **makes the decision**; the Dijkstra planner checks it.
   If Dijkstra has a safe path in that direction, BC's decision is executed; if not, Dijkstra's own
   path is the fallback (`--fusion gate`, the default). Every frame records three decision
   columns (BC, Dijkstra, final) and who steered.
4. **Black-line stop.** When the downward IR sensors see the black exit tape, the car drives on for
   1 second, then stops.
5. Older modes, still working: floor detection by colour (no training), the steering CNN on its
   own, Dijkstra on its own, and an A* planner on the colour floor mask (`path_planner.py`).
6. Tools to record data, label it in the browser and train the networks on a laptop.

All modes share the same sonar safety layer.

---

## Run it on the robot (quick start)

You need: the car with the Pico flashed (see [Setup > Pico](#pico)), the Pi 5 on the car, a laptop,
and two trained model folders: the floor/obstacle network `seg_final/` and the behaviour-cloning
steering network `bc_final/` (each `model.onnx` + `meta.json`). **Model
files are not in git** (the repo's `.gitignore` keeps weights out); download them from the
[`hriday-seg-final` release](https://github.com/Peace0fCake/AI-Robotics-Cranfield-Team-4/releases/tag/hriday-seg-final), or train your own (see
[Floor / obstacle network](#floor--obstacle-network-on-the-raw-view-test-in-manual-dry-runs)):
```bash
cd Hriday && mkdir -p models
curl -L -o seg_final.zip https://github.com/Peace0fCake/AI-Robotics-Cranfield-Team-4/releases/download/hriday-seg-final/seg_final.zip
unzip seg_final.zip -d models/          # -> models/seg_final/model.onnx, meta.json, model.pt
```
(`bc_final/` comes with the project zip; to train it yourself see
[Behaviour cloning + Dijkstra](#behaviour-cloning--dijkstra-the-main-mode).)
Below, `adeept6.local` is our Pi's name and `adeept` its user; change them to yours.

**1. Connect the laptop to the Pi's Wi-Fi hotspot**, then copy the code and the model to the Pi:
```bash
cd Hriday
scp collect_bridge.py avoid_bridge.py path_planner.py footprint.py dijkstra_planner.py hybrid.py \
    homography_default.json adeept@adeept6.local:~/
ssh adeept@adeept6.local 'mkdir -p ~/models'
scp -r models/seg_final models/bc_final adeept@adeept6.local:~/models/
```
If `adeept6.local` isn't found, use the Pi's hotspot address (ours is `10.42.0.1`).

**2. Log in to the Pi and stop anything still running** (they share port 8080):
```bash
ssh adeept@adeept6.local
pkill -f collect_bridge.py; pkill -f avoid_bridge.py
```

**3. Dry run first: motors off, everything else live.**
```bash
python3 avoid_bridge.py --planner dijkstra --seg-model ~/models/seg_final/model.onnx \
    --model ~/models/bc_final/model.onnx --dry-run
```
Open **http://adeept6.local:8080** in the laptop's browser. You see the whole camera view with the
network's floor (green) and obstacles (red), the 29 × 20 cm safety box, the planner's own best path
(yellow) and the path the car actually takes: **green** when BC's input was used, **orange** when
Dijkstra overrode it. The second header line shows the three decision columns, e.g.
`BC right -35 | Dijkstra right -17 | final right -17 (blend unsafe)`; the console log prints the
same plus running percentages of who steered. On the right is the top-down map with "Dijkstra FRONTIER"
(path found) or "Dijkstra BLOCKED". Move
the car by hand past cards, boxes and walls and check the map and path make sense, and that the
FPS in the top line is about 8 or more. Ctrl+C to stop.

**4. Real run, slowly.**
```bash
python3 avoid_bridge.py --planner dijkstra --seg-model ~/models/seg_final/model.onnx \
    --model ~/models/bc_final/model.onnx --speed 30
```
Leave out `--model ...` to drive on Dijkstra alone (the planner then chooses every direction).
The car follows the path; when it's blocked it stops, looks left and right with the sonar, reverses
and turns. When the IR sensors see the black exit line it drives 1 more second and stops. Stay
near the car; Ctrl+C stops it at any time, and the Pico stops the motors by itself 0.4 s after the
last command and whenever its sonar reads under 15 cm.

**5. Something wrong?** Click **Save raw** on the :8080 page at the moment the map or path looks
wrong: the browser downloads the raw camera frame (`raw_HHMMSS.png`) to the laptop. Use it to
correct labels or tune the planner.

Useful options (all: `python3 avoid_bridge.py --help`):

| Option | What it does |
|---|---|
| `--speed 30` | cruise speed (default 40) |
| `--dry-run` | motors off; steering, sonar and live view still run |
| `--ir-exit-run-s 1.5` | seconds to keep driving after the black line (default 1) |
| `--ir-exit-count 1` | IR sensors (of 3) that must see black (default 2) |
| `--no-ir-exit-stop` | ignore the black line |
| `--fusion gate` | How BC and Dijkstra are combined: `gate` (default: BC decides, Dijkstra checks and falls back), `check` (stricter: BC's exact angle must be clear) or `blend` (weighted) |
| `--match safe` | `check` only: `direction` also requires BC's right/straight/left to equal Dijkstra's |
| `--dijkstra-weight 0.75` | Blend: Dijkstra's share of the steering (0.75 = Dijkstra 75 : BC 25) |
| `--hybrid-align-deg 15` | Gate: BC's own angle is used when clear floor lies within this many degrees of its heading |
| `--planner astar` | the older A* planner on the colour floor mask (no model needed) |
| `--port 0` | no live view (saves a little CPU) |

---

## How it works

```
 LAPTOP                                   RASPBERRY PI 5                         PICO (MicroPython)
 car_drive_collect.py  ──ssh JSON──▶  collect_bridge.py   ──USB serial──▶  pico_main_avoid.py
 (W/A/S/D driving, C = record)         camera + recording + live view       motor, steering servo,
                                                                            sonar servo, HC-SR04
 train.py  ◀── rsync dataset ──────    ~/car_dataset_vN/session_*/
     │
     └── model.onnx ──scp──────────▶  avoid_bridge.py  (autonomous driving)  ──▶  same Pico program
```

Each frame, `avoid_bridge.py` on the Pi does the following:
1. **Camera.** Takes a 320×240 frame, or a 320×120 frame with `--region`. The view and the network
   input are covered below.
2. **Floor detection.** Pixels close to the saved floor colour (LAB colour space) count as floor
   (green). Everything else, plus sharp edges, counts as obstacle (red). For each of 32 vertical
   strips it measures how far up the floor reaches: the "free height" (yellow line).
3. **Network** (if `--model` is given). The CNN outputs P(left), P(straight), P(right) and
   P(blocked). Steering = 35° × (P(left) − P(right)). A turn needs a clear margin over "straight",
   otherwise the wheels stay centred.
4. **Sonar** (servo-mounted). It points where the car is steering. Under 15 cm it always stops the
   car. When it sees open space ahead (an echo from more than 40 cm), the camera needs to be 90%
   sure, for 3 frames in a row, before it can stop the car.
5. **Escape when blocked:**
   - **CHECK:** the car stops and the sonar looks 45° left and then 45° right.
   - **REVERSE:** the car backs straight up.
   - **TURN:** the car drives forward toward the side with more room.
6. **Safety.** The Pico stops the motors 0.4 s after the last command, and refuses to drive forward
   if its own sonar reading is under 15 cm (`GUARD_CM`).

### The CNN (`train.py`)
Default (`--arch mnv2`): an ImageNet-pretrained **MobileNetV2 feature extractor** with a small head,
about 670k parameters, about 2.7 MB as ONNX:

```
3×60×160 BGR image: the whole camera view scaled down (--raw-view), or the 320×120 --region view,
                    or the bottom half of the 320×240 view
frozen 1×1 conv: BGR → RGB + ImageNet mean/std normalisation (the Pi still feeds BGR / 255)
MobileNetV2 blocks 0–13, pretrained on ImageNet (depthwise-separable inverted residuals, BN + ReLU6),
    stride 16 → 96 × 4 × 10 feature map
1×1 conv 96 → 32 per cell (BN + ReLU) - keeps WHERE each feature is (left/right, near/far)
flatten (32×4×10) → dropout 0.4 → FC 96 → dropout 0.2 → FC 4
outputs: logits right / straight / left (softmax) + blocked (sigmoid)
```
Why: the old network learnt its filters from scratch on ~10k frames of one arena. The pretrained
blocks already detect edges, corners, textures and object parts, so the few thousand frames only
have to teach *how to steer* from them. That helps with white card borders on a white floor,
where single-pixel colour fails. The pretrained trunk is fine-tuned at 1/4 of the head's learning rate
(`--backbone-lr`). The weights are downloaded once to `~/.cache/torch` (laptop needs internet once;
no torchvision needed). `--arch pilot` trains the old 5-layer CNN (264k parameters); old models
still load, since `meta.json` stores the architecture.
- **Steering label:** the sign of your steering command (keyboard steering is −35 / 0 / +35). It is
  learned only from frames where the car moves forward. Each image is paired with the command you
  gave 2 frames later (`--label-shift 2`), to allow for human reaction time.
- **Blocked label:** you were reversing, *or* the sonar read under 25 cm straight ahead.
- **Training details:**
  - left/right mirror augmentation (the steering label is swapped too), plus brightness and tint
    changes, small up/down shifts (camera bob), motion blur and sensor noise
  - class weights for steering
  - extra weight on the rare "blocked" frames
  - the best epoch is chosen by steering accuracy + balanced "blocked" accuracy
- **Data split:** train / val / test in 50-frame chunks, about 80/10/10 *per session*, assigned by a
  hash. Adding new sessions later never reshuffles old frames, so scores of old and new models
  stay comparable.
- **Export:** ONNX, run on the Pi by **OpenCV's DNN module**, so the Pi needs no PyTorch or
  onnxruntime. `train.py` checks that OpenCV and PyTorch give the same output.

---

## Files

| File | Runs on | What it does |
|---|---|---|
| `pico_main_avoid.py` | Pico (save as `main.py`) | JSON-over-USB firmware: drive, `front` (sonar ping), `look` (aim the sonar servo), sweep, and an on-Pico sonar emergency stop (`GUARD_CM = 15`). Needs Adeept's `pico_car.py` library on the Pico |
| `pico_look_patch.txt`, `pico_guard_patch.txt` | — | The same two additions as patch notes, if you'd rather edit your own `main.py` |
| `collect_bridge.py` | Pi | Relays commands to the Pico, records camera frames + labels while recording is on, serves the live view (:8080), reconnects automatically if the Pico's USB drops |
| `car_drive_collect.py` | Laptop | Window for driving by keyboard (W/A/S/D, Q/E speed, C record); starts `collect_bridge.py` over ssh |
| `prepare_dataset.py` | Laptop | Checks sessions, drops stopped and sweep frames, makes `dataset_index.csv` (with splits; `--seg-split` shares the floor/obstacle network's held-out chunks) and `dataset.xlsx` |
| `crop_sessions.py` | Laptop | Crops old full-size sessions to the bottom half (only needed for very old data) |
| `car_dataset.py` | Laptop | PyTorch `Dataset` over `dataset_index.csv` (for your own experiments) |
| `train.py` | Laptop | Trains the behaviour-cloning steering CNN (`--init-from-seg` starts it from the floor/obstacle network), writes `model.onnx`, `model.pt`, `meta.json`, `test_preview.jpg` |
| `avoid_bridge.py` | Pi | Autonomous driving: floor detection only, `--model` for the CNN, `--planner astar` (LAB mask), `--planner dijkstra --seg-model` (network), or both networks for behaviour cloning + Dijkstra; live view, "Set floor" button |
| `hybrid.py` | Pi | Behaviour cloning + Dijkstra arbiter: BC's chosen direction is checked on the planner's map; BC steers, or the planner follows BC's direction, or overrides |
| `eval_hybrid.py` | Laptop | Offline evaluation on held-out frames: BC alone vs Dijkstra alone vs BC + Dijkstra |
| `fov_check.py` | Pi | Shows the camera's whole field of view in the browser, lets you drag the region the camera should use (saved to `~/fov_select.json`) |
| `seg_model.py` | Laptop | Floor/obstacle network (MobileNetV2 + decoder) and its OpenCV-safe ONNX export |
| `seg_labels.py` | Laptop | Automatic floor/obstacle labels for raw-view sessions (floor grown outward from the bumper) |
| `label_tool.py` | Laptop | Browser brush tool (localhost:8095) to fix those labels |
| `train_seg.py` | Laptop | Trains the floor/obstacle network, compares it with floor growing and the old LAB colour rule on held-out fixes |
| `footprint.py` | Both | Robot safety box (29 × 20 cm) swept ahead, projected into the raw view; gap to the first obstacle |
| `annotate_queue.py` | Laptop | Ranks frames worth annotating next with a trained model; contact sheets |
| `seg_live.py` | Laptop | Live (from the Pi's /raw.png) or offline: floor/obstacle map + Grad-CAM saliency + Dijkstra path |
| `dijkstra_planner.py` | Both | Dijkstra path planner on the network's floor/obstacle map: corrects the map, plans for the 29 × 20 cm box, Pure Pursuit steering (`avoid_bridge.py --planner dijkstra`) |
| `saliency.py` | Laptop | Grad-CAM / occlusion maps: which image areas drive the steering and "blocked" decisions |
| `features.py` | Laptop | Shows the CNN's learned conv1 filters and the feature maps of every layer for one image |
| `path_planner.py` | Pi | A* planner on the colour floor mask (`--planner astar`); also the shared plan result, sonar injection, Pure Pursuit and map drawing used by the Dijkstra planner |
| `homography_default.json` | Pi | Camera-to-floor mapping used by the A* planner |
| `test_path_planner.py`, `test_dijkstra_planner.py`, `test_hybrid.py` | Laptop | Unit tests (`python3 -m pytest -q test_*.py`), no robot needed |

---

## Setup

### Pico
1. Flash MicroPython on the Pico and copy Adeept's `pico_car.py` (from the kit's code) onto it.
2. Copy this folder's firmware onto the Pico as `main.py`, e.g. with
   [`mpremote`](https://docs.micropython.org/en/latest/reference/mpremote.html) (`pip install mpremote`):
   ```bash
   mpremote connect /dev/ttyACM0 cp :main.py main_backup.py     # back up the current one
   mpremote connect /dev/ttyACM0 cp pico_main_avoid.py :main.py
   mpremote connect /dev/ttyACM0 reset
   ```
   On Linux, if you get "failed to access /dev/ttyACM0", add yourself to the `dialout` group
   (`sudo usermod -aG dialout $USER`, then log out and back in).
3. Plug the Pico into the Pi with USB.

### Raspberry Pi 5 (Raspberry Pi OS)
```bash
sudo apt install python3-picamera2 python3-opencv python3-numpy python3-pil
```
Copy the Pi-side files over (from the laptop, inside this folder):
```bash
scp collect_bridge.py avoid_bridge.py path_planner.py footprint.py dijkstra_planner.py \
    homography_default.json fov_check.py <user>@<pi-host>.local:~/
```
They import each other, so keep them all in the same folder on the Pi.
If the Pi has no internet, share your phone's connection over USB to install packages.

### Laptop (training)
Python 3.10+:
```bash
pip install -r requirements-laptop.txt
```
**Keep `numpy` below 2** if your OpenCV comes from the OS packages (e.g. Ubuntu's `python3-opencv`
is built against numpy 1.x). `onnx==1.17.0` is pinned because newer versions pull in numpy 2.
Change the Pi address in `car_drive_collect.py` (`HOST`) or pass it as the first argument.

---

## Usage

### 1. Floor detection only (no training)
On the Pi:
```bash
python3 -u avoid_bridge.py --dry-run     # motors off, steering servo still moves
python3 -u avoid_bridge.py --speed 32    # drive
```
Open **http://\<pi-host\>.local:8080** in a browser:
- green = floor, red = obstacle
- yellow = how far the floor is clear in each strip
- magenta arrow = steering
- cyan box = where the floor colour is sampled

**Before the first run,** place the car on clear floor and click **"Set floor"**. The floor colour
is saved to `~/floor_ref.json` and reused on every run. While driving it may only drift a little
from that saved colour, so it can't slowly learn an obstacle as "floor".

**Tuning:**
- **Floor shows red:** raise `--color-tol` / `--light-tol`.
- **Obstacles show green:** lower them.
- **Patterned floor:** `--no-edges`.

### 2. Choose the camera view
**Recommended now: `--raw-view`.** It saves the *whole* Camera Module 3 view (full sensor), only scaled
down to 320×180, and `train.py` scales it to the network's 160×60. You don't have to find where
the floor starts or drag a region; the network learns what to ignore (ceiling, the car's own
bumper). `avoid_bridge.py` sees `"view": "raw"` in the model's `meta.json` and feeds the network the
whole view automatically, even when `--region` / `--planner astar` use the region for floor detection.
Raw-view data does not mix with region or old-view data, so use a new dataset folder.

The older region method:
In its default mode the Camera Module 3 only uses the centre 2/3 of its sensor. To see wider:
```bash
python3 -u fov_check.py      # on the Pi, then open http://<pi-host>.local:8080
```
1. Drag a box over the part of the whole view you want: the floor area, ending just above the
   car's own body.
2. Enter the lens height.
3. Click **"Use this region"**. It's saved to `~/fov_select.json`.

From then on, add `--region` to collection and driving. With `--region` the frames are 320×120
and are exactly what the network sees. Data and models from the default view and the region view
**don't mix**: use a separate dataset folder for each view. `train.py` warns if a dataset mixes
them, and `avoid_bridge.py` warns if the model and camera view don't match.

### 3. Collect training data
On the laptop:
```bash
python3 car_drive_collect.py --out=~/car_dataset_raw1 --raw-view   # whole camera view (recommended)
python3 car_drive_collect.py --out=~/car_dataset_v1            # add --region for the region view
python3 car_drive_collect.py --out=~/car_dataset_v1 --view-model=~/model/model.onnx   # show a model's opinion
```
Controls: W/S drive, A/D steer, Q/E speed, **C start/stop recording**, J/L/K sonar servo
left/right/centre, Esc quit.

**Reward marks while recording:** press **X** right after a mistake (wrong turn, clipped a card) and
**V** right after a good move. Each press is logged with the current frame in `marks.csv` in the
session folder (the window flashes "MISTAKE" or "GOOD MOVE" to confirm; marks are ignored when not
recording). For training, the 2 s before an X are dropped and the 2 s before a V count double.

**Reward scoring (reward-weighted behaviour cloning):** after copying the sessions to the laptop,
```bash
python3 reward_scoring.py --root ~/car_dataset_raw1      # writes <session>/reward.csv
python3 train.py --root ~/car_dataset_raw1 --reward --init-from-seg models/seg_final ...
```
gives every frame a weight from the run result (black line crossed or not), the X/V marks, sonar
near-misses (< 20 cm), good avoidances, dithering and stalls (rules at the top of
`reward_scoring.py`). Training weights each frame's steering loss by it; weight-0 frames are never
learned from.

The live view at
:8080 shows your steering, plus the model's left/straight/right/blocked bars if you passed
`--view-model`. The overlay is never saved into the data.

**What makes a good dataset** (this matters more than anything else):
- **Keep the car moving:** hold W. Only frames where the car moves are used. Don't press R (sonar
  sweep), which stops the car for 2 s.
- **Drive by consistent rules:**
  - straight on open floor
  - steer early around obstacles, toward the side with more room
  - **reverse** when an obstacle or wall fills the view (this teaches "blocked")
- **Balance left and right:** pass obstacles on both sides equally.
- **Record recoveries:** start close to or angled at an obstacle, then steer or reverse out.
- **Vary the scene:** obstacles, positions, floors and lighting between sessions.
- **Press C to pause** while you reposition the car.
- **Amount:** aim for 8,000+ usable frames, about 15+ minutes of moving time.

### 4. Prepare and train
On the laptop:
```bash
rsync -av --ignore-existing <user>@<pi-host>.local:car_dataset_v1/ ~/car_dataset_v1/
python3 prepare_dataset.py --root ~/car_dataset_v1       # prints frames kept and the left/straight/right balance
python3 train.py --root ~/car_dataset_v1                  # -> models/avoid_<time>/
```
`train.py` prints the test steering accuracy (chance = 33%), the confusion matrix, and blocked
recall and precision. Look at `test_preview.jpg`: green border = the model agreed with you, red = it
didn't.

To check *what* the model looks at:
```bash
python3 saliency.py models/avoid_<time>                     # blue = pushes left, orange = right, bright = "blocked"
python3 saliency.py models/avoid_<time> --threshold 0.6      # show only the strongest areas (default 0.45, 0 = all)
python3 saliency.py models/avoid_<time> --method occlusion
python3 features.py models/avoid_<time> some_frame.png      # learned filters + feature maps
```

### Floor / obstacle network on the raw view (test in manual dry runs)
A second network that replaces the hand-tuned LAB colour rule: for every 4×4-pixel cell of the
**whole raw camera view** (scaled to 160×60) it outputs P(obstacle). It uses the same pretrained
MobileNetV2 feature extractor with a small U-Net-style decoder (`seg_model.py`, ~590k parameters,
~7 ms per frame on the laptop with OpenCV DNN).

```bash
# 1. record raw-view sessions while driving by hand (Pi bridge serves the raw frame at :8080/raw.png)
python3 car_drive_collect.py --out=~/car_dataset_raw1 --raw-view
rsync -av --ignore-existing <user>@<pi-host>.local:car_dataset_raw1/ ~/car_dataset_raw1/
# 2. automatic labels from the LAB detector (0 floor / 1 obstacle / 255 ignore -> session/seg_auto/)
python3 seg_labels.py --root ~/car_dataset_raw1
# 3. fix the frames it gets wrong, in the browser: http://localhost:8095 (-> session/seg_fixed/)
python3 label_tool.py --root ~/car_dataset_raw1
#    after a first model: rank what to annotate next (queue goes first in label_tool + contact sheets)
python3 annotate_queue.py --root ~/car_dataset_raw1 --model models/seg_<time>
# 4. train; prints obstacle / floor IoU, and on YOUR fixed frames: network vs LAB detector
python3 train_seg.py --root ~/car_dataset_raw1            # -> models/seg_<time>/
# 5. live check during a manual dry run: floor/obstacle map + Grad-CAM saliency + P(obstacle)
python3 seg_live.py models/seg_<time>                     # reads http://adeept6.local:8080/raw.png
python3 seg_live.py models/seg_<time> --images ~/car_dataset_raw1/session_*/color/frame_0001*.jpg   # offline sheet
```
**Safety box (`footprint.py`):** the robot is 26 × 17 cm; with 1.5 cm margin on every side the box is
29 × 20 cm, centred on the camera (15 cm high, centre of the robot). The box swept straight ahead is
projected into the raw view (Camera Module 3 standard lens, 66° × 41°). `seg_live.py` and the Pi
live view (`--raw-view`) draw it with 60/80/100 cm lines and report the free gap between the front of
the box and the first obstacle in it. The camera can't see the floor closer than ~53 cm from the
camera (~38 cm ahead of the box); the sonar covers that. Check the geometry with a card at a measured
distance: `python3 footprint.py frame.png` (add `--pitch` if the camera tilts).

Saliency in `seg_live.py` answers "which image areas make the network say *obstacle in my driving
corridor*" (white box). Only areas above `--threshold` (default 0.45 of the strongest response) are
coloured. Hand-fixed frames count 4× in training (`--fixed-w`); 100–200 fixes spread over the
sessions is a good start. Focus on white card borders, bright walls and shadows.

### Dijkstra path planning on the floor/obstacle network

`dijkstra_planner.py` replaces A* for the network pipeline. It turns the network's P(obstacle) map of
the raw view into a top-down grid (40 x 32 cells of 5 cm = 2 m ahead x 1.6 m wide, through the camera
model in `footprint.py`), **corrects** it, and plans the cheapest safe path for the 29 x 20 cm box:

1. **Corrections to the network** before the map is trusted: probability smoothing; hysteresis
   (P < 0.35 floor, P > 0.65 obstacle, in between "unsure" = passable but costly); tiny obstacle
   blobs dropped and small floor holes filled; floor *behind* an obstacle along the camera's line
   of sight marked unseen (no paths through the far side of a card); blending with the previous
   frame so one bad frame can't flip the path; sonar echoes written into the camera's blind zone.
2. **Inflation** by half the box width (10 cm), so a path cell means the whole box fits.
3. **Dijkstra** from the box front over the 8-connected grid (no corner cutting). Step cost =
   length x (1 + nearness to obstacles + 3 x P(obstacle) + unseen penalty). Dijkstra gives the
   exact cheapest cost to every reachable cell, so the goal is picked afterwards: the reachable,
   observed floor cell that best trades distance ahead against path cost.
4. **Pure Pursuit** along the path gives the steering angle; no progress of 30 cm or more = blocked,
   and the car's usual sonar check / reverse / turn takes over.

Watch it in a dry run (4th panel: top-down grid + path, path also drawn on panel 1):
```bash
python3 seg_live.py models/seg_final
```
Run it on the car on its own (dry run first; add `--model ~/models/bc_final/model.onnx` for
behaviour cloning + Dijkstra, below):
```bash
python3 avoid_bridge.py --planner dijkstra --seg-model ~/models/seg_final/model.onnx --dry-run
```
`--planner astar` still runs the old A* planner on the LAB floor mask.

### Behaviour cloning + Dijkstra (the main mode)

BC decides and the planner checks; the planner has the last word only when BC's way is unsafe
(`hybrid.py`). Why BC first: there is no goal point, so Dijkstra's own choice is just the cheapest
open floor, and in a cluster of obstacles it circles back to the empty area the car came from.

**Blend (`--fusion blend --dijkstra-weight 0.75`).** Final steering =
0.75 × Dijkstra's steering + 0.25 × BC's steering. That heading is checked on the planner's inflated
map, from the safety box to 40 cm past the first row the camera sees; if it is not clear, Dijkstra's
own steering is used (`Dijkstra, blend unsafe`), because its path is collision-free by
construction. No path at all: `blocked`. Each frame records three decision columns, BC's, Dijkstra's
and the final one.

**Gate (default, `--fusion gate`).** The learned driver decides the direction; the planner
checks it and, only when it must, overrides. (`--fusion check` is a stricter version: BC's exact
angle must be clear, otherwise Dijkstra's own path; on the round-2 test frames it kept BC's decision
on only 19% of frames with a path, against 50% for gate.)

1. **Behaviour cloning (BC).** `train.py` learns, from frames of us driving the car by hand on the
   **raw view**, to output P(right), P(straight), P(left) and P(blocked). Its feature extractor starts
   from the trained floor/obstacle network (`--init-from-seg models/seg_final`), whose features
   already separate floor from obstacles in this arena, so the few thousand driving frames go into
   learning *how to drive*, not *what a box looks like*.
2. **Dijkstra check.** Each frame the planner has already searched its map (above) and knows the
   cheapest collision-free cost to every reachable cell. The arbiter asks: *is there reachable floor,
   at least 30 cm ahead, in the direction BC chose?* (right = bearings −90…−10°, straight = −20…+20°,
   left = +10…+90°).
   - **Yes, close to BC's own heading** (within `--hybrid-align-deg`, 15°) **and the straight line
     along that heading is clear** of inflated obstacles: **BC's steering angle drives** (`BC`).
   - **Yes, but only at a gentler angle:** the car follows the planner's path in BC's direction
     (`BC direction, Dijkstra path`).
   - **No:** the planner **overrides** with its own best path in any direction (`Dijkstra override`).
   - **No path at all:** `blocked` → sonar check, reverse, turn. BC's own P(blocked) also stops the
     car, but only when the planner sees less than 60 cm of room; otherwise it just slows the car.
3. **Why the direction and not BC's exact arc?** With the camera 15 cm up, the floor closer than
   ~38 cm in front of the safety box is never visible, and a sharp turn's arc lies almost entirely in
   that blind zone, so an arc check would pass anything. Checking the direction against floor the
   camera has actually seen is the honest test.

Train and evaluate (laptop):
```bash
python3 prepare_dataset.py --root ~/car_dataset_raw1 --seg-split      # same held-out chunks as the seg network
python3 train.py --root ~/car_dataset_raw1 --out models/bc_final --init-from-seg models/seg_final
python3 eval_hybrid.py --root ~/car_dataset_raw1 --bc models/bc_final --seg models/seg_final
```
`eval_hybrid.py` runs exactly what the car runs on every forward-driving test frame (held out from
both networks) and compares BC alone, Dijkstra alone, gate and blend: agreement with the human
driver, how often the commanded heading is clear on the planner's map, how often each stops, who
steered, and how many of BC's unsafe choices (heading not clear on the map) each combined mode
corrected. It writes `hybrid_eval.json`, `hybrid_decisions.csv` (one row per frame: human, BC,
Dijkstra, gate and blend decisions) and `hybrid_examples.jpg` into the BC model folder.

**Black line (IR):** when at least 2 of the 3 downward IR sensors see black on 2 readings in a row,
the car drives straight for 1 more second (`--ir-exit-run-s`), then stops for good (state
`EXIT_RUN` -> `EXIT_DONE`). The car must first have been on white floor. On by default in every
mode; `--no-ir-exit-stop` turns it off, `--ir-exit-count 1` triggers on a single sensor.

### 5. Drive with the model
```bash
scp models/avoid_<time>/model.onnx models/avoid_<time>/meta.json <user>@<pi-host>.local:~/model/
# on the Pi (add --region if the model was trained on region-view data):
python3 -u avoid_bridge.py --model ~/model/model.onnx --dry-run
python3 -u avoid_bridge.py --model ~/model/model.onnx --speed 30 --veto --block-p 0.5
```
`--veto` lets the floor detection also stop the car, which is a useful safety net while the model
is weak. Every option is listed by `python3 avoid_bridge.py -h`.

**The most useful options:**

| Option | Default | Effect |
|---|---|---|
| `--speed`, `--min-speed` | 40, 28 | Motor power (%) |
| `--block-p` | 0.6 | P(blocked) needed to stop and escape |
| `--block-p-clear`, `--block-frames` | 0.9, 3 | Same, while the sonar sees open space ahead |
| `--straight-bias` | 0.15 | A turn must beat P(straight) by this much |
| `--right-bias` | 0 | Prefer right turns (negative = prefer left) |
| `--steer-deadband` | 8 | Steering under this many degrees counts as straight |
| `--stop-cm`, `--slow-cm` | 15, 40 | Sonar stop / slow-down distances |
| `--reverse-steer` | 0 | Steering while reversing out (0 = straight back) |
| `--no-look` | — | Keep the sonar pointing straight ahead (needs the `look` command otherwise) |

---

## Results so far (our arena: white floor, cardboard walls, card obstacles)

| Model | Camera view | Data | Test steering | Blocked (balanced acc.) |
|---|---|---|---|---|
| `avoid_v6` | default | 12,365 frames | 66% | 70% |
| `avoid_r2` | region (~52° wide) | 8,156 frames | 57% | 71% |

Chance level is 33% (steering CNN).

**Floor / obstacle network `seg_final`** (raw view, 2,690 frames from 4 sessions, 207 corrected by
hand). Scored on 15 hand-corrected frames it never trained on (mostly close-up walls and boxes, the
hardest case):

| Method | Obstacle IoU | Floor IoU | Pixel accuracy | Obstacle pixels missed |
|---|---|---|---|---|
| **Network (`seg_final`)** | **98%** | **69%** | **98%** | **1%** |
| Floor growing (automatic labeller) | 89% | 2% | 89% | 6% |
| Old LAB colour rule | 89% | 0% | 89% | 6% |

On all 471 held-out frames: obstacle IoU 97%, floor IoU 66%, pixel accuracy 97%. With the
Dijkstra planner it finds the gap between cards in open arena views and reports BLOCKED in front of
a box face. Planning takes 9–30 ms per frame on a laptop CPU (not yet measured on the Pi).

The trained weights aren't in git, because the team's `.gitignore` excludes model files.
`seg_final` is attached to the [`hriday-seg-final` release](https://github.com/Peace0fCake/AI-Robotics-Cranfield-Team-4/releases/tag/hriday-seg-final); the steering CNNs
are not uploaded (ask for them or train your own with the steps above). Lessons learnt:
- **Usable data matters more than recording time.** Early sessions were 88% stopped or sweep
  frames, which all get discarded.
- **Inconsistent steering labels** (the same scene, different choices) limit steering accuracy more
  than the amount of data does.
- **Exposure and white balance** aren't locked while collecting, but they are while driving. Lock
  them, or expect the floor colour to vary between frames in recorded data.
- **The camera can't see the floor closer than about 4× the lens height** (about 40–50 cm here), so
  the sonar is essential at close range.
- **If the Pico's USB connection keeps dropping,** charge the battery or reseat the cable.
  `dmesg | tail` on the Pi shows whether it was a USB reset or under-voltage.
