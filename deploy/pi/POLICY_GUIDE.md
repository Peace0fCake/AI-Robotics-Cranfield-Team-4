# Driving the robot with the trained policy

`run_policy.py` drives the car from A to B with the trained policy. On each step (15 times a second) it
does what the simulator did in training:

1. It takes a camera frame. The v5 encoder turns it into 10 bearing bins (obstacle, class, distance,
   free floor).
2. It adds the sonar distance, the last command, and how far the car has turned since the start. The
   turn is worked out from the commands; there is no compass.
3. The policy picks the steering and the speed. They go to the Pico as a `drive` command.
4. The sonar servo follows the steering, as in training.

It stops on the finish tape (IR sensors), when you press Enter or Ctrl-C (there is no time limit unless you give `--seconds`), or if the Pico
link is lost. The Pico also protects the car by itself:

- the motors stop 0.4 s after the last command;
- forward is refused when the sonar reads under 15 cm.

## 1. Put it on the car

Copy this whole folder to the car, for example over the car's Wi-Fi:

```
scp -r robot_policy_* adeept@10.42.0.1:~/
```

Once per car, make the Python environment. picamera2, numpy and Pillow come from Raspberry Pi OS, so the
venv must see the system packages:

```
python3 -m venv --system-site-packages ~/venv-robot
~/venv-robot/bin/pip install onnxruntime
```

Only one program can use the camera and the Pico at a time, so **stop any other program using them
first**.

## 2. Check first, with the motors off

On the car (`ssh adeept@10.42.0.1`):

```
cd ~/robot_policy_*
~/venv-robot/bin/python run_policy.py --check
```

It runs everything except the motors. It prints twice a second:

- the steering and power it would send;
- the sonar reading and the servo angle;
- the IR sensors;
- the heading estimate;
- the loop rate.

Check these:

- **Loop rate about 15 Hz.** It prints a warning at the end if the loop is slower; the policy was
  trained at 15 Hz.
- **Sonar.** Put a hand at 20–50 cm in front: the reading follows it. `(not used)` right after the servo
  turns is normal.
- **IR.** `[0, 0, 0]` on the floor, 1s over the black tape.
- **Steering.** An obstacle on one side should steer the other way. The sonar servo turns with it.
- **Heading.** With the motors off it still changes: it counts the commands as if the car had moved.
  That is expected.

## 3. Drive

1. Put the car on the start and keep the path clear of people.
2. Keep the battery switch in reach.
3. Run:

```
~/venv-robot/bin/python run_policy.py --label try1
```

4. Press Enter to go. Press Enter or Ctrl-C to stop.

Useful options:

| Option | What it does |
|---|---|
| `--power-cap 45` | Slower than the policy expects. Use it for a first try only: the policy was trained with up to 60 % power. |
| `--min-power 35` | Any drive command is at least 35 % (forward and reverse). The car may not move at 28–34 %, which the older policies send for a gentle "go". The policy still decides when to stop. |
| `--seconds 60` | Stop after 60 s. Without it there is no time limit (the policy does not know the time; training episodes were 30 s up to `v5c2`, 90 s from `v5c3`). |
| `--no-finish` | Do not stop on black tape, for example to test the avoiding only. |
| `--finish-reads 2` | Ask for two black IR readings in a row, as the Pico firmware does. |
| `--no-record` | Do not save the run. |

**If the car does not move:** watch the line printed every 0.5 s.
- `power +0` all the time: the policy is choosing to stop. Send the run back (section 4).
- `power` between +28 and +34 but no motion: the car needs more. Run again with `--min-power 35`.
- `power` of 35 or more but no motion: check the battery, the Pico (the start shows `Pico at /dev/...`,
  not "Pico not found"), and that `--check` was not given (`motors OFF` in the `action:` line).
- `guard_stops` in the summary: the Pico refused forward commands (something under 15 cm).
- A `--power-cap` under 28 stops every command; the runner warns about it.

The IR sensors are read with the sonar, every second step (7.5 times a second, as the sonar in the
simulator). At full speed (about 0.3 m/s in the sim) that is one reading every 4 cm. Use tape at least
5 cm wide, or be ready to stop by hand.

## 4. Get the runs onto your PC

Each run is saved on the car in `~/policy_runs/<date_time>_<label>/`. The car's clock can be wrong, so
use the label. A run folder holds:

- `frames/`: what the camera saw, one JPEG per step.
- `log.jsonl`: one line per step with:
  - the encoder output;
  - the sonar reading and whether it was used;
  - the IR sensors;
  - the action;
  - the steering and power sent;
  - the heading estimate;
  - times.
- `meta.json`: the policy and settings, plus a summary (why it stopped, loop rate, guard stops).

```
scp -r adeept@10.42.0.1:~/policy_runs .
```

Or one run, zipped, to send by message or e-mail (on the car, then copy the zip):

```
cd ~/policy_runs && zip -qr ~/<date_time>_<label>.zip <date_time>_<label>
scp adeept@10.42.0.1:~/<date_time>_<label>.zip .
```

Leave out the frames if the zip is too big (`-x "*/frames/*"`): `log.jsonl` and `meta.json` alone show
what the policy saw and sent at every step; with the frames the run can also be replayed on a PC.

Write down what happened in each run:

- the start position and heading;
- where the sheets were;
- whether it reached the tape, hit something, or went out.

The logs show what the car saw; only you saw what it did.

## 5. Replay a run on a PC

The frames of a run can go through the same pipeline on any computer, with no motors, sonar or IR:

```
python run_policy.py --frames ~/policy_runs/<run>/frames --no-record
```

The replay is not the same as the live run: the replay has no sonar, so its actions differ slightly.
Use it to check the encoder and the policy on what the camera saw.

## What is different from the simulator

These are known gaps; watch for them.

- **Speed and steering** follow the simulator's model. Policies up to `v5c2` use its guesses (60 % power = 0.30 m/s); from `v5c3` the speed has three states (forward 35–38 %, stop, reverse 36 %, about 0.25 m/s, measured), shown in the `action:` line at the start. Steering 35° either way.
  If the real car is much faster or slower, the policy's moves will be too big or too small.
- **Heading** is worked out from the commands, as in training. Wheel slip makes it drift on the real
  car, as the training noise did.
- **Encoder errors** are the ones measured on the lab frames. Training added errors of that size, but
  new lighting or sheet positions can be worse.
