#!/usr/bin/env python3
"""Drive the robot with a trained policy (stage 2), doing on the robot what the sim does (rl/env.py, rl/obs.py).

Every control period (1/15 s, from policy/policy_spec.json):
  camera frame (640 x 360) -> encoder (models/<encoder>) -> per-bin head_obs
  + sonar [min(d, 3 m) / 3 m, valid] + the previous action + the heading turned since the start [cos, sin]
  -> one frame; the policy sees the last 4 frames, oldest first
  -> action [steer, speed] in [-1, 1] -> Pico drive: steer round(steer x 35) deg (+ = left),
     power round(speed x 60) % (under 28 % sent as 0: the sim's car does not move there); or, for a policy
     trained with three speed states (spec action.speed_mode three_state): forward / stop / reverse at fixed
     powers, forward power rising with the steering (more is needed in turns)
  -> the sonar servo follows the steering (15 deg steps, within +-30 deg, at most every 0.25 s); a ping is
     due 0.1 s after the last one, which at 15 Hz is every second step, as in the sim; a reading counts
     once the servo has settled, for at most 0.5 s. The IR sensors come with each ping.
  -> the heading is dead-reckoned from the commands with the sim's nominal model (there is no IMU)
It stops on the finish tape under the IR sensors (2 of 3 black, after first seeing white), after
--seconds if given (no time limit otherwise), on Enter or Ctrl-C. If this program dies, the Pico's watchdog stops the motors 0.4 s after
the last command, and the Pico itself refuses forward commands with something under 15 cm.

    python3 run_policy.py --check                     camera, encoder, policy, sonar, IR; motors off
    python3 run_policy.py                             drive (asks for Enter first)
    python3 run_policy.py --frames <dir> --no-pico    replay saved frames, on any computer
Options: --seconds N (default: no limit)  --power-cap N  --min-power N  --no-finish  --label <name>  --no-record  --lens 2.0  --port <dev>

Each run is saved in ~/policy_runs/<date_time>_<label>/: frames/ (what the camera saw), log.jsonl (per step:
encoder output, sonar, IR, action, commands sent, heading estimate, timings) and meta.json.
"""

import argparse
import json
import math
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab_capture as lc  # noqa: E402  (camera, saved-frame source, Pico link)
from encoder import EncoderModel  # noqa: E402

PER_BIN = 6


def actor_frame(spec, head, ultra, prev_action, heading):
    """One actor frame, as rl/obs.py actor_frame: head (n_bins x 6, distances in metres) with both distances
    divided by max_dist and clipped to [0, 1], then the other parts in the order of the spec's frame_layout."""
    o = spec["obs"]
    h = np.asarray(head, np.float32).reshape(-1, PER_BIN).copy()
    if h.shape[0] != o["n_bins"]:
        raise ValueError(f"the encoder gives {h.shape[0]} bins, the policy expects {o['n_bins']}")
    h[:, 4:6] = np.clip(h[:, 4:6] / o["max_dist_m"], 0, 1)
    out = [h.ravel()]
    for name, _ in o["frame_layout"][1:]:
        if name == "ultra":
            out.append(np.asarray(ultra, np.float32))
        elif name == "prev_act":
            out.append(np.asarray(prev_action, np.float32))
        elif name == "heading":
            out.append(np.array([math.cos(heading), math.sin(heading)], np.float32))
    return np.concatenate(out).astype(np.float32)


class CommandModel:
    """What the sim does with an action (rl/env.py _drive, _aim_sonar), repeated on the robot: the Pico
    command values, where the sonar servo points, and the heading dead-reckoned from the commands with the
    sim's nominal model. It measures nothing: it is the same bookkeeping the policy was trained with."""

    def __init__(self, spec, power_cap=None, min_power=None):
        a, s = spec["action"], spec["sonar"]
        self.a, self.s = a, s
        self.max_steer_deg = float(a["max_steer_deg"])
        self.power_cap = power_cap
        self.min_power = min_power                           # --min-power: nonzero commands at least this
        tab = np.array(a["speed_at_power"], float)
        self.pow_tab, self.speed_tab = tab[:, 0], tab[:, 1]
        self.three = a.get("three_state") if a.get("speed_mode") == "three_state" else None
        self.L = float(a["wheelbase_m"])
        self.delta = self.v = self.psi = 0.0                 # commanded steering (rad), speed (m/s), heading (rad)
        self.sonar_deg, self.sonar_moved = 0, -1e9

    def command(self, action):
        """Action [steer, speed] -> (steering degrees, motor power %) for the Pico, rounded as in the sim."""
        a0, a1 = (float(np.clip(v, -1, 1)) for v in action)
        steer = max(-35, min(35, int(round(a0 * self.max_steer_deg))))     # the Pico's range
        if self.three:                                       # as rl/env.py three_state_power
            ts = self.three
            if a1 >= ts["threshold"]:
                lo, hi = ts["forward_power"]
                power = int(round(lo + (hi - lo) * min(1.0, abs(steer) / self.max_steer_deg)))
            elif a1 <= -ts["threshold"]:
                power = -int(ts["reverse_power"])
            else:
                power = 0
            return steer, self._limits(power)
        power = int(round(a1 * self.a["power_max"]))
        if abs(power) < self.a["power_min"]:
            power = 0                                        # the sim's car does not move under power_min
        return steer, self._limits(power)

    def _limits(self, power):
        """--min-power raises a nonzero command to at least that (the car may stall just above power_min),
        then --power-cap limits it. Neither changes the stop decision."""
        if power and self.min_power:
            power = int(math.copysign(max(abs(power), self.min_power), power))
        if self.power_cap is not None:
            power = max(-self.power_cap, min(self.power_cap, power))
        return power

    def aim(self, t, steer_deg):
        """New sonar servo angle (deg, + = left) if the sim would move it at time t (s), else None."""
        s = self.s
        if not s.get("yaw_follows_steering", False):
            return None
        step, mx = s.get("yaw_step_deg", 15), s.get("yaw_max_deg", 30)
        target = int(np.clip(round(steer_deg * s.get("yaw_gain", 1.0) / step) * step, -mx, mx))
        if target != self.sonar_deg and t - self.sonar_moved >= s.get("yaw_min_interval_s", 0.25):
            self.sonar_deg, self.sonar_moved = target, t
            return target
        return None

    def advance(self, dt, steer_deg, power):
        """Dead reckoning over dt seconds of one command, with the sim's nominal model: steering servo rate
        limit, first-order motor lag, speed from speed_at_power, bicycle model about the rear axle."""
        if dt <= 0:
            return
        a = self.a
        rate = math.radians(a["steer_rate_deg_s"]) * dt
        self.delta += float(np.clip(math.radians(steer_deg) - self.delta, -rate, rate))
        p = abs(power)
        if self.three:
            v_target = math.copysign(float(self.three["speed"]), power) if power else 0.0
        else:
            v_target = 0.0 if p < a["power_min"] else math.copysign(float(np.interp(p, self.pow_tab,
                                                                                    self.speed_tab)), power)
        self.v += (v_target - self.v) * (1 - math.exp(-dt / max(a["speed_tau_s"], 1e-3)))
        self.psi += self.v * math.tan(self.delta) / self.L * dt


class Sonar:
    """Pings at ping_hz through the Pico ('front'), aims the servo ('look'), and turns the latest reading
    into the policy input [min(d, max) / max, valid]. Valid: an echo between min and max range, received
    at least `settle` s after the servo last moved (the sim: taken at the servo's current angle), and at
    most max_age s old. Without a Pico it is always [1, 0] (no reading)."""

    def __init__(self, pico, spec, settle):
        s = spec["sonar"]
        self.pico, self.settle = pico, settle
        self.period = 1.0 / s.get("ping_hz", 10)
        self.max_r, self.min_r = s["max_range_m"], s["min_range_m"]
        self.max_age = s.get("max_age_s", 0.5)
        self.next_ping, self.sent_t, self.look_t = 0.0, 0.0, -1e9

    def ping_if_due(self):
        now = time.time()
        if self.pico is not None and now >= self.next_ping:
            self.next_ping = now + self.period
            self.sent_t = now
            self.pico.send({"cmd": "front"})

    def look(self, deg):
        if self.pico is not None:
            self.pico.send({"cmd": "look", "a": int(deg)})
        self.look_t = time.time()

    def reading(self, wait_s=0.03):
        """(input [d, valid], cm, age s). Waits up to wait_s for the answer to a ping sent this step."""
        if self.pico is None:
            return np.array([1.0, 0.0], np.float32), None, None
        end = time.time() + wait_s
        while self.pico.front_t < self.sent_t and time.time() < end:
            time.sleep(0.002)
        cm, t = self.pico.front, self.pico.front_t
        age = time.time() - t if t else None
        ok = (isinstance(cm, (int, float)) and self.min_r * 100 <= cm <= self.max_r * 100
              and t >= self.look_t + self.settle and age is not None and age <= self.max_age)
        if not ok:
            return np.array([1.0, 0.0], np.float32), cm, age
        return np.array([min(cm / 100.0, self.max_r) / self.max_r, 1.0], np.float32), cm, age


class FrameSaver:
    """Writes camera frames as JPEG in a background thread, so saving does not slow the control loop."""

    def __init__(self, folder):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.q = queue.Queue(maxsize=64)
        self.dropped = 0
        threading.Thread(target=self._run, daemon=True).start()

    def put(self, i, rgb):
        try:
            self.q.put_nowait((i, rgb))
        except queue.Full:
            self.dropped += 1                                # drop a frame rather than slow the loop

    def _run(self):
        while True:
            i, rgb = self.q.get()
            try:
                Image.fromarray(rgb).save(self.dir / f"{i:05d}.jpg", quality=90)
            finally:
                self.q.task_done()

    def close(self):
        self.q.join()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=str(HERE / "policy"), help="folder with policy.onnx and policy_spec.json")
    ap.add_argument("--models", default=str(HERE / "models"), help="folder holding the encoder folder")
    ap.add_argument("--check", action="store_true", help="motors off: camera, encoder, policy, sonar, IR only")
    ap.add_argument("--no-pico", action="store_true", help="no Pico at all (no sonar, IR or motors)")
    ap.add_argument("--frames", help="replay saved frames instead of the camera (implies --no-pico)")
    ap.add_argument("--seconds", type=float, help="time limit (default: none; training episodes were 30 or 90 s, "
                                                   "the policy does not know the time)")
    ap.add_argument("--power-cap", type=int, help="limit motor power %% (slower than the policy expects)")
    ap.add_argument("--min-power", type=int, help="raise any nonzero command to at least this %% (e.g. 35: the "
                                                  "car may not move at 28-34 %%; the policy still decides when to stop)")
    ap.add_argument("--no-finish", action="store_true", help="do not stop on the finish tape")
    ap.add_argument("--finish-reads", type=int, default=1, help="IR readings in a row with 2 of 3 black")
    ap.add_argument("--settle", type=float, default=0.06, help="s after a sonar servo move before a reading counts")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="~/policy_runs")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--lens", type=float, default=2.0, help="fixed focus, dioptres (as the dashboard)")
    ap.add_argument("--port", help="Pico serial port (default: found automatically)")
    ap.add_argument("--yes", action="store_true", help="drive without waiting for Enter")
    a = ap.parse_args()
    if a.frames:
        a.no_pico = True

    pdir = Path(a.policy).expanduser()
    spec = json.loads((pdir / "policy_spec.json").read_text(encoding="utf-8"))
    o, act_spec = spec["obs"], spec["action"]
    if o.get("heading", "since_start") not in ("since_start", "none"):
        sys.exit(f"heading mode {o['heading']!r}: this runner does since_start (v5 policies) or none")
    if o.get("ultrasonic", "sensor") not in ("sensor", "none"):
        sys.exit(f"ultrasonic mode {o['ultrasonic']!r}: this runner feeds the real sensor (sensor) or nothing (none)")
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    policy = ort.InferenceSession(str(pdir / "policy.onnx"), so, providers=["CPUExecutionProvider"])
    enc = EncoderModel(Path(a.models).expanduser() / spec["encoder"]["name"])
    if enc.n_bins != o["n_bins"] or abs(enc.max_dist - o["max_dist_m"]) > 1e-6:
        sys.exit(f"encoder {enc.name}: {enc.n_bins} bins / {enc.max_dist} m, the policy expects {o['n_bins']} / "
                 f"{o['max_dist_m']} m")
    n_in = policy.get_inputs()[0].shape[1]
    if n_in != o["frame_size"] * o["stack"]:
        sys.exit(f"policy.onnx takes {n_in} inputs, the spec says {o['stack']} x {o['frame_size']}")
    period = float(act_spec["control_period_s"])
    if a.power_cap is not None and a.power_cap < 28:
        print(f"WARNING: --power-cap {a.power_cap} is under the ~28 % the car needs to move: it will not drive")
    model = CommandModel(spec, a.power_cap, a.min_power)
    replay = bool(a.frames)
    vt = [0.0]                                               # replay: time advances one period per frame

    def now():
        return vt[0] if replay else time.time()

    src = lc.FolderSource(a.frames) if replay else lc.PiCamera("16:9", a.lens)
    pico = None if a.no_pico else lc.Pico(a.port)
    drive = pico is not None and not a.check
    sonar = Sonar(pico, spec, a.settle)
    log, saver, run_dir = None, None, None
    why, i, n_sent, periods = "", 0, 0, []
    guard0 = 0
    try:
        if pico is not None:
            pico.send({"cmd": "stop"})
            sonar.look(0)
            guard0 = pico.guard_n
        p = spec["policy"]
        print(f"policy: {p['run']} {p['checkpoint']} (step {p['step']:,}, level {p.get('level')}), "
              f"{o['stack']} x {o['frame_size']} inputs; encoder {enc.name}")
        ts = model.three
        speed_txt = (f"speed: forward {ts['forward_power'][0]}-{ts['forward_power'][1]} % / stop / reverse "
                     f"{ts['reverse_power']} % (|a| >= {ts['threshold']:.2f} moves)" if ts else
                     f"power x {act_spec['power_max']} % (under {act_spec['power_min']} % sent as 0)")
        print(f"action: steer x {act_spec['max_steer_deg']:.1f} deg, {speed_txt}"
              f"{f', at least {a.min_power} %' if a.min_power else ''}"
              f"{f', capped at {a.power_cap} %' if a.power_cap else ''}; "
              f"{1 / period:.0f} Hz; {'DRIVING' if drive else 'motors OFF'}")
        rgb, md = src.read()
        if rgb is None:
            sys.exit("no frames")
        for _ in range(3):                                   # the first ONNX runs are slow
            enc(rgb)
            policy.run(["action"], {"obs": np.zeros((1, n_in), np.float32)})

        if not a.no_record:
            run_dir = Path(a.out).expanduser() / (time.strftime("%Y%m%d_%H%M%S") + (f"_{a.label}" if a.label else ""))
            saver = FrameSaver(run_dir / "frames")
            log = open(run_dir / "log.jsonl", "w")
            (run_dir / "meta.json").write_text(json.dumps(dict(
                spec=spec, args=vars(a), camera=src.info, started=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2))

        if drive and not a.yes:
            input("Car on the start, path clear of people. Enter = go, Ctrl-C = quit: ")
        stop = threading.Event()
        if not replay:
            def wait_enter():
                if sys.stdin.readline():                     # '' = no terminal (EOF): never stops the run
                    stop.set()
            threading.Thread(target=wait_enter, daemon=True).start()
            print("running: Enter or Ctrl-C stops", flush=True)

        # first frame, as at the sim's reset: heading 0, previous action 0, the frame repeated `stack` times
        t0 = now()
        sonar.ping_if_due()
        if not replay:
            rgb, md = src.read()
        head, enc_ms = enc(rgb)
        ultra, cm, age = sonar.reading(wait_s=0.3)
        prev_action = np.zeros(2, np.float32)
        # steps back of each policy frame, oldest first (obs.frames_back, D-044; older bundles: the last `stack`)
        back = o.get("frames_back") or list(range(o["stack"] - 1, -1, -1))
        stack = deque([actor_frame(spec, head, ultra, prev_action, model.psi)] * (back[0] + 1), maxlen=back[0] + 1)
        active = (0, 0)                                      # command in force (steer deg, power %)
        t_int = now()                                        # dead reckoning done up to here
        t_next, cmd_t, last_print, armed, black_run, last_ir = time.time(), None, -1.0, False, 0, None

        while True:
            obs = np.concatenate([stack[-1 - b] for b in back])[None].astype(np.float32)
            action = policy.run(["action"], {"obs": obs})[0][0]
            steer, power = model.command(action)
            t = now()
            model.advance(t - t_int, *active)                # the previous command acted until now
            t_int = t
            g_before = pico.guard_n if pico else 0
            if drive:
                pico.drive(power, steer)
            active = (steer, power)
            n_sent += 1
            look = model.aim(t - t0, steer)
            if look is not None:
                sonar.look(look)
            wall = time.time()
            if cmd_t is not None:
                periods.append(wall - cmd_t)
            cmd_t = wall

            ir = pico.ir if pico else None
            black = False
            if ir is not None and ir is not last_ir:         # a new IR reading (comes with each sonar ping)
                last_ir = ir
                n_black = sum(1 for v in ir if v)            # 1 = black
                armed = armed or n_black == 0                # as the firmware: white first, then the tape
                black = armed and n_black >= 2
                black_run = black_run + 1 if black else 0
            rec = dict(i=i, t=round(t - t0, 3), action=[round(float(v), 4) for v in action], steer_deg=steer,
                       power=power, look=model.sonar_deg, psi_deg=round(math.degrees(model.psi), 2),
                       v_est=round(model.v, 3), ultra=[round(float(v), 4) for v in ultra], front_cm=cm,
                       front_age_s=None if age is None else round(age, 3), ir=ir,
                       guard_stops=(pico.guard_n - guard0) if pico else None, enc_ms=round(enc_ms, 1),
                       head=[[round(float(v), 3) for v in b] for b in head], md=md)
            if log:
                log.write(json.dumps(rec, default=str) + "\n")
            if saver:
                saver.put(i, rgb)
            if t - last_print >= 0.5:
                last_print = t
                rate = "" if replay or not periods else f"  {1 / np.mean(periods[-15:]):4.1f} Hz"
                sonar_txt = "-" if cm is None else f"{cm:.0f} cm{'' if ultra[1] else ' (not used)'}"
                print(f"{t - t0:5.1f}s  steer {steer:+3d}  power {power:+3d}  sonar {sonar_txt} @ {model.sonar_deg:+d}"
                      f"  IR {ir}  heading {math.degrees(model.psi):+6.1f}{rate}", flush=True)

            if not a.no_finish and black and black_run >= a.finish_reads:
                why = "finish tape under the IR sensors"
            elif a.seconds and t - t0 >= a.seconds:
                why = f"{a.seconds:g} s time limit"
            elif not replay and stop.is_set():
                why = "stopped by hand"
            elif pico is not None and not pico.ok:
                why = "Pico link lost"
            if why:
                break
            i += 1

            # the command acts for one control period, then the next frame is taken
            if replay:
                vt[0] += period
            else:
                t_next += period
                wait = t_next - time.time()
                if wait > 0:
                    time.sleep(wait)
                else:
                    t_next = time.time()                     # behind: carry on at once, no catching up
            sonar.ping_if_due()
            rgb, md = src.read()
            if rgb is None:
                why = "end of the saved frames"
                break
            t = now()
            if power > 0 and pico is not None and pico.guard_n > g_before:
                active = (steer, 0)                          # the Pico refused it (under 15 cm): no motion
            model.advance(t - t_int, *active)
            t_int = t
            head, enc_ms = enc(rgb)
            ultra, cm, age = sonar.reading()
            prev_action = np.clip(np.asarray(action, np.float32), -1, 1)
            stack.append(actor_frame(spec, head, ultra, prev_action, model.psi))
    except KeyboardInterrupt:
        why = "Ctrl-C"
    finally:
        if pico is not None:
            pico.send({"cmd": "stop"})
            pico.send({"cmd": "look", "a": 0})
            time.sleep(0.2)
            pico.close()
        src.close()
        if log:
            log.close()
    hz = 1 / np.mean(periods) if periods else 0
    slow = float(np.percentile(periods, 95)) if periods else 0
    summary = dict(stopped=why, steps=n_sent, mean_hz=round(hz, 2), p95_period_ms=round(slow * 1000),
                   guard_stops=(pico.guard_n - guard0) if pico else None,
                   heading_turned_deg=round(math.degrees(model.psi), 1))
    print(f"stopped: {why}. {n_sent} steps"
          + ("" if replay else f", {hz:.1f} Hz (95% of periods under {slow * 1000:.0f} ms)"))
    if not replay and periods and hz < 0.93 / period:
        print(f"WARNING: the loop ran slower than the {1 / period:.0f} Hz the policy was trained at")
    if run_dir is not None:
        saver.close()
        summary["frames_not_saved"] = saver.dropped
        meta = json.loads((run_dir / "meta.json").read_text())
        meta["summary"] = summary
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print("saved to", run_dir)


if __name__ == "__main__":
    main()
