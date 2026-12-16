"""Policy observation: layout, normalisation, the encoder wrapper and the encoder-error model.

The robot must build exactly the same vector, so everything that defines it is here and
written to `obs_spec.json` next to the exported policy.

One actor frame (oldest frame first when stacked):
    head   6 x n_bins encoder `head_obs`, per bearing bin b = 0..n_bins-1 (left to right):
                  [P(present), P(human), P(car), P(building), obstacle dist / max_dist, free floor / max_dist]
                  (n_bins and max_dist come from the encoder's encoder_meta.json: 10 and 3 m for v5;
                  older encoders without it: 8 and 3 m)
    ultra      2  [min(distance, max_range) / max_range, valid 0/1]   (sensor turns with the steering)
    prev_act   2  last action sent, [steer, speed] in [-1, 1]
    heading    2  [cos, sin] of a heading from dead reckoning on the commanded steering and speed:
                  dead_reckoning  relative to +x (the finish direction), from the heading the robot
                                  was told it was put down with
                  since_start     how far the robot has turned since it was put down (0 at the start);
                                  the robot is not told which way it faces and finds the exit by sight
The policy sees `stack` frames concatenated, oldest first: the last `stack` control steps, or with
obs.frames_back the steps listed there (frames_back()).
"""

import json
from pathlib import Path

import numpy as np

PER_BIN = 6
N_BINS_DEFAULT = 8       # encoders before v5 (no encoder_meta.json)
MAX_DIST = 3.0           # metres; the encoder's distance range (training config max_dist)


def encoder_meta(run_dir):
    """The encoder's encoder_meta.json (v5 on), or {} for older runs."""
    p = Path(run_dir) / "encoder_meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def apply_encoder_meta(cfg, repo=None):
    """Put the encoder's bin count and distance range into cfg['obs'] (n_bins, max_dist), so the env,
    the policy, the evaluation and the robot spec all agree with the encoder in use."""
    d = Path(cfg["encoder"])
    if not d.is_absolute() and repo is not None:
        d = Path(repo) / d
    meta = encoder_meta(d)
    oc = cfg.setdefault("obs", {})
    oc["n_bins"] = int(meta.get("n_bins", oc.get("n_bins", N_BINS_DEFAULT)))
    oc["max_dist"] = float(meta.get("max_dist_m", oc.get("max_dist", MAX_DIST)))
    return cfg


def head_size(ocfg):
    return int(ocfg.get("n_bins", N_BINS_DEFAULT)) * PER_BIN


def frame_layout(ocfg):
    """Names and sizes of the parts of one actor frame, in order."""
    parts = [("head", head_size(ocfg))]
    if ocfg.get("ultrasonic", "sensor") != "none":
        parts.append(("ultra", 2))
    parts.append(("prev_act", 2))
    if ocfg.get("heading", "dead_reckoning") != "none":
        parts.append(("heading", 2))
    return parts


def frame_size(ocfg):
    return sum(n for _, n in frame_layout(ocfg))


def frames_back(ocfg):
    """Control steps back of each actor frame, oldest first (0 = the current frame). obs.frames_back if given
    (D-044: a few recent frames plus older ones spread out, e.g. [30, 23, 15, 8, 3, 2, 1, 0]), else the last
    `stack` steps. obs.stack must then equal the number of frames."""
    fb = ocfg.get("frames_back")
    if not fb:
        return list(range(int(ocfg.get("stack", 1)) - 1, -1, -1))
    back = sorted({int(b) for b in fb}, reverse=True)
    if back[-1] != 0 or len(back) != int(ocfg.get("stack", len(back))):
        raise ValueError(f"obs.frames_back {fb}: needs 0 (the current frame) and as many entries as obs.stack")
    return back


def actor_frame(ocfg, head_obs, ultra, prev_action, heading):
    """One actor frame. head_obs: 6 x n_bins raw encoder values (distances in metres);
    ultra: (distance m, valid) or None; prev_action: 2 values; heading: rad (estimate)."""
    h = np.asarray(head_obs, np.float32).reshape(-1, PER_BIN).copy()
    assert h.shape[0] == ocfg.get("n_bins", N_BINS_DEFAULT), f"encoder gives {h.shape[0]} bins, config expects " \
        f"{ocfg.get('n_bins', N_BINS_DEFAULT)}"
    h[:, 4:6] = np.clip(h[:, 4:6] / ocfg.get("max_dist", MAX_DIST), 0, 1)
    out = [h.ravel()]
    for name, _ in frame_layout(ocfg)[1:]:
        if name == "ultra":
            out.append(np.asarray(ultra, np.float32))
        elif name == "prev_act":
            out.append(np.asarray(prev_action, np.float32))
        elif name == "heading":
            out.append(np.array([np.cos(heading), np.sin(heading)], np.float32))
    return np.concatenate(out).astype(np.float32)


def write_spec(path, ocfg, env_cfg, arena_cfg):
    """Everything the robot needs to rebuild the observation and read the action."""
    rc = env_cfg["robot"]
    spec = dict(
        frame_layout=frame_layout(ocfg), frame_size=frame_size(ocfg), stack=len(frames_back(ocfg)),
        frames_back=frames_back(ocfg), order="oldest frame first",
        n_bins=ocfg.get("n_bins", N_BINS_DEFAULT), max_dist_m=ocfg.get("max_dist", MAX_DIST),
        head_obs="encoder_heads.onnx output 'head_obs'; per bin "
        "[P, P_human, P_car, P_building, dist_m / max_dist, floor_m / max_dist], clipped to [0, 1]",
        ultra=dict(max_range_m=env_cfg["ultrasonic"]["max_range"], value="[min(d, max)/max, valid]",
                   mode=ocfg.get("ultrasonic", "sensor")),
        heading=dict(mode=ocfg.get("heading", "dead_reckoning"),
                     note={"since_start": "start at 0 when the run starts, then integrate v_cmd * tan(steer_cmd) / "
                                          "wheelbase (rad, + = left); v_cmd from speed_at_power; [cos, sin]",
                           "dead_reckoning": "integrate v_cmd * tan(steer_cmd) / wheelbase from the heading the robot "
                                             "was put down with (0 = facing the finish); v_cmd from speed_at_power; "
                                             "[cos, sin]"}.get(ocfg.get("heading", "dead_reckoning"), "not used")),
        action=dict(steer="[-1, 1] -> round(steer * max_steer_deg) servo degrees (+ = left), Pico 'drive' steer",
                    speed="[-1, 1] -> round(speed * power_max) motor power % (+ forward, - reverse), Pico 'drive' v",
                    max_steer_deg=float(np.degrees(np.arctan(arena_cfg["robot"]["wheelbase"]
                                                             / arena_cfg["robot"]["min_turn_radius"]))),
                    power_max=rc["power_max"], power_min=rc["power_min"], speed_at_power=rc["speed_at_power"],
                    speed_mode=rc.get("speed_mode", "continuous"),
                    three_state=rc.get("three_state") if rc.get("speed_mode") == "three_state" else None,
                    control_period_s=env_cfg["dt"], wheelbase_m=arena_cfg["robot"]["wheelbase"]),
        sonar=dict(aim="servo = steer_deg * yaw_gain rounded to yaw_step_deg, within +-yaw_max_deg, "
                       "moved at most every yaw_min_interval_s",
                   **{k: arena_cfg["robot"]["ultrasonic"].get(k) for k in
                      ("yaw_follows_steering", "yaw_gain", "yaw_step_deg", "yaw_max_deg", "yaw_min_interval_s")},
                   ping_hz=env_cfg["ultrasonic"].get("ping_hz"), guard_cm=env_cfg["ultrasonic"].get("guard_cm")),
        camera=dict(input=f"whole frame resized to {arena_cfg['camera']['render_width']} x "
                          f"{arena_cfg['camera']['render_height']} (box filter), rows "
                          f"{arena_cfg['camera']['crop_rows'][0]}-{arena_cfg['camera']['crop_rows'][1]}, RGB / 255, "
                          "NCHW; the sensor mask is inside the encoder (see encoder_meta.json)"),
    )
    Path(path).write_text(json.dumps(spec, indent=2))


class Encoder:
    """The frozen encoder (ONNX, single thread so many environments can run side by side)."""

    def __init__(self, run_dir, crop_rows=(96, 192)):
        meta = encoder_meta(run_dir)
        if meta and tuple(meta["input"]["crop_rows"]) != tuple(crop_rows):
            raise ValueError(f"encoder {run_dir} was trained on rows {meta['input']['crop_rows']} but the arena "
                             f"config crops {list(crop_rows)}: use the arena config the encoder was trained with")
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        path = Path(run_dir) / "encoder_heads.onnx"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: train the encoder first (train_encoder.py)")
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.r0, self.r1 = crop_rows

    def __call__(self, rgb_full):
        x = rgb_full[self.r0:self.r1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return self.sess.run(["head_obs"], {"image": x})[0][0]


class HeadNoise:
    """Encoder errors the policy must tolerate on the robot (measured on the robot frames:
    distances read long at 0.6-1.6 m, edge-on sheets called 'car', a few misses).
    Drawn per episode (distance scale) and per step (noise, misses, false hits, class swaps)."""

    def __init__(self, ncfg, rng):
        self.c = ncfg or {}
        self.rng = rng
        self.reset()

    def reset(self):
        c, r = self.c, self.rng
        self.on = bool(c) and r.random() < c.get("prob", 1.0)
        self.d_scale = r.uniform(*c.get("dist_scale", [1, 1])) if self.on else 1.0
        self.f_scale = r.uniform(*c.get("floor_scale", [1, 1])) if self.on else 1.0

    def __call__(self, head):
        if not self.on:
            return head
        c, r = self.c, self.rng
        h = np.asarray(head, np.float32).reshape(-1, PER_BIN).copy()
        nb = h.shape[0]
        d = h[:, 4] * self.d_scale
        d += r.normal(0, 1, nb) * (c.get("dist_sigma", 0.0) + c.get("dist_sigma_rel", 0.0) * d)
        h[:, 4] = d
        h[:, 5] = h[:, 5] * self.f_scale + r.normal(0, c.get("floor_sigma", 0.0), nb)
        miss = r.random(nb) < c.get("miss", 0.0)
        h[miss, 0] *= r.uniform(0, 0.3, miss.sum())
        # phantom obstacles. Configs before 16 Dec wrote this as `false:`, which YAML reads as the boolean
        # False, not the string "false", so it was never applied (0 in every v5 run). Configs keep that bool
        # key to stay as trained; `phantom:` is the working name.
        false = r.random(nb) < c.get("phantom", c.get("false", 0.0))
        if false.any():
            h[false, 0] = np.maximum(h[false, 0], r.uniform(0.5, 1.0, false.sum()))
            h[false, 1:4] = r.dirichlet([1, 1, 1], false.sum())
            h[false, 4] = r.uniform(0.2, 2.5, false.sum())
        swap = r.random(nb) < c.get("class_swap", 0.0)
        if swap.any():
            onehot = np.eye(3, dtype=np.float32)[r.integers(0, 3, swap.sum())]
            h[swap, 1:4] = 0.3 * h[swap, 1:4] + 0.7 * onehot
        h[:, 4:6] = np.clip(h[:, 4:6], 0, MAX_DIST)
        return h.ravel()
