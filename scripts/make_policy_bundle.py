"""Package a trained policy checkpoint to drive the robot: deploy/pi/run_policy.py with the policy (ONNX),
its observation and action spec, and the encoder it was trained with, in one zip for the car.

  python scripts/make_policy_bundle.py --ckpt runs/policy/final/last.pt
  python scripts/make_policy_bundle.py --ckpt runs/policy/final/ckpt/step_<n>.pt
  python scripts/make_policy_bundle.py --ckpt <checkpoint without its run folder> --config configs/train_policy.yaml

The training config is the run folder's config.yaml (the folder of the checkpoint, or the one above for
ckpt/step_*.pt); --config replaces it. The checkpoint's actor is exported to ONNX as the robot runs it
(deterministic mean action, clipped to [-1, 1]) and checked against PyTorch on random inputs.

Zip contents (one top folder, robot_policy_<run>_<step>):
  run_policy.py, encoder.py, lab_capture.py   from deploy/pi (LF line endings: they run on the Pi)
  POLICY_GUIDE.md                             deploy/pi/POLICY_GUIDE.md
  policy/policy.onnx                          the actor
  policy/policy_spec.json                     observation layout, action scaling, sonar aiming, sources
  policy/config.yaml                          the training config, for the record
  models/<encoder>/                           encoder_heads.onnx + encoder_meta.json
"""

import argparse
import json
import math
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PI = REPO / "deploy" / "pi"
CODE = ["run_policy.py", "encoder.py", "lab_capture.py"]


def find_config(ckpt, override):
    if override:
        p = Path(override)
        return p if p.is_absolute() else REPO / p
    for d in (ckpt.parent, ckpt.parent.parent):
        if (d / "config.yaml").exists():
            return d / "config.yaml"
    raise SystemExit(f"no config.yaml next to {ckpt} (or one folder up): copy the run's config.yaml there, "
                     "or give --config")


def build_spec(cfg, arena, run, ckpt, state, enc_dir):
    from rl.obs import frame_layout, frame_size, frames_back
    oc, ec = cfg["obs"], cfg["env"]
    rc, ar, uc = ec["robot"], arena["robot"], ec["ultrasonic"]
    us = ar["ultrasonic"]
    return dict(
        format=1,
        policy=dict(run=run, checkpoint=ckpt.name, step=int(state.get("step", 0)), level=state.get("level"),
                    arch=cfg["policy"].get("arch", "mlp"), hidden=cfg["policy"].get("hidden")),
        encoder=dict(name=enc_dir.name),
        obs=dict(frame_layout=frame_layout(oc), frame_size=frame_size(oc), stack=len(frames_back(oc)),
                 frames_back=frames_back(oc),
                 order="oldest frame first, frames_back[i] control steps before the current one; "
                       "at the start the first frame repeated", n_bins=int(oc["n_bins"]),
                 max_dist_m=float(oc["max_dist"]), heading=oc.get("heading", "dead_reckoning"),
                 ultrasonic=oc.get("ultrasonic", "sensor"),
                 head="encoder head_obs per bin [P, P_human, P_car, P_building, dist_m / max_dist, "
                      "floor_m / max_dist], distances clipped to [0, 1]",
                 ultra="[min(d, max_range) / max_range, 1] or [1, 0] when there is no valid reading",
                 heading_note="since_start: 0 at the start, then the integral of v_cmd * tan(steer_cmd) / "
                              "wheelbase (rad, + = left), as [cos, sin]"),
        action=dict(max_steer_deg=math.degrees(math.atan(ar["wheelbase"] / ar["min_turn_radius"])),
                    power_max=rc["power_max"], power_min=rc["power_min"], speed_at_power=rc["speed_at_power"],
                    speed_mode=rc.get("speed_mode", "continuous"),
                    three_state=rc.get("three_state") if rc.get("speed_mode") == "three_state" else None,
                    control_period_s=ec["dt"], max_steps=ec.get("max_steps"), wheelbase_m=ar["wheelbase"],
                    steer_rate_deg_s=rc.get("steer_rate_deg_s", 300), speed_tau_s=rc.get("speed_tau", 0.15),
                    note="steer round(a0 * max_steer_deg) deg (+ = left); continuous: power round(a1 * power_max) %, "
                         "the car does not move under power_min; three_state: a1 >= threshold forward (power from "
                         "forward_power[0] straight to [1] at full lock), <= -threshold reverse_power back, else 0, "
                         "at about `speed` m/s either way"),
        sonar=dict(yaw_follows_steering=us.get("yaw_follows_steering", False), yaw_gain=us.get("yaw_gain", 1.0),
                   yaw_step_deg=us.get("yaw_step_deg", 15), yaw_max_deg=us.get("yaw_max_deg", 30),
                   yaw_min_interval_s=us.get("yaw_min_interval_s", 0.25), ping_hz=uc.get("ping_hz", 10),
                   guard_cm=uc.get("guard_cm"), min_range_m=uc.get("min_range", 0.02), max_range_m=uc["max_range"],
                   max_age_s=0.5),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="runs/policy/final/last.pt")
    ap.add_argument("--config", help="training config (default: the run folder's config.yaml)")
    ap.add_argument("--run", help="run name for the zip (default: the run folder's name)")
    ap.add_argument("--out", help="zip path (default: dist/robot_policy_<run>_<step>.zip)")
    a = ap.parse_args()

    import torch
    from rl.policy import Agent, export_actor
    from rl.ppo import load_cfg
    from sim.arena import load_config

    ckpt = Path(a.ckpt)
    ckpt = ckpt if ckpt.is_absolute() else REPO / ckpt
    if not ckpt.exists():
        raise SystemExit(f"{ckpt} not found")
    cfg_path = find_config(ckpt, a.config)
    run_dir = ckpt.parent.parent if ckpt.parent.name == "ckpt" else ckpt.parent
    run = a.run or run_dir.name
    cfg = load_cfg(cfg_path)
    enc_dir = Path(cfg["encoder"])
    enc_dir = enc_dir if enc_dir.is_absolute() else REPO / enc_dir
    onnx_enc, meta_enc = enc_dir / "encoder_heads.onnx", enc_dir / "encoder_meta.json"
    if not (onnx_enc.exists() and meta_enc.exists()):
        raise SystemExit(f"encoder {enc_dir}: no encoder_heads.onnx + encoder_meta.json")
    arena = load_config(cfg.get("arena_config", "configs/arena.yaml"))

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = state["agent"] if "agent" in state else state
    oc = cfg["obs"]
    from rl.obs import frame_size
    n_actor = frame_size(oc) * int(oc.get("stack", 1))
    n_critic = sd["critic.0.weight"].shape[1]
    if cfg["policy"].get("arch", "mlp") == "mlp" and sd["actor.net.0.weight"].shape[1] != n_actor:
        raise SystemExit(f"the checkpoint's actor takes {sd['actor.net.0.weight'].shape[1]} inputs, the config "
                         f"gives {n_actor} ({oc.get('stack')} x {frame_size(oc)}): wrong config for this checkpoint")
    agent = Agent(cfg, n_actor, n_critic)
    agent.load_state_dict(sd)
    agent.eval()

    spec = build_spec(cfg, arena, run, ckpt, state, enc_dir)
    step = spec["policy"]["step"]
    top = f"robot_policy_{run}_{step // 1000}k"
    out = Path(a.out) if a.out else REPO / "dist" / f"{top}.zip"
    out = out if out.is_absolute() else REPO / out
    out.parent.mkdir(parents=True, exist_ok=True)

    tmp = Path(tempfile.mkdtemp())
    try:
        onnx_path = export_actor(agent, n_actor, tmp / "policy.onnx")
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        x = np.random.default_rng(0).random((256, n_actor), dtype=np.float32)
        with torch.no_grad():
            ref = agent.actor(torch.from_numpy(x)).clamp(-1, 1).numpy()
        got = sess.run(["action"], {"obs": x})[0]
        err = float(np.abs(got - ref).max())
        if err > 1e-4:
            raise SystemExit(f"ONNX export differs from PyTorch by {err:.2e}")
        print(f"policy {run} {ckpt.name}: step {step:,}, level {spec['policy']['level']}, "
              f"{n_actor} inputs ({oc.get('stack')} x {frame_size(oc)}), ONNX matches PyTorch (max diff {err:.1e})")

        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            def put(name, data, exe=False):
                info = zipfile.ZipInfo(f"{top}/{name}", date_time=(2026, 12, 15, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (0o755 if exe else 0o644) << 16
                z.writestr(info, data)

            def text(name, s, exe=False):
                put(name, s.replace("\r\n", "\n").encode("utf-8"), exe)

            for f in CODE:
                text(f, (PI / f).read_text(encoding="utf-8"), exe=f in ("run_policy.py", "lab_capture.py"))
            text("POLICY_GUIDE.md", (PI / "POLICY_GUIDE.md").read_text(encoding="utf-8"))
            put("policy/policy.onnx", onnx_path.read_bytes())
            text("policy/policy_spec.json", json.dumps(spec, indent=2))
            text("policy/config.yaml", yaml.safe_dump(cfg, sort_keys=False))
            md = json.loads(meta_enc.read_text(encoding="utf-8"))
            md.pop("data_dir", None)                         # local path on the training PC
            text(f"models/{enc_dir.name}/encoder_meta.json", json.dumps(md, indent=2))
            put(f"models/{enc_dir.name}/encoder_heads.onnx", onnx_enc.read_bytes())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"encoder {enc_dir.name}: {md['n_bins']} bins; heading {spec['obs']['heading']}; "
          f"steer x {spec['action']['max_steer_deg']:.1f} deg, power x {spec['action']['power_max']} %")
    print(f"{out.relative_to(REPO) if out.is_relative_to(REPO) else out}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
