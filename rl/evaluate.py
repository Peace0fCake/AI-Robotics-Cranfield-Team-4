"""Evaluate a trained policy on held-out layouts, with the exported ONNX actor (what the robot runs).

    venv\\Scripts\\python -m rl.evaluate --run runs/policy/mlp4
Options: --episodes N  --policy policy_best.onnx|policy.onnx  --gifs 3

Episodes start as in the test (first plaque, any heading except towards the exit) when the config
has env.start. With a curriculum, every episode uses the last level's mix of sheet counts, whatever
level training reached, and the metrics include the success rate per number of sheets.
Two passes over the same layouts (seeds not used in training, a new scene every episode):
  noisy   encoder-error model on, as in training (closer to the robot)
  clean   encoder outputs as they are (sim upper bound)
Writes to <run>/eval/: metrics.json, metrics.txt, trajectories_<mode>.png, rollout_<k>.gif
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rl.ppo import REPO, episode_stats, load_cfg

COL = {"human": (220, 50, 50), "car": (50, 110, 230), "building": (40, 160, 70)}
OUTCOME = {"success": (30, 150, 30), "timeout": (200, 140, 0), "out_of_bounds": (150, 0, 150)}


def top_down(snap, scale=220, pad=0.25, reason=None):
    """Arena from above: floor, boxes, sheets (by class), finish line, path, final footprint."""
    xn, xp, yn, yp = snap["bounds"]
    W, H = int((xp - xn + 2 * pad) * scale), int((yp - yn + 2 * pad) * scale)

    def px(p):
        p = np.atleast_2d(p)
        return [((x - xn + pad) * scale, (yp + pad - y) * scale) for x, y in p[:, :2]]

    im = Image.new("RGB", (W, H), (150, 150, 155))
    d = ImageDraw.Draw(im)
    d.rectangle([*px([xn, yp])[0], *px([xp, yn])[0]], fill=(238, 238, 235))
    d.line(px([[snap["finish_x"], yn], [snap["finish_x"], yp]]), fill=(0, 0, 0), width=4)
    for b in snap["boxes"]:
        d.polygon(px(b), fill=(170, 125, 80), outline=(100, 70, 40))
    for p, c in zip(snap["panes"], snap["pane_cls"]):
        d.polygon(px(p), fill=COL[c], outline=COL[c])
        d.line(px(p[:2]), fill=COL[c], width=4)
    t = snap["traj"]
    if len(t) > 1:
        d.line(px(t[:, :2]), fill=(40, 40, 40), width=2)
    col = OUTCOME.get(reason, (230, 0, 0)) if reason else (40, 40, 40)
    d.polygon(px(snap["robot"]), outline=col, width=2)
    if reason:
        d.text((6, 4), reason, fill=col)
    return im


def run_episode(env, sess, seed, frames=False):
    o, _ = env.reset(seed=seed)
    done, info, shots = False, {}, []
    while not done:
        a = sess.run(["action"], {"obs": o["actor"][None]})[0][0]
        o, r, term, trunc, info = env.step(a)
        done = term or trunc
        if frames:
            cam = Image.fromarray(env.last_rgb).resize((384, 288))
            shots.append((cam, top_down(env.snapshot())))
    return info["episode"], env.snapshot(), shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--policy", default="policy_best.onnx")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--gifs", type=int, default=3)
    a = ap.parse_args()

    import onnxruntime as ort
    from rl.env import ArenaNavEnv

    run = Path(a.run)
    run = run if run.is_absolute() else REPO / run
    cfg = load_cfg(run / "config.yaml")
    pol = run / a.policy
    if not pol.exists():
        pol = run / "policy.onnx"
    sess = ort.InferenceSession(str(pol), providers=["CPUExecutionProvider"])
    n = a.episodes or cfg.get("eval", {}).get("episodes", 200)
    seed0 = cfg.get("eval", {}).get("seed", 12345)
    out = run / "eval"
    out.mkdir(exist_ok=True)

    results = {}
    for mode in ("noisy", "clean"):
        c = copy.deepcopy(cfg)
        c["env"]["episodes_per_scene"] = 1                       # every episode a new held-out scene
        if "start" in c["env"]:                                  # starts as in the test only
            c["env"]["start"] = dict(c["env"]["start"], test_like_prob=1.0)
        if mode == "clean":
            c["env"]["encoder_noise"] = {}
        env = ArenaNavEnv(c, seed=seed0)
        env.set_level(env.n_levels - 1)                          # curriculum: the last level's mix
        eps, snaps = [], []
        for i in range(n):
            e, s, _ = run_episode(env, sess, seed0 + i)
            eps.append(e)
            snaps.append((s, e["reason"]))
            if (i + 1) % 50 == 0:
                print(f"{mode}: {i + 1}/{n} episodes", flush=True)
        st = episode_stats(eps)
        succ = [e["l"] for e in eps if e["success"]]
        st["time_to_finish_s"] = float(np.mean(succ) * cfg["env"]["dt"]) if succ else None
        st["episodes"] = n
        for cl in ("human", "car", "building"):
            g = np.array([e[f"gap_{cl}"] for e in eps])
            g = g[np.isfinite(g)]                                # episodes with a sheet of this class
            st[f"gap_{cl}_below_5cm_share"] = float(np.mean(g < 0.05)) if len(g) else None
        if (c.get("curriculum") or {}).get("enabled"):
            for k in sorted({e["sheets"] for e in eps}):
                g = [e for e in eps if e["sheets"] == k]
                st[f"success_rate_{k}_sheets"] = sum(e["success"] for e in g) / len(g)
        results[mode] = st
        tiles = [top_down(s, scale=110, reason=r) for s, r in snaps[:24]]
        w, h = tiles[0].size
        sheet = Image.new("RGB", (w * 4, h * ((len(tiles) + 3) // 4)), (255, 255, 255))
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % 4) * w, (k // 4) * h))
        sheet.save(out / f"trajectories_{mode}.png")
        if mode == "noisy":
            for k in range(a.gifs):
                _, _, shots = run_episode(env, sess, seed0 + k, frames=True)
                fr = []
                for cam, td in shots:
                    td = td.resize((int(td.width * 288 / td.height), 288))
                    f = Image.new("RGB", (cam.width + td.width, 288))
                    f.paste(cam, (0, 0))
                    f.paste(td, (cam.width, 0))
                    fr.append(f)
                fr[0].save(out / f"rollout_{k}.gif", save_all=True, append_images=fr[1:], duration=100, loop=0)
        env.close()

    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    lines = [f"Policy {pol.name} on {n} held-out layouts (seeds {seed0}+), deterministic actions.", ""]
    keys = sorted(set(results["noisy"]) | set(results["clean"]))
    lines.append(f"{'metric':32s} {'noisy encoder':>14s} {'clean encoder':>14s}")
    for k in keys:
        def f(v):
            return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append(f"{k:32s} {f(results['noisy'].get(k)):>14s} {f(results['clean'].get(k)):>14s}")
    (out / "metrics.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
