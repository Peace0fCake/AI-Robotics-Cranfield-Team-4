"""Evaluate a run's kept snapshots, to choose the policy for the robot by test rather than by best.pt (D-037).

    venv\\Scripts\\python -m rl.eval_snapshots --run runs/policy/v5c2_mlp4
Options: --episodes N (per sheet count, default 40)  --counts 2 3 4 5 6  --last K (default 8)
         --all-levels  --extra best.pt last.pt  --workers N  --clean

Snapshots are <run>/ckpt/step_*.pt; by default the newest K among those at the highest curriculum level
any of them reached (earlier ones trained on fewer sheets). Each is exported to ONNX as the robot runs it
(deterministic actions) and driven on the same held-out layouts: --episodes per sheet count, starts as in
the test, the encoder-error model on (--clean: off). Every snapshot meets the same layouts, so the
comparison is paired: differences come from the policies, not from the draw of layouts.

Writes to <run>/eval_snapshots/: results.csv (one row per snapshot), summary.txt, policy_step_<n>.onnx
for each snapshot, and policy_selected.onnx, the best by mean success over the sheet counts.
"""

import argparse
import copy
import csv
import math
import os
import shutil
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

_env, _sessions = None, {}


def _init(cfg):
    """Worker: one environment for all its jobs (building it is the slow part)."""
    global _env
    from rl.env import ArenaNavEnv
    _env = ArenaNavEnv(cfg, seed=0)
    _env.set_level(_env.n_levels - 1)


def _job(job):
    """Run `seeds` episodes with exactly `k` sheets for one exported policy; returns one dict per episode."""
    import onnxruntime as ort
    path, k, seeds = job
    if path not in _sessions:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        _sessions[path] = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    sess = _sessions[path]
    _env._episode_sheets = lambda: (k, False)       # this sheet count every episode, no easier ones
    out = []
    for seed in seeds:
        o, _ = _env.reset(seed=seed)
        done, info = False, {}
        while not done:
            a = sess.run(["action"], {"obs": o["actor"][None]})[0][0]
            o, _, term, trunc, info = _env.step(a)
            done = term or trunc
        e = info["episode"]
        out.append(dict(path=path, k=k, seed=seed, success=bool(e["success"]), reason=e["reason"], steps=e["l"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--episodes", type=int, default=40, help="per sheet count and snapshot")
    ap.add_argument("--counts", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--last", type=int, default=8, help="newest K snapshots (0 = all)")
    ap.add_argument("--all-levels", action="store_true", help="not only snapshots at the highest level")
    ap.add_argument("--extra", nargs="*", default=[], help="other checkpoints in the run folder, e.g. best.pt last.pt")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--clean", action="store_true", help="encoder outputs as they are (no error model)")
    a = ap.parse_args()

    import torch
    from rl.env import ArenaNavEnv
    from rl.policy import Agent, export_actor
    from rl.ppo import REPO, load_cfg

    run = Path(a.run)
    run = run if run.is_absolute() else REPO / run
    cfg = load_cfg(run / "config.yaml")
    c = copy.deepcopy(cfg)
    c["env"]["episodes_per_scene"] = 1                      # a new held-out scene every episode
    if "start" in c["env"]:
        c["env"]["start"] = dict(c["env"]["start"], test_like_prob=1.0)   # starts as in the test
    if a.clean:
        c["env"]["encoder_noise"] = {}
    out = run / "eval_snapshots"
    out.mkdir(exist_ok=True)

    snaps = []                                              # (label, file, step, level)
    for f in sorted((run / "ckpt").glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1])):
        s = torch.load(f, weights_only=False, map_location="cpu")
        snaps.append((f.stem, f, s["step"], s.get("level", 0)))
    if snaps and not a.all_levels:
        top = max(lv for *_, lv in snaps)
        snaps = [x for x in snaps if x[3] == top]
    if a.last:
        snaps = snaps[-a.last:]
    for name in a.extra:
        s = torch.load(run / name, weights_only=False, map_location="cpu")
        snaps.append((Path(name).stem, run / name, s["step"], s.get("level", 0)))
    if not snaps:
        raise SystemExit(f"no snapshots in {run / 'ckpt'}")

    env = ArenaNavEnv(c, seed=0)                            # only for the observation sizes
    n_actor, n_critic = env.observation_space["actor"].shape[0], env.observation_space["critic"].shape[0]
    env.close()
    onnx = {}
    for label, f, step, level in snaps:
        agent = Agent(cfg, n_actor, n_critic)
        agent.load_state_dict(torch.load(f, weights_only=False, map_location="cpu")["agent"])
        onnx[label] = str(export_actor(agent, n_actor, out / f"policy_{label}.onnx"))

    seed0 = cfg.get("eval", {}).get("seed", 12345)
    seeds = {k: [seed0 + 1000 * k + i for i in range(a.episodes)] for k in a.counts}   # the same for every snapshot
    chunk = max(1, math.ceil(a.episodes / 2))
    jobs = [(onnx[label], k, seeds[k][i:i + chunk]) for label, *_ in snaps for k in a.counts
            for i in range(0, a.episodes, chunk)]
    n_ep = len(snaps) * len(a.counts) * a.episodes
    workers = min(a.workers, len(jobs))
    print(f"{len(snaps)} policies x {len(a.counts)} sheet counts x {a.episodes} episodes = {n_ep} episodes, "
          f"{workers} workers, {'clean' if a.clean else 'noisy'} encoder", flush=True)
    t0, done, eps = time.time(), 0, []
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(c,)) as pool:
        for res in pool.imap_unordered(_job, jobs):
            eps += res
            done += len(res)
            el = time.time() - t0
            print(f"  {done}/{n_ep} episodes, {el / 60:.1f} min, about {el / done * (n_ep - done) / 60:.0f} min left",
                  flush=True)

    rows = []
    for label, f, step, level in snaps:
        mine = [e for e in eps if e["path"] == onnx[label]]
        row = dict(policy=label, step=step, level=level)
        per = []
        for k in a.counts:
            g = [e["success"] for e in mine if e["k"] == k]
            row[f"success_{k}_sheets"] = round(float(np.mean(g)), 3)
            per.append(np.mean(g))
        n = len(mine)
        sr = float(np.mean(per))
        row.update(success_mean=round(sr, 3), success_se=round(math.sqrt(sr * (1 - sr) / n), 3),
                   collision_rate=round(sum(e["reason"].startswith("collision") for e in mine) / n, 3),
                   human_hit_rate=round(sum(e["reason"] == "collision_human" for e in mine) / n, 3),
                   timeout_rate=round(sum(e["reason"] == "timeout" for e in mine) / n, 3),
                   out_of_bounds_rate=round(sum(e["reason"] == "out_of_bounds" for e in mine) / n, 3),
                   steps_mean=round(float(np.mean([e["steps"] for e in mine])), 1))
        rows.append(row)
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    best = max(rows, key=lambda r: r["success_mean"])
    shutil.copyfile(onnx[best["policy"]], out / "policy_selected.onnx")
    head = f"{'policy':16s} {'step':>10s} {'lvl':>3s} " + " ".join(f"{k} sh".rjust(6) for k in a.counts) + \
        f" {'mean':>6s} {'+-se':>5s} {'coll':>5s} {'human':>5s} {'tout':>5s}"
    lines = [f"Snapshots of {run.name}: {a.episodes} held-out layouts per sheet count (the same for every policy), "
             f"test starts, {'clean' if a.clean else 'noisy'} encoder, deterministic actions.", "", head]
    for r in rows:
        lines.append(f"{r['policy']:16s} {r['step']:>10,} {r['level']:>3d} "
                     + " ".join(f"{r[f'success_{k}_sheets']:6.2f}" for k in a.counts)
                     + f" {r['success_mean']:6.3f} {r['success_se']:5.3f} {r['collision_rate']:5.2f} {r['human_hit_rate']:5.2f} {r['timeout_rate']:5.2f}"
                     + ("  <- selected" if r is best else ""))
    lines += ["", f"policy_selected.onnx = {best['policy']} (best mean success over {a.counts} sheets). Snapshots "
              "within about 2 standard errors of it are not clearly worse: prefer more episodes before choosing."]
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
