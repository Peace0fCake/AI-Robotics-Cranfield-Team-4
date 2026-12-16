"""PPO training (clipped objective, GAE, asymmetric critic), single file in the CleanRL style.

    venv\\Scripts\\python -m rl.ppo --config configs/train_policy.yaml
Options: --out-dir DIR  --steps N (total env steps)  --envs N  --fresh
         --resume-from FILE (continue from a kept snapshot, e.g. <run>/ckpt/step_1500000.pt)

Writes to the run folder: last.pt (resume point, every update), best.pt and policy_best.onnx
(best success rate over the last 100 training episodes; with a curriculum, the highest level
reached, then the best success rate at that level; only scored once the window is full, D-037),
policy.onnx (final), obs_spec.json, config.yaml, log.csv and TensorBoard logs in tb/.
best.pt is a training-time guess: rl/eval_snapshots.py picks the policy for the robot by test.
Kept snapshots in ckpt/: step_<n>.pt every ppo.snapshot_every steps, and the starting point of
every resume (settings may have changed since).
With `episode_log:` in the config (D-040): the last `failed` (default 100) failed and `success` (20) successful
training episodes, each with its layout and path, in episodes_latest.json.gz (every `every_updates` updates) and,
with each snapshot, ckpt/episodes_step_<n>.json.gz. Drawn by scripts/plot_episodes.py.
--resume-from with a checkpoint of ANOTHER run folder starts a new run at that step: its own log.csv,
TensorBoard curves (starting at that step) and best.pt; the other run is not touched.
--resume-from with this run's own ckpt/ starts a branch: the abandoned branch's later snapshots,
its last.pt / best.pt / policy_best.onnx and its full log.csv go to ckpt/before_resume_<n>/, its
curves after that step are dropped from log.csv and hidden in TensorBoard.
Either way, asking for the same --resume-from again (e.g. Run all after a disconnect) resumes from
last.pt instead of starting over.

Curriculum (`curriculum:` in the config, D-032): training starts at level 0 and moves up one level
when the success rate over the last `window` episodes at the current level (not counting the easier
mixed-in ones) reaches `promote_success` (one number, or a list with one per level, the last entry
also for higher levels), or after `max_steps_per_level` steps at a level (null = no limit). It never
moves down. The level and its recent episodes are kept in last.pt, so a resume does not refill the window.
Success per number of sheets (all episodes, easier ones included, last `curriculum.track_window` per
count) is logged as by_sheets/success_<k>_sheets, to see whether earlier skills are kept.

Learning rate (ppo.lr_schedule): constant | linear (decay to 0) | kl_adaptive (D-036): after each update,
divided by 1.5 if the update was cut short by target_kl (or its KL passed 2 x lr_kl_target), multiplied
by 1.5 if it ran every epoch and its KL stayed under lr_kl_target / 2; kept within [lr_min, lr_max] and
saved in the checkpoint. Without lr_schedule, anneal_lr picks linear (true) or constant (false).
The KL of an epoch (for target_kl, kl_adaptive and the log) is the last minibatch's, or with
ppo.kl_mean: true the mean over the epoch's minibatches (less noisy, D-037).

Files dropped into the run folder (e.g. uploaded on Drive) while it trains:
  PROMOTE*  move up one curriculum level at the next update (the file is then deleted)
  STOP*     end training after the next update, as if it had finished (evaluation then runs)
"""

import argparse
import csv
import gzip
import json
import shutil
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent


def _merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


# <run>/overrides.yaml (D-042; written by the settings cell of the Colab notebooks): values on top of the config.
# Read at every start; while training, re-read when it changes, and the LIVE values apply from the next update.
LIVE = {"ppo": {"lr", "target_kl", "clip", "epochs", "ent_coef", "vf_coef", "max_grad_norm", "total_steps",
                "snapshot_every"},
        "policy": {"min_action_std"},
        "curriculum": {"promote_success", "max_steps_per_level"}}
AT_START = ("env", "reward", "episode_log")      # the env workers get their settings when they start


def read_overrides(path):
    """overrides.yaml as a dict ({} if missing or unreadable), keeping only the sections and keys allowed
    above (anything else, e.g. obs or the network size, would not match the checkpoint)."""
    try:
        ov = yaml.safe_load(Path(path).read_text()) or {}
    except (OSError, yaml.YAMLError) as e:
        print(f"{path}: not read ({e.__class__.__name__}), ignored", flush=True)
        return {}
    keep, dropped = {}, []
    for sec, v in ov.items():
        if not isinstance(v, dict):
            dropped.append(sec)
        elif sec in AT_START:
            keep[sec] = v
        elif sec in LIVE:
            keep[sec] = {k: x for k, x in v.items() if k in LIVE[sec]}
            dropped += [f"{sec}.{k}" for k in v if k not in LIVE[sec]]
        else:
            dropped.append(sec)
    if dropped:
        print(f"{path}: ignored (not changeable in a run): {', '.join(dropped)}", flush=True)
    return keep


def load_cfg(path):
    """YAML config; `base: other.yaml` inherits everything from another config first."""
    p = Path(path)
    p = p if p.is_absolute() else REPO / p
    cfg = yaml.safe_load(open(p))
    if cfg.get("base"):
        cfg = _merge(load_cfg(cfg["base"]), {k: v for k, v in cfg.items() if k != "base"})
    if "encoder" in cfg:
        from rl.obs import apply_encoder_meta
        apply_encoder_meta(cfg, REPO)                 # obs.n_bins / max_dist from the encoder in use
    return cfg


def episode_stats(eps):
    """Summary of finished training episodes (dicts from info['episode'])."""
    if not eps:
        return {}
    reasons = [e["reason"] for e in eps]
    n = len(eps)
    out = dict(return_mean=float(np.mean([e["r"] for e in eps])), length_mean=float(np.mean([e["l"] for e in eps])),
               success_rate=reasons.count("success") / n, out_of_bounds_rate=reasons.count("out_of_bounds") / n,
               timeout_rate=reasons.count("timeout") / n,
               collision_rate=sum(r.startswith("collision") for r in reasons) / n)
    for k in ("human", "car", "building", "box"):
        out[f"hit_{k}_rate"] = reasons.count(f"collision_{k}") / n
    test = [e for e in eps if e.get("start") == "test"]       # starts as in the test (first plaque, any heading)
    if test:
        out["success_rate_test_start"] = sum(e["success"] for e in test) / len(test)
    if all("sheets" in e for e in eps):
        out["sheets_mean"] = float(np.mean([e["sheets"] for e in eps]))
    for c in ("human", "car", "building"):
        g = [e[f"gap_{c}"] for e in eps if np.isfinite(e.get(f"gap_{c}", np.nan))]
        if g:
            out[f"min_gap_{c}_m"] = float(np.mean(g))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_policy.yaml")
    ap.add_argument("--out-dir")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--envs", type=int)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--resume-from", help="a checkpoint to continue from instead of last.pt")
    a = ap.parse_args()

    cfg = load_cfg(a.config)
    out = Path(a.out_dir or cfg["out_dir"])
    out = out if out.is_absolute() else REPO / out
    out.mkdir(parents=True, exist_ok=True)
    ov_path = out / "overrides.yaml"
    ov_mtime = ov_path.stat().st_mtime if ov_path.exists() else None
    if ov_mtime is not None:
        ov = read_overrides(ov_path)
        if ov:
            cfg = _merge(cfg, ov)
            print(f"overrides.yaml: {json.dumps(ov)}", flush=True)
    pc = cfg["ppo"]
    if a.steps:
        pc["total_steps"] = a.steps
    if a.envs:
        pc["num_envs"] = a.envs
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    from torch.utils.tensorboard import SummaryWriter
    from rl.obs import write_spec
    from rl.policy import Agent, export_actor, n_params
    from rl.vec_env import SubprocVecEnv
    from sim.arena import load_config

    torch.set_num_threads(pc.get("torch_threads", 2))
    torch.manual_seed(cfg.get("seed", 0))
    N, T = pc["num_envs"], pc["n_steps"]
    print(f"starting {N} environments...", flush=True)
    envs = SubprocVecEnv(cfg, N, seed=cfg.get("seed", 0))
    n_actor = envs.observation_space["actor"].shape[0]
    n_critic = envs.observation_space["critic"].shape[0]
    agent = Agent(cfg, n_actor, n_critic)
    opt = torch.optim.Adam(agent.parameters(), lr=pc["lr"], eps=1e-5)
    write_spec(out / "obs_spec.json", cfg["obs"], cfg["env"], load_config(cfg.get("arena_config", "configs/arena.yaml")))
    print(f"actor {cfg['policy'].get('arch', 'mlp')}: {n_params(agent.actor):,} params, obs {n_actor}; "
          f"critic: {n_params(agent.critic):,} params, obs {n_critic if agent.privileged else n_actor}", flush=True)

    cur = cfg.get("curriculum") or {}
    use_cur = bool(cur.get("enabled"))
    last_level = len(cur["levels"]) - 1 if use_cur else 0
    ps = cur.get("promote_success", 1.0)

    def threshold(lv):                              # promote_success: one number, or one per level
        return float(ps[min(lv, len(ps) - 1)] if isinstance(ps, (list, tuple)) else ps)

    step, update, best, level = 0, 0, -1.0, 0      # best: success rate (curriculum: level + success rate)
    restored = {}                                   # the checkpoint resumed from (recent episodes etc.)
    level_start = 0                                 # step at which the current curriculum level began
    ckpt = out / "last.pt"
    snaps = out / "ckpt"                            # kept snapshots
    if a.resume_from and ckpt.exists() and not a.fresh:   # asked again (e.g. Run all after a disconnect):
        try:                                              # do not throw away what was trained since
            prev = torch.load(ckpt, weights_only=False)
        except Exception as e:                            # e.g. cut off mid-write when the runtime was deleted
            print(f"last.pt unreadable ({e.__class__.__name__}), branching from {a.resume_from}", flush=True)
            prev = {}
        if prev.get("branched_from") == Path(a.resume_from).name:
            print(f"--resume-from {a.resume_from}: this run already continued from it (last.pt is at step "
                  f"{prev['step']:,}), so it resumes from last.pt", flush=True)
            a.resume_from = None
    src = Path(a.resume_from) if a.resume_from else (ckpt if ckpt.exists() and not a.fresh else None)
    branch = None                                   # the snapshot this run continued from, if any
    new_run = False                                 # started from another run folder's checkpoint
    if src is not None:
        src = src if src.is_absolute() else REPO / src
        s = restored = torch.load(src, weights_only=False)
        agent.load_state_dict(s["agent"])
        opt.load_state_dict(s["opt"])
        agent.keep_min_std()
        step, update, best, level = s["step"], s["update"], s.get("best", -1.0), s.get("level", 0)
        level_start = s.get("level_start", step)    # older checkpoints: count from the resume
        branch = src.name if a.resume_from else s.get("branched_from")
        new_run = bool(a.resume_from) and out.resolve() not in src.resolve().parents
        if new_run:                       # its best.pt and curves start here; the other run is left as it is
            best = -1.0
            print(f"new run in {out}, starting from {src} at step {step:,}", flush=True)
        else:
            print(f"resumed from {src} at step {step:,}", flush=True)
        snaps.mkdir(exist_ok=True)
        if not (snaps / f"step_{step}.pt").exists():          # keep the starting point
            shutil.copyfile(src, snaps / f"step_{step}.pt")
        if a.resume_from and not new_run:   # a branch: what the abandoned one left goes to ckpt/before_resume_<n>/
            old = snaps / f"before_resume_{step}"
            old.mkdir(exist_ok=True)
            for f in snaps.glob("step_*.pt"):                 # its later snapshots (names would clash)
                if int(f.stem.split("_")[1]) > step:
                    shutil.move(str(f), str(old / f.name))
            for f in ("last.pt", "best.pt", "policy_best.onnx"):   # last.pt: its newest state, a fallback
                if (out / f).exists():
                    shutil.copyfile(out / f, old / f)
            log_path = out / "log.csv"
            if log_path.exists():                             # its curves: kept there, dropped from the run
                rows = log_path.read_text().splitlines(keepends=True)
                (old / "log.csv").write_text("".join(rows))
                log_path.write_text("".join(rows[:1] + [r for r in rows[1:] if r.strip() and int(r.split(",")[1]) <= step]))
    if use_cur:
        level = min(level, last_level)
        envs.set_level(level)
        gate_txt = f", moves up at {threshold(level):.2f} over {cur.get('window', 100)} episodes" if level < last_level else ""
        print(f"curriculum: level {level} of {last_level} ({cur['levels'][level]} sheets){gate_txt}", flush=True)
    writer = SummaryWriter(out / "tb", purge_step=step + 1 if a.resume_from and not new_run else None)
    if src is not None:
        writer.add_text("run/notes", f"{'started from ' + str(src.relative_to(src.parents[2])) if new_run else 'resumed from ' + src.name}"
                                     f" at step {step}", step)
    log_f = open(out / "log.csv", "a", newline="")
    log = None

    batch = N * T
    n_updates = int(pc["total_steps"] // batch)
    gamma, lam = pc["gamma"], pc["gae_lambda"]
    obs_a = torch.zeros(T, N, n_actor)
    obs_c = torch.zeros(T, N, n_critic)
    acts = torch.zeros(T, N, 2)
    logps = torch.zeros(T, N)
    rews = torch.zeros(T, N)
    dones = torch.zeros(T, N)
    vals = torch.zeros(T, N)
    eps = deque(maxlen=100)
    at_level = deque(maxlen=cur.get("window", 100))   # curriculum: episodes at the current level only
    by_sheets = {}                                    # sheet count -> recent successes (all episodes)
    track_n = cur.get("track_window", 100)
    if restored.get("level", 0) == level:            # recent episodes kept in the checkpoint (D-037; older ones: none)
        at_level.extend(restored.get("at_level", []))
        eps.extend(restored.get("recent_eps", []))
        for k, v in restored.get("by_sheets", {}).items():
            by_sheets[int(k)] = deque(v, maxlen=track_n)
        if restored.get("at_level"):
            print(f"curriculum window restored: {len(at_level)} episodes at level {level}", flush=True)
    elog = cfg.get("episode_log") or {}               # recent failed / successful episodes, drawable (D-040)
    log_fail, log_ok = deque(maxlen=elog.get("failed", 100)), deque(maxlen=elog.get("success", 20))

    def save_episodes(path):
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(dict(run=out.name, step=step, update=update, level=level,
                           failed=list(log_fail), success=list(log_ok)), f)

    sched = pc.get("lr_schedule") or ("linear" if pc.get("anneal_lr", True) else "constant")
    if sched not in ("constant", "linear", "kl_adaptive"):
        raise ValueError(f"ppo.lr_schedule: {sched}")

    o = envs.reset(seed=cfg.get("seed", 0) + update)
    t_start = time.time()
    try:
        while update < n_updates:
            ov_m = ov_path.stat().st_mtime if ov_path.exists() else None
            if ov_m != ov_mtime:                      # overrides.yaml changed (D-042); own names: the loop's
                ov_mtime = ov_m                       # variables (vals, v, k ...) must not be overwritten
                ov, changed, later = read_overrides(ov_path) if ov_m is not None else {}, [], []
                for ov_sec, ov_vals in ov.items():
                    ov_tgt = cfg.setdefault(ov_sec, {})
                    for ov_k, ov_v in ov_vals.items():
                        if ov_tgt.get(ov_k) == ov_v:
                            continue
                        if ov_sec in LIVE:
                            changed.append(f"{ov_sec}.{ov_k} {ov_tgt.get(ov_k)} -> {ov_v}")
                            ov_tgt[ov_k] = ov_v
                        else:
                            later.append(f"{ov_sec}.{ov_k}")
                if changed:
                    if "lr" in ov.get("ppo", {}) and sched == "kl_adaptive":
                        for ov_g in opt.param_groups:   # the adaptive rate goes on from the new value
                            ov_g["lr"] = pc["lr"]
                    if "min_action_std" in ov.get("policy", {}):
                        agent.min_log_std = float(np.log(cfg["policy"]["min_action_std"]))
                        agent.keep_min_std()
                    ps = cur.get("promote_success", 1.0)
                    n_updates = int(pc["total_steps"] // batch)
                    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
                    writer.add_text("run/overrides", "; ".join(changed), step)
                    print(f"overrides.yaml: {'; '.join(changed)} (from update {update + 1})", flush=True)
                if later:
                    print(f"overrides.yaml: {', '.join(later)} apply at the next start (Run all again)", flush=True)
            frac = 1.0 - update / n_updates
            if sched != "kl_adaptive":                # kl_adaptive: set after each update, kept in the checkpoint
                for g in opt.param_groups:
                    g["lr"] = pc["lr"] * (frac if sched == "linear" else 1.0)
            t0 = time.time()
            new_eps = []
            for t in range(T):
                oa, oc = torch.from_numpy(o["actor"]), torch.from_numpy(o["critic"])
                obs_a[t], obs_c[t] = oa, oc
                with torch.no_grad():
                    act, logp, _, v = agent.act(dict(actor=oa, critic=oc))
                acts[t], logps[t], vals[t] = act, logp, v
                o, r, term, trunc, infos = envs.step(act.numpy())
                r = torch.from_numpy(r)
                for i, info in enumerate(infos):
                    if trunc[i] and not term[i]:                     # timeout: bootstrap from the final state
                        fc = torch.from_numpy(info["final_critic"])[None]
                        with torch.no_grad():
                            r[i] += gamma * agent.value(dict(actor=fc[:, :n_actor], critic=fc))[0]
                    if "episode" in info:
                        new_eps.append(info["episode"])
                    if "episode_snap" in info:
                        e = dict(info["episode"], step=step + (t + 1) * N, snap=info["episode_snap"])
                        (log_ok if e["success"] else log_fail).append(e)
                rews[t] = r
                dones[t] = torch.from_numpy((term | trunc).astype(np.float32))
            step += batch
            eps.extend(new_eps)
            if use_cur:     # episodes that began before a level change still report their old level
                at_level.extend(e for e in new_eps if e.get("level") == level and not e.get("easier"))
            t_roll = time.time() - t0

            with torch.no_grad():
                nv = agent.value(dict(actor=torch.from_numpy(o["actor"]), critic=torch.from_numpy(o["critic"])))
                adv = torch.zeros(T, N)
                last = torch.zeros(N)
                for t in reversed(range(T)):
                    nxt = nv if t == T - 1 else vals[t + 1]
                    nonterm = 1.0 - dones[t]
                    delta = rews[t] + gamma * nxt * nonterm - vals[t]
                    last = delta + gamma * lam * nonterm * last
                    adv[t] = last
                ret = adv + vals

            b_a, b_c = obs_a.reshape(batch, -1), obs_c.reshape(batch, -1)
            b_act, b_logp, b_adv, b_ret, b_val = acts.reshape(batch, 2), logps.reshape(-1), adv.reshape(-1), \
                ret.reshape(-1), vals.reshape(-1)
            mb = batch // pc["minibatches"]
            clipfracs, kl, cut_short = [], 0.0, False
            for epoch in range(pc["epochs"]):
                perm = torch.randperm(batch)
                kls = []
                for s in range(0, batch, mb):
                    idx = perm[s:s + mb]
                    _, lp, ent, v = agent.act(dict(actor=b_a[idx], critic=b_c[idx]), b_act[idx])
                    ratio = (lp - b_logp[idx]).exp()
                    with torch.no_grad():
                        kls.append(float(((ratio - 1) - (lp - b_logp[idx])).mean()))
                        clipfracs.append(float(((ratio - 1).abs() > pc["clip"]).float().mean()))
                    A = b_adv[idx]
                    A = (A - A.mean()) / (A.std() + 1e-8)
                    pg = torch.max(-A * ratio, -A * ratio.clamp(1 - pc["clip"], 1 + pc["clip"])).mean()
                    vl = 0.5 * ((v - b_ret[idx]) ** 2).mean()
                    loss = pg + pc["vf_coef"] * vl - pc["ent_coef"] * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), pc["max_grad_norm"])
                    opt.step()
                    agent.keep_min_std()
                kl = float(np.mean(kls)) if pc.get("kl_mean") else kls[-1]   # this epoch's KL (D-037)
                if pc.get("target_kl") and kl > pc["target_kl"]:
                    cut_short = True
                    break
            update += 1

            y, p = b_ret.numpy(), b_val.numpy()
            ev = float(1 - np.var(y - p) / (np.var(y) + 1e-8))
            sps = batch / (time.time() - t0)
            row = dict(update=update, step=step, sps=round(sps), rollout_s=round(t_roll, 1),
                       update_s=round(time.time() - t0 - t_roll, 1), policy_loss=pg.item(), value_loss=vl.item(),
                       entropy=ent.mean().item(), approx_kl=kl, clipfrac=float(np.mean(clipfracs)), explained_var=ev,
                       action_std=agent.log_std.exp().mean().item(), lr=opt.param_groups[0]["lr"],
                       episodes=len(new_eps), **episode_stats(list(eps)))
            ep_keys = set(episode_stats(list(eps)))
            level_sr = float(np.mean([e["success"] for e in at_level])) if at_level else float("nan")
            if use_cur:
                row.update(level=level, level_success_rate=level_sr, level_episodes=len(at_level),
                           level_promote_success=threshold(level) if level < last_level else float("nan"))
            for e in new_eps:
                if "sheets" in e:
                    by_sheets.setdefault(e["sheets"], deque(maxlen=track_n)).append(float(e["success"]))
            for k in {e["sheets"] for e in new_eps if "sheets" in e}:   # only counts with new episodes
                if len(by_sheets[k]) >= cur.get("track_min", 20):
                    row[f"success_{k}_sheets"] = float(np.mean(by_sheets[k]))
            for k, v in row.items():
                if k not in ("update", "step"):
                    group = "curriculum" if k.startswith("level") else "by_sheets" if k.endswith("_sheets") \
                        else "episode" if k in ep_keys else "train"
                    writer.add_scalar(f"{group}/{k}", v, step)
            if sched == "kl_adaptive":                # next update's rate, from how far this one moved the policy
                lr, tgt = opt.param_groups[0]["lr"], pc.get("lr_kl_target", 0.015)
                if cut_short or kl > 2 * tgt:
                    lr = max(lr / 1.5, pc.get("lr_min", 1e-5))
                elif kl < tgt / 2:
                    lr = min(lr * 1.5, pc.get("lr_max", 1e-3))
                for g in opt.param_groups:
                    g["lr"] = lr
            if log is None:
                fields = ["update", "step", "sps", "rollout_s", "update_s", "return_mean", "length_mean", "success_rate",
                          "success_rate_test_start", "collision_rate",
                          "hit_human_rate", "hit_car_rate", "hit_building_rate", "hit_box_rate", "out_of_bounds_rate",
                          "timeout_rate", "min_gap_human_m", "min_gap_car_m", "min_gap_building_m", "policy_loss",
                          "value_loss", "entropy", "approx_kl", "clipfrac", "explained_var", "action_std", "lr",
                          "episodes", "sheets_mean", "level", "level_success_rate", "level_episodes",
                          "level_promote_success"]
                if use_cur:
                    fields += [f"success_{k}_sheets" for k in sorted(set(cur["levels"]) | set(cur.get("final_counts", [])))]
                if log_f.tell() > 0:                  # resumed: keep the columns this log already has
                    with open(out / "log.csv") as f0:
                        head = f0.readline().strip().split(",")
                    if head and head[0] == "update":
                        fields = head
                log = csv.DictWriter(log_f, fieldnames=fields, extrasaction="ignore")
                if log_f.tell() == 0:
                    log.writeheader()
            log.writerow(row)
            log_f.flush()
            sr = row.get("success_rate", float("nan"))
            el = time.time() - t_start
            lv = f"  level {level} ({len(at_level)} eps, success {level_sr:.2f})" if use_cur else ""
            ks = [k for k in sorted(by_sheets) if len(by_sheets[k]) >= cur.get("track_min", 20)]
            if ks:                                    # success per number of sheets, last track_window episodes each
                lv += "  by sheets " + " ".join(f"{k}:{np.mean(by_sheets[k]):.2f}" for k in ks)
            if "success_rate_test_start" in row:
                lv += f"  test starts {row['success_rate_test_start']:.2f}"
            print(f"update {update}/{n_updates}  step {step:,}  {sps:.0f} steps/s  return {row.get('return_mean', 0):.1f}"
                  f"  success {sr:.2f}  collision {row.get('collision_rate', 0):.2f}"
                  f"  out {row.get('out_of_bounds_rate', 0):.2f}  timeout {row.get('timeout_rate', 0):.2f}{lv}"
                  f"  [rollout {row['rollout_s']}s, update {row['update_s']}s, {el / 60:.1f} min]", flush=True)

            # best so far: success rate; with a curriculum, a higher level first, then success at that level.
            # Only with a full window (D-037): 50 episodes let a fresh promotion or a lucky start overwrite it
            score, enough = (level + level_sr, len(at_level) == at_level.maxlen) if use_cur \
                else (sr, len(eps) == eps.maxlen)
            if enough and score > best:
                best = score
                torch.save(dict(agent=agent.state_dict(), opt=opt.state_dict(), step=step, update=update, best=best,
                                level=level, level_start=level_start, branched_from=branch), out / "best.pt")
                export_actor(agent, n_actor, out / "policy_best.onnx")
            # move up: the success gate, or (max_steps_per_level) after that many steps at one level
            gate = use_cur and level < last_level and len(at_level) == at_level.maxlen \
                and level_sr >= threshold(level)
            valve = use_cur and level < last_level and bool(cur.get("max_steps_per_level")) \
                and step - level_start >= cur["max_steps_per_level"]
            promote_file = next(out.glob("PROMOTE*"), None)   # by hand, e.g. uploaded on Drive
            if promote_file is not None:
                promote_file.unlink(missing_ok=True)
            manual = use_cur and level < last_level and promote_file is not None
            if gate or valve or manual:
                level += 1
                level_start = step
                envs.set_level(level)
                at_level.clear()
                why = f"success gate {threshold(level - 1):.2f}" if gate \
                    else f"{cur['max_steps_per_level']:,} steps at the level" if valve else f"{promote_file.name} file"
                nxt = f"; next gate {threshold(level):.2f}" if level < last_level else ""
                print(f"curriculum: level {level} of {last_level} ({cur['levels'][level]} sheets) "
                      f"from step {step:,} ({why}{nxt})", flush=True)
                writer.add_text("curriculum", f"level {level} from step {step} ({why})", step)
            state = dict(agent=agent.state_dict(), opt=opt.state_dict(), step=step, update=update, best=best,
                         level=level, level_start=level_start, branched_from=branch,
                         at_level=list(at_level), recent_eps=list(eps),          # so a resume keeps the window
                         by_sheets={k: list(v) for k, v in by_sheets.items()})
            torch.save(state, ckpt)
            every = pc.get("snapshot_every")
            if every and step // every > (step - batch) // every:
                snaps.mkdir(exist_ok=True)
                torch.save(state, snaps / f"step_{step}.pt")
                if elog:                                 # the episodes that led up to this snapshot
                    save_episodes(snaps / f"episodes_step_{step}.json.gz")
            if elog and update % elog.get("every_updates", 20) == 0:
                save_episodes(out / "episodes_latest.json.gz")
            stop_file = next(out.glob("STOP*"), None)
            if stop_file is not None:
                stop_file.unlink(missing_ok=True)
                print(f"{stop_file.name} file found: training ends at step {step:,}", flush=True)
                break
    finally:
        envs.close()
        writer.close()
        log_f.close()
    if elog:
        save_episodes(out / "episodes_latest.json.gz")
    export_actor(agent, n_actor, out / "policy.onnx")
    if use_cur:
        print(f"done: {out}  (reached level {level} of {last_level}; best.pt score {best:.2f} = level + success rate)",
              flush=True)
    else:
        print(f"done: {out}  (best training success rate {best:.2f})", flush=True)


if __name__ == "__main__":
    main()
