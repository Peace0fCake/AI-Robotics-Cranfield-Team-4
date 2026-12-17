"""Deep Q-learning (double DQN, dueling head, n-step returns) on rl/nav/car_env.py.

    python3 -m rl.nav.train_dqn --steps 3000000 --out rl/nav/runs/dqn1

Many simulators run in worker processes in lock-step; the learner (PyTorch, CPU) trains a small MLP.
Every --eval-every env steps the greedy policy is evaluated on fixed held-out seeds (never used for
training) and the best checkpoint is kept. The final policy is exported as plain numpy weights
(policy.npz) so the Raspberry Pi needs no PyTorch (rl/nav/policy.py).
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

EVAL_SEEDS = list(range(900000, 900200))


def worker(conn, seed, kw):
    from rl.nav.car_env import CarNavEnv
    env = CarNavEnv(seed=seed, **kw)
    rng = np.random.default_rng(seed)
    obs = env.reset(seed=int(rng.integers(1 << 30)))
    conn.send(obs)
    while True:
        cmd, a = conn.recv()
        if cmd == "close":
            break
        o, r, done, info = env.step(int(a))
        if done:
            o = env.reset(seed=int(rng.integers(1 << 30)))
        conn.send((o, r, done, info))


def evaluate(net, n_eps=200, kw=None, policy="net", seeds=None, record=False):
    """Greedy rollouts on held-out seeds. Returns metrics (and per-episode info)."""
    import torch
    from rl.nav.car_env import CarNavEnv
    from rl.nav.baseline import HandController
    env = CarNavEnv(seed=1, **(kw or {}))
    seeds = seeds or EVAL_SEEDS[:n_eps]
    eps = []
    hc = HandController()
    for s in seeds:
        o = env.reset(seed=s)
        hc.reset()
        done, ret, steps, rev, minh, mino = False, 0.0, 0, 0, 9.0, 9.0
        traj, dst, last_st = [], [], 0.0
        while not done:
            if policy == "net":
                with torch.no_grad():
                    qv = net(torch.as_tensor(o[None])).numpy()[0]
                a = int(np.argmax(np.where(env.allowed(o), qv, -1e9)))
            else:
                a = hc.act(o, env)
            o, r, done, info = env.step(a)
            st = getattr(env, "applied_steer", 0.0)
            dst.append(abs(st - last_st))
            last_st = st
            ret += r
            steps += 1
            c = env._clearance()
            minh, mino = min(minh, c.get("human", 9.0)), min(mino, c.get("other", 9.0))
            if record:
                traj.append(env.state())
        eps.append({"seed": s, "success": info["success"], "collision": info["collision"], "t": info["t"],
                    "x": info["x"], "ret": ret, "min_clear_human": minh, "min_clear_other": mino,
                    "steer_change": float(np.mean(dst)) if dst else 0.0,
                    "big_jumps": int(sum(1 for d in dst if d > 20)),
                    "traj": traj if record else None})
    succ = np.array([e["success"] for e in eps])
    coll = np.array([e["collision"] for e in eps])
    t = np.array([e["t"] for e in eps])
    res = {"episodes": len(eps), "success_rate": float(succ.mean()), "collision_rate": float(coll.mean()),
           "timeout_rate": float((~succ & ~coll).mean()),
           "time_to_finish_median_s": float(np.median(t[succ])) if succ.any() else None,
           "return_mean": float(np.mean([e["ret"] for e in eps])),
           "progress_mean_m": float(np.mean([e["x"] for e in eps])),
           "steer_change_mean_deg": float(np.mean([e["steer_change"] for e in eps])),
           "lock_to_lock_jumps_per_episode": float(np.mean([e["big_jumps"] for e in eps]))}
    hum = [e["min_clear_human"] for e in eps if e["min_clear_human"] < 9]
    oth = [e["min_clear_other"] for e in eps if e["min_clear_other"] < 9]
    res["min_clearance_human_median_m"] = float(np.median(hum)) if hum else None
    res["min_clearance_other_median_m"] = float(np.median(oth)) if oth else None
    return res, eps


def make_net(obs_dim, n_act, hidden=256):
    import torch.nn as nn

    class Dueling(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            self.v = nn.Linear(hidden, 1)
            self.a = nn.Linear(hidden, n_act)

        def forward(self, x):
            h = self.body(x)
            a = self.a(h)
            return self.v(h) + a - a.mean(1, keepdim=True)
    return Dueling()


def export_npz(net, path, meta):
    sd = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    np.savez(path, **{k.replace(".", "_"): v for k, v in sd.items()}, meta=json.dumps(meta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", default="rl/nav/runs/dqn1")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--nstep", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=1_000_000)
    ap.add_argument("--eps-steps", type=int, default=600_000)
    ap.add_argument("--train-every", type=int, default=7, help="env steps (all workers) per gradient step / workers")
    ap.add_argument("--target-every", type=int, default=4000)
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--eval-eps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-generic", action="store_true")
    ap.add_argument("--no-human-flags", action="store_true")
    ap.add_argument("--noise", choices=("sim", "real"), default="sim")
    ap.add_argument("--init", default=None, help="start from these weights (a .pt state dict)")
    ap.add_argument("--steer-mode", choices=("abs", "delta"), default="abs",
                    help="abs: actions are steering angles; delta: actions change the steering by +-6.5/13 deg")
    ap.add_argument("--w-jerk", type=float, default=0.05, help="steering-jerk penalty weight (delta mode)")
    ap.add_argument("--shield", action="store_true", help="safety shield (rl/nav/shield.py) masks unsafe forward actions")
    ap.add_argument("--scenarios", default=None,
                    help='training arena mix, e.g. "normal=0.4,straight=0.3,centre=0.3" (eval stays on normal arenas)')
    ap.add_argument("--w-straight", type=float, default=0.0, help="penalty for steering when the way ahead is clear")
    ap.add_argument("--servo-delay", action="store_true", help="random servo lag (0.05-0.2 s) in the simulator")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(2)
    from rl.nav.car_env import N_ACT, OBS_DIM, OBS_DIM_DELTA
    if a.steer_mode == "delta":
        OBS_DIM = OBS_DIM_DELTA
    os.makedirs(a.out, exist_ok=True)
    kw = {"generic": not a.no_generic, "human_flags": not a.no_human_flags, "noise": a.noise,
          "steer_mode": a.steer_mode, "w_jerk": a.w_jerk, "shield": a.shield, "servo_delay": a.servo_delay,
          "w_straight": a.w_straight}
    mix = {k: float(v) for k, v in (x.split("=") for x in a.scenarios.split(","))} if a.scenarios else None
    wkw = dict(kw, scenario_mix=mix)               # workers train on the mix; the main eval uses normal arenas
    from rl.nav.car_env import ACTIONS as _A, DACTIONS as _DA
    from rl.nav.shield import allowed as _allowed
    acts_list = _DA if a.steer_mode == "delta" else _A
    mask_fn = (lambda X: _allowed(X, acts_list, a.steer_mode == "delta")) if a.shield else \
        (lambda X: np.ones((len(X), N_ACT), bool))
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "log.csv"), "w")
    log.write("env_steps,episodes,eps,train_success,train_coll,loss,eval_success,eval_coll,eval_time,elapsed_s,"
              "straight_success,straight_coll,centre_success,centre_coll\n")

    ctx = mp.get_context("fork")
    pipes, procs = [], []
    for w in range(a.workers):
        p1, p2 = ctx.Pipe()
        pr = ctx.Process(target=worker, args=(p2, a.seed * 1000 + w, wkw), daemon=True)
        pr.start()
        pipes.append(p1)
        procs.append(pr)
    obs = np.stack([p.recv() for p in pipes])

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    q, qt = make_net(OBS_DIM, N_ACT), make_net(OBS_DIM, N_ACT)
    if a.init:
        q.load_state_dict(torch.load(a.init))
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=a.lr)
    B = a.buffer
    S = np.zeros((B, OBS_DIM), np.float32)
    S2 = np.zeros((B, OBS_DIM), np.float32)
    A = np.zeros(B, np.int64)
    R = np.zeros(B, np.float32)
    D = np.zeros(B, np.float32)
    ptr, full = 0, False
    # n-step accumulation per worker
    hist = [[] for _ in range(a.workers)]
    g_pow = a.gamma ** a.nstep

    def push(s, act, ret, s2, done, n):
        nonlocal ptr, full
        S[ptr], A[ptr], R[ptr], S2[ptr] = s, act, ret, s2
        D[ptr] = 1.0 if done else 0.0
        ptr = (ptr + 1) % B
        full = full or ptr == 0

    steps, episodes, t0 = 0, 0, time.time()
    recent = []
    losses = []
    best = -1.0
    next_eval = a.eval_every
    upd = 0
    while steps < a.steps:
        eps = max(0.05, 1.0 - steps / a.eps_steps * 0.95)
        mk = mask_fn(obs)
        with torch.no_grad():
            qa = np.where(mk, q(torch.as_tensor(obs)).numpy(), -1e9).argmax(1)
        rand = rng.random(a.workers) < eps
        ra = np.array([rng.choice(np.nonzero(m)[0]) for m in mk])        # explore among allowed actions
        acts = np.where(rand, ra, qa)
        for p, ac in zip(pipes, acts):
            p.send(("step", int(ac)))
        # learn while the simulators step (overlap)
        size = B if full else ptr
        if size > 20000:
            for _ in range(max(1, a.workers // a.train_every)):
                idx = rng.integers(0, size, a.batch)
                s_, a_, r_, s2_, d_ = (torch.as_tensor(S[idx]), torch.as_tensor(A[idx]), torch.as_tensor(R[idx]),
                                       torch.as_tensor(S2[idx]), torch.as_tensor(D[idx]))
                with torch.no_grad():
                    m2 = torch.as_tensor(mask_fn(S2[idx]))
                    a2 = q(s2_).masked_fill(~m2, -1e9).argmax(1, keepdim=True)
                    target = r_ + g_pow * (1 - d_) * qt(s2_).gather(1, a2).squeeze(1)
                pred = q(s_).gather(1, a_[:, None]).squeeze(1)
                loss = torch.nn.functional.smooth_l1_loss(pred, target)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                opt.step()
                losses.append(float(loss.detach()))
                upd += 1
                if upd % a.target_every == 0:
                    qt.load_state_dict(q.state_dict())
        res = [p.recv() for p in pipes]
        nobs = np.stack([r_[0] for r_ in res])
        for w, (o2, r, done, info) in enumerate(res):
            hist[w].append((obs[w], acts[w], r))
            if len(hist[w]) == a.nstep and not done:
                ret = sum(a.gamma ** i * h[2] for i, h in enumerate(hist[w]))
                push(hist[w][0][0], hist[w][0][1], ret, o2, False, a.nstep)
                hist[w].pop(0)
            if done:
                # flush: every pending start gets its (shorter) return, terminal
                while hist[w]:
                    ret = sum(a.gamma ** i * h[2] for i, h in enumerate(hist[w]))
                    term = info["success"] or info["collision"]
                    # timeouts are not terminal states: bootstrap from the last obs is not available
                    # (auto-reset), so treat them as terminal with a small bias; they are rare late in training
                    push(hist[w][0][0], hist[w][0][1], ret, o2, True, len(hist[w]))
                    hist[w].pop(0)
                episodes += 1
                recent.append((info["success"], info["collision"]))
                recent = recent[-300:]
        obs = nobs
        steps += a.workers
        if steps >= next_eval or steps >= a.steps:
            next_eval += a.eval_every
            q.eval()
            ev, _ = evaluate(q, a.eval_eps, kw)
            evs, _ = evaluate(q, a.eval_eps // 2, dict(kw, scenario_mix={"straight": 1.0}))
            evc, _ = evaluate(q, a.eval_eps // 2, dict(kw, scenario_mix={"centre": 1.0}))
            q.train()
            tr = np.array(recent) if recent else np.zeros((1, 2))
            line = "%d,%d,%.3f,%.3f,%.3f,%.4f,%.3f,%.3f,%s,%.0f,%.3f,%.3f,%.3f,%.3f" % (
                steps, episodes, eps, tr[:, 0].mean(), tr[:, 1].mean(), np.mean(losses[-2000:]) if losses else 0,
                ev["success_rate"], ev["collision_rate"], ev["time_to_finish_median_s"], time.time() - t0,
                evs["success_rate"], evs["collision_rate"], evc["success_rate"], evc["collision_rate"])
            log.write(line + "\n")
            log.flush()
            print("steps %8d eps %.2f | train succ %.2f coll %.2f | EVAL succ %.2f coll %.2f t %s"
                  " | straight succ %.2f coll %.2f t %s | centre succ %.2f coll %.2f | %.0fs"
                  % (steps, eps, tr[:, 0].mean(), tr[:, 1].mean(), ev["success_rate"], ev["collision_rate"],
                     ev["time_to_finish_median_s"], evs["success_rate"], evs["collision_rate"],
                     evs["time_to_finish_median_s"], evc["success_rate"], evc["collision_rate"],
                     time.time() - t0), flush=True)
            score = (0.5 * (ev["success_rate"] - ev["collision_rate"]) + 0.25 * (evs["success_rate"] -
                     evs["collision_rate"]) + 0.25 * (evc["success_rate"] - evc["collision_rate"]))
            torch.save(q.state_dict(), os.path.join(a.out, "last.pt"))
            if score > best:
                best = score
                torch.save(q.state_dict(), os.path.join(a.out, "best.pt"))
                json.dump({"steps": steps, **ev, "straight": evs, "centre": evc}, open(os.path.join(a.out, "best_eval.json"), "w"), indent=1)
    for p in pipes:
        p.send(("close", 0))
    q.load_state_dict(torch.load(os.path.join(a.out, "best.pt")))
    from rl.nav.car_env import ACTIONS, DACTIONS, HFOV_DEG, MAX_RANGE, N_RAYS, STEER_MAX
    export_npz(q, os.path.join(a.out, "policy.npz"),
               {"obs_dim": OBS_DIM, "actions": DACTIONS if a.steer_mode == "delta" else ACTIONS,
                "n_rays": N_RAYS, "hfov_deg": HFOV_DEG, "max_range": MAX_RANGE,
                "human_flags": not a.no_human_flags, "steer_mode": a.steer_mode, "steer_max": STEER_MAX,
                "shield": a.shield})
    print("done; best eval", json.load(open(os.path.join(a.out, "best_eval.json"))))


if __name__ == "__main__":
    main()
