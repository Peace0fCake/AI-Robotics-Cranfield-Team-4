"""Sim-to-real fine-tuning with Implicit Q-Learning (IQL, Kostrikov et al. 2022) on REAL recorded runs.

The DQN policy is trained in MuJoCo (rl/nav/train_dqn.py). The real car has also logged hours of driving
(car_dataset_raw1). dijkstra_CNN/rl_real_dataset.py turns those logs into transitions in the policy's own
observation format (real camera -> floor/obstacle network -> map -> rays/memory/sonar/odometry) with the
measurable reward terms (contacts / stuck / X marks, sonar clearance, V marks, IR black line).

IQL learns only from actions that were actually taken (no max over unseen actions), which is what makes it
safe on a fixed real dataset:
    V  <- expectile_tau( Q_target(s, a) )                              (tau = 0.7)
    Q  <- r + gamma (1 - done) V(s')
    pi <- argmax of an advantage-weighted classifier: weight exp(beta (Q - V)) on the dataset action
Real transitions are mixed 50/50 with simulator transitions from the DQN policy (so the sim competence is
kept). Q starts from the DQN weights; the policy net (same dueling shape, so rl_driver.py runs it unchanged)
starts from them as well.

    python3 -m rl.nav.iql_finetune --init rl/nav/runs/dqn2/best.pt --real ~/car_dataset_raw1/rl_real.npz \
        --out rl/nav/runs/iql1
"""
import argparse
import json
import os

import numpy as np


def collect_sim(weights, n, seed=0, eps=0.1, steer_mode="abs"):
    import torch
    torch.set_num_threads(1)
    from rl.nav.car_env import CarNavEnv, N_ACT
    from rl.nav.train_dqn import make_net
    env = CarNavEnv(seed=seed, noise="real", steer_mode=steer_mode)
    net = make_net(env.obs_dim, N_ACT)
    net.load_state_dict(torch.load(weights))
    net.eval()
    rng = np.random.default_rng(seed)
    O, A, R, O2, D = [], [], [], [], []
    o = env.reset(seed=int(rng.integers(1 << 30)))
    while len(O) < n:
        with torch.no_grad():
            a = int(net(torch.as_tensor(o[None])).argmax(1)) if rng.random() > eps else int(rng.integers(N_ACT))
        o2, r, done, info = env.step(a)
        O.append(o), A.append(a), R.append(r), O2.append(o2), D.append(float(info["success"] or info["collision"]))
        o = env.reset(seed=int(rng.integers(1 << 30))) if done else o2
    return (np.array(O, np.float32), np.array(A), np.array(R, np.float32), np.array(O2, np.float32),
            np.array(D, np.float32))


def _load(path, obs_dim, n_act):
    import torch
    from rl.nav.train_dqn import make_net
    n = make_net(obs_dim, n_act)
    n.load_state_dict(torch.load(path))
    n.eval()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sim-n", type=int, default=200_000)
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--real-frac", type=float, default=0.5)
    ap.add_argument("--steer-mode", choices=("abs", "delta"), default="abs")
    ap.add_argument("--drop-idle", action="store_true", help="drop long standing-still stretches from the real data")
    ap.add_argument("--holdout", type=int, default=5, help="hold out every k-th real session (0 = none) for the "
                                                          "real-data check in rl/nav/real_check.py")
    a = ap.parse_args()
    import multiprocessing as mp

    import torch
    import torch.nn as nn
    from rl.nav.car_env import (ACTIONS, DACTIONS, HFOV_DEG, MAX_RANGE, N_ACT, N_RAYS, OBS_DIM, OBS_DIM_DELTA,
                                STEER_MAX)
    if a.steer_mode == "delta":
        OBS_DIM, ACTIONS = OBS_DIM_DELTA, DACTIONS
    from rl.nav.train_dqn import evaluate, export_npz, make_net
    torch.set_num_threads(4)
    os.makedirs(a.out, exist_ok=True)
    z = np.load(os.path.expanduser(a.real))
    sess = z["session"]
    names = sorted(set(sess))
    held = set(names[::a.holdout]) if a.holdout else set()
    keep = np.array([s_ not in held for s_ in sess])
    json.dump(sorted(held), open(os.path.join(a.out, "heldout_sessions.json"), "w"), indent=1)
    if a.drop_idle:
        # standing still for > 1 s (5 decisions) with nothing happening is idling, not a decision: drop it
        act_all = z["act"]
        stop = act_all == (N_ACT - 1)
        idle = stop.copy()
        for k in range(-5, 6):
            idle &= np.roll(stop, k)
        idle &= z["rew"] > -1
        keep &= ~idle
        print("dropped %d idle frames" % int(idle.sum()), flush=True)
    real = [z[k][keep] for k in ("obs", "act", "rew", "next_obs", "done")]
    print("real sessions: %d train, %d held out" % (len(names) - len(held), len(held)), flush=True)
    assert real[0].shape[1] == OBS_DIM, (real[0].shape, OBS_DIM)
    print("real transitions", len(real[0]), "contacts", int((real[2] <= -19).sum()), flush=True)
    with mp.get_context("fork").Pool(8) as pool:
        parts = pool.starmap(collect_sim, [(a.init, a.sim_n // 8, s, 0.1, a.steer_mode) for s in range(8)])
    sim = [np.concatenate([p[k] for p in parts]) for k in range(5)]
    print("sim transitions", len(sim[0]), flush=True)

    q, qt, pi = make_net(OBS_DIM, N_ACT), make_net(OBS_DIM, N_ACT), make_net(OBS_DIM, N_ACT)
    sd = torch.load(a.init)
    q.load_state_dict(sd), qt.load_state_dict(sd), pi.load_state_dict(sd)
    v = nn.Sequential(nn.Linear(OBS_DIM, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1))
    oq, ov, op = (torch.optim.Adam(q.parameters(), 1e-4), torch.optim.Adam(v.parameters(), 3e-4),
                  torch.optim.Adam(pi.parameters(), 1e-4))
    rng = np.random.default_rng(0)
    B = 512
    nr = int(B * a.real_frac)

    def batch():
        ir = rng.integers(0, len(real[0]), nr)
        is_ = rng.integers(0, len(sim[0]), B - nr)
        return [torch.as_tensor(np.concatenate([real[k][ir], sim[k][is_]])) for k in range(5)]

    log = open(os.path.join(a.out, "log.csv"), "w")
    log.write("step,v_loss,q_loss,pi_loss\n")
    for it in range(a.steps):
        s, act, r, s2, d = batch()
        with torch.no_grad():
            qa_t = qt(s).gather(1, act[:, None]).squeeze(1)
        vs = v(s).squeeze(1)
        u = qa_t - vs
        w = torch.abs(a.tau - (u < 0).float())
        lv = (w * u ** 2).mean()
        ov.zero_grad(), lv.backward(), ov.step()
        with torch.no_grad():
            tgt = r + a.gamma * (1 - d) * v(s2).squeeze(1)
        lq = nn.functional.smooth_l1_loss(q(s).gather(1, act[:, None]).squeeze(1), tgt)
        oq.zero_grad(), lq.backward(), oq.step()
        with torch.no_grad():
            adv = qt(s).gather(1, act[:, None]).squeeze(1) - v(s).squeeze(1)
            wt = torch.clamp(torch.exp(a.beta * adv), max=100.0)
        lp = (wt * nn.functional.cross_entropy(pi(s), act, reduction="none")).mean()
        op.zero_grad(), lp.backward(), op.step()
        with torch.no_grad():
            for p_, pt in zip(q.parameters(), qt.parameters()):
                pt.mul_(0.995).add_(0.005 * p_)
        if it % 5000 == 0:
            log.write("%d,%.4f,%.4f,%.4f\n" % (it, lv, lq, lp))
            log.flush()
            print("it %6d  V %.3f  Q %.3f  pi %.3f" % (it, lv, lq, lp), flush=True)
    torch.save(pi.state_dict(), os.path.join(a.out, "policy.pt"))
    torch.save(q.state_dict(), os.path.join(a.out, "q.pt"))
    pi.eval()
    ev, _ = evaluate(pi, 200, {"noise": "real", "steer_mode": a.steer_mode})
    ev_dqn, _ = evaluate(qt if False else _load(a.init, OBS_DIM, N_ACT), 200, {"noise": "real", "steer_mode": a.steer_mode})
    ev = {"iql": ev, "dqn_start": ev_dqn}
    json.dump(ev, open(os.path.join(a.out, "sim_eval.json"), "w"), indent=1)
    print("sim eval of the IQL policy:", ev, flush=True)
    export_npz(pi, os.path.join(a.out, "policy.npz"),
               {"obs_dim": OBS_DIM, "actions": ACTIONS, "n_rays": N_RAYS, "hfov_deg": HFOV_DEG,
                "max_range": MAX_RANGE, "human_flags": True, "kind": "iql", "steer_mode": a.steer_mode,
                "steer_max": STEER_MAX})


if __name__ == "__main__":
    main()
