"""Systematic evaluation of RL policies against the hand-written controller (brief: success rate, collision rate,
completion time, repeatability, safety margins). 200 held-out arenas per condition (seeds never used in
training); every controller sees exactly the same arenas.

    python3 -m rl.nav.evaluate --policy dqn_abs=rl/nav/runs/dqn2/best.pt:abs \
        --policy dqn_delta=rl/nav/runs/dqn3/best.pt:delta --out rl/nav/runs/compare.json
"""
import argparse
import json
import multiprocessing as mp

import numpy as np

from rl.nav.train_dqn import EVAL_SEEDS, evaluate, make_net

CONDITIONS = {
    "standard": {},                                           # panes (1-2 per class) + 0-4 generic obstacles, any start
    "arena_start": {"start_yaw": "arena"},                    # start as in the brief: facing down the arena (+-10 deg)
    "pictures_only": {"generic": False},                      # only the three printed classes
    "dense": {"n_generic": 8},                                # up to 8 extra random obstacles
    "real_noise": {"noise": "real"},                          # map noise matched to the real car
    "turn_radius_measured": {"wheelbase": 0.45},              # car turns wide (camera-measured)
    "turn_radius_geometric": {"wheelbase": 0.15},             # car turns tight (geometry)
    "servo_delay": {"servo_delay": True},                     # wheels lag the command by 0.05-0.2 s
}


def _run(job):
    name, cond, pol, path, mode, n = job
    shield = mode.endswith("+shield")
    mode = mode.replace("+shield", "")
    import torch
    torch.set_num_threads(1)
    kw = dict(CONDITIONS[cond])
    if pol == "hand":
        res, _ = evaluate(None, n, kw, policy="hand", seeds=EVAL_SEEDS[:n])
    else:
        from rl.nav.car_env import N_ACT, OBS_DIM, OBS_DIM_DELTA
        kw["steer_mode"] = mode
        kw["shield"] = shield
        net = make_net(OBS_DIM_DELTA if mode == "delta" else OBS_DIM, N_ACT)
        net.load_state_dict(torch.load(path))
        net.eval()
        res, _ = evaluate(net, n, kw, policy="net", seeds=EVAL_SEEDS[:n])
    return name, cond, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", default=[],
                    help="name=weights.pt:abs|delta[+shield] (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--procs", type=int, default=14)
    a = ap.parse_args()
    pols = [("hand", "hand", None, "abs")]
    for p in a.policy:
        name, rest = p.split("=", 1)
        path, mode = rest.rsplit(":", 1)
        pols.append((name, "net", path, mode))
    jobs = [(name, c, kind, path, mode, a.n) for c in a.conditions.split(",") for name, kind, path, mode in pols]
    with mp.get_context("fork").Pool(a.procs) as pool:
        res = pool.map(_run, jobs)
    out = {}
    for name, cond, r in res:
        out.setdefault(cond, {})[name] = r
    json.dump(out, open(a.out, "w"), indent=1)
    names = [p[0] for p in pols]
    print("%-22s" % "condition" + "".join("| %-28s" % n for n in names))
    for cond in a.conditions.split(","):
        cells = []
        for n in names:
            r = out[cond][n]
            cells.append("| succ %.2f coll %.2f jump %4.1f" % (r["success_rate"], r["collision_rate"],
                                                               r["lock_to_lock_jumps_per_episode"]))
        print("%-22s" % cond + "".join("%-30s" % c for c in cells))
    print("\nall conditions pooled:")
    for n in names:
        rs = [out[c][n] for c in a.conditions.split(",")]
        print("  %-14s success %.2f  collisions %.2f  timeouts %.2f  jumps/run %.1f  steer change %.1f deg" % (
            n, np.mean([r["success_rate"] for r in rs]), np.mean([r["collision_rate"] for r in rs]),
            np.mean([r["timeout_rate"] for r in rs]), np.mean([r["lock_to_lock_jumps_per_episode"] for r in rs]),
            np.mean([r["steer_change_mean_deg"] for r in rs])))


if __name__ == "__main__":
    main()
