#!/usr/bin/env python3
"""Turn the real recorded runs (car_dataset_raw1) into reinforcement-learning transitions in the policy's own
observation format, for offline RL (implicit Q-learning, team repo rl/nav/iql_finetune.py) and for checks.

Per session, every 2nd frame (~0.2 s, the policy's decision period):
  obs        rl_driver.RLDriver.obs: floor/obstacle network -> Dijkstra map -> rays + memory + sonar + odometry
             (odometry from decisions.csv pos/heading in autonomous runs; zeros in manual runs)
  action     the command actually sent, snapped to the nearest of the policy's 8 actions
  reward     the simulator's reward terms that can be measured on the real car:
               -0.02 per step, -0.03 reversing, -0.02 stop;
               clearance penalty from the sonar (< 15 cm ahead);
               -20 for a contact: sonar < 6 cm while driving forward, or a 'stuck' / X mark within 0.4 s;
               +2 for a V mark; +20 when the IR sees the black line (>= 2 sensors) while driving forward
  done       black line (a new episode starts after it) or end of session
Writes an .npz with obs, act, rew, next_obs, done, session, steer (deg), speed (%).
to_delta() converts it to the delta-steering policy's format (obs + steering/26, action = steering change).

    python3 rl_real_dataset.py --out ~/car_dataset_raw1/rl_real.npz
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import pandas as pd

from dijkstra_planner import DijkstraConfig, DijkstraPlanner
from navigator import Navigator
from rl_driver import RLDriver


def nearest_action(actions, v, steer):
    if v == 0:
        return [i for i, a in enumerate(actions) if a[0] == 0][0]
    d = 1 if v > 0 else -1
    cand = [(abs(a[1] - steer), i) for i, a in enumerate(actions) if a[0] == d]
    return min(cand)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/car_dataset_raw1"))
    ap.add_argument("--seg", default=os.path.expanduser("~/adeept_astar/Hriday/models/seg_r2"))
    ap.add_argument("--policy", required=True, help="any policy.npz (only its meta: actions, rays) is used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--max-sessions", type=int, default=0)
    a = ap.parse_args()
    sm = json.load(open(os.path.join(a.seg, "meta.json")))
    seg = cv2.dnn.readNetFromONNX(os.path.join(a.seg, "model.onnx"))
    ss = (sm["input"]["width"], sm["input"]["height"])
    pl = DijkstraPlanner(DijkstraConfig())
    drv = RLDriver(a.policy, pl, human="all")
    acts = drv.actions
    O, A, R, D, S, ST, V = [], [], [], [], [], [], []
    sessions = sorted(glob.glob(os.path.join(a.root, "session_*")))
    if a.max_sessions:
        sessions = sessions[-a.max_sessions:]
    for sd in sessions:
        lbp = os.path.join(sd, "labels.csv")
        if not os.path.exists(lbp):
            continue
        lb = pd.read_csv(lbp)
        if len(lb) < 100 or "color_path" not in lb:
            continue
        auto = os.path.exists(os.path.join(sd, "decisions.csv"))
        dc = pd.read_csv(os.path.join(sd, "decisions.csv")) if auto else None
        mk = pd.read_csv(os.path.join(sd, "marks.csv")) if os.path.exists(os.path.join(sd, "marks.csv")) else None
        drv.reset()
        pl.reset_memory()
        nav = Navigator()
        obs_s, act_s, rew_s, done_s, st_s, v_s = [], [], [], [], [], []
        for i in range(0, len(lb), a.every):
            r = lb.iloc[i]
            img = cv2.imread(os.path.join(sd, str(r.color_path)))
            if img is None:
                continue
            seg.setInput(cv2.resize(img, ss, interpolation=cv2.INTER_AREA).astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
            prob = 1 / (1 + np.exp(-seg.forward()[0, 0]))
            plan = pl.plan(prob)
            sonar = float(r.sonar_cm) - 5.5 if pd.notna(r.sonar_cm) else None
            if auto and i < len(dc) and "pos_x_cm" in dc and pd.notna(dc.pos_x_cm.iloc[i]):
                nav.x, nav.y = float(dc.pos_x_cm.iloc[i]), float(dc.pos_y_cm.iloc[i])
                nav.heading = float(dc.heading_deg.iloc[i]) if pd.notna(dc.heading_deg.iloc[i]) else 0.0
                use_nav = nav
            else:
                use_nav = None
            t = float(r.t_unix)
            o, depth = drv.obs(plan, sonar, use_nav, t)
            if drv.t_go is None:
                drv.t_go = t
            v, st = float(r.speed_pct), float(r.steer_cmd_deg)
            ai = nearest_action(acts, v, st)
            drv.prev_depth = depth
            drv.prev_a = ai
            drv.n_rev = drv.n_rev + 1 if v < 0 else max(0, drv.n_rev - 1)
            rew = -0.02 - (0.03 if v < 0 else 0) - (0.02 if v == 0 else 0)
            if sonar is not None and v > 0 and sonar < 15:
                rew -= 0.3 * (15 - sonar) / 15
            contact = v > 0 and sonar is not None and sonar < 6
            done = False
            if mk is not None and len(mk):
                dt = mk.t_unix.to_numpy() - t
                near = (dt >= 0) & (dt < 0.4)
                if near.any():
                    kinds = set(mk.kind[near])
                    contact = contact or bool(kinds & {"stuck", "bad"})
                    if "good" in kinds:
                        rew += 2.0
            if contact:
                rew -= 20.0
            ir = sum(int(r[k]) for k in ("ir_l", "ir_m", "ir_r") if k in r and pd.notna(r[k]))
            if ir >= 2 and v > 0:
                rew += 20.0
                done = True
            obs_s.append(o)
            st_s.append(st)
            v_s.append(v)
            act_s.append(ai)
            rew_s.append(rew)
            done_s.append(done)
            if done:                         # the line ends an episode; manual sessions cross it many times
                drv.reset()
                pl.reset_memory()
        if len(obs_s) < 3:
            continue
        done_s[-1] = True
        O += obs_s
        A += act_s
        R += rew_s
        D += done_s
        S += [os.path.basename(sd)] * len(obs_s)
        ST += st_s
        V += v_s
        print("%s: %d transitions (%s), reward sum %.1f, contacts %d" % (os.path.basename(sd), len(obs_s),
              "auto" if auto else "manual", sum(rew_s), sum(1 for x in rew_s if x <= -19)), flush=True)
    O = np.array(O, np.float32)
    nxt = np.concatenate([O[1:], O[-1:]])
    np.savez_compressed(a.out, obs=O, act=np.array(A), rew=np.array(R, np.float32), next_obs=nxt,
                        done=np.array(D, np.float32), session=np.array(S),
                        steer=np.array(ST, np.float32), speed=np.array(V, np.float32))
    print("wrote %s: %d transitions from %d sessions" % (a.out, len(O), len(set(S))))


if __name__ == "__main__":
    main()


def to_delta(npz_path, out_path, dsteer=6.5, steer_max=26.0):
    """Absolute-steering dataset -> delta-steering dataset (obs + steer/26; action = snapped change of steering;
    previous-action one-hot recomputed in delta terms)."""
    z = dict(np.load(npz_path))
    O, ST, V, D, S = z["obs"], z["steer"], z["speed"], z["done"], z["session"]
    acts = [(1, -2 * dsteer), (1, -dsteer), (1, 0.0), (1, dsteer), (1, 2 * dsteer),
            (-1, 2 * dsteer), (-1, -2 * dsteer), (0, 0.0)]
    n = len(O)
    A = np.zeros(n, int)
    prev_st = 0.0
    for i in range(n):
        if i == 0 or D[i - 1] > 0 or S[i] != S[i - 1]:
            prev_st = 0.0
        ds = ST[i] - prev_st
        if V[i] == 0:
            A[i] = 7
        elif V[i] > 0:
            A[i] = int(np.argmin([abs(ds - a[1]) for a in acts[:5]]))
        else:
            A[i] = 5 if ds >= 0 else 6
        prev_st = float(np.clip(ST[i], -steer_max, steer_max))
    O2 = O.copy()
    O2[:, 66:74] = 0.0
    prev_a = np.full(n, 2)
    for i in range(1, n):
        prev_a[i] = 2 if (D[i - 1] > 0 or S[i] != S[i - 1]) else A[i - 1]
    O2[np.arange(n), 66 + prev_a] = 1.0
    steer_prev = np.zeros(n, np.float32)
    for i in range(1, n):
        steer_prev[i] = 0.0 if (D[i - 1] > 0 or S[i] != S[i - 1]) else np.clip(ST[i - 1], -steer_max, steer_max)
    O2 = np.hstack([O2, (steer_prev / steer_max)[:, None]]).astype(np.float32)
    nxt = np.concatenate([O2[1:], O2[-1:]])
    np.savez_compressed(out_path, obs=O2, act=A, rew=z["rew"], next_obs=nxt, done=D, session=S)
    return out_path
