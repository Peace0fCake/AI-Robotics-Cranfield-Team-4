#!/usr/bin/env python3
"""Reward scoring for behaviour cloning: turns each recorded frame into a training WEIGHT. LAPTOP.

    python3 reward_scoring.py --root ~/car_dataset_raw1            # writes <session>/reward.csv
    python3 train.py --root ~/car_dataset_raw1 --reward ...        # training uses the weights

This is reward-weighted behaviour cloning (a simple form of offline reinforcement learning): the
steering network still copies the driver, but frames that led to good outcomes count more and frames
that led to bad ones count less or not at all. Rewards come from the logs (sonar, IR, steering,
images) plus the driver's own X / V key marks (marks.csv, car_drive_collect.py).

Per frame, the weight is the PRODUCT of these factors (0 = never learned from):

  run result     a run = one recording segment (C on ... C off). Reward 1 if the IR sensors saw the
                 black finish line (>= 2 of 3 sensors black) during the run -> x1.0, reward 0 -> x0.5.
                 Sessions recorded before runs were used (one long segment, no line) -> x1.0.
  X mark         driver pressed X ("that was a mistake"): the 2 s before it          -> x0 (dropped)
  V mark         driver pressed V ("that was a good move"): the 2 s before it         -> x2
  stuck          automatic: the car had to stop and reverse (avoid_bridge.py logs kind 'stuck' in
                 marks.csv every time): the 2 s before it                             -> x0.25
  near-miss      driving forward and the sonar straight ahead (|aim| <= 30 deg, fresh reading)
                 reads < 20 cm: that frame and the 1.5 s before it                    -> x0 (dropped)
  good avoidance turning while the sonar ahead reads < 45 cm, and within 1 s it opens to > 60 cm -> x1.5
  dithering      steering flips left <-> right more than twice within 1 s             -> x0.5
  stall          driving forward but the camera image barely changes for 1 s (stuck): that 1 s -> x0

The final weight is capped at 4. Only forward-driving frames matter for steering; others get their
factors too but train.py ignores them for the steering loss anyway.

Writes <session>/reward.csv (frame_id, weight, run, run_reward, reasons) and prints a summary.

--advantage (advantage-weighted, closer to policy-gradient RL): instead of the fixed factors above,
every frame gets an instantaneous reward r per second (V +1, X -1, near-miss -1, stall -0.5,
dithering -0.25, good avoidance +0.5; a 2 s V window is about +2 in total) and every run a terminal
reward (reached the line +3, did not -1). The return
G = sum of the rewards that follow, discounted with a half-life of 3 s, says how well things went
AFTER that frame. Advantage A = (G - mean G) / std G over all forward frames, and the weight is
exp(A) clipped to 0.25..3 (advantage-weighted regression): moves followed by better-than-average
outcomes count more, worse-than-average less. Frames hard-dropped above (X, near-miss, stall)
stay at 0. The fixed-factor weight is kept in the column weight_fixed.
"""
import argparse, glob, json, os

import cv2
import numpy as np
import pandas as pd

MARK_S = 2.0          # X / V cover this many seconds before the key press
NEAR_CM = 20.0        # sonar near-miss threshold
NEAR_BEFORE_S = 1.5
SONAR_FRESH_S = 0.5   # ignore sonar readings older than this
AVOID_FROM_CM, AVOID_TO_CM, AVOID_S = 45.0, 60.0, 1.0
DITHER_S, DITHER_FLIPS = 1.0, 2
STALL_S, STALL_DIFF = 1.0, 2.0   # mean abs grey difference (0-255) over STALL_S below this = stuck
CAP = 4.0
# advantage weighting (--advantage)
HALF_LIFE_S = 3.0
R_V, R_X, R_NEAR, R_STALL, R_DITHER, R_AVOID = 1.0, -1.0, -1.0, -0.5, -0.25, 0.5
R_STUCK = -1.0        # automatic stuck penalty (per second over the 2 s before it)
R_LINE, R_NO_LINE = 3.0, -1.0
ADV_MIN, ADV_MAX = 0.25, 3.0


def discounted_return(t, r, runs):
    """G_i = r_i + 0.5**((t_{i+1} - t_i) / HALF_LIFE_S) * G_{i+1}, restarted at every run."""
    g = np.zeros(len(r))
    for i in range(len(r) - 1, -1, -1):
        if i + 1 < len(r) and runs[i + 1] == runs[i]:
            g[i] = r[i] + 0.5 ** (max(0.0, t[i + 1] - t[i]) / HALF_LIFE_S) * g[i + 1]
        else:
            g[i] = r[i]
    return g


def window_before(t, events, seconds):
    """Boolean mask: frame time t lies in (event - seconds, event] for any event."""
    m = np.zeros(len(t), bool)
    for e in events:
        m |= (t > e - seconds) & (t <= e)
    return m


def score_session(d):
    x = pd.read_csv(os.path.join(d, "labels.csv"))
    n = len(x)
    if n == 0:
        return None
    t = x.t_unix.to_numpy(float)
    fwd = (x.speed_pct > 0).to_numpy()
    steer = np.sign(x.steer_cmd_deg.to_numpy(float))
    w = np.ones(n)
    r_inst = np.zeros(n)                     # instantaneous reward for --advantage
    why = [[] for _ in range(n)]
    REW = {"X mark": R_X, "V mark": R_V, "near-miss": R_NEAR, "good avoidance": R_AVOID,
           "dithering": R_DITHER, "stall": R_STALL, "stuck": R_STUCK}

    # window rewards are per SECOND (x frame duration), so a 2 s V window adds about +2 in total
    # whatever the frame rate, comparable to the terminal reward for reaching the line (+3)
    dt_f = np.diff(t, append=t[-1] + (np.median(np.diff(t)) if n > 1 else 0.1)) if n else np.zeros(0)
    dt_f = np.clip(dt_f, 0.0, 0.5)

    def apply(mask, factor, tag):
        for i in np.nonzero(mask)[0]:
            w[i] *= factor
            why[i].append(tag)
            r_inst[i] += REW.get(tag, 0.0) * dt_f[i]

    # --- run result (IR finish line) ------------------------------------------------------------
    black = (x[["ir_l", "ir_m", "ir_r"]].sum(axis=1) >= 2).to_numpy()
    runs = x.segment.to_numpy()
    multi_run = len(np.unique(runs)) > 1 or black.any()
    run_reward = np.ones(n, int)
    meta_f = os.path.join(d, "meta.json")
    meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
    autonomous = str(meta.get("source", "")).startswith("autonomous")
    for r in np.unique(runs):
        m = runs == r
        # self-learning sessions (avoid_bridge.py --record): one run per session, finished only if the
        # driver itself reached the line (EXIT_DONE); black under the IR during the start grace does not count
        rew = int(bool(meta.get("exit_crossed"))) if autonomous else (int(black[m].any()) if multi_run else 1)
        run_reward[m] = rew
        if not rew:
            apply(m, 0.5, "run not finished")
        if autonomous or multi_run:                    # terminal reward on the run's last frame
            r_inst[np.nonzero(m)[0][-1]] += R_LINE if rew else R_NO_LINE

    # --- driver marks ---------------------------------------------------------------------------
    mp = os.path.join(d, "marks.csv")
    if os.path.exists(mp):
        mk = pd.read_csv(mp)
        apply(window_before(t, mk.t_unix[mk.kind == "bad"], MARK_S), 0.0, "X mark")
        apply(window_before(t, mk.t_unix[mk.kind == "good"], MARK_S), 2.0, "V mark")
        apply(window_before(t, mk.t_unix[mk.kind == "stuck"], MARK_S), 0.25, "stuck")

    # --- near-miss (sonar) ----------------------------------------------------------------------
    son = x.sonar_cm.to_numpy(float)
    ahead = (x.sonar_servo_deg.fillna(0).abs() <= 30).to_numpy()
    fresh = (x.sonar_age_s.fillna(99) <= SONAR_FRESH_S).to_numpy()
    valid = ahead & fresh & (son > 0)
    near = fwd & valid & (son < NEAR_CM)
    apply(window_before(t, t[near], NEAR_BEFORE_S), 0.0, "near-miss")

    # --- good avoidance -------------------------------------------------------------------------
    good = np.zeros(n, bool)
    for i in np.nonzero(fwd & (steer != 0) & valid & (son < AVOID_FROM_CM))[0]:
        j = (t > t[i]) & (t <= t[i] + AVOID_S) & valid
        if j.any() and son[j].max() > AVOID_TO_CM:
            good[i] = True
    apply(good, 1.5, "good avoidance")

    # --- dithering ------------------------------------------------------------------------------
    nz = np.nonzero(steer != 0)[0]
    flip_t = [t[b] for a_, b in zip(nz[:-1], nz[1:]) if steer[a_] != steer[b]]
    dither = np.zeros(n, bool)
    if flip_t:
        ft = np.array(flip_t)
        for i in range(n):
            if ((ft > t[i] - DITHER_S / 2) & (ft <= t[i] + DITHER_S / 2)).sum() > DITHER_FLIPS:
                dither[i] = True
    apply(dither & fwd, 0.5, "dithering")

    # --- stall (driving but the picture does not change) ----------------------------------------
    small = []
    for p in x.grey_path:
        g = cv2.imread(os.path.join(d, p), cv2.IMREAD_GRAYSCALE)
        small.append(cv2.resize(g, (40, 22), interpolation=cv2.INTER_AREA).astype(np.float32)
                     if g is not None else None)
    stall = np.zeros(n, bool)
    for i in range(n):
        if not fwd[i] or small[i] is None:
            continue
        j = np.nonzero((t >= t[i] - STALL_S) & (t < t[i] - 0.5 * STALL_S))[0]   # a frame ~1 s earlier
        if len(j) and small[j[0]] is not None and fwd[j[0]:i + 1].all():
            if np.abs(small[i] - small[j[0]]).mean() < STALL_DIFF:
                stall[(t >= t[j[0]]) & (t <= t[i])] = True
    apply(stall, 0.0, "stall")

    w = np.minimum(w, CAP)
    ret = discounted_return(t, r_inst, runs)
    out = pd.DataFrame({"frame_id": x.frame_id, "weight": w.round(3), "run": runs,
                        "run_reward": run_reward, "reasons": ["; ".join(r) for r in why],
                        "reward": r_inst.round(3), "return": ret.round(3)})
    out.to_csv(os.path.join(d, "reward.csv"), index=False)
    return out, fwd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--advantage", action="store_true",
                    help="advantage-weighted: weight = exp((G - mean) / std) of the discounted return (see top)")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    rows, scored = [], []
    for d in sorted(glob.glob(os.path.join(root, "session_*"))):
        if not os.path.exists(os.path.join(d, "labels.csv")):
            continue
        r = score_session(d)
        if r is not None:
            scored.append((d,) + r)
    if a.advantage and scored:
        allg = np.concatenate([o["return"].to_numpy()[f] for _, o, f in scored])
        mu, sd = float(allg.mean()), float(allg.std()) or 1.0
        print("advantage weighting: return over %d forward frames mean %.2f, std %.2f" % (len(allg), mu, sd))
        for d, o, f in scored:
            o["weight_fixed"] = o["weight"]
            adv = (o["return"].to_numpy() - mu) / sd
            wa = np.clip(np.exp(adv), ADV_MIN, ADV_MAX)
            o["advantage"] = adv.round(3)
            o["weight"] = np.where(o["weight_fixed"].to_numpy() > 0, wa, 0.0).round(3)
            o.to_csv(os.path.join(d, "reward.csv"), index=False)
    for d, out, fwd in scored:
        f = out[fwd]
        runs = out.groupby("run").run_reward.first()
        tags = pd.Series([t for s in f.reasons for t in s.split("; ") if t]).value_counts()
        rows.append({"session": os.path.basename(d), "forward": len(f), "runs": len(runs),
                     "runs_finished": int(runs.sum()), "dropped": int((f.weight == 0).sum()),
                     "up": int((f.weight > 1).sum()), "down": int(((f.weight > 0) & (f.weight < 1)).sum()),
                     "mean_weight": round(float(f.weight.mean()), 2) if len(f) else 0.0,
                     **{k: int(v) for k, v in tags.items()}})
    if not rows:
        raise SystemExit("no sessions with labels.csv under %s" % root)
    s = pd.DataFrame(rows).fillna(0)
    for c in s.columns[1:]:
        if s[c].dtype == float and (s[c] % 1 == 0).all() and c != "mean_weight":
            s[c] = s[c].astype(int)
    pd.set_option("display.width", 200)
    print(s.to_string(index=False))
    tot = s.sum(numeric_only=True)
    print("\nforward frames %d: dropped %d (%.0f%%), weighted up %d, weighted down %d"
          % (tot.forward, tot.dropped, 100 * tot.dropped / max(1, tot.forward), tot.up, tot.down))
    print("wrote reward.csv in each session; train with: python3 train.py --root %s --reward ..." % a.root)


if __name__ == "__main__":
    main()
