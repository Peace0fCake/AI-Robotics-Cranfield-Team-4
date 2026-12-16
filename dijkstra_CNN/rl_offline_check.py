#!/usr/bin/env python3
"""Sim-to-real check: run the MuJoCo-trained RL policy on REAL recorded frames (car_dataset_raw1 sessions).

For every frame: floor/obstacle network -> Dijkstra map -> RL observation (rl_driver.py) -> policy action,
compared with what the human driver did in that frame (manual sessions) and with the sonar:

  * direction agreement: policy forward-left / straight / right / reverse vs the human's command
  * unsafe forward: the policy drives forward while the sonar reads < 25 cm from the bumper
  * blocked agreement: the policy reverses / stops where the human reversed or stopped

    python3 rl_offline_check.py models/rl_policy/policy.npz --sessions 8 --every 5
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

from dijkstra_planner import DijkstraConfig, DijkstraPlanner
from rl_driver import RLDriver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--root", default=os.path.expanduser("~/car_dataset_raw1"))
    ap.add_argument("--seg", default=os.path.expanduser("~/adeept_astar/Hriday/models/seg_r2"))
    ap.add_argument("--sessions", type=int, default=8, help="newest manual sessions to use")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--human", default="all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sm = json.load(open(os.path.join(a.seg, "meta.json")))
    seg = cv2.dnn.readNetFromONNX(os.path.join(a.seg, "model.onnx"))
    ss = (sm["input"]["width"], sm["input"]["height"])
    pl = DijkstraPlanner(DijkstraConfig())
    drv = RLDriver(a.policy, pl, human=a.human)
    manual = []
    for d in sorted(glob.glob(os.path.join(a.root, "session_*"))):
        if os.path.exists(os.path.join(d, "decisions.csv")):
            continue                                         # autonomous run, not a human
        lb = os.path.join(d, "labels.csv")
        if os.path.exists(lb) and len(pd.read_csv(lb, usecols=["frame_id"])) > 200:
            manual.append(d)
    manual = manual[-a.sessions:]
    rows = []
    for d in manual:
        lb = pd.read_csv(os.path.join(d, "labels.csv"))
        drv.reset()
        pl.reset_memory()
        for i in range(0, len(lb), 1):
            r = lb.iloc[i]
            if i % a.every:
                continue
            img = cv2.imread(os.path.join(d, r.color_path))
            if img is None:
                continue
            seg.setInput(cv2.resize(img, ss, interpolation=cv2.INTER_AREA).astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
            prob = 1 / (1 + np.exp(-seg.forward()[0, 0]))
            plan = pl.plan(prob)
            sonar = r.sonar_cm - 5.5 if pd.notna(r.sonar_cm) else None
            drv.last_t = -1e9                                # decide on every sampled frame
            v, steer, ai, why = drv.step(plan, sonar, None, float(r.t_unix), stop_cm=-1)
            hv, hs = float(r.speed_pct), float(r.steer_cmd_deg)
            rows.append({"session": os.path.basename(d), "frame": int(r.frame_id), "rl_v": v, "rl_steer": steer,
                         "human_v": hv, "human_steer": hs, "sonar": sonar, "centre_depth": float(drv.last_depth[7])})
    df = pd.DataFrame(rows)

    def cls(v, s):
        if v < 0:
            return "reverse"
        if v == 0:
            return "stop"
        return "left" if s > 8 else "right" if s < -8 else "straight"
    df["rl"] = [cls(v, s) for v, s in zip(df.rl_v, df.rl_steer)]
    df["human"] = [cls(v, s) for v, s in zip(df.human_v, df.human_steer)]
    fw = df[df.human_v > 0]
    res = {"frames": len(df), "sessions": len(manual),
           "human_forward_frames": len(fw),
           "agree_direction_when_human_forward": float((fw.rl == fw.human).mean()),
           "rl_forward_when_human_forward": float((fw.rl_v > 0).mean()),
           "rl_class_counts": df.rl.value_counts().to_dict(),
           "human_class_counts": df.human.value_counts().to_dict()}
    close = df[(df.sonar.notna()) & (df.sonar < 25)]
    res["close_frames_sonar_lt_25cm"] = len(close)
    res["rl_forward_straight_when_close"] = float(((close.rl_v > 0) & (close.rl == "straight")).mean()) if len(close) else None
    res["rl_turn_or_back_when_close"] = float((close.rl != "straight").mean()) if len(close) else None
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
        df.to_csv(a.out.replace(".json", ".csv"), index=False)


if __name__ == "__main__":
    sys.exit(main())
