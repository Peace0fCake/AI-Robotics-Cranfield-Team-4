#!/usr/bin/env python3
"""Evaluate behaviour cloning + Dijkstra offline, on held-out frames. LAPTOP.

    python3 prepare_dataset.py --root ~/car_dataset_raw1 --seg-split      # once
    python3 eval_hybrid.py --root ~/car_dataset_raw1 --bc models/bc_seginit --seg models/seg_final
    -> models/bc_seginit/hybrid_eval.json, hybrid_examples.jpg

Runs exactly what the car runs (both networks through OpenCV DNN on the raw view, the Dijkstra
planner, hybrid.HybridArbiter) on every forward-driving TEST frame. The test chunks are held out
from both networks (the shared train_seg.py split), so neither network has seen these images.

For six drivers - BC alone, Dijkstra alone, BC + Dijkstra "check" (BC decides, Dijkstra checks
and falls back; --match safe and --match direction), "gate" and "blend"
(Dijkstra 60 : BC 40 by default) - it reports:
  * agreement with the human driver (left / straight / right, 2 frames of reaction delay, as in
    train.py), with a 95% confidence interval: how human-like the driving is
  * clear-heading rate: how often the commanded heading is clear of (inflated) obstacles on the
    planner's map for the next ~40 cm the camera can see: a collision-risk proxy. It is judged on
    the floor/obstacle network's map, so it measures consistency with that map, not ground truth
  * who steered in each combined mode
  * BC's unsafe choices ("false positives": BC drives a heading that is NOT clear on the map) and
    how many of them each combined mode turned into a clear heading - the direct answer to
    "does Dijkstra correct BC?"
It also writes hybrid_decisions.csv: one row per frame with the decision columns - what the human
did, what BC wanted, what Dijkstra wanted, and the final decision of each mode.
"""
import argparse, csv, json, math, os

import cv2
import numpy as np

from dijkstra_planner import DijkstraConfig, DijkstraPlanner
from hybrid import CLASS_NAMES, HybridArbiter, bc_steer, heading_clear as _heading_clear, steer_class, draw_decision
from train import load_index


def wilson(k, n, z=1.96):
    """95% confidence interval of a proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_net(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    net = cv2.dnn.readNetFromONNX(os.path.join(d, "model.onnx"))
    return net, (meta["input"]["width"], meta["input"]["height"]), meta


def run(net, size, img):
    x = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    net.setInput(x.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
    return net.forward()


def heading_clear(plan, steer, planner):
    """hybrid.heading_clear with the planner's settings."""
    return _heading_clear(plan, steer, planner.cfg)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", default="~/car_dataset_raw1")
    ap.add_argument("--bc", required=True, help="behaviour-cloning model folder (train.py, raw view)")
    ap.add_argument("--seg", default="models/seg_final", help="floor/obstacle model folder (train_seg.py)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--label-shift", type=int, default=2)
    ap.add_argument("--align-deg", type=float, default=15.0, help="gate mode: see avoid_bridge.py --hybrid-align-deg")
    ap.add_argument("--dijkstra-weight", type=float, default=0.75, help="blend mode: Dijkstra's share of the steering")
    ap.add_argument("--free-space-frac", type=float, default=0.5, help="blend mode: Dijkstra alone above this open-floor share")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)

    df = load_index(root, a.label_shift, 25)
    df = df[(df.split == a.split) & (df.forward > 0)].reset_index(drop=True)
    bc_net, bc_size, bc_meta = load_net(a.bc)
    seg_net, seg_size, _ = load_net(a.seg)
    if bc_meta.get("view") != "raw":
        raise SystemExit("the BC model must be trained on raw-view data")
    planner = DijkstraPlanner(DijkstraConfig(memory=0.0))      # frames are evaluated one at a time
    temp = float(bc_meta.get("temperature", 1.0))
    arbs = {"check": HybridArbiter(planner, mode="check", match="safe", temperature=temp),
            "check_dir": HybridArbiter(planner, mode="check", match="direction", temperature=temp),
            "gate": HybridArbiter(planner, align_tol_deg=a.align_deg, mode="gate", temperature=temp),
            "blend": HybridArbiter(planner, mode="blend", dijkstra_weight=a.dijkstra_weight,
                                   free_space_frac=a.free_space_frac, temperature=temp)}
    modes = tuple(arbs)

    rows, examples = [], []
    for i, r in df.iterrows():
        img = cv2.imread(os.path.join(root, r.color_path))
        o = run(bc_net, bc_size, img)[0]
        e = np.exp(o[:3] - o[:3].max())
        pr = e / e.sum()
        nn = (float(pr[0]), float(pr[1]), float(pr[2]), float(1 / (1 + np.exp(-o[3]))))
        prob = 1.0 / (1.0 + np.exp(-run(seg_net, seg_size, img)[0, 0]))
        planner.prev = None
        plan = planner.plan(prob)
        bc_only = bc_steer(*nn[:3])
        dj_only = 0.0 if plan.blocked else float(plan.steer_deg)
        row = {"file": r.color_path, "human": int(r.steer_cls),
               "bc": steer_class(bc_only), "bc_steer": bc_only,
               "dijkstra": None if plan.blocked else steer_class(dj_only), "dijkstra_steer": dj_only,
               "clear_bc": heading_clear(plan, bc_only, planner),
               "clear_dijkstra": None if plan.blocked else heading_clear(plan, dj_only, planner),
               "clear_human": heading_clear(plan, 35.0 * (int(r.steer_cls) - 1), planner),
               "plan_blocked": bool(plan.blocked)}
        for m in modes:
            d = arbs[m].decide(nn, plan)
            row[m] = None if d.source == "blocked" else steer_class(d.steer)
            row[m + "_steer"] = d.steer
            row[m + "_source"] = d.source
            row["clear_" + m] = None if d.source == "blocked" else heading_clear(plan, d.steer, planner)
            if m == "blend" and d.source == "Dijkstra, blend unsafe" and len(examples) < 6:
                v = img.copy()
                p = cv2.resize(prob, (v.shape[1], v.shape[0]))
                tint = np.zeros_like(v)
                tint[p <= 0.5], tint[p > 0.5] = (0, 160, 0), (0, 0, 200)
                v = cv2.addWeighted(v, 0.6, tint, 0.4, 0)
                v = draw_decision(v, planner, d)
                for k, t in enumerate(("BC %s, Dijkstra %s -> %s" % (d.bc_decision, d.dijkstra_decision, d.final_decision),
                                       "human drove %s" % CLASS_NAMES[int(r.steer_cls)])):
                    cv2.putText(v, t, (5, 14 + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                examples.append(v)
        rows.append(row)

    n = len(rows)
    name = lambda c: "stop" if c is None else CLASS_NAMES[c]
    with open(os.path.join(a.bc, "hybrid_decisions.csv"), "w", newline="") as f:   # the decision columns
        wr = csv.writer(f)          # quotes fields such as "BC direction, Dijkstra path"
        wr.writerow(["frame", "human", "bc_decision", "bc_steer", "dijkstra_decision", "dijkstra_steer",
                     "check_decision", "check_steer", "check_source",
                     "check_dir_decision", "check_dir_steer", "check_dir_source",
                     "gate_decision", "gate_steer", "gate_source", "blend_decision", "blend_steer",
                     "blend_source", "bc_heading_clear", "check_heading_clear", "blend_heading_clear"])
        for x in rows:
            wr.writerow([x["file"], CLASS_NAMES[x["human"]], name(x["bc"]), "%.1f" % x["bc_steer"],
                         "blocked" if x["plan_blocked"] else name(x["dijkstra"]), "%.1f" % x["dijkstra_steer"],
                         name(x["check"]), "%.1f" % x["check_steer"], x["check_source"],
                         name(x["check_dir"]), "%.1f" % x["check_dir_steer"], x["check_dir_source"],
                         name(x["gate"]), "%.1f" % x["gate_steer"], x["gate_source"],
                         name(x["blend"]), "%.1f" % x["blend_steer"], x["blend_source"],
                         x["clear_bc"], x["clear_check"], x["clear_blend"]])

    res = {"frames": n, "split": a.split, "bc_model": a.bc, "seg_model": a.seg,
           "dijkstra_weight": a.dijkstra_weight, "drivers": {}}
    for k in ("bc", "dijkstra") + modes:
        agree = sum(1 for x in rows if x[k] == x["human"])
        moving = [x for x in rows if x["clear_" + k] is not None]       # a stop is never "unclear"
        clear = sum(1 for x in moving if x["clear_" + k])
        agree_m = sum(1 for x in rows if x[k] is not None and x[k] == x["human"])
        n_m = sum(1 for x in rows if x[k] is not None)
        res["drivers"][k] = {"agree_human": agree / max(n, 1), "agree_ci95": wilson(agree, n),
                             "agree_when_moving": agree_m / max(n_m, 1), "agree_moving_ci95": wilson(agree_m, n_m),
                             "clear_heading": clear / max(len(moving), 1), "clear_ci95": wilson(clear, len(moving)),
                             "stopped": sum(1 for x in rows if x[k] is None) / max(n, 1)}
    hc = sum(1 for x in rows if x["clear_human"])
    res["human_clear_heading"] = hc / max(n, 1)
    res["sources"] = {m: {s: sum(1 for x in rows if x[m + "_source"] == s) / max(n, 1)
                          for s in arbs[m].counts if any(x[m + "_source"] == s for x in rows)} for m in modes}
    # BC's unsafe choices, where the planner did find a path: does the combined driver fix them?
    unsafe = [x for x in rows if not x["plan_blocked"] and not x["clear_bc"]]
    res["bc_unsafe"] = {"frames": len(unsafe), "of_frames_with_path": sum(1 for x in rows if not x["plan_blocked"]),
                        "bc_drives_with_no_path": sum(1 for x in rows if x["plan_blocked"]),
                        "human_agreed_with_bc": sum(1 for x in unsafe if x["bc"] == x["human"])}
    for m in modes:
        res["bc_unsafe"][m + "_made_clear"] = sum(1 for x in unsafe if x["clear_" + m])
        res["bc_unsafe"][m + "_changed_decision"] = sum(1 for x in unsafe if x[m] != x["bc"])
        res["bc_unsafe"][m + "_human_agreed"] = sum(1 for x in unsafe if x[m] == x["human"])
    out = os.path.join(a.bc, "hybrid_eval.json")
    json.dump(res, open(out, "w"), indent=2)

    w = round(100 * a.dijkstra_weight)
    names = {"bc": "BC alone", "dijkstra": "Dijkstra alone", "gate": "BC+Dijkstra gate",
             "check": "check (safe)", "check_dir": "check (same dir)",
             "blend": "blend D%d:BC%d" % (w, 100 - w)}
    print("%d forward-driving %s frames (held out from both networks)\n" % (n, a.split))
    print("%-18s %-24s %-26s %-26s %s" % ("driver", "agrees with human", "agrees, when moving",
                                          "heading clear, when moving", "stops"))
    for k in ("bc", "dijkstra") + modes:
        r = res["drivers"][k]
        print("%-18s %3.0f%% (CI %2.0f-%2.0f%%)      %3.0f%% (CI %2.0f-%2.0f%%)        %3.0f%% (CI %2.0f-%2.0f%%)        %3.0f%%"
              % (names[k], 100 * r["agree_human"], 100 * r["agree_ci95"][0], 100 * r["agree_ci95"][1],
                 100 * r["agree_when_moving"], 100 * r["agree_moving_ci95"][0], 100 * r["agree_moving_ci95"][1],
                 100 * r["clear_heading"], 100 * r["clear_ci95"][0], 100 * r["clear_ci95"][1], 100 * r["stopped"]))
    print("%-18s %-26s %3.0f%%" % ("human", "", 100 * res["human_clear_heading"]))
    for m in modes:
        print("\nwho steered (%s): " % names[m] + ", ".join("%s %.0f%%" % (s, 100 * v) for s, v in res["sources"][m].items()), end="")
    u = res["bc_unsafe"]
    print("\n\nBC's unsafe choices: %d of the %d frames where the planner found a path (BC would also drive on "
          "the %d frames where the planner sees no path)" % (u["frames"], u["of_frames_with_path"], u["bc_drives_with_no_path"]))
    for m in modes:
        print("  %-18s made clear %d/%d, changed BC's decision %d/%d, human agreed with the result %d/%d (with BC %d/%d)"
              % (names[m], u[m + "_made_clear"], u["frames"], u[m + "_changed_decision"], u["frames"],
                 u[m + "_human_agreed"], u["frames"], u["human_agreed_with_bc"], u["frames"]))
    if examples:
        while len(examples) % 3:
            examples.append(np.zeros_like(examples[0]))
        sheet = np.vstack([np.hstack(examples[i:i + 3]) for i in range(0, len(examples), 3)])
        cv2.imwrite(os.path.join(a.bc, "hybrid_examples.jpg"), sheet)
    print("\nwrote %s and hybrid_decisions.csv" % out)


if __name__ == "__main__":
    main()
