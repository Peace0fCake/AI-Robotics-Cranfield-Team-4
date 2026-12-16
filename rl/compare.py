"""Compare policy runs: learning curves (training episodes) and held-out evaluation side by side.

    venv\\Scripts\\python -m rl.compare --runs runs/policy/mlp4 runs/policy/mlp1 runs/policy/binconv4
Writes runs/policy/compare.png and runs/policy/compare.txt
"""

import argparse
import csv
import json
from pathlib import Path

from rl.ppo import REPO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="runs/policy")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    keys = [("success_rate", "success rate"), ("collision_rate", "collision rate"), ("return_mean", "return"),
            ("min_gap_human_m", "closest approach to humans (m)")]
    logs = {r: list(csv.DictReader(open(REPO / r / "log.csv"))) for r in a.runs}
    if any(x.get("level") not in (None, "") for rows in logs.values() for x in rows):
        keys.append(("sheets_mean", "sheets per episode (curriculum)"))
    fig, axs = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.6))
    lines = []
    for r in a.runs:
        p = REPO / r
        name = p.name
        rows = logs[r]
        steps = [int(x["step"]) for x in rows]
        for ax, (k, lab) in zip(axs, keys):
            ys = [float(x[k]) if x.get(k) not in (None, "") else float("nan") for x in rows]
            ax.plot(steps, ys, label=name)
            ax.set_title(lab)
            ax.set_xlabel("environment steps")
        m = p / "eval" / "metrics.json"
        if m.exists():
            ev = json.loads(m.read_text())
            for mode in ("noisy", "clean"):
                e = ev[mode]
                lines.append(f"{name:12s} {mode:6s} success {e['success_rate']:.3f}  collision {e['collision_rate']:.3f}"
                             f"  (human {e['hit_human_rate']:.3f}, car {e['hit_car_rate']:.3f}, building "
                             f"{e['hit_building_rate']:.3f}, box {e['hit_box_rate']:.3f})  out {e['out_of_bounds_rate']:.3f}"
                             f"  timeout {e['timeout_rate']:.3f}  closest m: human {e.get('min_gap_human_m', float('nan')):.3f}"
                             f" car {e.get('min_gap_car_m', float('nan')):.3f}"
                             f" building {e.get('min_gap_building_m', float('nan')):.3f}")
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(out / "compare.png", dpi=120)
    text = "Held-out evaluation (rl/evaluate.py), deterministic actions\n" + "\n".join(lines) + "\n"
    (out / "compare.txt").write_text(text)
    print(text)
    print(f"written {out / 'compare.png'}")


if __name__ == "__main__":
    main()
