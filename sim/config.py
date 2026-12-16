"""YAML config loading with inheritance, shared by the sim and the training code (no MuJoCo import).

A config with `base: other.yaml` starts from that file (recursively, paths relative to the repo
root) and overrides it key by key: nested dicts are merged, anything else replaces the base value
(so `sensor_mask: null` removes the base's mask). Example: configs/arena_v5_nomask.yaml.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def merge(base, over):
    """Deep merge: dicts are merged recursively, other values in `over` replace those in `base`."""
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(out.get(k), dict) and isinstance(v, dict) else v
    return out


def load_config(path):
    """Read a YAML config (path relative to the repo root), following `base:`."""
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with open(p, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base = cfg.pop("base", None)
    return merge(load_config(base), cfg) if base else cfg
