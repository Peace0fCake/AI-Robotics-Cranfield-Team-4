"""Train the driving policy (stage 2) in one go: PPO with the frozen encoder in the loop, then the
held-out evaluation, for one or more configs in turn, and a comparison of the runs at the end.

    python train_policy.py                                  the final recipe (configs/train_policy.yaml)
    python train_policy.py --steps 2000000                  a shorter run (the config has 10M)
    python train_policy.py --config my_a.yaml my_b.yaml     several configs in turn, then compared

Options:  --steps N (env steps per run)   --envs N   --fresh (start over)   --no-eval
          --resume-from FILE (one config only: continue from a kept snapshot, <run>/ckpt/step_<n>.pt)
          --port 6007 (dashboard port)    --no-dashboard
Needs a trained encoder (the `encoder:` folder in the config, runs/encoder/v5 by default).
The TensorBoard dashboard (http://localhost:6007) shows every run under runs/policy. On Windows the
PC is kept awake. Closing the terminal stops training; running this file again resumes each run
from its last update.
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent


def keep_awake(on):
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def start_dashboard(port, logdir="runs/policy"):
    import socket
    import time
    import webbrowser
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            print(f"dashboard: port {port} already in use, assuming TensorBoard runs there: http://localhost:{port}")
            webbrowser.open(f"http://localhost:{port}")
            return None
    (REPO / logdir).mkdir(parents=True, exist_ok=True)
    log = open(REPO / logdir / "tensorboard.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", logdir, "--port", str(port),
                             "--reload_interval", "15"], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(40):
        time.sleep(0.5)
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                print(f"dashboard: http://localhost:{port}", flush=True)
                webbrowser.open(f"http://localhost:{port}")
                return proc
        if proc.poll() is not None:
            break
    print(f"dashboard did not start; see {logdir}/tensorboard.log", flush=True)
    return proc


def run(args):
    print(">", " ".join(args), flush=True)
    return subprocess.run([sys.executable, *args], cwd=REPO).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", default=["configs/train_policy.yaml"])
    ap.add_argument("--steps", type=int)
    ap.add_argument("--envs", type=int)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--resume-from")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--port", type=int, default=6007)
    ap.add_argument("--no-dashboard", action="store_true")
    a = ap.parse_args()
    configs = a.config
    if a.resume_from and len(configs) > 1:
        ap.error("--resume-from works with one config only")

    sys.path.insert(0, str(REPO))
    from rl.ppo import load_cfg

    keep_awake(True)
    dash = None if a.no_dashboard else start_dashboard(a.port)
    runs = []
    try:
        for c in configs:
            out = load_cfg(c)["out_dir"]
            cmd = ["-m", "rl.ppo", "--config", c]
            if a.steps:
                cmd += ["--steps", str(a.steps)]
            if a.envs:
                cmd += ["--envs", str(a.envs)]
            if a.fresh:
                cmd.append("--fresh")
            if a.resume_from:
                cmd += ["--resume-from", a.resume_from]
            if run(cmd):
                print(f"training failed for {c}; going on with the next config", flush=True)
                continue
            runs.append(out)
            if not a.no_eval:
                run(["-m", "rl.evaluate", "--run", out])
        if len(runs) > 1:
            run(["-m", "rl.compare", "--runs", *runs])
    finally:
        keep_awake(False)
        if dash and dash.poll() is None:
            input("\nTraining finished. Press Enter to close the dashboard... ")
            dash.terminate()


if __name__ == "__main__":
    main()
