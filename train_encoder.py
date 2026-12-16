"""Train the encoder in one go: generate the dataset if missing, train (resuming if a run exists),
then write the review sheets. Everything comes from the training config (default
configs/train_encoder.yaml = encoder v5). Run it from a terminal that stays open:

    venv\\Scripts\\python train_encoder.py                                     (Windows)
    venv/bin/python train_encoder.py                                          (Linux)

Options:  --epochs N   --out-dir DIR   --fresh (start over)   --no-review
          --port 6006 (dashboard port)   --no-dashboard
The TensorBoard dashboard is started alongside and opened in the browser (http://localhost:6006);
it stops when this script ends. To look at a finished run: venv\\Scripts\\tensorboard --logdir runs/encoder
On Windows the PC is kept awake while this runs. Closing the terminal stops training; running
this file again resumes from the last finished epoch.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent


def keep_awake(on):
    if sys.platform == "win32":
        import ctypes
        flags = 0x80000001 if on else 0x80000000          # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def start_dashboard(port):
    """Launch TensorBoard on runs/encoder in the background and open it. Returns the process or None."""
    import socket
    import time
    import webbrowser
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            print(f"dashboard: port {port} already in use, assuming TensorBoard runs there: "
                  f"http://localhost:{port}", flush=True)
            webbrowser.open(f"http://localhost:{port}")
            return None
    (REPO / "runs" / "encoder").mkdir(parents=True, exist_ok=True)
    log = open(REPO / "runs" / "encoder" / "tensorboard.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", "runs/encoder",
                             "--port", str(port), "--reload_interval", "15"],
                            cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(40):                                   # wait until it answers, up to ~20 s
        time.sleep(0.5)
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                print(f"dashboard: http://localhost:{port}", flush=True)
                webbrowser.open(f"http://localhost:{port}")
                return proc
        if proc.poll() is not None:
            break
    print("dashboard did not start; see runs/encoder/tensorboard.log", flush=True)
    return proc


def run(args):
    print(">", " ".join(args), flush=True)
    r = subprocess.run([sys.executable, *args], cwd=REPO)
    if r.returncode:
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_encoder.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--out-dir")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--no-review", action="store_true")
    ap.add_argument("--port", type=int, default=6006)
    ap.add_argument("--no-dashboard", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from sim.config import load_config
    cfg = load_config(a.config)                      # follows `base:` (sim/config.py)
    data = cfg["data"]
    out_dir = a.out_dir or cfg["train"]["out_dir"]
    keep_awake(True)
    dash = None if a.no_dashboard else start_dashboard(a.port)
    try:
        run(["-m", "perception.dataset.generate", "--out", data["dir"], "--frames", str(data.get("frames", 30000)),
             "--floor-version", str(data.get("floor_version", 2)),
             "--config", data.get("arena_config", "configs/arena.yaml")])
        train = ["-m", "perception.train", "--config", a.config, "--out-dir", out_dir]
        if a.epochs:
            train += ["--epochs", str(a.epochs)]
        if a.fresh:
            train.append("--fresh")
        run(train)
        if not a.no_review:
            run(["-m", "perception.review", "--run", out_dir, "--train-config", a.config])
    finally:
        keep_awake(False)
        if dash and dash.poll() is None:
            input("\nTraining finished. Press Enter to close the dashboard... ")
            dash.terminate()


if __name__ == "__main__":
    main()
