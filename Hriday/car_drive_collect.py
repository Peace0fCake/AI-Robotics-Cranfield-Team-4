#!/usr/bin/env python3
"""Game-style driving + DATA COLLECTION for the Adeept Pico car. Runs on the LAPTOP.

    python3 car_drive_collect.py              # Pi at adeept@adeept6.local runs ~/collect_bridge.py
    python3 car_drive_collect.py user@host    # Pi at another address
    python3 car_drive_collect.py --local      # Pico + camera on this laptop
    python3 car_drive_collect.py --mock       # no hardware: fake Pico + fake camera (testing)
    python3 car_drive_collect.py --out=~/car_dataset_v2   # save sessions in another folder on the Pi
    python3 car_drive_collect.py --out=~/car_dataset_v2 --view-model=~/model/model.onnx
    python3 car_drive_collect.py --out=~/car_dataset_v5 --region    # camera region from fov_check.py
    python3 car_drive_collect.py --out=~/car_dataset_raw1 --raw-view   # whole camera view, scaled down
    Live view while driving: http://adeept6.local:8080 (green floor / red obstacles, your steering)

Hold W/S to drive, A/D to steer. C = start/stop recording.
X = mark "that was a mistake" (the last 2 s are dropped from training)
V = mark "that was a good move" (the last 2 s count double)   -> marks.csv in the session folder
J / L / K = sonar servo left / right / centre (needs the 'look' patch in main.py).
Path: laptop window -> ssh -> Pi (collect_bridge.py: camera + logging) -> USB -> Pico.
"""
import glob, json, os, queue, subprocess, sys, threading, time
import tkinter as tk

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
HOST = ARGS[0] if ARGS else "adeept@adeept6.local"
LOCAL = "--local" in sys.argv
MOCK = "--mock" in sys.argv
OUT = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--out=")), None)
OUT_ARGS = ["--out", OUT] if OUT else []      # e.g. --out=~/car_dataset_v2 (folder on the Pi)
VIEW_MODEL = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--view-model=")), None)
if VIEW_MODEL:                                 # show a trained network's opinion in the live view
    OUT_ARGS += ["--view-model", VIEW_MODEL]
if "--region" in sys.argv:                      # use the camera region chosen with fov_check.py
    OUT_ARGS += ["--region"]
if "--raw-view" in sys.argv:                    # save the whole camera view (no region / crop)
    OUT_ARGS += ["--raw-view"]
BRIDGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "collect_bridge.py")
SONAR_STEP = 15
STEER = 35          # degrees, servo limit in main.py
SEND_MS = 100       # resend while held (Pico auto-stops after 400 ms of silence)
ANGLES = (90, 45, 0, -45, -90)

KEYMAP = {"w": "w", "up": "w", "s": "s", "down": "s",
          "a": "a", "left": "a", "d": "d", "right": "d"}


class Car:
    def __init__(self, root):
        self.root = root
        self.held = set()
        self.pending_release = {}
        self.speed = 40
        self.last_sent = (0, 0)
        self.auto_front = False
        self.inbox = queue.Queue()
        self.recording = False
        self.rec_text = "REC off  (C to start)"
        self.sonar_angle = 0

        if MOCK:
            print("Mock mode: fake Pico + fake camera, data goes to ~/car_dataset")
            cmd = [sys.executable, "-u", BRIDGE, "--mock"] + OUT_ARGS
        elif LOCAL:
            if not glob.glob("/dev/ttyACM*"):
                sys.exit("--local: no Pico plugged into this laptop (/dev/ttyACM*).")
            print("Using the Pico plugged into this laptop...")
            cmd = [sys.executable, "-u", BRIDGE] + OUT_ARGS
        else:
            print("Connecting to %s (enter the Pi's password here if asked)..." % HOST)
            cmd = ["ssh", HOST, "python3 -u ~/collect_bridge.py" + "".join(" " + x for x in OUT_ARGS)]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=self.reader, daemon=True).start()

        root.title("Pico car")
        root.configure(bg="#111")
        font = ("DejaVu Sans Mono", 13)
        self.status = tk.Label(root, font=("DejaVu Sans Mono", 22, "bold"),
                               fg="#7CFC00", bg="#111", width=26)
        self.status.pack(padx=16, pady=(16, 4))
        self.info = tk.Label(root, font=font, fg="#ddd", bg="#111", justify="left")
        self.info.pack(padx=16, pady=4)
        self.sensor = tk.Label(root, font=font, fg="#6cf", bg="#111", justify="left")
        self.sensor.pack(padx=16, pady=4)
        self.rec = tk.Label(root, font=("DejaVu Sans Mono", 15, "bold"),
                            fg="#ccc", bg="#111", text=self.rec_text)
        self.rec.pack(padx=16, pady=4)
        tk.Label(root, font=("DejaVu Sans Mono", 11), fg="#999", bg="#111", justify="left",
                 text="W/S or ↑/↓  drive      A/D or ←/→  steer   (hold; release = stop)\n"
                      "C  record on/off        X  mark mistake   V  mark good move\n"
                      "J / L / K  sonar left / right / centre\n"
                      "Q / E  slower / faster   Space  stop\n"
                      "F  front distance        G  auto front distance on/off\n"
                      "R  full sonar sweep (moves sonar servo)    Esc  quit"
                 ).pack(padx=16, pady=(4, 16))
        self.sensor_text = "sensors: press F (front) or R (sweep)"

        root.bind("<KeyPress>", self.on_press)
        root.bind("<KeyRelease>", self.on_release)
        root.bind("<FocusOut>", lambda e: self.held.clear())   # never keep driving unfocused
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.tick()
        self.poll_inbox()
        self.front_loop()

    def flash(self, text, colour):
        """Show a short message under the REC line for 1.5 s (mark feedback)."""
        self.rec.config(text=text, fg=colour)
        self.root.after(1500, lambda: self.rec.config(text=self.rec_text,
                                                      fg="#f44" if self.recording else "#ccc"))

    # --- link ---------------------------------------------------------------
    def send(self, obj):
        try:
            self.proc.stdin.write(json.dumps(obj) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            self.status.config(text="DISCONNECTED", fg="#f44")

    def reader(self):
        for line in self.proc.stdout:
            if line.startswith("RL:"):
                try:
                    self.inbox.put(json.loads(line[3:]))
                except ValueError:
                    pass
        self.inbox.put({"_closed": True})

    def poll_inbox(self):
        while not self.inbox.empty():
            msg = self.inbox.get()
            if msg.get("_closed"):
                self.status.config(text="DISCONNECTED", fg="#f44")
            elif "rec" in msg:
                self.recording = msg["rec"]
                self.rec_text = "%s  frames %d  segment %d" % (
                    "● REC" if msg["rec"] else "REC off", msg["frames"], msg["segment"])
                self.rec.config(text=self.rec_text, fg="#f44" if msg["rec"] else "#ccc")
            elif "mark_ignored" in msg:
                self.flash(msg["mark_ignored"], "#f44")
            elif "mark" in msg:
                bad = msg["mark"] == "bad"
                self.flash("%s marked at frame %d  (%s #%d)" % (
                    "✗ MISTAKE" if bad else "✓ GOOD MOVE", msg.get("frame", -1),
                    "X" if bad else "V", msg.get("count") or 0), "#f80" if bad else "#4f4")
            elif "look" in msg:
                self.sonar_angle = msg["look"]
            elif msg.get("ready"):
                self.sensor_text = "connected - Pico ready" + (
                    "  (session %s)" % msg["session"] if "session" in msg else "")
            elif "front" in msg:
                f = msg["front"]
                self.sensor_text = "front: %s    IR L/M/R: %s" % (
                    "%.1f cm" % f if f is not None else "--", " ".join(map(str, msg["ir"])))
            elif "sonar" in msg or "obs" in msg:
                o = msg.get("obs", msg)
                parts = ["%+d°:%s" % (a, "%.0f" % d if d is not None else "--")
                         for a, d in zip(ANGLES, o.get("sonar", []))]
                self.sensor_text = "sweep cm: " + "  ".join(parts) + \
                                   "\nIR L/M/R: " + " ".join(map(str, o.get("ir", [])))
            elif "error" in msg:
                self.sensor_text = "Pico error: " + msg["error"]
        self.sensor.config(text=self.sensor_text)
        self.root.after(50, self.poll_inbox)

    # --- keys (debounced: X11 auto-repeat sends fake release/press pairs) ----
    def on_press(self, e):
        k = e.keysym.lower()
        if k in KEYMAP:
            key = KEYMAP[k]
            if key in self.pending_release:
                self.root.after_cancel(self.pending_release.pop(key))
            self.held.add(key)
        elif k == "c":
            self.send({"cmd": "rec", "on": not self.recording})
        elif k in ("x", "v"):                              # reward marks for the last 2 s of driving
            if not self.recording:
                self.flash("not recording - press C first", "#f44")
            else:
                self.send({"cmd": "mark", "kind": "bad" if k == "x" else "good"})
        elif k in ("j", "l", "k"):
            a = {"j": self.sonar_angle + SONAR_STEP, "l": self.sonar_angle - SONAR_STEP, "k": 0}[k]
            self.send({"cmd": "look", "a": max(-90, min(90, a))})
        elif k == "q":
            self.speed = max(20, self.speed - 10)
        elif k == "e":
            self.speed = min(100, self.speed + 10)
        elif k == "space":
            self.held.clear()
            self.send({"cmd": "drive", "v": 0, "steer": 0})
        elif k == "f":
            self.send({"cmd": "front"})
        elif k == "g":
            self.auto_front = not self.auto_front
        elif k == "r":
            self.held.clear()
            self.sensor_text = "sweeping..."
            self.send({"cmd": "sense"})
        elif k == "escape":
            self.quit()

    def on_release(self, e):
        k = e.keysym.lower()
        if k in KEYMAP:
            key = KEYMAP[k]
            self.pending_release[key] = self.root.after(
                40, lambda: (self.held.discard(key), self.pending_release.pop(key, None)))

    # --- control loop ---------------------------------------------------------
    def tick(self):
        v = (self.speed if "w" in self.held else 0) - (self.speed if "s" in self.held else 0)
        steer = (STEER if "a" in self.held else 0) - (STEER if "d" in self.held else 0)
        if (v, steer) != (0, 0) or self.last_sent != (0, 0):
            self.send({"cmd": "drive", "v": v, "steer": steer})
            self.last_sent = (v, steer)
        word = {1: "FORWARD", -1: "REVERSE", 0: "STOPPED"}[(v > 0) - (v < 0)]
        turn = {1: " LEFT", -1: " RIGHT", 0: ""}[(steer > 0) - (steer < 0)]
        if self.status.cget("text") != "DISCONNECTED":
            self.status.config(text=word + turn, fg="#7CFC00" if v else "#ccc")
        self.info.config(text="speed %d%%   sonar servo %+d°   auto front: %s"
                              % (self.speed, self.sonar_angle, "ON" if self.auto_front else "off"))
        self.root.after(SEND_MS, self.tick)

    def front_loop(self):
        if self.auto_front:
            self.send({"cmd": "front"})
        self.root.after(400, self.front_loop)

    def quit(self):
        self.send({"cmd": "drive", "v": 0, "steer": 0})
        self.send({"cmd": "stop"})
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=20)   # bridge flushes images + writes labels.xlsx
        except Exception:
            self.proc.terminate()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Car(root)
    root.mainloop()
