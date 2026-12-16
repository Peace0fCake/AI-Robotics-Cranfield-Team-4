#!/usr/bin/env python3
"""Lab capture on the robot: camera -> encoder -> per-bin overlay, recorded for checking the encoder
against measured obstacle positions. Runs on the Pi 5; also runs on a PC on a folder of images.

Each frame: the camera view is cut to 4:3 (the view the sim and the encoder use, D-026), resized to
256 x 192, and its bottom half (256 x 96) goes through encoder_heads.onnx. The overlay shows, per bin:
  coloured bar + text   class, obstacle distance (m), presence p and class confidence c
  thick coloured line   where the encoder thinks that obstacle meets the floor
  magenta line          where it thinks the free floor ends
  (a thick line sitting on a sheet's base means the distance is right)
The top half (not seen by the encoder) is dimmed.

Run on the Pi (ssh in a terminal, so the keys work):
  python3 lab_capture.py --label setup1                 camera + encoder + recording, no driving
  python3 lab_capture.py --label setup1_drive --pico    + keyboard driving and sonar/IR logging
  python3 lab_capture.py --pico --timed-run 40 --seconds 2            speed calibration (no camera)
  python3 lab_capture.py --pico --timed-run 40 --seconds 6 --steer 35  turning circle at full left lock
Live view in a browser: http://<pi address>:8081
On a PC, on saved frames or any image folder (e.g. with a newer encoder):
  python deploy/pi/lab_capture.py --source data/real_cam41 --out runs/lab --view-port 0

Keys (terminal): w/s  faster forward / faster reverse (from stop: start at --power-start; the opposite
key stops first)   a/d  steer left/right by --steer-step   c  centre steering   space  stop
m  mark: save this frame losslessly (robot at a measured pose)   r  pause/resume recording   q  quit
Safety: the Pico stops the motors 0.4 s after the last command (so a crash or lost ssh stops the car)
and refuses to drive forward under 15 cm. Reverse has no guard.

Output, one folder per run in --out (default ~/lab_runs/<date_time>_<label>/):
  frames/NNNNNN.jpg   the camera frames as captured (full view, JPEG 95)
  annotated.mp4       the overlay video (ffmpeg or OpenCV; else annotated/NNNNNN.jpg)
  marks/              lossless PNG of each marked frame + its overlay
  log.jsonl           per frame: time, encoder output (8 bins x [p, p_human, p_car, p_building,
                      dist m, floor m]), sonar cm, IR, drive command, camera metadata, marks
  meta.json           settings, camera model, sensor mode and ScalerCrop, model file
"""

import argparse
import glob
import io
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RES = getattr(Image, "Resampling", Image)
N_BINS, PER_BIN = 8, 6
ENC_W, ENC_H, CROP = 256, 192, (96, 192)       # encoder geometry (configs/arena.yaml camera section)
NAMES = ("human", "car", "building")
COLOURS = ((235, 50, 50), (40, 120, 255), (30, 170, 60))
VIEW_W, VIEW_H, PANEL = 640, 480, 44


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                   # Pillow < 10.1
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default()


FONT, FONT_S = font(14), font(12)


# ----------------------------------------------------------------------------- encoder
class Encoder:
    def __init__(self, path):
        import onnxruntime as ort
        self.path = Path(path)
        self.sess = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])

    def __call__(self, rgb43):
        img = Image.fromarray(rgb43).resize((ENC_W, ENC_H), RES.LANCZOS)    # same resize as the review
        x = np.asarray(img, np.float32)[CROP[0]:CROP[1]].transpose(2, 0, 1)[None] / 255.0
        t = time.perf_counter()
        head = self.sess.run(["head_obs"], {"image": x})[0][0].reshape(N_BINS, PER_BIN)
        return head, (time.perf_counter() - t) * 1000


def to_43(rgb):
    """Centre crop to 4:3. From the whole-sensor 16:9 view this is the same region the camera's own
    4:3 output (320 x 240) covers: 3456 of the 4608 sensor columns, about 52 x 41 deg."""
    h, w = rgb.shape[:2]
    if abs(w * 3 - h * 4) <= 2:
        return rgb
    if w * 3 > h * 4:
        cw = int(round(h * 4 / 3))
        x0 = (w - cw) // 2
        return rgb[:, x0:x0 + cw]
    ch = int(round(w * 3 / 4))
    y0 = (h - ch) // 2
    return rgb[y0:y0 + ch]


# ----------------------------------------------------------------------------- frame sources
class PiCamera:
    """Camera Module 3 through Picamera2, whole sensor (2304 x 1296 binned mode), with the team
    driving code's controls: short exposure, manual focus."""

    def __init__(self, view, lens):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        size = (640, 360) if view == "16:9" else (320, 240)
        cfg = self.cam.create_video_configuration(main={"size": size, "format": "RGB888"},
                                                  raw={"size": (2304, 1296)}, buffer_count=4)
        self.cam.configure(cfg)
        self.cam.start()
        self.cam.set_controls({"AeExposureMode": 1, "AfMode": 0, "LensPosition": lens})
        time.sleep(1.0)                                  # exposure settles
        md = self.cam.capture_metadata()
        conf = self.cam.camera_configuration()
        self.info = dict(model=str(self.cam.camera_properties.get("Model")),
                         pixel_array=str(self.cam.camera_properties.get("PixelArraySize")),
                         raw_mode=str(conf.get("raw", {}).get("size")), main=str(conf["main"]["size"]),
                         scaler_crop=str(md.get("ScalerCrop")), lens_position=md.get("LensPosition"))
        print("camera:", json.dumps(self.info))
        if "wide" in self.info["model"]:
            print("WARNING: this is the WIDE camera module; the sim assumes the standard lens (41 deg).")

    def read(self):
        req = self.cam.capture_request()
        try:
            arr = req.make_array("main")
            md = req.get_metadata()
        finally:
            req.release()
        # Picamera2 "RGB888" is B, G, R in memory: flip to RGB for the encoder
        rgb = np.ascontiguousarray(arr[:, :, :3][:, :, ::-1])
        keep = {k: md.get(k) for k in ("SensorTimestamp", "ExposureTime", "AnalogueGain", "LensPosition")}
        return rgb, keep

    def close(self):
        self.cam.stop()


class FolderSource:
    def __init__(self, path):
        exts = (".jpg", ".jpeg", ".png", ".bmp")
        self.files = sorted(p for p in Path(path).expanduser().iterdir() if p.suffix.lower() in exts)
        if not self.files:
            sys.exit(f"no images in {path}")
        self.k = 0
        self.info = dict(model="folder", source=str(path), frames=len(self.files))

    def read(self):
        if self.k >= len(self.files):
            return None, None
        f = self.files[self.k]
        self.k += 1
        return np.asarray(Image.open(f).convert("RGB")), {"file": f.name}

    def close(self):
        pass


# ----------------------------------------------------------------------------- Pico link
class Pico:
    """USB serial link to the Pico running the team's pico_main_avoid.py (JSON lines; replies start
    with 'RL:'). Commands: drive {v -100..100 % power, steer -35..35 deg, + = left}, front (sonar cm
    + IR line sensors), look (sonar servo angle), stop."""

    def __init__(self, port=None):
        import tty
        ports = [port] if port else (sorted(glob.glob("/dev/serial/by-id/*MicroPython*"))
                                     + sorted(glob.glob("/dev/ttyACM*")))
        if not ports:
            sys.exit("Pico not found (no /dev/ttyACM*): check the USB cable, and that nothing else uses it.")
        self.fd = os.open(ports[0], os.O_RDWR | os.O_NOCTTY)
        tty.setraw(self.fd)
        self.lock = threading.Lock()
        self.front = self.ir = None
        self.front_t = 0.0
        self.guard_n = 0
        self.ok = True
        os.write(self.fd, b'\n{"cmd": "stop"}\n')
        if not self._wait(1.5, b"RL:"):
            for k in range(3):          # restart main.py: Ctrl-C twice, then Ctrl-D (soft reset)
                print(f"restarting main.py on the Pico (try {k + 1})")
                os.write(self.fd, b"\x03"); time.sleep(0.3)
                os.write(self.fd, b"\x03"); time.sleep(0.3)
                os.write(self.fd, b"\x04")
                if self._wait(5, b'RL:{"ready"'):
                    break
            else:
                sys.exit("Pico did not answer: unplug/replug its USB cable and try again.")
        time.sleep(0.2)
        self._drain()
        print("Pico at", ports[0])
        threading.Thread(target=self._reader, daemon=True).start()

    def _wait(self, seconds, token):
        import select
        buf, end = b"", time.time() + seconds
        while time.time() < end:
            if select.select([self.fd], [], [], 0.1)[0]:
                buf += os.read(self.fd, 4096)
                if token in buf:
                    return True
        return False

    def _drain(self):
        import select
        while select.select([self.fd], [], [], 0)[0]:
            os.read(self.fd, 4096)

    def _reader(self):
        import select
        buf = b""
        while self.ok:
            try:
                if not select.select([self.fd], [], [], 0.5)[0]:
                    continue
                data = os.read(self.fd, 4096)
            except OSError:
                data = b""
            if not data:
                print("Pico link lost: the car stops by itself (watchdog). Camera keeps running.")
                self.ok = False
                return
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip().decode(errors="replace")
                if not line.startswith("RL:"):
                    continue
                try:
                    msg = json.loads(line[3:])
                except ValueError:
                    continue
                if "front" in msg:
                    self.front, self.front_t = msg["front"], time.time()
                    if "ir" in msg:
                        self.ir = msg["ir"]
                    if msg.get("guard"):
                        self.guard_n += 1
                if "error" in msg:
                    print("Pico error:", msg["error"])

    def send(self, obj):
        if not self.ok:
            return
        with self.lock:
            try:
                os.write(self.fd, json.dumps(obj).encode() + b"\n")
            except OSError as e:
                print("Pico write failed:", e)
                self.ok = False

    def drive(self, v, steer):
        self.send({"cmd": "drive", "v": int(v), "steer": int(steer)})

    def close(self):
        self.send({"cmd": "stop"})
        time.sleep(0.2)
        self.ok = False
        try:
            os.close(self.fd)
        except OSError:
            pass


# ----------------------------------------------------------------------------- keyboard
class Keys:
    """Single key presses from the ssh terminal (Linux), without Enter."""

    def __init__(self):
        import termios
        import tty
        self.termios = termios
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)

    def get(self):
        import select
        out = []
        while select.select([self.fd], [], [], 0)[0]:
            out.append(os.read(self.fd, 1).decode(errors="ignore"))
        return out

    def restore(self):
        self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.old)


class DriveState:
    def __init__(self, a):
        self.a, self.v, self.steer = a, 0, 0

    def key(self, ch):
        a = self.a
        if ch == "w":
            self.v = 0 if self.v < 0 else (a.power_start if self.v == 0 else min(self.v + 5, a.power_max))
        elif ch == "s":
            self.v = 0 if self.v > 0 else (-a.power_start if self.v == 0 else max(self.v - 5, -a.power_max))
        elif ch == " ":
            self.v = 0
        elif ch == "a":
            self.steer = min(self.steer + a.steer_step, 35)
        elif ch == "d":
            self.steer = max(self.steer - a.steer_step, -35)
        elif ch == "c":
            self.steer = 0


# ----------------------------------------------------------------------------- output
class VideoOut:
    """Annotated video: ffmpeg (H.264, else MPEG-4), else OpenCV, else numbered JPEGs."""

    def __init__(self, path, w, h, fps):
        self.p = self.cv = self.dir = None
        self.k = 0
        if shutil.which("ffmpeg"):
            enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
            codec = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23"] if "libx264" in enc \
                else ["-c:v", "mpeg4", "-q:v", "4"]
            self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                       "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-", *codec, "-pix_fmt", "yuv420p",
                                       str(path)], stdin=subprocess.PIPE)
            return
        try:
            import cv2
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            self._cv2 = cv2
            return
        except ImportError:
            pass
        self.dir = Path(path).with_suffix("")
        self.dir.mkdir(exist_ok=True)
        print(f"no ffmpeg or OpenCV: annotated frames go to {self.dir}/ instead of a video")

    def write(self, img):
        if self.p:
            self.p.stdin.write(np.asarray(img, np.uint8).tobytes())
        elif self.cv:
            self.cv.write(np.asarray(img)[:, :, ::-1])
        else:
            img.save(self.dir / f"{self.k:06d}.jpg", quality=90)
        self.k += 1

    def close(self):
        if self.p:
            self.p.stdin.close()
            self.p.wait()
        elif self.cv:
            self.cv.release()


class Recorder:
    """Writes frames, video and log on a background thread so the loop keeps its rate."""

    def __init__(self, root, label, fps, meta):
        self.dir = Path(root).expanduser() / (time.strftime("%Y%m%d_%H%M%S") + (f"_{label}" if label else ""))
        (self.dir / "frames").mkdir(parents=True)
        (self.dir / "marks").mkdir()
        self.meta = meta
        self.log = open(self.dir / "log.jsonl", "w")
        self.video = VideoOut(self.dir / "annotated.mp4", VIEW_W, VIEW_H + PANEL, fps)
        self.q = queue.Queue(maxsize=64)
        self.n = self.marks = 0
        self.recording = True
        self._write_meta()
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        print("recording to", self.dir)

    def _write_meta(self):
        with open(self.dir / "meta.json", "w") as f:
            json.dump(self.meta, f, indent=2, default=str)

    def _loop(self):
        while True:
            job = self.q.get()
            if job is None:
                return
            kind, a, b = job
            if kind == "frame":
                Image.fromarray(a).save(self.dir / "frames" / b, quality=95)
            elif kind == "video":
                self.video.write(a)
            elif kind == "png":
                a.save(self.dir / "marks" / b)
            elif kind == "log":
                self.log.write(json.dumps(a, default=float) + "\n")

    def add(self, i, rgb, ov, entry):
        name = f"{i:06d}.jpg"
        entry["file"] = f"frames/{name}"
        self.q.put(("frame", rgb, name))
        self.q.put(("video", ov, None))
        self.q.put(("log", entry, None))
        self.n += 1

    def mark(self, i, rgb, ov):
        self.marks += 1
        self.q.put(("png", Image.fromarray(rgb), f"mark{self.marks:02d}_frame{i:06d}.png"))
        self.q.put(("png", ov, f"mark{self.marks:02d}_frame{i:06d}_overlay.png"))
        return self.marks

    def close(self, extra):
        self.q.put(None)
        self.t.join()
        self.video.close()
        self.log.close()
        self.meta.update(extra)
        self._write_meta()


class LiveView:
    """MJPEG stream of the overlay: open http://<pi>:PORT in a browser."""

    def __init__(self, port):
        self.jpg, self.cond = None, threading.Condition()
        view = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path.startswith("/stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            with view.cond:
                                view.cond.wait(2.0)
                                jpg = view.jpg
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                             % len(jpg) + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                else:
                    page = (b"<html><body style='background:#111;margin:0'>"
                            b"<img src='/stream' style='width:100%;max-width:960px'></body></html>")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)

        self.srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        print(f"live view: http://<this machine's address>:{port}")

    def push(self, img):
        b = io.BytesIO()
        img.save(b, "JPEG", quality=80)
        with self.cond:
            self.jpg = b.getvalue()
            self.cond.notify_all()


# ----------------------------------------------------------------------------- overlay
def floor_row(dist, a, h=VIEW_H):
    """Image row of the floor `dist` m ahead of the lens (level camera at a.cam_height)."""
    f = (h / 2) / math.tan(math.radians(a.fovy / 2))
    return float(np.clip((h - 1) / 2 + f * a.cam_height / max(float(dist), 0.05), h / 2, h - 1))


def overlay(rgb43, head, a, lines):
    W, H = VIEW_W, VIEW_H
    arr = np.asarray(Image.fromarray(rgb43).resize((W, H), RES.BILINEAR)).copy()
    arr[:H // 2] = (arr[:H // 2] * 0.5).astype(np.uint8)          # the encoder does not see the top half
    canvas = Image.new("RGB", (W, H + PANEL), (20, 20, 20))
    canvas.paste(Image.fromarray(arr), (0, 0))
    d = ImageDraw.Draw(canvas)
    bw = W // N_BINS
    d.rectangle([0, H // 2 - 47, W, H // 2 - 1], fill=(12, 12, 12))   # backing for the per-bin text
    d.line([(0, H // 2), (W, H // 2)], fill=(200, 200, 200))
    for b in range(N_BINS):
        x0, x1 = b * bw, (b + 1) * bw
        if b:
            d.line([(x0, H // 2), (x0, H - 1)], fill=(110, 110, 110))
        p, probs, dist, floor = float(head[b, 0]), head[b, 1:4], float(head[b, 4]), float(head[b, 5])
        yf = floor_row(floor, a)
        d.line([(x0 + 6, yf), (x1 - 6, yf)], fill=(255, 0, 255), width=2)
        if p >= a.thresh:
            c = int(np.argmax(probs))
            col = COLOURS[c]
            yo = floor_row(dist, a)
            d.line([(x0 + 3, yo), (x1 - 3, yo)], fill=col, width=4)
            d.rectangle([x0 + 3, H // 2 - 12, x1 - 4, H // 2 - 3], fill=col)
            d.text((x0 + 4, H // 2 - 44), f"{NAMES[c]} {dist:.2f}", fill=col, font=FONT_S)
            d.text((x0 + 4, H // 2 - 29), f"p{p:.2f} c{float(probs[c]):.2f}", fill=(220, 220, 220), font=FONT_S)
        elif p >= 0.3:
            d.rectangle([x0 + 3, H // 2 - 12, x1 - 4, H // 2 - 3], outline=(150, 150, 150))
    for k, t in enumerate(lines):
        d.text((6, H + 4 + 19 * k), t, fill=(255, 220, 0) if k == 0 else (230, 230, 230), font=FONT)
    return canvas


# ----------------------------------------------------------------------------- modes
def timed_run(pico, a):
    """Drive at a fixed power (and steering) for a fixed time, then stop: measure the distance
    (speed calibration) or the circle (turning radius) with a tape measure."""
    print(f"timed run: power {a.timed_run:+d} %, steer {a.steer:+d} deg, {a.seconds} s. Starting in 3 s "
          "(Ctrl-C stops).")
    time.sleep(3)
    pico.send({"cmd": "front"})
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        pico.drive(a.timed_run, a.steer)
        time.sleep(0.05)
    pico.drive(0, a.steer)
    pico.send({"cmd": "stop"})
    print(f"stopped after {time.time() - t0:.2f} s; guard stops: {pico.guard_n}. "
          "Measure the distance travelled (same point on the car before and after).")


def default_model():
    for p in (HERE / "encoder_heads.onnx", HERE.parent.parent / "runs" / "encoder" / "v4" / "encoder_heads.onnx"):
        if p.exists():
            return p
    sys.exit("encoder_heads.onnx not found: pass --model, or copy it next to this script")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="encoder_heads.onnx (default: next to this script, else runs/encoder/v4)")
    ap.add_argument("--source", default="picam", help="'picam' or a folder of images")
    ap.add_argument("--view", choices=["16:9", "4:3"], default="16:9",
                    help="16:9 = record the whole sensor (640x360); the encoder gets its 4:3 centre. "
                         "4:3 = 320x240 exactly as the driving code captures")
    ap.add_argument("--lens", type=float, default=2.0, help="fixed focus, dioptres (2.0 = 0.5 m, as the driving code)")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--out", default="~/lab_runs")
    ap.add_argument("--label", default="")
    ap.add_argument("--paused", action="store_true", help="start with recording paused (r starts it)")
    ap.add_argument("--view-port", type=int, default=8081, help="live view port (0 = off)")
    ap.add_argument("--thresh", type=float, default=0.5, help="presence threshold for drawing an obstacle")
    ap.add_argument("--cam-height", type=float, default=0.145, help="lens height, m (configs/arena.yaml)")
    ap.add_argument("--fovy", type=float, default=41.0, help="vertical field of view of the 4:3 view, deg")
    ap.add_argument("--pico", action="store_true", help="connect to the Pico: keyboard driving, sonar + IR logging")
    ap.add_argument("--port", help="Pico serial device (default: auto)")
    ap.add_argument("--ping-hz", type=float, default=5.0, help="sonar pings per second (with --pico)")
    ap.add_argument("--power-start", type=int, default=35, help="motor power %% on the first w/s press")
    ap.add_argument("--power-max", type=int, default=60)
    ap.add_argument("--steer-step", type=int, default=12, help="degrees per a/d press")
    ap.add_argument("--timed-run", type=int, metavar="POWER", help="drive at POWER %% for --seconds, then stop")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--steer", type=int, default=0, help="steering for --timed-run, deg (+ = left)")
    a = ap.parse_args()

    pico = Pico(a.port) if (a.pico or a.timed_run is not None) else None
    if a.timed_run is not None:
        try:
            timed_run(pico, a)
        finally:
            pico.close()
        return

    model = Path(a.model) if a.model else default_model()
    enc = Encoder(model)
    src = PiCamera(a.view, a.lens) if a.source == "picam" else FolderSource(a.source)
    live = LiveView(a.view_port) if a.view_port else None
    keys = Keys() if (sys.stdin.isatty() and os.name == "posix") else None
    drive = DriveState(a)
    meta = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), args=vars(a), model=str(model),
                model_bytes=model.stat().st_size, camera=src.info,
                encoder_input="4:3 centre of the frame -> 256x192 (Lanczos) -> rows 96-192, RGB / 255",
                head_layout="per bin [p_present, p_human, p_car, p_building, dist_m, floor_m], bins left->right")
    rec = Recorder(a.out, a.label, a.fps, meta)
    rec.recording = not a.paused
    if pico:
        pico.send({"cmd": "look", "a": 0})                # sonar straight ahead
    period = 1.0 / a.fps if a.source == "picam" else 0.0
    i, t_start, next_ping, last_print, fps = 0, time.time(), 0.0, 0.0, 0.0
    print("keys: w/s speed, a/d steer, c centre, space stop, m mark, r pause/resume, q quit" if keys
          else "no keyboard (not a Linux terminal): Ctrl-C quits")
    try:
        while True:
            t0 = time.time()
            rgb, md = src.read()
            if rgb is None:
                break
            mark = False
            for ch in (keys.get() if keys else []):
                if ch == "q":
                    raise KeyboardInterrupt
                if ch == "r":
                    rec.recording = not rec.recording
                    print("recording" if rec.recording else "paused")
                mark |= ch == "m"
                drive.key(ch)
            if pico:
                pico.drive(drive.v, drive.steer)
                if t0 >= next_ping:
                    pico.send({"cmd": "front"})
                    next_ping = t0 + 1.0 / a.ping_hz
            rgb43 = to_43(rgb)
            head, ms = enc(rgb43)
            front = pico.front if pico else None
            front_age = round(t0 - pico.front_t, 2) if pico and pico.front is not None else None
            status = [f"{'REC' if rec.recording else 'PAUSED'}  {a.label}  frame {i}  {fps:4.1f} fps  "
                      f"encoder {ms:4.1f} ms  marks {rec.marks}  {model.parent.name}/{model.name}",
                      (f"sonar {front} cm   IR {pico.ir}   drive {drive.v:+d} %  steer {drive.steer:+d} deg   "
                       f"guard stops {pico.guard_n}") if pico else
                      (f"{md.get('file', '')}" if md and "file" in md else "no Pico (camera only)")]
            ov = overlay(rgb43, head, a, status)
            entry = dict(i=i, t=round(t0 - t_start, 3), head=np.round(head, 3).tolist(), enc_ms=round(ms, 1),
                         front_cm=front, front_age_s=front_age, ir=pico.ir if pico else None,
                         v=drive.v, steer=drive.steer, guard_stops=pico.guard_n if pico else None, md=md)
            if mark:
                entry["mark"] = rec.mark(i, rgb, ov)
                print(f"mark {entry['mark']} saved (frame {i})")
            if rec.recording:
                rec.add(i, rgb, ov, entry)
            if live:
                live.push(ov)
            i += 1
            dt = time.time() - t0
            fps = 0.9 * fps + 0.1 / max(dt, 1e-3) if fps else 1 / max(dt, 1e-3)
            if t0 - last_print > 2.0:
                print(" | ".join(status), flush=True)
                last_print = t0
            if period > dt:
                time.sleep(period - dt)
    except KeyboardInterrupt:
        pass
    finally:
        if pico:
            pico.close()
        if keys:
            keys.restore()
        src.close()
        rec.close(dict(frames_seen=i, frames_recorded=rec.n, marks=rec.marks,
                       duration_s=round(time.time() - t_start, 1)))
        print(f"{rec.n} frames, {rec.marks} marks -> {rec.dir}")


if __name__ == "__main__":
    main()
