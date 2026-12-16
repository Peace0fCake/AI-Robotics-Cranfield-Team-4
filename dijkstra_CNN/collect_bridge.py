#!/usr/bin/env python3
"""Data-collecting drop-in replacement for pico_bridge.py.  Runs on the PI.

Same job as pico_bridge.py (relay JSON lines laptop <-> Pico), plus while
recording it saves, at a fixed rate:
    <session>/color/frame_000123.jpg      colour camera frame
    <session>/grey/frame_000123.png       same frame, greyscale (same file name)
    <session>/labels.csv  (+ labels.xlsx) one row per frame: steering servo,
                                          sonar servo, speed, distances, ...
Labels are taken from the commands this bridge forwards to the Pico, so they
are exactly what the car was told to do at the moment the frame was logged.

Usage (normally started by `car_drive.py --collect` over ssh):
    python3 -u collect_bridge.py [--out ~/car_dataset] [--fps 10] [--mock]
Extra commands it understands (not forwarded to the Pico):
    {"cmd": "rec", "on": true|false}     start / stop a recording segment
"""
import argparse, csv, glob, json, os, queue, random, select, socket, sys, threading, time, tty

import numpy as np

try:                      # OpenCV is optional: Pillow (preinstalled on Raspberry Pi OS) is enough
    import cv2
except ImportError:
    cv2 = None
from PIL import Image


def resize(frame, size):
    if cv2 is not None:
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return np.asarray(Image.fromarray(frame).resize(size, Image.BILINEAR))


def save_pair(frame_bgr, color_file, grey_file, quality):
    """Save the colour JPEG and the greyscale PNG of one BGR frame."""
    if cv2 is not None:
        cv2.imwrite(color_file, frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        cv2.imwrite(grey_file, cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        return
    img = Image.fromarray(np.ascontiguousarray(frame_bgr[:, :, ::-1]))   # BGR -> RGB
    img.save(color_file, quality=quality)
    img.convert("L").save(grey_file)        # ITU-R 601 luma, same formula as OpenCV

STEER_TRIM = -5           # must match TRIM in the Pico main.py
STEER_LIMIT = 35          # |steer| limit in main.py drive()
DRIVE_TIMEOUT = 0.4       # Pico stops the motor after 400 ms with no drive cmd
SWEEP_ANGLES = (90, 45, 0, -45, -90)

out_lock = threading.Lock()


def out(obj):
    """Send a status line to the laptop in the same 'RL:' format as the Pico."""
    with out_lock:
        sys.stdout.write("RL:" + json.dumps(obj) + "\n")
        sys.stdout.flush()


def log(msg):
    sys.stderr.write("[collect] %s\n" % msg)
    sys.stderr.flush()


# ----------------------------------------------------------------------------- Pico links
class SerialPico:
    """USB serial link to the Pico; handshake copied from pico_bridge.py.
    If the USB link drops (Pico reset by a battery dip, loose cable), it reconnects by itself
    instead of crashing; commands sent while it is away are dropped (the car is stopped anyway:
    the Pico's watchdog stops the motors 0.4 s after the last command)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.fd = None
        self.drops = 0
        if not self._open(first=True):
            sys.exit("Pico did not answer. Unplug/replug its USB cable and try again.")

    def _open(self, first=False):
        ports = (sorted(glob.glob("/dev/serial/by-id/*MicroPython*"))
                 + sorted(glob.glob("/dev/ttyACM*")))
        if not ports:
            if first:
                sys.exit("Pico not found: no /dev/ttyACM* device.")
            return False
        log("Using Pico at %s" % ports[0])
        try:
            fd = os.open(ports[0], os.O_RDWR | os.O_NOCTTY)
            tty.setraw(fd)
            self.fd = fd
            os.write(fd, b'\n{"cmd": "stop"}\n')
            ok = self._read_for(1.5, b"RL:")
            tries = 0
            while not ok and tries < 3:
                tries += 1
                log("Restarting main.py on the Pico (try %d)..." % tries)
                os.write(fd, b"\x03"); time.sleep(0.3)
                os.write(fd, b"\x03"); time.sleep(0.3)
                os.write(fd, b"\x04")
                ok = self._read_for(5, b'RL:{"ready"')
            if not ok:
                return False
            time.sleep(0.2)
            while select.select([fd], [], [], 0)[0]:
                os.read(fd, 4096)
            return True
        except OSError as e:
            log("Pico open failed: %s" % e)
            return False

    def _reconnect(self, why):
        """Called with self.lock held."""
        self.drops += 1
        log("Pico link lost (%s) - reconnecting... (check battery / USB cable; 'dmesg | tail' shows why)" % why)
        try:
            os.close(self.fd)
        except OSError:
            pass
        self.fd = None
        t_end = time.time() + 30
        while time.time() < t_end:
            time.sleep(1.0)
            if self._open():
                log("Pico reconnected (link drop #%d)" % self.drops)
                return True
        log("Pico still not back after 30 s - will keep trying on the next command")
        return False

    def _read_for(self, seconds, until):
        buf, end = b"", time.time() + seconds
        while time.time() < end:
            if select.select([self.fd], [], [], 0.1)[0]:
                buf += os.read(self.fd, 4096)
                if until in buf:
                    return True
        return False

    def write(self, line):
        with self.lock:
            if self.fd is None and not self._reconnect("not connected"):
                return
            try:
                os.write(self.fd, line.encode() + b"\n")
            except OSError as e:
                self._reconnect(e)

    def lines(self):
        buf = b""
        while True:
            fd = self.fd
            if fd is None:
                time.sleep(0.2)
                continue
            try:
                if not select.select([fd], [], [], 1.0)[0]:
                    continue
                data = os.read(fd, 4096)
            except (OSError, ValueError):
                data = None
            if not data:                       # link dropped: let write() reconnect, keep reading
                if fd is self.fd:
                    with self.lock:
                        if fd is self.fd:
                            self._reconnect("read failed")
                buf = b""
                continue
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                yield line.strip().decode(errors="replace")

    def close(self):
        try:
            if self.fd is not None:
                os.write(self.fd, b'{"cmd": "stop"}\n')
                time.sleep(0.2)
                os.close(self.fd)
        except OSError:
            pass


class MockPico:
    """Fake Pico for testing the pipeline without hardware."""

    def __init__(self):
        self.q = queue.Queue()
        self.sonar = 0

    def _dist(self, a):
        return round(60 + 40 * np.sin(time.time() + a / 30) + random.uniform(-2, 2), 1)

    def write(self, line):
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "front":
            self.q.put({"front": self._dist(self.sonar), "ir": [0, 0, 0]})
        elif cmd == "look":
            self.sonar = int(req.get("a", 0))
            self.q.put({"look": self.sonar})
        elif cmd == "sense":
            time.sleep(0.3)
            self.sonar = 0
            self.q.put({"sonar": [self._dist(a) for a in SWEEP_ANGLES], "ir": [0, 0, 0],
                        "valid": True, "crash": False, "finish": False})
        elif cmd == "stop":
            self.q.put({"stopped": True})

    def lines(self):
        while True:
            yield "RL:" + json.dumps(self.q.get())

    def close(self):
        pass


# ----------------------------------------------------------------------------- camera
# ----------------------------------------------------------------------------- camera region
REGION_SIZE = (320, 120)        # frame size in --region mode (= the network's view, 8:3)
REGION_ROI_TOP = 0.35           # floor detection starts this far down a region frame
CAR_TOP = 0.88                  # the car's own body is visible below ~0.90 of the whole view
RAW_SIZE = (320, 180)           # --raw-view: the WHOLE sensor view (16:9), only scaled down -
                                # no region, no crop, no "where does the floor start" calibration


class FloorGrow:
    """Floor in the RAW view by growing outward from the bumper: each pixel is compared with its
    NEIGHBOUR (not with one fixed floor colour), so the fill follows the floor as it gets darker and
    warmer further away, and it stops at edges (card bases, wall bottoms, box seams).
    A fixed colour rule fails here: far floor is ~45 L darker than near floor, while the cream
    wall is closer to the near floor than the far floor is.
    Seeds must look like the floor seen in earlier frames (ref), so a card right in front of the
    bumper is not flooded as floor; then grow() returns None (= unsure)."""

    def __init__(self, lo=(3, 2, 2), canny=(30, 90), max_dl=30.0, max_dab=10.0, neutral=(10.0, 16.0),
                 reset_after=10, min_l=110):
        self.lo, self.canny, self.max_dl, self.max_dab = lo, canny, max_dl, max_dab
        self.neutral = neutral                # floor is white/grey: |a-128|, |b-128| below these
        self.reset_after, self.fails = reset_after, 0
        self.min_l = min_l                    # floor is bright: dark screens / shadows are not seeds
        self.ref = None                       # LAB of the floor right in front of the bumper

    def grow(self, bgr, y0):
        """bgr = the frame ABOVE the car body; rows above y0 are never floor (y0 = the highest row
        where the floor can appear, e.g. 58% down the raw view). -> bool mask or None (unsure)."""
        h, w = bgr.shape[:2]
        b = cv2.bilateralFilter(bgr, 7, 30, 7)
        lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB)
        edges = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), *self.canny)
        mask = np.zeros((h + 2, w + 2), np.uint8)
        mask[1:-1, 1:-1] = cv2.dilate(edges, np.ones((2, 2), np.uint8)) > 0
        mask[1:y0 + 1, 1:-1] = 1
        y = h - 4
        flags = 4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8)
        seeded = 0
        for x in range(w // 2 - w // 8, w // 2 + w // 8, max(2, w // 50)):
            if mask[y + 1, x + 1]:
                continue
            c = lab[y, x].astype(np.float32)
            if c[0] < self.min_l or abs(c[1] - 128) > self.neutral[0] or abs(c[2] - 128) > self.neutral[1]:
                continue                      # coloured (cardboard, skirting...): not floor
            if self.ref is not None and (abs(c[0] - self.ref[0]) > self.max_dl or
                                         np.abs(c[1:] - self.ref[1:]).max() > self.max_dab):
                continue                      # doesn't look like the floor: not a seed
            cv2.floodFill(lab, mask, (x, y), 0, self.lo, self.lo, flags)
            seeded += 1
        if not seeded:
            return self._fail()
        floor = cv2.morphologyEx((mask[1:-1, 1:-1] == 2).astype(np.uint8), cv2.MORPH_CLOSE,
                                 np.ones((3, 3), np.uint8)) > 0
        near = floor[h - 10:h - 2, w // 2 - w // 8:w // 2 + w // 8]
        if near.mean() < 0.5:                 # the bumper patch isn't mostly floor: unsure
            return self._fail()
        self.fails = 0
        pm = lab[h - 10:h - 2, w // 2 - w // 8:w // 2 + w // 8][near].reshape(-1, 3).mean(0)
        self.ref = pm if self.ref is None else 0.9 * self.ref + 0.1 * pm
        return floor

    def _fail(self):
        self.fails += 1
        if self.fails >= self.reset_after:    # floor colour memory is stale (new place / lighting)
            self.ref, self.fails = None, 0
        return None


def load_region(path, car_top=CAR_TOP):
    """(x0, y0, x1, y1) from fov_check.py's file, bottom edge kept above the car body."""
    d = json.load(open(os.path.expanduser(path)))
    x0, y0, x1, y1 = (float(d[k]) for k in ("x0", "y0", "x1", "y1"))
    if y1 > car_top:
        log("region bottom %.3f reaches the car body - using %.2f instead" % (y1, car_top))
        y1 = car_top
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        sys.exit("bad region in %s" % path)
    log("camera region x %.3f-%.3f  y %.3f-%.3f of the whole sensor view" % (x0, x1, y0, y1))
    return (x0, y0, x1, y1)


class Camera:
    """Grabs frames continuously in a thread; read() returns the newest one."""

    def __init__(self, kind, width, height, index=0, crop=None, full_fov=False, region=None,
                 raw_view=False):
        """region = (x0, y0, x1, y1) as fractions of the WHOLE sensor view (from fov_check.py);
        that part is cut out of a whole-sensor frame and scaled to width x height.
        raw_view = also keep the whole sensor view scaled down to RAW_SIZE (read_raw()), which is
        what --raw-view networks see; read() still gives the region/crop frame for the floor code."""
        self.frame, self.t, self.n = None, 0.0, 0
        self.raw = None
        self.region = region
        self.raw_view = raw_view
        if region or raw_view:
            full_fov = True
        grab_size = (960, 540) if (region or raw_view) else (width, height)    # whole sensor, 16:9
        self.crop = crop          # (y0, y1, x0, x1) in pixels of the width x height frame, or None
        self.lock = threading.Lock()
        self.kind = kind
        if kind == "auto":
            try:
                from picamera2 import Picamera2  # noqa: F401
                self.kind = "picam"
            except ImportError:
                self.kind = "usb"
        if self.kind == "picam":
            from picamera2 import Picamera2
            self.cam = Picamera2()
            # "RGB888" in picamera2 is BGR byte order in memory -> what OpenCV expects
            cfg = {"main": {"size": grab_size, "format": "RGB888"}}
            if full_fov:
                # IMX708 (Camera Module 3): 2304x1296 = whole sensor, 2x2 binned. Without this,
                # small outputs get the 1536x864 mode, which only sees the centre 2/3 of the sensor.
                cfg["raw"] = {"size": (2304, 1296)}
            self.cam.configure(self.cam.create_video_configuration(**cfg))
            self.cam.start()
            try:
                log("camera sensor mode: %s" % (self.cam.camera_configuration().get("raw", {}).get("size"),))
            except Exception:
                pass
            self._grab = lambda: self.cam.capture_array()
        elif self.kind == "usb":
            if cv2 is None:
                sys.exit("USB camera needs OpenCV (python3-opencv); picamera2 not found either.")
            self.cam = cv2.VideoCapture(index)
            self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if not self.cam.isOpened():
                sys.exit("Could not open camera %d" % index)
            self._grab = lambda: self.cam.read()[1]
        else:  # mock
            self._grab = lambda: self._fake(width, height)
        self.size = (width, height)
        threading.Thread(target=self._loop, daemon=True).start()
        log("camera: %s %dx%d" % (self.kind, width, height))

    @staticmethod
    def _fake(w, h):
        time.sleep(1 / 30)
        img = np.zeros((h, w, 3), np.uint8)
        x = int((np.sin(time.time()) * 0.4 + 0.5) * w)
        img[h // 3:, max(0, x - 3):x + 3] = 255          # a moving white "lane line"
        return img

    def _loop(self):
        while True:
            f = self._grab()
            if f is None:
                time.sleep(0.01)
                continue
            if f.ndim == 3 and f.shape[2] == 4:
                f = f[:, :, :3]
            raw = resize(f, RAW_SIZE) if self.raw_view else None    # before any region / crop
            if self.region:                                 # cut the chosen part of the whole view
                H, W = f.shape[:2]
                x0, y0, x1, y1 = self.region
                f = f[int(round(y0 * H)):int(round(y1 * H)), int(round(x0 * W)):int(round(x1 * W))]
            if f.shape[1] != self.size[0] or f.shape[0] != self.size[1]:
                f = resize(f, self.size)
            if self.crop:
                y0, y1, x0, x1 = self.crop
                f = f[y0:y1, x0:x1]
            with self.lock:
                self.frame, self.raw, self.t, self.n = f, raw, time.time(), self.n + 1

    def read(self):
        with self.lock:
            return self.frame, self.t, self.n

    def read_raw(self):
        """Whole sensor view at RAW_SIZE (needs raw_view=True), same timestamp/counter as read()."""
        with self.lock:
            return self.raw, self.t, self.n


# ----------------------------------------------------------------------------- car state
class CarState:
    """What the car is doing right now, built from forwarded commands + Pico replies."""

    def __init__(self):
        self.lock = threading.Lock()
        self.v = 0                  # commanded motor power, -100..100 (+ = forward)
        self.steer = 0              # commanded steer, -35..35 (+ = left)
        self.last_drive = 0.0
        self.sonar_angle = 0        # sonar servo angle (Pico centres it to 0 at boot)
        self.front, self.front_t = None, 0.0
        self.ir = [None, None, None]
        self.sweep, self.sweep_t = [None] * len(SWEEP_ANGLES), 0.0
        self.busy = None            # "sweep"/"act" while the Pico runs a blocking routine

    def on_command(self, req):
        cmd = req.get("cmd")
        with self.lock:
            if cmd == "drive":
                self.v = max(-100, min(100, int(req.get("v", 0))))
                self.steer = max(-STEER_LIMIT, min(STEER_LIMIT, int(req.get("steer", 0))))
                self.last_drive = time.time()
            elif cmd in ("sense", "reset", "act"):
                self.v, self.steer = 0, 0
                self.busy = "act" if cmd == "act" else "sweep"
            elif cmd == "stop":
                self.v = 0

    def on_reply(self, msg):
        now = time.time()
        with self.lock:
            if "front" in msg:
                self.front, self.front_t = msg["front"], now
            if "look" in msg:
                self.sonar_angle = msg["look"]
            o = msg.get("obs", msg)
            if "sonar" in o:                      # end of a sweep / act: servo back at 0
                self.sweep, self.sweep_t = o["sonar"], now
                self.sonar_angle, self.busy = 0, None
            if "ir" in o:
                self.ir = o["ir"]
            if "error" in msg:
                self.busy = None

    def snapshot(self):
        now = time.time()
        with self.lock:
            moving = self.v != 0 and now - self.last_drive <= DRIVE_TIMEOUT and not self.busy
            v = self.v if moving else 0
            return {
                "phase": self.busy or "drive",
                "steer_cmd_deg": self.steer,
                "steering_servo_deg": STEER_TRIM + self.steer,
                "steer_norm": round(self.steer / STEER_LIMIT, 4),
                "speed_pct": v,
                "speed_norm": round(v / 100.0, 4),
                "direction": "forward" if v > 0 else "reverse" if v < 0 else "stopped",
                "sonar_servo_deg": None if self.busy else self.sonar_angle,
                "sonar_cm": self.front,
                "sonar_age_s": round(now - self.front_t, 3) if self.front_t else None,
                "ir_l": self.ir[0], "ir_m": self.ir[1], "ir_r": self.ir[2],
                **{"sweep_%+d" % a: d for a, d in zip(SWEEP_ANGLES, self.sweep)},
                "sweep_age_s": round(now - self.sweep_t, 3) if self.sweep_t else None,
            }


# ----------------------------------------------------------------------------- recorder
COLUMNS = (["frame_id", "file", "segment", "t_unix", "t_rel_s", "cam_t_unix", "cam_lag_s",
            "color_path", "grey_path", "width", "height"]
           + list(CarState().snapshot().keys()))


class Recorder:
    def __init__(self, root, jpeg_quality):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(os.path.expanduser(root), "session_" + stamp)
        os.makedirs(os.path.join(self.dir, "color"))
        os.makedirs(os.path.join(self.dir, "grey"))
        self.csv_f = open(os.path.join(self.dir, "labels.csv"), "w", newline="")
        self.csv = csv.DictWriter(self.csv_f, fieldnames=COLUMNS)
        self.csv.writeheader()
        self.quality = jpeg_quality
        self.q = queue.Queue(maxsize=200)
        self.writer = threading.Thread(target=self._write_loop, daemon=True)
        self.writer.start()
        self.active, self.segment, self.n, self.t0 = False, 0, 0, None
        self.marks = {"bad": 0, "good": 0, "stuck": 0}     # stuck = automatic penalty (avoid_bridge.py)
        log("session folder: %s" % self.dir)

    def mark(self, kind):
        """Driver's reward mark (X = bad, V = good) for the moment the key was pressed, written to
        marks.csv. For training, the 2 s of frames before a bad mark are dropped, before a good one doubled."""
        if kind not in self.marks:
            return None
        path = os.path.join(self.dir, "marks.csv")
        new = not os.path.exists(path)
        now = time.time()
        with open(path, "a") as f:
            if new:
                f.write("t_unix,t_rel_s,frame_id,segment,kind\n")
            f.write("%.4f,%s,%d,%d,%s\n" % (now, "%.4f" % (now - self.t0) if self.t0 else "",
                                             self.n - 1, self.segment, kind))
        self.marks[kind] += 1
        return self.marks[kind]

    def start(self):
        if not self.active:
            self.active, self.segment = True, self.segment + 1
            self.t0 = self.t0 or time.time()

    def stop(self):
        self.active = False

    def _write_loop(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            name, frame = item
            save_pair(frame, os.path.join(self.dir, "color", name + ".jpg"),
                      os.path.join(self.dir, "grey", name + ".png"), self.quality)
            self.q.task_done()

    def add(self, frame, cam_t, state):
        now = time.time()
        name = "frame_%06d" % self.n
        try:
            self.q.put_nowait((name, frame.copy()))
        except queue.Full:
            log("disk too slow, dropping frame")
            return
        row = {"frame_id": self.n, "file": name, "segment": self.segment,
               "t_unix": round(now, 4), "t_rel_s": round(now - self.t0, 4),
               "cam_t_unix": round(cam_t, 4), "cam_lag_s": round(now - cam_t, 4),
               "color_path": "color/%s.jpg" % name, "grey_path": "grey/%s.png" % name,
               "width": frame.shape[1], "height": frame.shape[0], **state}
        self.csv.writerow(row)
        self.n += 1
        if self.n % 25 == 0:
            self.csv_f.flush()

    def close(self, meta):
        self.active = False
        self.q.put(None)
        self.writer.join()
        self.csv_f.close()
        meta.update(frames=self.n, segments=self.segment, columns=COLUMNS, marks=self.marks)
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        try:
            import pandas as pd
            pd.read_csv(os.path.join(self.dir, "labels.csv")).to_excel(
                os.path.join(self.dir, "labels.xlsx"), index=False, sheet_name="frames")
            log("wrote labels.xlsx")
        except Exception as e:  # pandas/openpyxl missing on the Pi -> prepare_dataset.py does it
            log("labels.xlsx skipped (%s); run prepare_dataset.py on the laptop" % e)
        if self.n == 0:
            log("no frames recorded")



# ----------------------------------------------------------------------------- live view
class LiveView:
    """Browser view while collecting: http://<pi>:PORT - floor zones (green/red), yellow free-floor
    line, your steering (magenta arrow), sonar, and optionally a trained network's opinion.
    Only for watching: the saved training images never contain the overlay."""

    def __init__(self, cam, state, rec, args, crop):
        import avoid_bridge as ab                     # same vision + drawing as the autopilot
        self.ab, self.cam, self.state, self.rec = ab, cam, state, rec
        # avoid_bridge looks at rows 55%..100% of the full frame; express that inside the crop
        self.floor_rows = None                    # raw view: floor detection only above the car body
        if getattr(cam, "region", None):          # region frame: floor detection from 35% down
            rt = REGION_ROI_TOP
        elif getattr(cam, "raw_view", False):     # whole view: floor from 40% down, car body cut off
            self.floor_rows = CAR_TOP
            rt = 0.40 / CAR_TOP
        elif crop:
            rt = min(0.9, max(0.0, (0.55 * args.height - crop[0]) / float(crop[1] - crop[0])))
        else:
            rt = 0.55
        over = {"roi_top": rt}
        if self.floor_rows:
            # the whole view is exposed differently (bright walls/ceiling darken the floor), so the
            # region-view floor colour in ~/floor_ref.json doesn't fit: keep a separate one
            over["floor_ref"] = "~/floor_ref_raw.json"
        self.a = ab.default_args(**over)
        self.grower = FloorGrow() if self.floor_rows else None
        self.fp = None
        if self.floor_rows:                       # robot safety box (29 x 20 cm) swept ahead
            try:
                from footprint import Footprint
                self.fp = Footprint()
            except ImportError:
                log("footprint.py not found next to collect_bridge.py - no safety box in the view")
        self.vision = ab.FreeSpace(self.a)
        self.stream = ab.Stream(args.view_port)
        def _set_floor():
            self.vision.relearn_req = True
            return "Floor colour will be taken from the box in front of the bumper and saved."
        self.stream.actions["/set_floor"] = _set_floor
        self.net, self.nn_size, self.nn_raw = None, (160, 60), False
        if args.view_model:
            m = os.path.expanduser(args.view_model)
            meta_f = os.path.join(os.path.dirname(os.path.abspath(m)), "meta.json")
            try:
                meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
                inp = meta.get("input", {})
                self.nn_size = (inp.get("width", 160), inp.get("height", 60))
                self.nn_raw = meta.get("view") == "raw"
                if self.nn_raw and not getattr(cam, "raw_view", False):
                    log("WARNING: %s was trained on --raw-view frames - start with --raw-view" % m)
            except (ValueError, UnicodeDecodeError):
                log("WARNING: %s is not valid JSON - using 160x60 input" % meta_f)
            self.net = cv2.dnn.readNetFromONNX(m)
            log("live view shows network %s" % m)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        ab, a, last_n, fps, t_last = self.ab, self.a, -1, 0.0, time.time()
        while True:
            frame, _, n = self.cam.read()
            if frame is None or n == last_n:
                time.sleep(0.02)
                continue
            last_n = n
            try:
                snap = self.state.snapshot()
                age = snap["sonar_age_s"]
                cm = snap["sonar_cm"] if age is not None and age < 0.5 else None
                if self.floor_rows:
                    frame = frame[:int(round(frame.shape[0] * self.floor_rows))]
                vis = self.vision.analyse(frame, may_learn=cm is None or cm > a.slow_cm,
                                          may_relearn=cm is None or cm > a.stop_cm + 15)
                if self.grower is not None:           # raw view: grown floor replaces the colour rule
                    fl = self.grower.grow(frame, vis["y0"])
                    if fl is not None:
                        vis = dict(vis, obst=(~fl[vis["y0"]:]).astype(np.uint8))
                gap = None
                if self.fp is not None and self.grower is not None and fl is not None:
                    full = np.zeros(frame.shape[:2], bool)       # obstacle map of the whole raw view
                    full[:vis["y0"]] = True
                    full[vis["y0"]:] = vis["obst"] > 0
                    gap = self.fp.clear_distance(full)
                free = vis["free"]
                nb = len(free)
                c0, c1 = int(nb * (0.5 - a.corridor / 2)), int(np.ceil(nb * (0.5 + a.corridor / 2)))
                info = {"state": ("REC #%d" % self.rec.n) if self.rec.active else "not recording",
                        "left": float(free[: nb // 2].mean()), "centre": float(free[c0:c1].min()),
                        "right": float(free[nb // 2:].mean()), "look": snap["sonar_servo_deg"] or 0}
                if self.net is not None:
                    src = frame
                    if self.nn_raw and getattr(self.cam, "raw_view", False):
                        src = self.cam.read_raw()[0]           # raw-view net: whole sensor view
                    x = cv2.resize(src, self.nn_size, interpolation=cv2.INTER_AREA)
                    self.net.setInput(x.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
                    o = self.net.forward()[0]
                    e = np.exp(o[:3] - o[:3].max())
                    pr = e / e.sum()
                    info["nn"] = (float(pr[0]), float(pr[1]), float(pr[2]), float(1 / (1 + np.exp(-o[3]))))
                # black band on top for the text, so it doesn't hide the (short) cropped image
                pad = 50
                canvas = np.vstack([np.zeros((pad, frame.shape[1], 3), np.uint8), frame])
                vis = dict(vis, y0=vis["y0"] + pad)
                now = time.time()
                fps = 0.9 * fps + 0.1 / max(1e-3, now - t_last)
                t_last = now
                if self.fp is not None:
                    info["extra"] = ["Safety box 29x20 cm: " + (
                        "path clear to 100 cm" if gap is None or gap[0] is None else
                        "obstacle %.0f cm ahead of the box%s" % (gap[0], "  STOP" if gap[0] < 10 else ""))]
                img = ab.draw(canvas, vis, snap["speed_pct"], snap["steer_cmd_deg"], info,
                              (cm, info["look"]), fps)
                if self.fp is not None:                   # box swept ahead, on the raw-view part
                    raw_h = int(round(frame.shape[0] / self.floor_rows))
                    self.fp.draw(img, gap=gap, size=(frame.shape[1], raw_h), oy=pad)
                raw = self.cam.read_raw()[0] if getattr(self.cam, "raw_view", False) else None
                self.stream.push(img, frame if raw is None else raw)   # /raw.png = whole view with --raw-view
            except Exception as e:                    # never let the view break data collection
                log("live view error: %s" % e)
                time.sleep(1.0)
            time.sleep(0.05)

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="~/car_dataset")
    ap.add_argument("--fps", type=float, default=10.0, help="frames logged per second")
    ap.add_argument("--ping-hz", type=float, default=8.0, help="sonar pings/s while recording")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--crop", default="120,240,0,320",
                    help="keep rows y0..y1 and columns x0..x1 of the WIDTHxHEIGHT frame, "
                         "as 'y0,y1,x0,x1' (default: bottom half). 'none' = full frame")
    ap.add_argument("--camera", choices=["auto", "picam", "usb", "mock"], default="auto")
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--lens", type=float, default=2.0, help="fixed focus in dioptres (2.0 = 0.5 m)")
    ap.add_argument("--full-fov", action="store_true",
                    help="use the whole camera sensor (wider view, floor visible closer). "
                         "Models trained without it will NOT match - collect new data with it.")
    ap.add_argument("--region", nargs="?", const="~/fov_select.json", default=None,
                    help="use the camera region chosen in fov_check.py (default file ~/fov_select.json). "
                         "Frames become 320x120 = exactly what the network sees; models trained "
                         "without --region do NOT match")
    ap.add_argument("--raw-view", action="store_true",
                    help="save the WHOLE camera view scaled down to %dx%d (no region / crop / floor "
                         "start point): train.py feeds it to the network as-is. With --region too, the "
                         "live view still uses the region for floor detection" % RAW_SIZE)
    ap.add_argument("--view-port", type=int, default=8080, help="live view in a browser (0 = off)")
    ap.add_argument("--view-model", default=None, help="model.onnx to show its predictions in the live view")
    ap.add_argument("--mock", action="store_true", help="fake Pico + fake camera")
    args = ap.parse_args()

    pico = MockPico() if args.mock else SerialPico()
    region = load_region(args.region) if args.region else None
    if region:                       # the region already IS the network view: no further crop
        args.crop, args.height = "none", REGION_SIZE[1]
        args.width = REGION_SIZE[0]
    elif args.raw_view:              # whole view: nothing cut away
        args.crop = "none"
        args.width, args.height = RAW_SIZE
    crop = None
    if args.crop.lower() != "none":
        crop = tuple(int(v) for v in args.crop.split(","))
        y0, y1, x0, x1 = crop
        if not (0 <= y0 < y1 <= args.height and 0 <= x0 < x1 <= args.width):
            sys.exit("--crop %s is outside the %dx%d frame" % (args.crop, args.width, args.height))
    cam = Camera("mock" if args.mock else args.camera, args.width, args.height,
                 args.camera_index, crop, full_fov=args.full_fov, region=region,
                 raw_view=args.raw_view)
    if cam.kind == "picam":
        # same camera settings as avoid_bridge.py, so training images look like what the car sees
        # when driving: short exposure (less motion blur) + fixed focus at ~0.5 m
        try:
            cam.cam.set_controls({"AeExposureMode": 1, "AfMode": 0, "LensPosition": args.lens})
        except Exception as e:
            log("camera controls not applied: %s" % e)
    state = CarState()
    rec = Recorder(args.out, args.jpeg_quality)
    if args.view_port:
        try:
            LiveView(cam, state, rec, args, crop)
        except Exception as e:
            log("live view off: %s" % e)
    running = threading.Event(); running.set()

    def pico_reader():
        for line in pico.lines():
            if line.startswith("RL:"):
                try:
                    state.on_reply(json.loads(line[3:]))
                except ValueError:
                    pass
                with out_lock:
                    sys.stdout.write(line + "\n"); sys.stdout.flush()

    def logger():
        period, ping_period = 1.0 / args.fps, 1.0 / args.ping_hz
        next_t = next_ping = time.time()
        last_n = -1
        while running.is_set():
            now = time.time()
            if rec.active and now >= next_ping:
                next_ping = now + ping_period
                if not state.busy:                    # Pico can't answer during a sweep
                    pico.write('{"cmd": "front"}')
            if rec.active and now >= next_t:
                next_t += period
                if next_t < now:                      # fell behind: don't burst-catch-up
                    next_t = now + period
                frame, cam_t, n = cam.read_raw() if args.raw_view else cam.read()
                if frame is not None and n != last_n:  # never log the same frame twice
                    last_n = n
                    rec.add(frame, cam_t, state.snapshot())
                    if rec.n % 20 == 0:
                        out({"rec": True, "frames": rec.n, "segment": rec.segment})
            time.sleep(0.005)

    threading.Thread(target=pico_reader, daemon=True).start()
    log_thread = threading.Thread(target=logger, daemon=True)
    log_thread.start()
    out({"ready": True, "collect": True, "session": os.path.basename(rec.dir)})

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError:
                continue
            if req.get("cmd") == "mark":                 # X / V reward marks: logged here, not sent to the Pico
                k = req.get("kind")
                if not rec.active:
                    out({"mark_ignored": "not recording - press C first"})
                else:
                    n = rec.mark(k)
                    out({"mark": k, "count": n, "frame": rec.n - 1})
                continue
            if req.get("cmd") == "rec":
                on = req.get("on", not rec.active)
                rec.start() if on else rec.stop()
                out({"rec": rec.active, "frames": rec.n, "segment": rec.segment})
                continue
            state.on_command(req)
            pico.write(line)
    finally:
        running.clear()
        log_thread.join(timeout=2)
        rec.close({"host": socket.gethostname(), "fps": args.fps, "ping_hz": args.ping_hz,
                   "camera": cam.kind, "steer_trim": STEER_TRIM, "steer_limit": STEER_LIMIT,
                   "capture_size": list(RAW_SIZE) if args.raw_view else [args.width, args.height],
                   "view": "raw" if args.raw_view else ("region" if region else "crop"),
                   "crop_y0_y1_x0_x1": list(crop) if crop else None,
                   "region": list(region) if region else None,
                   "sweep_angles": SWEEP_ANGLES, "mock": args.mock,
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")})
        pico.close()
        log("saved %d frames to %s" % (rec.n, rec.dir))


if __name__ == "__main__":
    main()
