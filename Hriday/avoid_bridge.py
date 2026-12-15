#!/usr/bin/env python3
"""Camera obstacle avoidance (floor segmentation + sonar) for the Adeept Pico car. Runs on the PI.

    python3 -u avoid_bridge.py --dry-run     # vision only, motors never move (tune first!)
    python3 -u avoid_bridge.py               # drive
    python3 -u avoid_bridge.py --mock        # fake camera + fake Pico (no hardware)

Live debug view: open http://adeept6.local:8080 in a browser on the laptop.
Stop: Ctrl-C (the Pico also stops by itself 400 ms after the last command).

How it works
  1. Floor model: the colour (LAB) of a patch just in front of the bumper is learned at
     start-up (START WITH CLEAR FLOOR IN FRONT OF THE CAR) and slowly updated while the
     sonar says the way ahead is clear.
  2. Every frame, pixels whose colour is close to the floor model = floor, the rest = obstacle.
  3. The image is cut into vertical bands; for each band we measure how far up the floor
     reaches before the first obstacle ("free height", 0 = blocked at bumper, 1 = clear).
  4. Steer toward the band with the most free floor (with a bias to go straight), slow down
     as the centre gets blocked.
  5. Blocked (camera or sonar < --stop-cm): reverse with the wheels turned the other way,
     then drive forward turning toward the freer side (a 3-point turn), then carry on.
Needs collect_bridge.py in the same folder (Pico link + camera thread are reused from it).
"""
import argparse, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import cv2

from collect_bridge import Camera, MockPico, SerialPico, STEER_LIMIT, REGION_SIZE, REGION_ROI_TOP, load_region


def log(msg):
    sys.stderr.write("[avoid] %s\n" % msg)
    sys.stderr.flush()


# ----------------------------------------------------------------------------- vision
def _pname(plan):
    """Planner name for labels: 'A*' (path_planner) or 'Dijkstra' (dijkstra_planner)."""
    return plan.extra.get("planner", "A*") if getattr(plan, "extra", None) else "A*"


class FreeSpace:
    def __init__(self, a):
        self.a = a
        self.mean = None            # floor colour model (LAB mean / std of the reference patch)
        self.std = None
        self.bad_since = None       # when the bumper patch started looking unlike the floor
        self.ref_mean = None        # anchor: the floor colour may only drift this far from it
        self.relearn_req = False    # set by the "Set floor" button on the web page
        self.ref_path = os.path.expanduser(a.floor_ref) if getattr(a, "floor_ref", None) else None
        if self.ref_path and os.path.exists(self.ref_path):
            try:
                d = json.load(open(self.ref_path))
                self.mean, self.std = np.array(d["mean"], np.float32), np.array(d["std"], np.float32)
                self.ref_mean = self.mean.copy()
                log("floor colour loaded from %s (saved %s): LAB %s"
                    % (self.ref_path, d.get("saved", "?"), self.mean.round(1)))
            except (ValueError, KeyError, OSError) as e:
                log("could not read %s (%s) - learning floor from the camera" % (self.ref_path, e))

    def _clamp(self):
        """Keep the adapted floor colour near the reference (stops drifting to e.g. cardboard)."""
        if self.ref_mean is not None:
            lim = np.array([self.a.drift_l, self.a.drift_ab, self.a.drift_ab], np.float32)
            self.mean = np.clip(self.mean, self.ref_mean - lim, self.ref_mean + lim)

    def _near_ref(self, pm):
        if self.ref_mean is None:
            return True
        lim = np.array([self.a.drift_l, self.a.drift_ab, self.a.drift_ab], np.float32)
        return bool(np.all(np.abs(pm - self.ref_mean) <= lim))

    def set_floor(self, pm, ps, why):
        self.mean, self.std, self.ref_mean, self.bad_since = pm.copy(), ps.copy(), pm.copy(), None
        msg = "floor colour set (%s): LAB mean %s std %s" % (why, pm.round(1), ps.round(1))
        if self.ref_path:
            try:
                json.dump({"mean": pm.tolist(), "std": ps.tolist(), "saved": time.strftime("%Y-%m-%d %H:%M:%S")},
                          open(self.ref_path, "w"))
                msg += " -> saved to %s" % self.ref_path
            except OSError as e:
                msg += " (not saved: %s)" % e
        log(msg)

    def _global_change(self, lab, py0, px0, px1, pm, tol):
        """True if the floor left AND right of the patch changed the same way as the patch
        (= lighting / exposure change). An object only covers part of the bottom strip."""
        rh, rw = lab.shape[:2]
        gap = rw // 16
        for x0, x1 in ((rw // 16, px0 - gap), (px1 + gap, rw - rw // 16)):
            side = lab[py0:rh - 2, x0:x1].reshape(-1, 3).mean(0)
            if np.max(np.abs(side - self.mean) / tol) < 1.0:     # this side still matches old floor
                return False
            if np.max(np.abs(side - pm) / tol) >= 1.0:           # and doesn't match the patch
                return False
        return True

    def analyse(self, bgr, may_learn, may_relearn=None):
        """Returns dict with free heights per band + the masks for the debug view."""
        a = self.a
        h, w = bgr.shape[:2]
        y0 = int(h * a.roi_top)
        roi = cv2.GaussianBlur(bgr[y0:], (5, 5), 0)
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        rh, rw = lab.shape[:2]

        # reference patch: bottom 15% of the ROI, middle quarter of the width
        py0, px0, px1 = int(rh * 0.85), rw // 2 - rw // 8, rw // 2 + rw // 8
        patch = lab[py0:rh - 2, px0:px1].reshape(-1, 3)
        pm, ps = patch.mean(0), patch.std(0)
        edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 60, 150)
        patch_edges = float((edges[py0:rh - 2, px0:px1] > 0).mean())   # object edge in the patch?
        if self.relearn_req:                                  # "Set floor" button
            self.relearn_req = False
            self.set_floor(pm, ps, "button")
        elif self.mean is None:                               # no saved floor: learn from this frame
            self.mean, self.std, self.ref_mean = pm, ps, pm.copy()
            log("floor model learned from the first frame: LAB mean %s std %s%s"
                % (pm.round(1), ps.round(1), "" if patch_edges < 0.03 and ps.max() < 12 else
                   "  WARNING: the patch in front of the bumper is not plain floor - press 'Set floor'"))

        eff_std = np.minimum(self.std, np.array([4.0, 2.0, 2.0], np.float32))
        tol = np.maximum(eff_std * a.color_tol, a.min_tol)
        tol[0] *= a.light_tol                                 # brightness varies more (shadows)
        patch_dev = float(np.max(np.abs(pm - self.mean) / tol))
        patch_ok = patch_dev < 1.0 and patch_edges < 0.03     # bumper patch still looks like floor?
        now = time.time()
        if patch_ok:
            self.bad_since = None
        elif self.bad_since is None:
            self.bad_since = now
        if may_learn and patch_ok:                            # slow adaptation to lighting changes
            r = a.learn_rate
            self.mean = (1 - r) * self.mean + r * pm
            self.std = np.minimum((1 - r) * self.std + r * ps, np.array([4.0, 2.0, 2.0], np.float32))
            self._clamp()
        elif ((may_learn if may_relearn is None else may_relearn) and patch_edges < 0.03 and ps[0] < 5.0
              and self.bad_since is not None and now - self.bad_since > a.relearn_s and self._near_ref(pm)
              and self._global_change(lab, py0, px0, px1, pm, tol)):
            # patch has looked "different" for a while, but it is smooth and the sonar says clear:
            # the lighting changed, not an obstacle -> start the floor model again
            self.mean = pm
            self.std = np.minimum(ps, np.array([4.0, 2.0, 2.0], np.float32))
            self.bad_since = None
            log("floor model re-learned (lighting changed): LAB mean %s" % pm.round(1))
            tol = np.maximum(self.std * a.color_tol, a.min_tol)
            tol[0] *= a.light_tol
            patch_dev, patch_ok = 0.0, True

        floor = (np.abs(lab - self.mean) / tol).max(axis=2) < 1.0
        obst = (~floor).astype(np.uint8)
        k = np.ones((5, 5), np.uint8)
        obst = cv2.morphologyEx(obst, cv2.MORPH_OPEN, k)      # remove specks / floor texture
        obst = cv2.morphologyEx(obst, cv2.MORPH_CLOSE, k)
        if a.edges:                                           # optional: sharp edges = obstacle
            obst |= (cv2.dilate(edges, k) > 0).astype(np.uint8)
        if getattr(a, "white_frame_fix", True):
            # Spatial hysteresis for white cardboard frames around printed obstacles:
            # compare against live illuminated floor L (60th percentile) so stale floor_ref offsets
            # cannot break open floor, and grow ONLY from confirmed obstacle cores within a local halo.
            live_floor_px = lab[obst == 0]
            if len(live_floor_px) >= 100:
                live_l = float(np.percentile(live_floor_px[:, 0], 60))
                core = obst.copy()
                drop = float(getattr(a, "white_frame_drop", 8.0))
                weak_l = ((live_l - lab[:, :, 0]) >= drop).astype(np.uint8)
                weak_l = cv2.morphologyEx(weak_l, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                hw = max(25, int(rw * 0.35)) | 1
                hh = max(15, int(rh * 0.45)) | 1
                halo = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_RECT, (hw, hh)))
                cand = (core | (weak_l & halo)).astype(np.uint8)
                _, labels = cv2.connectedComponents(cand, connectivity=8)
                core_labels = np.unique(labels[core > 0])
                core_labels = core_labels[core_labels > 0]
                if len(core_labels):
                    obst |= np.isin(labels, core_labels).astype(np.uint8)
            # Disconnected bright islands floating above baseboards/obstacles (walls, top white borders)
            # cannot be driven onto from the bottom floor -> mark as obstacle.
            floor_u8 = (1 - obst).astype(np.uint8)
            _, flabels = cv2.connectedComponents(floor_u8, connectivity=4)
            bot_labels = np.unique(flabels[int(rh * 0.80):, :])
            bot_labels = bot_labels[bot_labels > 0]
            if len(bot_labels):
                obst = (~np.isin(flabels, bot_labels)).astype(np.uint8)
            obst = cv2.morphologyEx(obst, cv2.MORPH_CLOSE, k)

        side_w = max(1, rw // 3)
        left_bg = float((obst[:, :side_w] == 0).mean())
        right_bg = float((obst[:, rw - side_w:] == 0).mean())

        # free height per vertical band, scanning up from the bottom of the ROI
        nb = a.bands
        bw = rw // nb
        band = obst[:, :bw * nb].reshape(rh, nb, bw).mean(axis=2) > 0.4      # (rh, nb)
        up = band[::-1].astype(np.int32)                                      # row 0 = bumper
        run = a.min_run
        c = np.vstack([np.zeros((1, nb), np.int32), np.cumsum(up, axis=0)])
        hit = (c[run:] - c[:-run]) >= run                                     # run of obstacle rows
        any_hit = hit.any(axis=0)
        first = np.where(any_hit, hit.argmax(axis=0), rh)
        free = first / float(rh)
        free = np.convolve(np.pad(free, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        return {"free": free, "obst": obst, "y0": y0, "patch": (py0, px0, px1),
                "patch_ok": patch_ok, "patch_dev": patch_dev, "bw": bw,
                "lab": lab, "floor_mean": self.mean.copy(), "side_bg": (left_bg, right_bg)}


# ----------------------------------------------------------------------------- decisions
class Controller:
    """Camera picks the direction; the sonar (on its servo) checks it.

    sonar argument to step(): (cm, angle) of a fresh reading taken with the servo settled at
    `angle` (+ = left), cm None = no echo; or None if there is no fresh reading.
    step() returns (v, steer, look, info); look = where the sonar servo should point."""

    def __init__(self, a, can_look=False):
        self.a = a
        self.can_look = can_look
        self.state, self.state_until = "DRIVE", 0.0
        self.side = 1               # +1 = turn left, -1 = turn right (escape direction)
        self.last_escape = -1e9
        self.commit_streak = 0      # consecutive "same side" escapes (capped by --commit-max)
        self.backoff_count = 0      # consecutive active-inspection backoffs (capped by --backoff-max)
        self.last_inspect_clear = -1e9
        self.steer_f = 0.0
        self.bad_patch = 0
        self.cam_block = 0          # consecutive frames the network said "blocked"
        self.floor_block = 0        # consecutive frames floor detection said "blocked" (--veto)
        self.plan_block = 0         # consecutive frames A* planner said "blocked"
        self.hybrid = None          # hybrid.HybridArbiter: behaviour cloning + Dijkstra (set in main)
        self.decision = None        # its decision for the current frame
        self.ir_armed = False       # armed once car has been seen on white floor (IR=[0,0,0])
        self.ir_exit_streak = 0     # consecutive IR samples detecting the black exit tape
        self.check = None           # CHECK state: [(angle, [readings]), ...] and index
        self.cam_side = 1

    def _start_escape(self, now, why, cam_side):
        a = self.a
        self.cam_side = cam_side
        commit_max = getattr(a, "commit_max", 2)
        recent = (now - self.last_escape <= a.commit_s) and (self.commit_streak < commit_max)
        self.last_escape = now
        if recent:                  # keep turning the same way (stops left/right ping-pong, capped)
            self.commit_streak += 1
            self._go_reverse(now, "blocked (%s), same side as last time (%d/%d)"
                             % (why, self.commit_streak, commit_max))
        elif self.can_look:         # stop and look left/right with the sonar first
            self.commit_streak = 0
            self.state, self.state_until = "CHECK", now + a.check_s
            self.check = [[a.check_angle, []], [-a.check_angle, []]]
            self.check_i = 0
            log("blocked (%s) -> sonar check left/right" % why)
        else:
            self.commit_streak = 0
            self.side = cam_side
            self._go_reverse(now, "blocked (%s)" % why)

    def _go_reverse(self, now, msg):
        self.state, self.state_until = "REVERSE", now + self.a.reverse_s
        log("%s -> reverse, then turn %s" % (msg, "left" if self.side > 0 else "right"))

    def step(self, vis, sonar, now, ir=None):
        a = self.a
        free = vis["free"]
        nb = len(free)
        x = (np.arange(nb) + 0.5) / nb                        # band centres, 0 = left edge
        c0, c1 = int(nb * (0.5 - a.corridor / 2)), int(np.ceil(nb * (0.5 + a.corridor / 2)))
        centre = float(free[c0:c1].min())
        left, right = float(free[: nb // 2].mean()), float(free[nb // 2:].mean())
        self.bad_patch = self.bad_patch + 1 if not vis["patch_ok"] else 0
        plan = vis.get("plan")                                # PlanResult when --planner astar
        nn = vis.get("nn")                                    # (p_right, p_straight, p_left, p_blocked)
        # behaviour cloning + Dijkstra: BC picks the direction, the planner checks it (hybrid.py)
        self.decision = self.hybrid.decide(nn, plan) if (self.hybrid and nn is not None and plan is not None) else None

        # Black tape under the car (3 downward IR sensors, 1 = black; on unless --no-ir-exit-stop):
        # keep driving straight for --ir-exit-run-s (1 s), then stop for good
        if self.state == "EXIT_RUN":
            if now < self.state_until:
                return a.speed, 0, 0, {"centre": centre, "left": left, "right": right,
                                       "state": "EXIT_RUN", "why": "black seen (IR), driving %.1fs more"
                                       % (self.state_until - now),
                                       "src": ("%s %s %.1fms" % (_pname(plan), plan.goal_type, plan.latency_ms)) if plan is not None else None,
                                       "nn": nn, "plan": plan, "ir": ir}
            self.state = "EXIT_DONE"
            log("EXIT: %.1f s after the black line -> motors stopped" % a.ir_exit_run_s)
        if self.state == "EXIT_DONE":
            return 0, 0, 0, {"centre": centre, "left": left, "right": right,
                             "state": "EXIT_DONE", "why": "exit crossed (IR)",
                             "src": ("%s %s %.1fms" % (_pname(plan), plan.goal_type, plan.latency_ms)) if plan is not None else None,
                             "nn": nn, "plan": plan, "ir": ir}
        if getattr(a, "ir_exit_stop", False) and ir is not None and len(ir) >= 3:
            ir_sum = sum(1 for b in ir[:3] if b)
            if self.state == "EXIT_DONE":
                return 0, 0, 0, {"centre": centre, "left": left, "right": right,
                                 "state": "EXIT_DONE", "why": "exit crossed (IR)",
                                 "src": ("%s %s %.1fms" % (_pname(plan), plan.goal_type, plan.latency_ms)) if plan is not None else None,
                                 "nn": nn, "plan": plan, "ir": ir}
            if not self.ir_armed:
                if ir_sum == 0:
                    self.ir_armed = True
                    self.ir_exit_streak = 0
            else:
                if ir_sum >= getattr(a, "ir_exit_count", 3):
                    self.ir_exit_streak += 1
                else:
                    self.ir_exit_streak = 0
                if self.ir_exit_streak >= getattr(a, "ir_exit_frames", 2):
                    self.state, self.state_until = "EXIT_RUN", now + a.ir_exit_run_s
                    log("BLACK LINE (IR=%s) -> driving straight %.1f s more, then stop"
                        % (list(ir[:3]), a.ir_exit_run_s))
                    return a.speed, 0, 0, {"centre": centre, "left": left, "right": right,
                                     "state": "EXIT_RUN", "why": "black seen (IR)",
                                     "src": ("%s %s %.1fms" % (_pname(plan), plan.goal_type, plan.latency_ms)) if plan is not None else None,
                                     "nn": nn, "plan": plan, "ir": ir}

        if nn is not None:
            p_r, p_s, p_l, p_b = nn
            if a.right_bias:              # move probability from "left" to "right" (negative = other way)
                rb = a.right_bias
                p_r, p_l = max(0.0, p_r + rb), max(0.0, p_l - rb)
                tot = p_r + p_s + p_l
                p_r, p_s, p_l = p_r / tot, p_s / tot, p_l / tot
            floor_centre = centre
            centre, left, right = 1.0 - p_b, p_l, p_r         # shown as "C/L/R" in log + overlay
        cm, ang = sonar if sonar else (None, None)
        # a forward-ish reading close enough to matter (servo within +-35 deg)
        near = cm if (cm is not None and ang is not None and abs(ang) <= 35) else None
        # sonar pointing (nearly) straight ahead AND getting an echo from far away = path is clear.
        # No echo is NOT trusted as clear (soft/angled objects give no echo).
        sonar_clear = cm is not None and ang is not None and abs(ang) <= 15 and cm > a.clear_cm

        why = None
        if near is not None and near < a.stop_cm:
            why = "sonar %.0fcm at %+d deg" % (near, ang)
            if centre > a.slow_free:
                why += ", camera thought it was free"
        elif plan is not None:
            self.plan_block = self.plan_block + 1 if plan.blocked else 0
            if self.plan_block >= getattr(a, "planner_block_frames", 2):
                why = "%s blocked (depth %.0fcm)" % (_pname(plan), plan.max_depth_cm)
            elif self.decision is not None:
                # BC's own "blocked" output stops the car only if the planner also sees little room
                self.cam_block = self.cam_block + 1 if (p_b > a.block_p and plan.max_depth_cm < 60.0) else 0
                if self.cam_block >= a.block_frames:
                    why = "BC blocked %.0f%% and Dijkstra room only %.0fcm" % (100 * p_b, plan.max_depth_cm)
        elif nn is not None:
            # when the sonar sees open space ahead, the camera must be much surer, for several
            # frames in a row, before it may stop the car (it can still steer)
            thr = a.block_p_clear if sonar_clear else a.block_p
            self.cam_block = self.cam_block + 1 if p_b > thr else 0
            self.floor_block = self.floor_block + 1 if (a.veto and floor_centre < a.stop_free) else 0
            if self.cam_block >= a.block_frames:
                why = "network: blocked %.0f%%%s" % (100 * p_b, ", sonar %.0fcm clear but camera sure" % cm
                                                      if sonar_clear else "")
            elif self.floor_block >= a.block_frames and not sonar_clear:
                why = "floor veto, centre %.2f" % floor_centre
        elif centre < a.stop_free:
            why = "camera centre %.2f" % centre
        elif self.bad_patch >= 3:
            why = "floor patch changed"

        side_bg_pair = vis.get("side_bg")
        if side_bg_pair is None:
            obst_m = vis.get("obst")
            if obst_m is not None and obst_m.size:
                sw = max(1, obst_m.shape[1] // 3)
                side_bg_pair = (float((obst_m[:, :sw] == 0).mean()),
                                float((obst_m[:, obst_m.shape[1] - sw:] == 0).mean()))
            else:
                side_bg_pair = (left, right)
        left_bg, right_bg = side_bg_pair
        side_bg = max(left_bg, right_bg)
        inspect_cm = getattr(a, "inspect_cm", 25.0)
        inspect_s = getattr(a, "inspect_s", 0.35)
        inspect_min_bg = getattr(a, "inspect_min_bg", 0.28)
        backoff_s = getattr(a, "backoff_s", 0.45)
        backoff_max = getattr(a, "backoff_max", 3)

        if self.state == "DRIVE" and not why:
            if now - self.last_escape > a.commit_s:
                self.commit_streak = 0
            if near is None or (inspect_cm > 0 and near >= inspect_cm + 5.0):
                self.backoff_count = 0

        if self.state == "DRIVE" and why:
            if plan is not None:
                cam_side = plan.escape_side
            else:
                rb = a.right_bias if nn is None else 0.0          # (network values are already biased)
                cam_side = 1 if left > right + rb else -1
            # Fixed-camera active backup-for-FOV: when close to an obstacle and open space/background
            # pixels around its sides are too short to tell which way goes around, back up and re-inspect.
            if (inspect_cm > 0 and near is not None and near < inspect_cm
                    and side_bg < inspect_min_bg and self.backoff_count < backoff_max):
                self.backoff_count += 1
                self.state, self.state_until = "BACKOFF", now + backoff_s
                log("close obstacle (%s), side space too small (L%.0f%% R%.0f%% < %.0f%%) -> backoff (%d/%d)"
                    % (why, 100 * left_bg, 100 * right_bg, 100 * inspect_min_bg, self.backoff_count, backoff_max))
            else:
                self._start_escape(now, why, cam_side)
        elif (self.state == "DRIVE" and inspect_cm > 0 and near is not None and near < inspect_cm
              and (now - self.last_inspect_clear > 1.5) and side_bg < inspect_min_bg):
            self.state, self.state_until = "INSPECT", now + inspect_s
            log("sonar %.0fcm < %.0fcm -> stop & inspect obstacle clearance (L%.0f%% R%.0f%%)"
                % (near, inspect_cm, 100 * left_bg, 100 * right_bg))
        elif self.state == "INSPECT":
            if now >= self.state_until:
                if side_bg < inspect_min_bg and self.backoff_count < backoff_max:
                    self.backoff_count += 1
                    self.state, self.state_until = "BACKOFF", now + backoff_s
                    log("inspect: side space still short (L%.0f%% R%.0f%% < %.0f%%) -> backoff (%d/%d)"
                        % (100 * left_bg, 100 * right_bg, 100 * inspect_min_bg, self.backoff_count, backoff_max))
                elif side_bg >= inspect_min_bg:
                    best_side = 1 if left_bg > right_bg + a.right_bias else -1
                    self.backoff_count = 0
                    self.commit_streak = 0
                    self.last_inspect_clear = now
                    log("inspect: enough space around obstacle (L%.0f%% R%.0f%%) -> go around %s"
                        % (100 * left_bg, 100 * right_bg, "left" if best_side > 0 else "right"))
                    if (plan is not None and not plan.blocked) and (near is None or near >= a.stop_cm):
                        self.state = "DRIVE"
                    elif near is not None and near < a.stop_cm:
                        self._start_escape(now, "inspect clear %s" % ("left" if best_side > 0 else "right"), best_side)
                    else:
                        self.side = best_side
                        self.state, self.state_until = "TURN", now + a.turn_s
                else:
                    self.backoff_count = 0
                    cam_side = plan.escape_side if plan is not None else (1 if left_bg > right_bg + a.right_bias else -1)
                    self._start_escape(now, "inspect boxed in after %d backoffs" % backoff_max, cam_side)
        elif self.state == "BACKOFF" and now >= self.state_until:
            self.state, self.state_until = "INSPECT", now + inspect_s
        elif self.state == "CHECK":
            ca, readings = self.check[self.check_i]
            if sonar is not None and ang == ca:
                readings.append(300.0 if cm is None else cm)   # no echo = nothing close
            if now >= self.state_until:
                if self.check_i == 0:
                    self.check_i, self.state_until = 1, now + a.check_s
                else:
                    dl = max(self.check[0][1]) if self.check[0][1] else None
                    dr = max(self.check[1][1]) if self.check[1][1] else None
                    if dr is not None:
                        dr = dr + a.right_bias * 100          # right side counts as a bit more open
                    if dl is not None and dr is not None and abs(dl - dr) >= a.check_diff_cm:
                        self.side, how = (1 if dl > dr else -1), "sonar"
                    else:
                        self.side, how = self.cam_side, "camera"
                    self._go_reverse(now, "sonar left %s / right %s cm, chose by %s"
                                     % (dl and round(dl), dr and round(dr), how))
        elif self.state == "REVERSE" and now >= self.state_until:
            self.state, self.state_until = "TURN", now + a.turn_s
        elif self.state == "TURN":
            if near is not None and near < a.stop_cm:        # still blocked: back up again (or re-check)
                commit_max = getattr(a, "commit_max", 2)
                if self.commit_streak >= commit_max:
                    cam_side = plan.escape_side if plan is not None else (1 if left > right + a.right_bias else -1)
                    self._start_escape(now, "still blocked while turning", cam_side)
                else:
                    self.commit_streak += 1
                    self._go_reverse(now, "still blocked while turning (%d/%d)" % (self.commit_streak, commit_max))
            elif now >= self.state_until:
                self.state = "DRIVE"

        if self.state == "INSPECT":
            v, steer, look = 0, 0, 0
        elif self.state == "BACKOFF":
            v, steer, look = -a.min_speed, 0, 0
        elif self.state == "CHECK":
            v, steer, look = 0, 0, self.check[self.check_i][0]
        elif self.state == "REVERSE":     # straight back by default; --reverse-steer > 0 swings the nose
            v, steer, look = -a.min_speed, -int(round(self.side * a.reverse_steer)), 0
        elif self.state == "TURN":        # sonar looks where the nose is going
            v, steer, look = a.min_speed, self.side * STEER_LIMIT, self.side * a.look_max
        elif self.decision is not None:
            # behaviour cloning + Dijkstra (hybrid.py): blend = 0.6 x Dijkstra + 0.4 x BC when that
            # heading is clear, else Dijkstra's own angle; gate = BC's angle when its way is clear
            d = self.decision
            target = d.steer
            self.steer_f += a.steer_smooth * (target - self.steer_f)
            steer = int(round(self.steer_f))
            k = 1.0 - 0.35 * abs(steer) / float(STEER_LIMIT)
            k = min(k, float(np.clip((plan.path_clearance_cm - 5.0) / 25.0, 0.2, 1.0)))
            k = min(k, float(np.clip(1.0 - p_b / max(a.block_p, 1e-3), 0.3, 1.0)))   # BC unsure -> slower
            if near is not None:
                k = min(k, float(np.clip((near - a.stop_cm) / max(1, a.slow_cm - a.stop_cm), 0.0, 1.0)))
            v = int(round(a.min_speed + (a.speed - a.min_speed) * k))
            look = int(np.clip(round(steer * a.look_gain / 15.0) * 15, -a.look_max, a.look_max))
        elif plan is not None:
            # Receding-horizon A* + Pure Pursuit steering
            target = plan.steer_deg
            self.steer_f += a.steer_smooth * (target - self.steer_f)
            steer = int(round(self.steer_f))
            k = 1.0 - 0.35 * abs(steer) / float(STEER_LIMIT)
            k = min(k, float(np.clip((plan.path_clearance_cm - 5.0) / 25.0, 0.2, 1.0)))
            if near is not None:
                k = min(k, float(np.clip((near - a.stop_cm) / max(1, a.slow_cm - a.stop_cm), 0.0, 1.0)))
            v = int(round(a.min_speed + (a.speed - a.min_speed) * k))
            look = int(np.clip(round(steer * a.look_gain / 15.0) * 15, -a.look_max, a.look_max))
        elif nn is not None:
            # go straight unless a turn clearly wins: P(left) or P(right) must beat P(straight)
            # by --straight-bias, otherwise the wheels stay centred
            bias = a.straight_bias + (a.clear_straight_bonus if sonar_clear else 0.0)
            if max(p_l, p_r) < p_s + bias:
                target = 0.0
            else:
                target = (p_l - p_r) / max(p_l + p_r, 1e-6) * STEER_LIMIT * min(1.0, max(p_l, p_r) / 0.6)
            self.steer_f += a.steer_smooth * (target - self.steer_f)
            steer = int(round(self.steer_f))
            k = float(np.clip(1.0 - p_b / (a.block_p_clear if sonar_clear else a.block_p), 0, 1))
            if near is not None:
                k = min(k, np.clip((near - a.stop_cm) / max(1, a.slow_cm - a.stop_cm), 0, 1))
            v = int(round(a.min_speed + (a.speed - a.min_speed) * k))
            look = int(np.clip(round(steer * a.look_gain / 15.0) * 15, -a.look_max, a.look_max))
        else:
            # a direction is only as good as the worst band the car's width would sweep through
            half = max(1, int(nb * a.corridor / 2))
            padded = np.pad(free, half, mode="edge")
            wide = np.array([padded[i:i + 2 * half + 1].min() for i in range(nb)])
            score = wide - a.centre_bias * np.abs(x - 0.5) + a.right_bias * (x > 0.5)
            tx = float(x[int(np.argmax(score))])
            target = np.clip((0.5 - tx) * 2 * a.steer_gain, -1, 1) * STEER_LIMIT   # + = left
            self.steer_f += a.steer_smooth * (target - self.steer_f)
            steer = int(round(self.steer_f))
            k = np.clip((centre - a.stop_free) / max(1e-3, a.slow_free - a.stop_free), 0, 1)
            if near is not None:
                k = min(k, np.clip((near - a.stop_cm) / max(1, a.slow_cm - a.stop_cm), 0, 1))
            v = int(round(a.min_speed + (a.speed - a.min_speed) * k))
            # point the sonar along the path the camera chose (in 15 deg steps)
            look = int(np.clip(round(steer * a.look_gain / 15.0) * 15, -a.look_max, a.look_max))
        if self.state == "DRIVE" and abs(steer) < a.steer_deadband:   # tiny corrections -> straight
            steer = 0
            look = 0 if self.can_look else look
        if self.state != "DRIVE":
            self.steer_f = float(steer)
        if not self.can_look:
            look = 0
        src = None
        if self.decision is not None:
            d = self.decision
            src = "%s | %s" % (d.columns(), self.hybrid.summary())      # BC | Dijkstra | final columns
        elif plan is not None:
            src = "%s %s %.1fms d=%.0fcm" % (_pname(plan), plan.goal_type, plan.latency_ms, plan.max_depth_cm)
        elif nn is not None:
            src = "net L%.2f S%.2f R%.2f blk%.2f" % (nn[2], nn[1], nn[0], nn[3])
        return v, steer, look, {"centre": centre, "left": left, "right": right,
                                "state": self.state, "why": why, "hybrid": self.decision,
                                "src": src, "nn": nn, "plan": plan, "ir": ir,
                                "side_bg": (left_bg, right_bg)}


# ----------------------------------------------------------------------------- debug stream
class Stream:
    """Serves the newest debug JPEG as an MJPEG stream on http://<pi>:port/"""

    def __init__(self, port):
        self.jpg, self.raw, self.cond = None, None, threading.Condition()
        self.actions = {}                 # url path -> function returning a message
        self.api = {}                     # url path -> function(query dict) returning a dict (JSON)
        self.index = None                 # custom start page (bytes), replaces the default one
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                path, _, query = self.path.partition("?")
                if path in outer.api:                          # e.g. /select?x0=..  -> JSON reply
                    from urllib.parse import parse_qs
                    q = {k: v[0] for k, v in parse_qs(query).items()}
                    try:
                        body = json.dumps(outer.api[path](q)).encode()
                    except Exception as e:
                        body = json.dumps({"error": str(e)}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/" and outer.index:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(outer.index)
                    return
                if self.path in outer.actions:                 # e.g. /set_floor
                    msg = outer.actions[self.path]()
                    body = ("<html><body style='background:#111;color:#ddd;font:18px sans-serif;margin:20px'>"
                            "%s<br><br><a style='color:#6cf' href='/'>back</a></body></html>" % msg).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/raw.png":                    # camera frame without overlay
                    raw = outer.raw
                    ok, buf = cv2.imencode(".png", raw) if raw is not None else (False, None)
                    if not ok:
                        self.send_error(503)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Disposition",
                                     "attachment; filename=raw_%s.png" % time.strftime("%H%M%S"))
                    self.end_headers()
                    self.wfile.write(buf.tobytes())
                    return
                if self.path not in ("/", "/stream"):
                    self.send_error(404)
                    return
                if self.path == "/":
                    body = (b"<html><body style='background:#111;margin:0'>"
                            b"<img src='/stream' style='width:100%;max-width:960px'><br>"
                            b"<a href='/raw.png' style='color:#6cf;font:16px sans-serif;margin:8px;"
                            b"display:inline-block'>Save raw frame (for tuning)</a>"
                            b"<a href='/set_floor' style='color:#7f7;font:16px sans-serif;margin:8px;"
                            b"display:inline-block'>Set floor (car on clear floor!)</a></body></html>")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
                self.end_headers()
                try:
                    while True:
                        with outer.cond:
                            outer.cond.wait(1.0)
                            jpg = outer.jpg
                        if jpg is None:
                            continue
                        self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                         % len(jpg) + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        srv = ThreadingHTTPServer(("0.0.0.0", port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        log("debug view: http://<pi-address>:%d" % port)

    def push(self, img, raw=None):
        self.raw = raw
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            with self.cond:
                self.jpg = buf.tobytes()
                self.cond.notify_all()


def draw(frame, vis, v, steer, info, sonar, fps):
    img = frame.copy()
    h, w = img.shape[:2]
    y0, obst = vis["y0"], vis["obst"]
    roi = img[y0:]
    tint = np.zeros_like(roi)
    tint[obst == 0] = (0, 160, 0)
    tint[obst == 1] = (0, 0, 200)
    img[y0:] = cv2.addWeighted(roi, 0.6, tint, 0.4, 0)
    plan = info.get("plan")
    if vis.get("seg_view") is not None:
        # Dijkstra mode: show the whole raw view with the NETWORK's floor/obstacle map, the
        # 29x20 cm safety box and the Dijkstra path (instead of the LAB colour tint)
        img = vis["seg_view"]
        h, w = img.shape[:2]
        if info.get("hybrid") is not None and vis.get("planner_ref") is not None:
            # yellow = the planner's own best path; green = the path BC's choice rests on (accepted),
            # orange = Dijkstra overrode BC
            from hybrid import draw_decision
            img = draw_decision(img.copy(), vis["planner_ref"], info["hybrid"])
    elif plan is not None:
        from path_planner import draw_plan_on_frame
        draw_plan_on_frame(img, plan, y0)
    else:
        rh = h - y0
        pts = [(int((i + 0.5) * w / len(vis["free"])), int(h - f * rh)) for i, f in enumerate(vis["free"])]
        cv2.polylines(img, [np.array(pts, np.int32)], False, (0, 255, 255), 2)
    if vis.get("seg_view") is None:
        cv2.line(img, (0, y0), (w, y0), (255, 255, 255), 1)
        py0, px0, px1 = vis["patch"]
        cv2.rectangle(img, (px0, y0 + py0), (px1, h - 2), (255, 255, 0) if vis["patch_ok"] else (0, 0, 255), 1)

    # Upscale 2x before drawing HUD text & A* radar so :8080 renders at crisp 1:1 native resolution
    scale = 2 if (plan is not None and w <= 400) else 1
    if scale > 1:
        img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]

    # steering arrow (+ steer = left)
    ang = np.radians(90 + steer * 1.5)
    alen = 50 * scale
    tip = (int(w / 2 + alen * np.cos(ang)), int(h - 10 * scale - alen * np.sin(ang)))
    cv2.arrowedLine(img, (w // 2, h - 10 * scale), tip, (255, 0, 255), 2 + scale, cv2.LINE_AA, tipLength=0.3)
    # Plain-English 3-line HUD banner
    hyb = info.get("hybrid")
    if hyb is not None:
        line2 = hyb.columns()                 # BC <dir> | Dijkstra <dir> | final <dir> (who steered)
    elif plan is not None:
        g_lbl = {"blocked": "Blocked", "frontier": "Frontier", "black_line": "Exit Line"}.get(
            plan.goal_type, plan.goal_type.title()
        )
        line2 = "Planner: %s %s (%.1f ms) | Path: %.0f cm" % (_pname(plan), g_lbl, plan.latency_ms, plan.max_depth_cm)
    elif info.get("nn") is not None:
        pr, ps, pl, _ = info["nn"]
        line2 = "Planner: CNN | L %.0f%% / S %.0f%% / R %.0f%%" % (100 * pl, 100 * ps, 100 * pr)
    else:
        line2 = "Planner: Floor Scan | Open L %.0f%% / C %.0f%% / R %.0f%%" % (
            100 * info["left"], 100 * info["centre"], 100 * info["right"]
        )

    sonar_val = ("%.0f cm" % sonar[0]) if (sonar and sonar[0] is not None) else "No echo"
    nn_val = info.get("nn")
    cnn_txt = ("CNN Blocked: %.0f%%" % (100 * nn_val[3])) if nn_val is not None else "CNN: Off"
    if info.get("side_bg") is not None:
        lbg, rbg = info["side_bg"]
        floor_txt = "Clear Floor: L %.0f%% / R %.0f%%" % (100 * lbg, 100 * rbg)
    else:
        floor_txt = "Clear Floor: L %.0f%% / R %.0f%%" % (100 * info["left"], 100 * info["right"])

    txt = [
        "State: %s | Speed: %d%% | Steer: %+d | %.0f FPS" % (info["state"], v, steer, fps),
        line2,
        "Sonar: %s (Aim %+d) | %s | %s" % (sonar_val, info.get("look", 0), cnn_txt, floor_txt),
    ]
    txt += info.get("extra", [])
    fscale = 0.44 if scale > 1 else 0.34
    dy = 22 if scale > 1 else 14
    bar_h = min(h, (12 if scale > 1 else 8) + dy * len(txt))
    img[:bar_h] = (img[:bar_h].astype(np.float32) * 0.42).astype(np.uint8)
    pad_x = 10 if scale > 1 else 5
    for i, t in enumerate(txt):
        fs = fscale
        tw = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0]
        if tw > w - 2 * pad_x and tw > 0:
            fs = max(0.28, fs * (w - 2 * pad_x) / float(tw))
        y_t = (22 if scale > 1 else 13) + dy * i
        cv2.putText(img, t, (pad_x, y_t), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (pad_x, y_t), cv2.FONT_HERSHEY_SIMPLEX, fs, (245, 248, 252), 1, cv2.LINE_AA)
    nn = info.get("nn")
    if nn is not None:                       # network outputs in a side panel on the right
        p_r, p_s, p_l, p_b = nn
        if h < 150:                          # short (region) frame: make room for all four bars
            img = np.vstack([img, np.full((150 - h, img.shape[1], 3), 25, np.uint8)])
            h = 150
        panel = np.full((h, 120, 3), 25, np.uint8)
        cv2.putText(panel, "NETWORK", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        for i, (name, val, col) in enumerate((("left", p_l, (255, 200, 0)), ("straight", p_s, (230, 230, 230)),
                                              ("right", p_r, (0, 200, 255)), ("BLOCKED", p_b, (60, 60, 255)))):
            y = 26 + 30 * i
            cv2.putText(panel, "%s %.0f%%" % (name, 100 * val), (8, y + 9), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (255, 255, 255), 1)
            cv2.rectangle(panel, (8, y + 13), (112, y + 21), (60, 60, 60), -1)
            cv2.rectangle(panel, (8, y + 13), (8 + int(104 * val), y + 21), col, -1)
        img = np.hstack([img, panel])
    if plan is not None:
        from path_planner import render_grid_overlay
        cpx = 10 if img.shape[0] >= 440 else (8 if scale > 1 else 5)
        grid_panel = render_grid_overlay(plan, target_height=img.shape[0], cell_px=cpx, ir=info.get("ir"), active_steer=steer)
        if grid_panel.shape[0] > img.shape[0]:
            pad = np.full((grid_panel.shape[0] - img.shape[0], img.shape[1], 3), 20, np.uint8)
            img = np.vstack([img, pad])
        elif img.shape[0] > grid_panel.shape[0]:
            pad = np.full((img.shape[0] - grid_panel.shape[0], grid_panel.shape[1], 3), 20, np.uint8)
            grid_panel = np.vstack([grid_panel, pad])
        sep = np.full((img.shape[0], 2, 3), 55, np.uint8)
        img = np.hstack([img, sep, grid_panel])
    if info.get("state") == "EXIT_DONE":
        bh = 34 if scale > 1 else 24
        cv2.rectangle(img, (0, img.shape[0] - bh), (img.shape[1], img.shape[0]), (0, 140, 0), -1)
        cv2.putText(img, "EXIT CROSSED (IR STOP)", (12, img.shape[0] - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72 if scale > 1 else 0.52, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group("run")
    g.add_argument("--dry-run", action="store_true", help="never move the motors")
    g.add_argument("--dry-run-steer", action=argparse.BooleanOptionalAction, default=False,
                   help="also move the steering servo during --dry-run (default off for quiet inspection)")
    g.add_argument("--mock", action="store_true", help="fake Pico + fake camera")
    g.add_argument("--port", type=int, default=8080, help="debug web view port (0 = off)")
    g.add_argument("--hz", type=float, default=15, help="control loop rate")
    g.add_argument("--ping-hz", type=float, default=10, help="sonar pings per second")
    g.add_argument("--width", type=int, default=320)
    g.add_argument("--height", type=int, default=240)
    g.add_argument("--lock-exposure", action=argparse.BooleanOptionalAction, default=True,
                   help="freeze exposure/white balance after start-up")
    g.add_argument("--region", nargs="?", const="~/fov_select.json", default=None,
                   help="use the camera region from fov_check.py (model must be trained on --region data)")
    g.add_argument("--full-fov", action="store_true",
                   help="use the whole camera sensor (wider view). The model must be trained on --full-fov data")
    g.add_argument("--lens", type=float, default=2.0,
                   help="fixed focus, dioptres (1/metres): 2.0 = sharp at 0.5 m; <0 = leave autofocus on")
    g = ap.add_argument_group("speed (motor %)")
    g.add_argument("--speed", type=int, default=30, help="cruise speed when the way is clear (30%% motor power)")
    g.add_argument("--min-speed", type=int, default=28, help="slowest speed that still moves the car")
    g = ap.add_argument_group("vision")
    g.add_argument("--roi-top", type=float, default=0.55, help="ignore image above this fraction")
    g.add_argument("--bands", type=int, default=32)
    g.add_argument("--min-run", type=int, default=4, help="obstacle rows needed to count as a hit")
    g.add_argument("--color-tol", type=float, default=2.5, help="floor = within this many std devs")
    g.add_argument("--min-tol", type=float, nargs=3, default=(8.0, 4.0, 6.0), help="min L,A,B tolerance")
    g.add_argument("--light-tol", type=float, default=1.6, help="extra tolerance multiplier for brightness")
    g.add_argument("--white-frame-fix", action=argparse.BooleanOptionalAction, default=True,
                   help="spatial hysteresis + floor-connectivity filter to catch white obstacle frames")
    g.add_argument("--white-frame-drop", type=float, default=8.0,
                   help="LAB L drop below live illuminated floor used to absorb adjacent white card frames")
    g.add_argument("--learn-rate", type=float, default=0.02)
    g.add_argument("--floor-ref", default="~/floor_ref.json",
                   help="saved floor colour: loaded at start, written by the 'Set floor' button ('' = off)")
    g.add_argument("--drift-l", type=float, default=25, help="max brightness drift from the saved floor (LAB L)")
    g.add_argument("--drift-ab", type=float, default=6, help="max colour drift from the saved floor (LAB a/b)")
    g.add_argument("--relearn-s", type=float, default=2.0,
                   help="re-learn floor colour after the clear, smooth bumper patch looked wrong this long")
    g.add_argument("--edges", action=argparse.BooleanOptionalAction, default=True,
                   help="also treat sharp edges as obstacles (--no-edges for patterned floors)")
    g = ap.add_argument_group("behaviour")
    g.add_argument("--corridor", type=float, default=0.4, help="width fraction the car needs")
    g.add_argument("--stop-free", type=float, default=0.35, help="centre free height that means blocked")
    g.add_argument("--slow-free", type=float, default=0.7, help="centre free height for full speed")
    g.add_argument("--stop-cm", type=float, default=15, help="sonar: blocked closer than this")
    g.add_argument("--slow-cm", type=float, default=40, help="sonar: start slowing down below this")
    g.add_argument("--centre-bias", type=float, default=0.3)
    g.add_argument("--steer-gain", type=float, default=1.5)
    g.add_argument("--steer-smooth", type=float, default=0.5)
    g.add_argument("--steer-deadband", type=float, default=8, help="steering smaller than this (deg) = straight")
    g.add_argument("--right-bias", type=float, default=0.0,
                   help="prefer turning right: 0.1 = mild, 0.2 = strong (negative = prefer left)")
    g.add_argument("--straight-bias", type=float, default=0.15,
                   help="network: a turn must beat P(straight) by this much, else go straight")
    g.add_argument("--reverse-steer", type=float, default=0,
                   help="steering while reversing out (0 = straight back, 35 = full 3-point turn)")
    g.add_argument("--reverse-s", type=float, default=0.7)
    g.add_argument("--turn-s", type=float, default=0.8)
    g.add_argument("--commit-s", type=float, default=3.0)
    g.add_argument("--commit-max", type=int, default=2,
                   help="max consecutive same-side escapes before forcing a fresh left/right re-check")
    g = ap.add_argument_group("active close-obstacle inspection (backup-for-FOV)")
    g.add_argument("--inspect-cm", type=float, default=25.0,
                   help="sonar distance to stop and inspect side clearance (0 = disable)")
    g.add_argument("--inspect-s", type=float, default=0.35,
                   help="pause duration while stopped to inspect obstacle clearance")
    g.add_argument("--inspect-min-bg", type=float, default=0.28,
                   help="minimum open-floor fraction on left or right side to consider bypass clearly visible")
    g.add_argument("--backoff-s", type=float, default=0.45,
                   help="straight-back pulse duration to widen fixed camera FOV around a close obstacle")
    g.add_argument("--backoff-max", type=int, default=3,
                   help="max consecutive backup-for-FOV pulses before falling back to CHECK/REVERSE/TURN")
    g = ap.add_argument_group("trained network (from train.py)")
    g.add_argument("--model", default=None, help="model.onnx: steer + blocked from the network")
    g.add_argument("--block-p", type=float, default=0.6, help="blocked if P(blocked) above this")
    g.add_argument("--block-p-clear", type=float, default=0.9,
                   help="same, but while the sonar sees open space ahead (camera must be surer)")
    g.add_argument("--block-frames", type=int, default=3, help="camera must say blocked this many frames in a row")
    g.add_argument("--clear-cm", type=float, default=40, help="sonar echo farther than this ahead = path clear")
    g.add_argument("--clear-straight-bonus", type=float, default=0.15,
                   help="extra preference for straight while the sonar sees open space ahead")
    g.add_argument("--veto", action="store_true",
                   help="with --model: floor detection can also declare 'blocked'")
    g = ap.add_argument_group("sonar servo (needs the 'look' command from pico_look_patch.txt)")
    g.add_argument("--look", action=argparse.BooleanOptionalAction, default=True,
                   help="aim the sonar along the camera's chosen path + look left/right when blocked")
    g.add_argument("--look-gain", type=float, default=1.0, help="sonar angle per degree of steering")
    g.add_argument("--look-max", type=int, default=30, help="max sonar angle while driving")
    g.add_argument("--check-angle", type=int, default=45, help="sonar angle for the left/right check")
    g.add_argument("--check-s", type=float, default=0.6, help="time spent looking each way")
    g.add_argument("--check-diff-cm", type=float, default=20,
                   help="left/right sonar difference needed to override the camera's choice")
    g.add_argument("--settle-s", type=float, default=0.2, help="ignore pings this soon after a servo move")
    g = ap.add_argument_group("A* local path planner (--planner astar)")
    g.add_argument("--planner", choices=["none", "astar", "dijkstra"], default="none",
                   help="path planner mode: 'none' keeps existing floor/CNN modes; 'astar' enables local grid A* + "
                        "Pure Pursuit on the LAB floor mask; 'dijkstra' plans with Dijkstra on the floor/obstacle "
                        "NETWORK (--seg-model) over the whole raw camera view, with the 29x20 cm safety box")
    g.add_argument("--seg-model", default=None,
                   help="floor/obstacle network model.onnx from train_seg.py (needed for --planner dijkstra)")
    g.add_argument("--fusion", choices=("gate", "check", "blend"), default="gate",
                   help="behaviour cloning + Dijkstra (--planner dijkstra --seg-model ... --model ...): "
                        "check = BC decides; if Dijkstra finds BC's direction safe (reachable floor that way and BC's heading clear) BC steers, otherwise Dijkstra's own path takes over (fallback); blend = weighted steering, Dijkstra --dijkstra-weight : BC the rest, falling back to "
                        "Dijkstra when the blended heading is not clear; gate = BC picks the direction and "
                        "Dijkstra overrides only when no clear route exists that way (hybrid.py)")
    g.add_argument("--match", choices=("safe", "direction"), default="safe",
                   help="check: when BC's decision counts as matching Dijkstra. safe = Dijkstra finds BC's "
                        "direction collision-free; direction = also the same right/straight/left as Dijkstra")
    g.add_argument("--dijkstra-weight", type=float, default=0.75,
                   help="blend: Dijkstra's share of the steering (0.75 = Dijkstra 75 : BC 25)")
    g.add_argument("--free-space-frac", type=float, default=0.5,
                   help="blend: Dijkstra steers alone when at least this share of the cone 1 m ahead "
                        "(+/-30 deg) is seen free floor and the path reaches 60 cm (> 1 = off)")
    g.add_argument("--hybrid-align-deg", type=float, default=15.0,
                   help="gate: BC's own steering angle is used when reachable floor lies within this many "
                        "degrees of its heading and the heading is clear; otherwise the planner's path")
    g.add_argument("--homography", default=None,
                   help="JSON calibration file for IPM bird's-eye grid (default: homography_default.json)")
    g.add_argument("--grid-rows", type=int, default=40, help="occupancy grid rows ahead (default 40 = 2.0 m at 5 cm/cell)")
    g.add_argument("--grid-cols", type=int, default=32, help="occupancy grid cols wide (default 32 = 1.6 m at 5 cm/cell)")
    g.add_argument("--cell-cm", type=float, default=5.0, help="occupancy grid resolution in cm/cell")
    g.add_argument("--inflate-cm", type=float, default=15.0, help="obstacle inflation radius in cm (half car width + margin)")
    g.add_argument("--lookahead-cm", type=float, default=40.0, help="Pure Pursuit lookahead distance along A* path (cm)")
    g.add_argument("--wheelbase-cm", type=float, default=15.0, help="car wheelbase for Pure Pursuit steering (cm)")
    g.add_argument("--planner-steer-gain", type=float, default=1.25, help="steering gain applied to Pure Pursuit angle")
    g.add_argument("--planner-block-frames", type=int, default=2,
                   help="consecutive blocked A* frames required before entering CHECK/REVERSE/TURN recovery")
    g.add_argument("--black-l-max", type=float, default=95.0, help="max LAB L (0..255) for black exit tape detection")
    g.add_argument("--black-chroma-max", type=float, default=20.0, help="max LAB chroma for neutral black exit tape")
    g.add_argument("--ir-exit-stop", action=argparse.BooleanOptionalAction, default=True,
                   help="when the downward IR sensors see black: drive straight --ir-exit-run-s more, then stop "
                        "(default on; --no-ir-exit-stop to turn off)")
    g.add_argument("--ir-exit-run-s", type=float, default=1.0,
                   help="seconds to keep driving straight after the IR sensors see black, before stopping")
    g.add_argument("--ir-exit-count", type=int, default=2,
                   help="number of IR sensors (1..3) required to detect black tape for --ir-exit-stop")
    g.add_argument("--ir-exit-frames", type=int, default=2,
                   help="consecutive IR readings required before latching EXIT_DONE")
    return ap


def default_args(**over):
    """avoid_bridge settings with their defaults (used by collect_bridge's live view)."""
    a = build_parser().parse_args([])
    a.min_tol = np.array(a.min_tol, np.float32)
    for k, v in over.items():
        setattr(a, k, v)
    return a


def main():
    a = build_parser().parse_args()
    a.min_tol = np.array(a.min_tol, np.float32)

    pico = MockPico() if a.mock else SerialPico()
    region = load_region(a.region) if a.region else None
    if region:
        a.width, a.height = REGION_SIZE
        if a.roi_top == build_parser().get_default("roi_top"):
            a.roi_top = REGION_ROI_TOP
    # a --raw-view model sees the whole sensor view: read its meta first so the camera keeps that view
    meta, nn_raw = {}, False
    if a.model:
        a.model = os.path.expanduser(a.model)
        meta_f = os.path.join(os.path.dirname(os.path.abspath(a.model)), "meta.json")
        try:
            meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
        except (ValueError, UnicodeDecodeError):
            log("WARNING: %s is not valid JSON (copied the wrong file?) - using 160x60 input" % meta_f)
            meta = {}
        nn_raw = meta.get("view") == "raw"
    if a.planner == "dijkstra":
        nn_raw = True                         # the floor/obstacle network sees the whole raw view
    cam = Camera("mock" if a.mock else "auto", a.width, a.height, full_fov=a.full_fov, region=region,
                 raw_view=nn_raw)
    if cam.kind == "picam":
        ctrl = {"AeExposureMode": 1}                          # "Short": less motion blur
        if a.lens >= 0:
            ctrl.update(AfMode=0, LensPosition=a.lens)        # manual focus
        try:
            cam.cam.set_controls(ctrl)
        except Exception as e:
            log("camera controls not applied: %s" % e)
    stream = Stream(a.port) if a.port else None
    net = None
    if a.model:
        if not os.path.isfile(a.model):
            sys.exit("model file not found: %s\n  find it with:  find ~ -name model.onnx" % a.model)
        nn_size = (meta.get("input", {}).get("width", 160), meta.get("input", {}).get("height", 60))
        net = cv2.dnn.readNetFromONNX(a.model)
        m_region = meta.get("region")
        if nn_raw:
            log("network sees the RAW view: whole sensor scaled to %dx%d (region/crop only used for the "
                "floor detection / planner)" % nn_size)
        elif meta and (m_region is None) != (region is None):
            log("WARNING: model was trained %s but the camera runs %s - the images won't match!"
                % ("WITH --region" if m_region else "on the old view (no --region)",
                   "with --region" if region else "without --region"))
        log("network %s, input %dx%d (trained %s, test steering acc %s)"
            % (a.model, nn_size[0], nn_size[1], meta.get("created", "?"),
               "%.0f%%" % (100 * meta["test"]["steer_acc"]) if meta.get("test") else "?"))

    sonar = {"cm": None, "t": 0.0, "angle": 0, "ir": None, "ir_t": 0.0}
    servo = {"angle": 0, "t": 0.0}          # where the sonar servo points, when it was moved
    look_reply = threading.Event()
    look_error = threading.Event()

    def pico_reader():
        for line in pico.lines():
            if not line.startswith("RL:"):
                continue
            try:
                msg = json.loads(line[3:])
            except ValueError:
                continue
            now = time.time()
            if "front" in msg and now - servo["t"] > a.settle_s:   # ignore pings mid servo move
                sonar["cm"], sonar["t"], sonar["angle"] = msg["front"], now, servo["angle"]
            if "ir" in msg and isinstance(msg["ir"], list):
                sonar["ir"], sonar["ir_t"] = msg["ir"], now
            if "look" in msg:
                look_reply.set()
            if "error" in msg:
                look_error.set()
                if look_reply.is_set():
                    log("Pico: %s" % msg["error"])

    threading.Thread(target=pico_reader, daemon=True).start()

    can_look = False
    if a.look:                               # does the Pico understand {"cmd": "look"}?
        pico.write('{"cmd": "look", "a": 0}')
        for _ in range(20):
            if look_reply.is_set() or look_error.is_set():
                break
            time.sleep(0.05)
        can_look = look_reply.is_set()
        log("sonar servo aiming: %s" % ("ON" if can_look else
            "OFF (Pico has no 'look' command - apply pico_look_patch.txt to enable)"))
    vision, brain = FreeSpace(a), Controller(a, can_look)
    planner, seg_net = None, None
    if a.planner == "dijkstra":
        if not a.seg_model or not os.path.isfile(os.path.expanduser(a.seg_model)):
            sys.exit("--planner dijkstra needs --seg-model <model.onnx from train_seg.py>")
        from dijkstra_planner import DijkstraConfig, DijkstraPlanner
        seg_path = os.path.expanduser(a.seg_model)
        seg_meta_f = os.path.join(os.path.dirname(os.path.abspath(seg_path)), "meta.json")
        seg_meta = json.load(open(seg_meta_f)) if os.path.exists(seg_meta_f) else {}
        seg_size = (seg_meta.get("input", {}).get("width", 160), seg_meta.get("input", {}).get("height", 60))
        seg_net = cv2.dnn.readNetFromONNX(seg_path)
        dcfg = DijkstraConfig(rows=a.grid_rows, cols=a.grid_cols, cell_cm=a.cell_cm,
                              lookahead_cm=a.lookahead_cm, wheelbase_cm=a.wheelbase_cm,
                              steer_limit=float(STEER_LIMIT), steer_gain=a.planner_steer_gain,
                              stop_cm=a.stop_cm, right_bias=a.right_bias)
        planner = DijkstraPlanner(dcfg)
        log("Dijkstra planner ON: network %s (%dx%d raw view) -> %dx%d grid (%.0f cm/cell), safety box %.0fx%.0f cm, "
            "inflate %.0f cm" % (seg_path, seg_size[0], seg_size[1], dcfg.rows, dcfg.cols, dcfg.cell_cm,
                                 planner.fp.box_len, planner.fp.box_wid, dcfg.inflate_cm))
        if net is not None:
            if meta.get("view") != "raw":
                sys.exit("--model with --planner dijkstra needs a behaviour-cloning model trained on --raw-view "
                         "data (its meta.json has \"view\": \"raw\")")
            from hybrid import HybridArbiter
            brain.hybrid = HybridArbiter(planner, straight_bias=a.straight_bias, align_tol_deg=a.hybrid_align_deg,
                                         mode=a.fusion, dijkstra_weight=a.dijkstra_weight,
                                         free_space_frac=a.free_space_frac,
                                         temperature=float(meta.get("temperature", 1.0)), match=a.match)
            if a.fusion == "check":
                log("BEHAVIOUR CLONING + DIJKSTRA, check: %s decides; it steers when Dijkstra finds its choice "
                    "safe (match: %s), otherwise Dijkstra's own path is the fallback" % (a.model, a.match))
            elif a.fusion == "blend":
                log("BEHAVIOUR CLONING + DIJKSTRA, blend: steering = %.0f%% Dijkstra + %.0f%% BC (%s), "
                    "Dijkstra alone on open floor or when the blend is not clear" % (100 * a.dijkstra_weight, 100 - 100 * a.dijkstra_weight, a.model))
            else:
                log("BEHAVIOUR CLONING + DIJKSTRA, gate: %s decides the direction, the planner checks it and "
                    "overrides unsafe choices" % a.model)
    elif a.planner == "astar":
        from path_planner import LocalAStarPlanner, PlannerConfig
        pcfg = PlannerConfig(
            rows=a.grid_rows,
            cols=a.grid_cols,
            cell_cm=a.cell_cm,
            inflate_cm=a.inflate_cm,
            lookahead_cm=a.lookahead_cm,
            wheelbase_cm=a.wheelbase_cm,
            steer_limit=float(STEER_LIMIT),
            steer_gain=a.planner_steer_gain,
            stop_cm=a.stop_cm,
            right_bias=a.right_bias,
            black_l_max=a.black_l_max,
            black_chroma_max=a.black_chroma_max,
            homography_path=a.homography,
            preset="region" if region else "default",
        )
        planner = LocalAStarPlanner(pcfg, region=region)
        log("A* local planner ON: %dx%d grid (%.1fcm/cell = %.1fx%.1fm), inflate=%.0fcm, lookahead=%.0fcm, ir_exit_stop=%s"
            % (pcfg.rows, pcfg.cols, pcfg.cell_cm,
               pcfg.rows * pcfg.cell_cm / 100.0, pcfg.cols * pcfg.cell_cm / 100.0,
               pcfg.inflate_cm, pcfg.lookahead_cm, a.ir_exit_stop))
    if stream:
        def _set_floor():
            vision.relearn_req = True
            return "Floor colour will be taken from the box in front of the bumper on the next frame" \
                   " and saved - make sure the car is standing on clear floor."
        stream.actions["/set_floor"] = _set_floor

    log("waiting for camera...")
    while cam.read()[0] is None:
        time.sleep(0.05)
    time.sleep(1.5)                                           # let auto-exposure settle
    if cam.kind == "picam" and a.lock_exposure:
        # Freeze exposure + white balance. Otherwise the camera re-adjusts when a bright window,
        # a person or a dark box enters the view, the floor changes colour and turns "red".
        try:
            md = cam.cam.capture_metadata()
            cam.cam.set_controls({"AeEnable": False, "AwbEnable": False,
                                  "ExposureTime": md["ExposureTime"],
                                  "AnalogueGain": md["AnalogueGain"],
                                  "ColourGains": md["ColourGains"]})
            log("exposure locked: %d us, gain %.2f" % (md["ExposureTime"], md["AnalogueGain"]))
            time.sleep(0.3)
        except Exception as e:
            log("could not lock exposure: %s" % e)
    log("running%s - Ctrl-C to stop" % (" (DRY RUN, motors off)" if a.dry_run else ""))

    period, ping_period = 1.0 / a.hz, 1.0 / a.ping_hz
    next_ping, last_n, fps, t_last, last_log = 0.0, -1, 0.0, time.time(), 0.0
    try:
        while True:
            t0 = time.time()
            if t0 >= next_ping:
                next_ping = t0 + ping_period
                pico.write('{"cmd": "front"}')
            frame, _, n = cam.read()
            if n == last_n:
                time.sleep(0.003)
                continue
            last_n = n
            # fresh reading taken at the servo's current angle; cm None = no echo (nothing within
            # 3 m, OR a soft/angled surface) -> trust the camera
            fresh = time.time() - sonar["t"] < 0.5 and sonar["angle"] == servo["angle"]
            reading = (sonar["cm"], sonar["angle"]) if fresh else None
            s = sonar["cm"] if fresh else None
            drive = brain.state == "DRIVE"
            vis = vision.analyse(frame, may_learn=(s is None or s > a.slow_cm) and drive,
                                 may_relearn=(s is None or s > a.stop_cm + 15) and drive)
            if seg_net is not None:                   # Dijkstra on the floor/obstacle network
                rawf = cam.read_raw()[0]
                rawf = frame if rawf is None else rawf
                xs = cv2.resize(rawf, seg_size, interpolation=cv2.INTER_AREA)
                seg_net.setInput(xs.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
                prob = 1.0 / (1.0 + np.exp(-seg_net.forward()[0, 0]))
                vis["plan"] = planner.plan(prob, reading)
                if stream:
                    sv = rawf.copy()
                    pr = cv2.resize(prob, (sv.shape[1], sv.shape[0]))
                    tint = np.zeros_like(sv)
                    tint[pr <= 0.5] = (0, 160, 0)
                    tint[pr > 0.5] = (0, 0, 200)
                    sv = cv2.addWeighted(sv, 0.6, tint, 0.4, 0)
                    planner.fp.draw(sv, 100, planner.fp.clear_distance((pr > 0.5).astype(np.uint8), 100))
                    planner.draw_path(sv, vis["plan"])
                    vis["seg_view"] = sv
                    vis["planner_ref"] = planner
            elif planner is not None:
                vis["plan"] = planner.plan_from_vision(vis, reading)
            if net is not None:
                # same view the training images had: whole raw view / region / bottom half of 320x240
                fh = frame.shape[0]
                if nn_raw:
                    view = cam.read_raw()[0]
                    view = frame if view is None else view
                else:
                    view = frame if region else frame[fh // 2:]   # region frame = the network view
                x = cv2.resize(view, nn_size, interpolation=cv2.INTER_AREA)
                net.setInput(x.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
                o = net.forward()[0]
                e = np.exp(o[:3] - o[:3].max())
                pr = e / e.sum()
                vis["nn"] = (float(pr[0]), float(pr[1]), float(pr[2]), float(1 / (1 + np.exp(-o[3]))))
            ir_val = sonar["ir"] if (time.time() - sonar["ir_t"] < 1.0) else None
            v, steer, look, info = brain.step(vis, reading, t0, ir=ir_val)
            send_steer = steer
            if a.dry_run:
                v = 0
                if not getattr(a, "dry_run_steer", False):
                    send_steer = 0
            pico.write(json.dumps({"cmd": "drive", "v": v, "steer": send_steer}))
            # move the sonar servo (not more often than every 0.25 s, except during the check)
            if can_look and look != servo["angle"] and (t0 - servo["t"] > 0.25 or info["state"] == "CHECK"):
                servo["angle"], servo["t"] = look, time.time()
                pico.write(json.dumps({"cmd": "look", "a": look}))
            info["look"] = servo["angle"]

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(1e-3, now - t_last)
            t_last = now
            if stream:
                img = draw(frame, vis, v, steer, info, reading, fps)
                stream.push(img, frame)
            if now - last_log > 1.0:
                last_log = now
                log("%-7s v=%3d steer=%+3d  %s  sonar=%s@%+d  patch=%.1f%s  %.0ffps"
                    % (info["state"], v, steer, info.get("src") or "free L%.2f C%.2f R%.2f"
                       % (info["left"], info["centre"], info["right"]),
                       "--" if s is None else "%.0f" % s, servo["angle"], vis["patch_dev"],
                       "" if vis["patch_ok"] else "(BAD)", fps))
            time.sleep(max(0.0, period - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        pico.write('{"cmd": "drive", "v": 0, "steer": 0}')
        if can_look:
            pico.write('{"cmd": "look", "a": 0}')
        pico.close()
        log("stopped")


if __name__ == "__main__":
    main()
