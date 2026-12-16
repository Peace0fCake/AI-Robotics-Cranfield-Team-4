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
import argparse, json, math, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import cv2

from collect_bridge import Camera, MockPico, SerialPico, STEER_LIMIT, REGION_SIZE, REGION_ROI_TOP, load_region


def log(msg):
    sys.stderr.write("[avoid] %s\n" % msg)
    sys.stderr.flush()


# ----------------------------------------------------------------------------- vision
def _pname(plan):
    """Planner name for labels (always Dijkstra now; A* was removed)."""
    return plan.extra.get("planner", "Dijkstra") if getattr(plan, "extra", None) else "Dijkstra"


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
                "lab": lab, "floor_mean": self.mean.copy(), "side_bg": (left_bg, right_bg),
                "motion_gray": cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (80, 30),
                                          interpolation=cv2.INTER_AREA)}


# ----------------------------------------------------------------------------- decisions
def floor_edge(prob, w=320, h=180):
    """Far-end cue from the floor/obstacle map: (share of image columns with floor in view, median row of the
    floor's far edge, 20-80 % spread of that row). At the finish end the carpet beyond the line is labelled
    obstacle, leaving a thin floor strip with a straight edge across most of the view; a box filling the view
    leaves floor in under half the columns. Measured on 18 real moments: far end 0.58-0.84, boxes <= 0.45."""
    ob = cv2.resize(np.asarray(prob, np.float32), (w, h)) > 0.5
    rows = []
    for c in range(8, w - 8, 8):
        fl = np.flatnonzero(~ob[: h - 20, c])
        rows.append(fl.min() if len(fl) else -1)
    rows = np.asarray(rows)
    have = rows >= 0
    if have.sum() < 3:
        return float(have.mean()), 0, 999
    r = rows[have]
    return float(have.mean()), int(np.median(r)), int(np.percentile(r, 80) - np.percentile(r, 20))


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
        self.plan_block = 0         # consecutive frames planner said "blocked"
        self.turn_plan_block = 0    # consecutive frames planner said "blocked" while turning forward
        self.ir_armed = False       # armed once car has been seen on white floor (IR=[0,0,0])
        self.ir_exit_streak = 0     # consecutive IR samples detecting the black exit tape
        self.check = None           # CHECK state: [(angle, [readings]), ...] and index
        self.cam_side = 1
        self.recover_check = False      # after a stall reverse, run a fresh sonar CHECK before turning
        self.skip_check_reverse = False # skip extra REVERSE after CHECK when room ahead is already clear
        self.hybrid = None              # hybrid.HybridArbiter: behaviour cloning + Dijkstra (set in main)
        self.decision = None            # its decision for the current frame (BC | Dijkstra | final columns)
        self.check_front_cm = None      # forward sonar reading when entering CHECK
        self.pinched_frames = 0         # consecutive pinched-but-open planner grace frames (capped)
        self.start_t = None         # sonar-guarded straight launch at start-up
        self.run_start_t = None     # timestamp of first control step (for IR start-tape grace)
        self.start_done = False
        self.start_logged = False
        self.prev_gray, self.prev_gray_t, self.stall_since = None, 0.0, None   # impact / stall check

    def _stall(self, vis, now):
        """True if the picture hasn't changed for --stall-s while driving (wheels stuck on / against
        something the camera and sonar missed) -> treat as blocked."""
        a = self.a
        g = vis.get("motion_gray")
        if self.state != "DRIVE" or a.dry_run or a.stall_s <= 0 or g is None:
            self.prev_gray, self.stall_since = None, None
            return None
        if self.prev_gray is None:
            self.prev_gray, self.prev_gray_t, self.stall_since = g, now, now
        elif now - self.prev_gray_t >= 0.25:
            diff = float(cv2.absdiff(g, self.prev_gray).mean())
            if diff >= a.stall_diff:
                self.prev_gray, self.prev_gray_t, self.stall_since = g, now, now
            elif now - self.stall_since >= a.stall_s:
                self.prev_gray, self.stall_since = None, None
                return "stall: picture frozen %.1fs while driving (diff %.1f)" % (a.stall_s, diff)
        return None

    def _launch(self, plan, near, now):
        """Start-up: wait (max 0.5 s) for a sonar reading, then drive straight for --start-straight-s
        unless something is close. Returns 'wait', 'straight' or None."""
        a = self.a
        if self.start_done or plan is None or a.start_straight_s <= 0 or a.dry_run or self.state != "DRIVE":
            return None
        if self.start_t is None:
            self.start_t = now
        if near is None and not self.start_logged and now - self.start_t < 0.5:
            return "wait"
        if (near is not None and near < max(65.0, a.clear_cm, a.stop_cm + 15.0)) or plan.blocked or plan.max_depth_cm < 75.0:
            self.start_done = True
            return None
        if not self.start_logged:
            self.start_logged, self.start_t = True, now
            log("start-up: straight launch %.1fs (sonar %s)" % (a.start_straight_s,
                                                               "--" if near is None else "%.0fcm" % near))
        if now - self.start_t >= a.start_straight_s:
            self.start_done = True
            return None
        return "straight"

    def _start_escape(self, now, why, cam_side, skip_reverse=False, front_cm=None):
        a = self.a
        self.cam_side = cam_side
        commit_max = getattr(a, "commit_max", 2)
        recent = (now - self.last_escape <= a.commit_s) and (self.commit_streak < commit_max)
        self.last_escape = now
        if recent:                  # keep turning the same way (stops left/right ping-pong, capped)
            self.commit_streak += 1
            if skip_reverse and (front_cm is None or front_cm >= a.stop_cm + 10.0):
                self.turn_plan_block = 0
                self.state, self.state_until = "TURN", now + a.turn_s
                log("blocked (%s), same side as last time (%d/%d) -> turn %s (room ahead, skip reverse)"
                    % (why, self.commit_streak, commit_max, "left" if self.side > 0 else "right"))
            else:
                self._go_reverse(now, "blocked (%s), same side as last time (%d/%d)"
                                 % (why, self.commit_streak, commit_max))
        elif self.can_look:         # stop and look left/right with the sonar first
            self.commit_streak = 0
            self.skip_check_reverse = bool(skip_reverse)
            self.check_front_cm = front_cm
            self.state, self.state_until = "CHECK", now + a.check_s
            self.check = [[a.check_angle, []], [-a.check_angle, []]]
            self.check_i = 0
            log("blocked (%s) -> sonar check left/right" % why)
        else:
            self.commit_streak = 0
            self.side = cam_side
            self._go_reverse(now, "blocked (%s)" % why)

    def _reverse(self, now, dur, why):
        """Stuck: stand still --stuck-wait-s (0.4 s) first, then REVERSE for dur s. Every time counts as
        'stuck' (automatic penalty: marks.csv kind 'stuck' when recording, see reward_scoring.py)."""
        if not getattr(self, "man_active", False):           # a new stuck -> new recovery manoeuvre
            self.n_stuck = getattr(self, "n_stuck", 0) + 1
            if getattr(self, "on_stuck", None) is not None:
                self.on_stuck(why)
            self.man_active, self.man_legs = True, 0
            self.man_h0 = getattr(self, "heading", None)
        else:
            self.n_stuck = getattr(self, "n_stuck", 0)
        wait = float(getattr(self.a, "stuck_wait_s", 0.4))
        if wait > 0:
            self.pending_rev = dur
            self.state, self.state_until = "WAIT", now + wait
        else:
            self.state, self.state_until = "REVERSE", now + dur

    def _go_reverse(self, now, msg):
        self._reverse(now, self.a.reverse_s, msg)
        log("%s -> STUCK #%d: wait %.1fs, reverse, then turn %s"
            % (msg, self.n_stuck, getattr(self.a, "stuck_wait_s", 0.4), "left" if self.side > 0 else "right"))

    def step(self, vis, sonar, now, ir=None):
        a = self.a
        free = vis["free"]
        nb = len(free)
        x = (np.arange(nb) + 0.5) / nb                        # band centres, 0 = left edge
        c0, c1 = int(nb * (0.5 - a.corridor / 2)), int(np.ceil(nb * (0.5 + a.corridor / 2)))
        centre = float(free[c0:c1].min())
        left, right = float(free[: nb // 2].mean()), float(free[nb // 2:].mean())
        self.bad_patch = self.bad_patch + 1 if not vis["patch_ok"] else 0
        plan = vis.get("plan")                                # Dijkstra's PlanResult
        nn = vis.get("nn")                                    # (p_right, p_straight, p_left, p_blocked)
        # behaviour cloning + Dijkstra (hybrid.py): Dijkstra 80 : BC 20 by default, Dijkstra alone on
        # open floor or when the blend's heading is not clear. Blocking/stopping stays with the planner.
        # lock mode: only lock while driving forward; reversing / checking ends a lock
        mp_ = getattr(self.hybrid, "mppi", None) if self.hybrid is not None else None
        if mp_ is not None:                  # sonar as MPPI's hard barrier (forward reading, cm from the bumper)
            s_cm, s_ang = sonar if sonar else (None, None)
            mp_.sonar_cm = s_cm if (s_cm is not None and s_ang is not None and abs(s_ang) <= 15) else None
        self.decision = (self.hybrid.decide(nn, plan, may_lock=self.state == "DRIVE")
                         if (self.hybrid is not None and nn is not None and plan is not None) else None)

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
        cm, ang = sonar if sonar else (None, None)
        # a forward-ish reading close enough to matter (servo within +-35 deg)
        near = cm if (cm is not None and ang is not None and abs(ang) <= 35) else None
        # sonar pointing (nearly) straight ahead AND getting an echo from far away = path is clear.
        # No echo is NOT trusted as clear (soft/angled objects give no echo).
        sonar_clear = cm is not None and ang is not None and abs(ang) <= 15 and cm > a.clear_cm

        if self.run_start_t is None:
            self.run_start_t = now
        if getattr(a, "ir_exit_stop", False) and ir is not None and len(ir) >= 3:
            ir_sum = sum(1 for b in ir[:3] if b)
            if not self.ir_armed:
                if ir_sum == 0:
                    self.ir_armed = True
                    self.ir_exit_streak = 0
            elif (self.state == "REVERSE" or (now - self.run_start_t < getattr(a, "ir_exit_grace_s", 2.0))
                  or (near is not None and near < a.stop_cm + 5.0)):
                # Not while reversing, in the first seconds (start tape), or with an obstacle close ahead
                # on the sonar (grazing a card with black printed borders once stopped a run early).
                # Removed (they hid the real line): "floor patch in front of the bumper does not look like
                # floor" - black tape always makes it look so - and "planner blocked" - the exit can be
                # next to a wall. Any forward state counts now, not only DRIVE.
                self.ir_exit_streak = 0
            else:
                if ir_sum >= getattr(a, "ir_exit_count", 2):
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

        # Reinforcement-learning driver (rl_driver.py, trained in MuJoCo): it drives, forward and reverse;
        # the IR finish above, the sonar veto inside RLDriver.step and the Pico's 15 cm guard stay on top.
        RECOVERY = ("CHECK", "WAIT", "REVERSE", "TURN", "SETTLE", "BACKOFF", "INSPECT")
        # Finish approach: at the far end the camera sees the grey carpet beyond the black line (labelled
        # obstacle) and an over-exposed wall, so the map says "blocked" while the sonar has metres of room.
        # Far from GO, map blocked, sonar echo far away -> creep straight ahead to let the IR find the line.
        if getattr(self, "rl", None) is not None and plan is not None and self.state == "PROBE":
            if near is not None and near < getattr(a, "probe_abort_cm", 35.0):
                self.state, self.probe_next_t = "RL", now + getattr(a, "probe_gap_s", 4.0)
                log("finish approach aborted: sonar %.0f cm" % near)
            elif now >= self.state_until:
                self.state, self.probe_next_t = "RL", now + getattr(a, "probe_gap_s", 4.0)
                log("finish approach: no line after %.1f s -> back to RL" % getattr(a, "probe_s", 1.5))
            else:
                return a.speed, 0, 0, {"centre": centre, "left": left, "right": right, "state": "PROBE",
                                       "why": "finish approach: map blocked, sonar %s cm" % ("--" if near is None else "%.0f" % near),
                                       "src": None, "nn": nn, "plan": plan, "ir": ir, "nav": getattr(self, "nav", None)}
        nav_ = getattr(self, "nav", None)
        edge = vis.get("floor_edge") if isinstance(vis, dict) else None
        edge_ok = (edge is not None and edge[0] >= getattr(a, "probe_edge_cov", 0.55)
                   and edge[1] >= 120 and edge[2] <= getattr(a, "probe_edge_spread", 15))
        go_ok = (nav_ is None or getattr(a, "probe_min_go_cm", 0.0) <= 0
                 or math.hypot(nav_.x, nav_.y) >= a.probe_min_go_cm)
        s_cm_, s_ang_ = sonar if sonar else (None, None)
        ahead = s_cm_ if (s_cm_ is not None and s_ang_ is not None and abs(s_ang_) <= 10) else None
        if (getattr(self, "rl", None) is not None and plan is not None
                and self.state in ("RL", "WAIT", "CHECK", "SETTLE")
                and getattr(a, "probe_s", 1.5) > 0 and plan.blocked and edge_ok and go_ok
                and ahead is not None and ahead >= getattr(a, "probe_sonar_cm", 120.0)
                and now >= getattr(self, "probe_next_t", 0.0)):
            self.state, self.state_until = "PROBE", now + getattr(a, "probe_s", 1.5)
            self.rl_stall_t0 = None
            self.n_probe = getattr(self, "n_probe", 0) + 1
            if self.rl.delta:
                self.rl.steer_cmd = 0.0
            self.side = 0
            log("finish approach #%d: map blocked by a straight far edge (floor in %.0f%% of columns), sonar %.0f cm "
                "-> straight ahead %.1f s" % (self.n_probe, 100 * edge[0], ahead, getattr(a, "probe_s", 1.5)))
            return a.speed, 0, 0, {"centre": centre, "left": left, "right": right, "state": "PROBE",
                                   "why": "finish approach", "src": None, "nn": nn, "plan": plan, "ir": ir, "nav": nav_}
        if getattr(self, "rl", None) is not None and plan is not None and self.state in RECOVERY:
            self.rl_stall_t0 = None              # a rules recovery is running (below); RL resumes after it
        elif getattr(self, "rl", None) is not None and plan is not None:
            if self.state != "RL":               # back from a recovery: start the policy from straight wheels
                self.rl_stall_t0 = None
                if self.rl.delta:
                    self.rl.steer_cmd = 0.0
            v, steer, ai, why = self.rl.step(plan, near, getattr(self, "nav", None), now, stop_cm=a.stop_cm)
            mp = getattr(self, "rl_mppi", None)
            if mp is not None and v > 0:
                # MPPI-RL hybrid: RL decides go/stop/reverse and proposes the steering; MPPI turns the proposal
                # into a drivable, map- and sonar-checked arc (RL steering = MPPI's main sampling centre)
                mp.sonar_cm = near
                ref, extra, bc_txt = float(steer), None, ""
                if nn is not None and getattr(a, "bc_weight", 0.0) > 0:
                    # behaviour cloning in the loop: BC's steering (from your driving) and RL's proposal are blended
                    # into MPPI's reference, and MPPI samples around both of them as well as Dijkstra's
                    from hybrid import bc_steer, calibrate
                    T = getattr(self.hybrid, "temperature", 1.0) if self.hybrid is not None else 1.0
                    bc = float(bc_steer(*calibrate(nn[0], nn[1], nn[2], T)))
                    w_bc = float(a.bc_weight)
                    ref = (1.0 - w_bc) * float(steer) + w_bc * bc
                    extra = (bc,)
                    bc_txt = " BC %+.0f ref %+.0f" % (bc, ref)
                    self.last_bc_deg = bc
                st_m, _cells, info = mp.solve(plan, ref, float(plan.steer_deg), extra=extra)
                if not info["collides"]:
                    why += " | MPPI %+.0f (RL %+d%s)" % (st_m, steer, bc_txt)
                    steer = int(round(st_m))
                elif getattr(plan, "goal_type", "") != "blocked":
                    why += " | MPPI unsafe -> Dijkstra %+.0f" % plan.steer_deg
                    steer = int(round(plan.steer_deg))
                else:
                    why += " | no safe arc: stop"
                    v = 0
                if self.rl.delta:                 # keep the policy's steering state = what was executed
                    self.rl.steer_cmd = float(np.clip(steer, -self.rl.steer_max, self.rl.steer_max))
            # Stall breaker: standing still never changes what the policy sees, so a "stop" (chosen, sonar-vetoed
            # or "no safe arc") can last forever. After --rl-stall-s without moving, hand over to the rules
            # recovery (stuck penalty, sonar check left/right, reverse, turn until a way out) and resume after it.
            if v == 0:
                if getattr(self, "rl_stall_t0", None) is None:
                    self.rl_stall_t0 = now
                elif now - self.rl_stall_t0 >= getattr(a, "rl_stall_s", 1.0):
                    self.rl_stall_t0 = None
                    cam_side = plan.escape_side if plan is not None else 1
                    self._start_escape(now, "RL stalled %.1f s (%s)" % (getattr(a, "rl_stall_s", 1.0), why),
                                       cam_side, front_cm=near)
                    self.n_rl_stall = getattr(self, "n_rl_stall", 0) + 1
                    return 0, 0, 0, {"centre": centre, "left": left, "right": right, "state": self.state,
                                     "why": "RL stalled -> rules recovery", "src": None, "nn": nn, "plan": plan,
                                     "ir": ir, "nav": getattr(self, "nav", None)}
            else:
                self.rl_stall_t0 = None
            self.state = "RL"
            q = self.rl.last_q
            return v, steer, 0, {"centre": centre, "left": left, "right": right, "state": "RL", "why": why,
                                 "src": "RL %s  Q=%s" % (self.rl.actions[ai],
                                                         "" if q is None else " ".join("%.1f" % x for x in q)),
                                 "nn": nn, "plan": plan, "ir": ir, "hybrid": self.decision,
                                 "planner": self.hybrid.planner if self.hybrid is not None else None,
                                 "nav": getattr(self, "nav", None)}

        if nn is not None:
            p_r, p_s, p_l, p_b = nn
            if a.right_bias:              # move probability from "left" to "right" (negative = other way)
                rb = a.right_bias
                p_r, p_l = max(0.0, p_r + rb), max(0.0, p_l - rb)
                tot = p_r + p_s + p_l
                p_r, p_s, p_l = p_r / tot, p_s / tot, p_l / tot
            floor_centre = centre
            centre, left, right = 1.0 - p_b, p_l, p_r         # shown as "C/L/R" in log + overlay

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

        why = None
        stall_why = self._stall(vis, now)
        launch = self._launch(plan, near, now) if stall_why is None else None
        if stall_why:
            why = stall_why
        elif launch:
            self.plan_block = 0
        elif near is not None and near < a.stop_cm:
            why = "sonar %.0fcm at %+d deg" % (near, ang)
            if centre > a.slow_free:
                why += ", camera thought it was free"
        elif plan is not None:
            # Brief grace when the grid is momentarily pinched while live floor/sonar still show open space
            # Never treat a near-zero depth block (<= 15 cm) as open unless straight sonar confirms clear
            patch_clear = vis["patch_ok"] or vis["patch_dev"] < 1.5
            pinched_cand = (plan.blocked
                            and patch_clear
                            and (sonar_clear or plan.max_depth_cm > 15.0)
                            and ((sonar_clear and (side_bg >= 0.25 or centre >= 0.35))
                                 or (near is None and side_bg >= 0.35 and centre >= 0.35)))
            self.pinched_frames = (self.pinched_frames + 1) if pinched_cand else 0
            pinched_but_open = pinched_cand and self.pinched_frames <= 12
            self.plan_block = (self.plan_block + 1) if (plan.blocked and not pinched_but_open) else 0
            close_need = getattr(a, "planner_close_block_frames", 2)
            need_frames = close_need if plan.max_depth_cm <= 25.0 else getattr(a, "planner_block_frames", 6)
            if self.plan_block >= need_frames:
                why = "%s blocked (depth %.0fcm)" % (_pname(plan), plan.max_depth_cm)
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
            if vis.get("v5_ms") is not None and abs(left_bg - right_bg) >= 0.04:
                cam_side = 1 if left_bg > right_bg + a.right_bias else -1
            elif plan is not None:
                cam_side = plan.escape_side
            else:
                rb = a.right_bias if nn is None else 0.0          # (network values are already biased)
                cam_side = 1 if left > right + rb else -1
            if stall_why:
                # Stalled / caught -> reverse STRAIGHT back first, then run a fresh sonar CHECK
                self.prev_gray, self.stall_since = None, None
                self.commit_streak = 0
                self.cam_side = cam_side
                self.side = cam_side
                self.recover_check = bool(self.can_look)
                self._reverse(now, max(a.reverse_s, 0.85), why)
                log("%s -> STUCK #%d: wait %.1fs, reverse straight back!" % (why, self.n_stuck, getattr(a, "stuck_wait_s", 0.4)))
            elif (inspect_cm > 0 and near is not None and near < inspect_cm
                    and side_bg < inspect_min_bg and self.backoff_count < backoff_max):
                self.backoff_count += 1
                self.state, self.state_until = "BACKOFF", now + backoff_s
                log("close obstacle (%s), side space too small (L%.0f%% R%.0f%% < %.0f%%) -> backoff (%d/%d)"
                    % (why, 100 * left_bg, 100 * right_bg, 100 * inspect_min_bg, self.backoff_count, backoff_max))
            else:
                self._start_escape(now, why, cam_side,
                                   skip_reverse=(near is not None and near >= a.clear_cm
                                                 and (plan is None or not plan.blocked)),
                                   front_cm=near)
        elif (self.state == "DRIVE" and inspect_cm > 0 and near is not None and near < inspect_cm
              and (now - self.last_inspect_clear > 1.5) and side_bg < inspect_min_bg
              and (plan is None or plan.blocked or near < a.stop_cm + 2.0)):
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
            # Record ONLY real echoes: angled obstacles return None (never hallucinate 300 cm!)
            if sonar is not None and ang == ca and cm is not None:
                readings.append(float(cm))
            if now >= self.state_until:
                if self.check_i == 0:
                    self.check_i, self.state_until = 1, now + a.check_s
                else:
                    dl = float(np.median(self.check[0][1])) if self.check[0][1] else None
                    dr = float(np.median(self.check[1][1])) if self.check[1][1] else None
                    dr_adj = (dr + a.right_bias * 100.0) if dr is not None else None
                    if dl is not None and dr_adj is not None and abs(dl - dr_adj) >= a.check_diff_cm:
                        self.side, how = (1 if dl > dr_adj else -1), "sonar"
                    elif dl is not None and dl < 25.0 and dr is None:
                        self.side, how = -1, "sonar-left-blocked"
                    elif dr is not None and dr < 25.0 and dl is None:
                        self.side, how = 1, "sonar-right-blocked"
                    else:
                        self.side, how = self.cam_side, "camera"
                    # navigator: when both sides have room, turn back towards the course / away from the
                    # trail instead (stops the back-off-and-turn loop at the arena's boundary walls)
                    nav = getattr(self, "nav", None)
                    pref = nav.trail_side() if nav is not None else 0
                    roomy = lambda d_: d_ is None or d_ >= a.stop_cm + 15.0
                    if how != "sonar":                      # longer open view: deeper echo by > 5 cm
                        dlv = 150.0 if dl is None else dl
                        drv = 150.0 if dr is None else dr
                        if abs(dlv - drv) > 5.0:
                            self.side, how = (1 if dlv > drv else -1), "longer view"
                        elif pref != 0 and roomy(dl) and roomy(dr):
                            self.side, how = pref, "trail"
                    chosen_d = dl if self.side > 0 else dr
                    front_ok = (plan is None or not plan.blocked) and (
                        self.skip_check_reverse or (
                            self.check_front_cm is not None and self.check_front_cm >= a.stop_cm + 15.0
                        )
                    )
                    side_ok = (chosen_d is None) or (chosen_d >= a.stop_cm + 15.0)
                    self.skip_check_reverse = False
                    self.check_front_cm = None
                    dl_s = "--" if dl is None else "%d" % round(dl)
                    dr_s = "--" if dr is None else "%d" % round(dr)
                    if front_ok and side_ok:
                        self.turn_plan_block = 0
                        if not getattr(self, "man_active", False):   # turn (no reverse) is a recovery too
                            self.man_active, self.man_legs = True, 0
                            self.man_h0 = getattr(self, "heading", None)
                        self.state, self.state_until = "TURN", now + a.turn_s
                        log("sonar left %s / right %s cm, chose by %s -> turn %s (room ahead, skip reverse)"
                            % (dl_s, dr_s, how, "left" if self.side > 0 else "right"))
                    else:
                        self._go_reverse(now, "sonar left %s / right %s cm, chose by %s"
                                         % (dl_s, dr_s, how))
        elif self.state == "WAIT" and now >= self.state_until:          # stuck pause over -> reverse
            self.state, self.state_until = "REVERSE", now + getattr(self, "pending_rev", a.reverse_s)
        elif self.state == "REVERSE" and now >= self.state_until:
            if self.recover_check and self.can_look:
                self.recover_check = False
                self.skip_check_reverse = True
                self.check_front_cm = near
                self.state, self.state_until = "CHECK", now + a.check_s
                self.check = [[a.check_angle, []], [-a.check_angle, []]]
                self.check_i = 0
                log("backed off obstacle -> sonar check left/right")
            else:
                self.recover_check = False
                self.turn_plan_block = 0
                self.state, self.state_until = "TURN", now + a.turn_s
        elif self.state == "TURN":
            turn_v5_blk = (plan is not None and plan.blocked and plan.max_depth_cm <= 25.0 and not sonar_clear)
            self.turn_plan_block = (self.turn_plan_block + 1) if turn_v5_blk else 0
            turn_need = getattr(a, "planner_close_block_frames", 2)
            turn_why = None
            if near is not None and near < a.stop_cm:
                turn_why = "still blocked while turning (sonar %.0fcm)" % near
            elif self.turn_plan_block >= turn_need:
                turn_why = "still blocked while turning (%s d=%.0fcm)" % (_pname(plan), plan.max_depth_cm)
            man = getattr(self, "man_active", False)
            h, h0 = getattr(self, "heading", None), getattr(self, "man_h0", None)
            turned = abs(h - h0) if (h is not None and h0 is not None) else None
            way_out = (plan is not None and not plan.blocked and plan.max_depth_cm >= a.way_out_cm
                       and (near is None or near >= a.stop_cm + 15.0))
            if turn_why is not None and man and self.man_legs < a.recover_legs:
                # still facing the wall: another reverse + turn leg of the same manoeuvre, same side,
                # no new sonar check / penalty (a 3-point turn until the car points somewhere open)
                self.turn_plan_block = 0
                self.man_legs += 1
                self.recover_check = False
                self._reverse(now, self.a.reverse_s, turn_why)
                log("%s -> recovery leg %d/%d (turned %s deg so far): reverse, turn %s again"
                    % (turn_why, self.man_legs, a.recover_legs, "?" if turned is None else "%.0f" % turned,
                       "left" if self.side > 0 else "right"))
            elif turn_why is not None:      # abort forward TURN immediately on close sonar or planner block
                self.turn_plan_block = 0
                self.man_active = False
                commit_max = getattr(a, "commit_max", 2)
                if self.commit_streak >= commit_max:
                    cam_side = plan.escape_side if plan is not None else (1 if left > right + a.right_bias else -1)
                    self._start_escape(now, turn_why, cam_side)
                else:
                    self.commit_streak += 1
                    self._go_reverse(now, "%s (%d/%d)" % (turn_why, self.commit_streak, commit_max))
            elif man and not (way_out or (turned is not None and turned >= a.recover_turn_deg)) \
                    and now < self.state_until + a.recover_turn_max_s:
                pass                        # keep turning: no way out yet and not turned enough
            elif now >= self.state_until or (man and way_out and now >= self.state_until - a.turn_s / 2):
                if man:
                    log("recovery done: %s after %d legs, turned %s deg"
                        % ("way out (%.0f cm clear)" % plan.max_depth_cm if way_out else "turned enough / time",
                           self.man_legs, "?" if turned is None else "%.0f" % turned))
                self.man_active = False
                self.turn_plan_block = 0
                settle_s = getattr(a, "turn_settle_s", 0.35)
                if settle_s > 0:
                    self.state, self.state_until = "SETTLE", now + settle_s
                else:
                    self.steer_f = 0.0
                    self.state = "DRIVE"
        elif self.state == "SETTLE":
            if now >= self.state_until:
                settle_why = None
                if near is not None and near < a.stop_cm:
                    settle_why = "blocked after turn (sonar %.0fcm)" % near
                elif plan is not None and plan.blocked and plan.max_depth_cm <= 25.0 and not sonar_clear:
                    settle_why = "blocked after turn (%s d=%.0fcm)" % (_pname(plan), plan.max_depth_cm)
                if settle_why is not None:
                    cam_side = plan.escape_side if plan is not None else (1 if left > right + a.right_bias else -1)
                    self._start_escape(now, settle_why, cam_side, front_cm=near)
                else:
                    self.steer_f = 0.0
                    self.plan_block = 0
                    self.state = "DRIVE"

        rev_v = max(a.min_speed, a.reverse_speed)
        if launch == "wait":
            v, steer, look = 0, 0, 0
        elif launch == "straight":
            v, steer, look = a.min_speed, 0, 0
        elif self.state in ("INSPECT", "SETTLE", "WAIT"):
            v, steer, look = 0, 0, 0
        elif self.state == "BACKOFF":
            v, steer, look = -rev_v, 0, 0
        elif self.state == "CHECK":
            v, steer, look = 0, 0, self.check[self.check_i][0]
        elif self.state == "REVERSE":     # 3-point turn swings nose away (straight back on stall recovery)
            rev_steer = 0 if self.recover_check else -int(round(self.side * a.reverse_steer))
            v, steer, look = -rev_v, rev_steer, 0
        elif self.state == "TURN":        # sonar looks where the nose is going (cap steering to avoid full-lock stall)
            turn_max = min(STEER_LIMIT, int(getattr(a, "turn_steer_max", 28)))
            v, steer, look = a.min_speed, self.side * turn_max, self.side * a.look_max
        elif plan is not None:
            # Receding-horizon Dijkstra + Pure Pursuit (brief corridor steer if momentarily pinched)
            drive_max = float(min(STEER_LIMIT, int(getattr(a, "drive_steer_max", 26))))
            if plan.blocked:
                half = max(1, int(nb * a.corridor / 2))
                padded = np.pad(free, half, mode="edge")
                wide = np.array([padded[i:i + 2 * half + 1].min() for i in range(nb)])
                score = wide - a.centre_bias * np.abs(x - 0.5) + a.right_bias * (x > 0.5)
                tx = float(x[int(np.argmax(score))])
                target = float(np.clip((0.5 - tx) * 2.0 * a.steer_gain, -1.0, 1.0) * drive_max)
                if abs(target) < 8.0:
                    target = plan.escape_side * min(22.0, drive_max)
            else:
                d = self.decision
                planned = d.steer if (d is not None and d.source != "blocked") else plan.steer_deg
                target = float(np.clip(planned, -drive_max, drive_max))
            self.steer_f += a.steer_smooth * (target - self.steer_f)
            steer = int(round(np.clip(self.steer_f, -drive_max, drive_max)))
            if plan.blocked and self.plan_block > 0:
                # Brake immediately while confirming a planner block instead of rolling forward into it
                v = 0
            else:
                k = 1.0 - 0.30 * abs(steer) / max(1.0, drive_max)
                k = min(k, 0.2 if plan.blocked else float(np.clip((plan.path_clearance_cm - 2.0) / 20.0, 0.25, 1.0)))
                if near is not None:
                    k = min(k, float(np.clip((near - a.stop_cm) / max(1, a.slow_cm - a.stop_cm), 0.0, 1.0)))
                v = int(round(a.min_speed + (a.speed - a.min_speed) * k))
            # Keep sonar steady at 0 deg during DRIVE so servo moves don't trigger 0.2s settle dropouts
            # (CHECK still sweeps +-45 deg left/right, and TURN still aims into the turn)
            look = 0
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
            # Keep sonar steady at 0 deg during DRIVE so servo moves don't trigger 0.2s settle dropouts
            # (CHECK still sweeps +-45 deg left/right, and TURN still aims into the turn)
            look = 0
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
            # Keep sonar steady at 0 deg during DRIVE so servo moves don't trigger 0.2s settle dropouts
            # (CHECK still sweeps +-45 deg left/right, and TURN still aims into the turn)
            look = 0
        if self.state == "DRIVE" and abs(steer) < a.steer_deadband:   # tiny corrections -> straight
            steer = 0
            look = 0 if self.can_look else look
        if self.state != "DRIVE":
            self.steer_f = float(steer)
        if a.turn_boost > 0 and v != 0 and abs(steer) >= 20:     # sharp turns scrub: add power
            mag = max(abs(v), a.min_speed + a.turn_boost)
            v = mag if v > 0 else -mag
        if not self.can_look:
            look = 0
        src = None
        if self.decision is not None:
            src = "%s | %s" % (self.decision.columns(), self.hybrid.summary())   # BC | Dijkstra | final
        elif plan is not None:
            src = "%s %s %.1fms d=%.0fcm" % (_pname(plan), plan.goal_type, plan.latency_ms, plan.max_depth_cm)
        elif nn is not None:
            src = "net L%.2f S%.2f R%.2f blk%.2f" % (nn[2], nn[1], nn[0], nn[3])
        return v, steer, look, {"centre": centre, "left": left, "right": right,
                                "state": self.state, "why": why,
                                "src": src, "nn": nn, "plan": plan, "ir": ir, "hybrid": self.decision,
                                "planner": self.hybrid.planner if self.hybrid is not None else None,
                                "nav": getattr(self, "nav", None),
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
    plan = info.get("plan")
    if vis.get("seg_view") is not None:
        # Dijkstra mode (v5 or seg_final): show the whole raw view with CNN overlay, safety box & path
        img = vis["seg_view"].copy()
        h, w = img.shape[:2]
        if info.get("hybrid") is not None and info.get("planner") is not None:
            from hybrid import draw_bc_path, draw_decision
            draw_bc_path(img, info["planner"], info["hybrid"])     # BC's predicted path: blue, red after a hit
            if info["hybrid"].source == "MPPI":
                draw_decision(img, info["planner"], info["hybrid"])  # MPPI's optimised path: green
    else:
        img = frame.copy()
        h, w = img.shape[:2]
        y0, obst = vis["y0"], vis["obst"]
        roi = img[y0:]
        tint = np.zeros_like(roi)
        tint[obst == 0] = (0, 160, 0)
        tint[obst == 1] = (0, 0, 200)
        img[y0:] = cv2.addWeighted(roi, 0.6, tint, 0.4, 0)
        if plan is not None:
            from planner_common import draw_plan_on_frame
            draw_plan_on_frame(img, plan, y0)
        else:
            rh = h - y0
            pts = [(int((i + 0.5) * w / len(vis["free"])), int(h - f * rh)) for i, f in enumerate(vis["free"])]
            cv2.polylines(img, [np.array(pts, np.int32)], False, (0, 255, 255), 2)
        cv2.line(img, (0, y0), (w, y0), (255, 255, 255), 1)
        py0, px0, px1 = vis["patch"]
        cv2.rectangle(img, (px0, y0 + py0), (px1, h - 2), (255, 255, 0) if vis["patch_ok"] else (0, 0, 255), 1)

    # Upscale 2x before drawing HUD text & planner radar so :8080 renders at crisp 1:1 native resolution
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
    if info.get("hybrid") is not None:
        line2 = info["hybrid"].columns()          # BC <dir> | Dijkstra <dir> | final <dir> (who steered)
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
    if nn_val is not None:
        cnn_txt = "CNN Blocked: %.0f%%" % (100 * nn_val[3])
    elif vis.get("v5_ms") is not None:
        cnn_txt = "CNN: v5 (%.1f ms)" % vis["v5_ms"]
    elif vis.get("seg_view") is not None:
        cnn_txt = "CNN: seg"
    else:
        cnn_txt = "CNN: Off"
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
        from planner_common import render_grid_overlay
        cpx = 10 if img.shape[0] >= 440 else (8 if scale > 1 else 5)
        extra = None
        if info.get("hybrid") is not None:
            from hybrid import bc_path_segments, BC_PATH_COL, BC_HIT_COL
            extra = list(zip(bc_path_segments(info["hybrid"]), (BC_PATH_COL, BC_HIT_COL)))
            if info["hybrid"].source == "MPPI":
                extra.append((info["hybrid"].path, (0, 220, 0)))
        trail = None
        if info.get("nav") is not None and info.get("planner") is not None:
            trail = [(info["nav"].trail_cells(info["planner"]), (150, 110, 60))]      # visited floor: grey-blue
        grid_panel = render_grid_overlay(plan, target_height=img.shape[0], cell_px=cpx, ir=info.get("ir"),
                                         active_steer=steer, extra_paths=extra, extra_cells=trail)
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
    g.add_argument("--record", default=None, metavar="DIR",
                   help="self-learning runs: record every frame the car drives (whole raw view, same session format "
                        "as car_drive_collect.py) plus decisions.csv (BC / Dijkstra / final / who steered) into "
                        "DIR/session_<time>; press V (good move) or X (bad move) on the :8080 page to mark the "
                        "last 2 s for reward-weighted retraining (reward_scoring.py + train.py --reward)")
    g.add_argument("--wait-go", action="store_true",
                   help="open :8080 live view in STANDBY (motors off) until GO is clicked or /api/go is called")
    g.add_argument("--dry-run-steer", action=argparse.BooleanOptionalAction, default=False,
                   help="also move the steering servo during --dry-run (default off for quiet inspection)")
    g.add_argument("--mock", action="store_true", help="fake Pico + fake camera")
    g.add_argument("--port", type=int, default=8080, help="debug web view port (0 = off)")
    g.add_argument("--hz", type=float, default=15, help="control loop rate")
    g.add_argument("--ping-hz", type=float, default=15,
                   help="sonar pings per second (each reply also carries the IR sensors, so this is the IR rate)")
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
    g.add_argument("--speed", type=int, default=30, help="cruise speed when the way is clear (30%% power)")
    g.add_argument("--min-speed", type=int, default=30, help="slowest speed that still moves the car")
    g.add_argument("--reverse-speed", type=int, default=30, help="speed while reversing / backing off")
    g.add_argument("--rl-no-idle-cm", type=float, default=30.0,
                   help="RL driver: the policy may only choose 'stop' with the sonar under this (cm) or the map blocked (0 = off)")
    g.add_argument("--away-weight", type=float, default=4.0,
                   help="rl-mppi: MPPI reward per 5 cm that a plan ends farther from the GO position (0 = off)")
    g.add_argument("--rl-no-reverse-cm", type=float, default=30.0,
                   help="RL driver: the policy may only reverse with the sonar under this (cm) or the map blocked (0 = off)")
    g.add_argument("--probe-s", type=float, default=1.5,
                   help="RL driver finish approach: drive straight this long when the map is blocked but the sonar "
                        "is clear far ahead near the far end (0 = off)")
    g.add_argument("--probe-sonar-cm", type=float, default=120.0, help="finish approach: sonar echo at least this far")
    g.add_argument("--probe-min-go-cm", type=float, default=0.0,
                   help="finish approach: also require this far from GO by dead reckoning (0 = off; the estimate "
                        "undercounts, so the floor-edge cue is used instead)")
    g.add_argument("--probe-edge-cov", type=float, default=0.55,
                   help="finish approach: floor in at least this share of image columns (far end 0.58-0.84, boxes <= 0.45)")
    g.add_argument("--probe-edge-spread", type=float, default=15.0,
                   help="finish approach: the floor's far edge must be this straight (pixel spread, 320x180)")
    g.add_argument("--probe-abort-cm", type=float, default=35.0, help="finish approach: stop it if the sonar drops below")
    g.add_argument("--probe-gap-s", type=float, default=4.0, help="finish approach: wait at least this long between tries")
    g.add_argument("--bc-weight", type=float, default=0.5,
                   help="--driver rl-mppi with --model <BC model.onnx>: share of the behaviour-cloning steering in "
                        "MPPI's reference (0 = RL only, 1 = BC only); MPPI also samples around BC's own angle")
    g.add_argument("--rl-stall-s", type=float, default=1.0,
                   help="RL driver: standing still this long hands over to the rules recovery (check, reverse, turn)")
    g.add_argument("--driver", choices=("rules", "rl", "rl-mppi"), default="rules",
                   help="rl = the reinforcement-learning policy (rl_driver.py, trained in MuJoCo) drives; rl-mppi = "
                        "RL decides and proposes the steering, MPPI refines it into a safe drivable arc (Dijkstra "
                        "if none); both need --planner dijkstra, --seg-model and the camera heading")
    g.add_argument("--rl-policy", default="models/rl_policy/policy.npz", help="--driver rl: policy weights")
    g.add_argument("--rl-human", choices=("all", "none"), default="all",
                   help="--driver rl: which obstacles count as human pictures (widest clearance). 'all' = every "
                        "obstacle (safe default without a person detector)")
    g.add_argument("--way-out-cm", type=float, default=80.0,
                   help="recovery turn ends once the camera map shows this much clear floor ahead")
    g.add_argument("--recover-turn-deg", type=float, default=90.0,
                   help="... or once the car has turned this far since it got stuck (camera heading)")
    g.add_argument("--recover-legs", type=int, default=4,
                   help="max extra reverse+turn legs in one recovery before a fresh sonar check / side switch")
    g.add_argument("--recover-turn-max-s", type=float, default=3.0,
                   help="max seconds a recovery turn may run past --turn-s while looking for a way out")
    g.add_argument("--stuck-wait-s", type=float, default=0.4,
                   help="when stuck, stand still this long before reversing (each time is logged as a "
                        "'stuck' penalty when recording)")
    g.add_argument("--turn-boost", type=int, default=6,
                   help="extra motor %% over --min-speed during sharp turns (|steer|>=25) so full lock never stalls")
    g.add_argument("--start-straight-s", type=float, default=0.5,
                   help="planner mode: drive straight this long at start-up (sonar-guarded; 0 = off)")
    g.add_argument("--stall-s", type=float, default=1.2,
                   help="picture frozen this long while driving = stuck -> escape (0 = off)")
    g.add_argument("--stall-diff", type=float, default=2.5, help="mean grey change that counts as moving")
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
    g.add_argument("--stop-cm", type=float, default=10.0, help="sonar: blocked closer than this (from front bumper)")
    g.add_argument("--slow-cm", type=float, default=25.0, help="sonar: start slowing down below this")
    g.add_argument("--centre-bias", type=float, default=0.3)
    g.add_argument("--steer-gain", type=float, default=1.5)
    g.add_argument("--steer-smooth", type=float, default=0.4)
    g.add_argument("--steer-deadband", type=float, default=4, help="steering smaller than this (deg) = straight")
    g.add_argument("--drive-steer-max", type=int, default=26,
                   help="max steering angle in DRIVE (deg; keeps wheels out of full-lock scrub stall)")
    g.add_argument("--turn-steer-max", type=int, default=22,
                   help="max steering angle during TURN recovery (deg; gentler turnaround)")
    g.add_argument("--right-bias", type=float, default=0.0,
                   help="prefer turning right: 0.1 = mild, 0.2 = strong (negative = prefer left)")
    g.add_argument("--straight-bias", type=float, default=0.15,
                   help="network: a turn must beat P(straight) by this much, else go straight")
    g.add_argument("--reverse-steer", type=float, default=20,
                   help="steering while reversing out (0 = straight back, 35 = full 3-point turn)")
    g.add_argument("--reverse-s", type=float, default=0.75)
    g.add_argument("--turn-s", type=float, default=0.7)
    g.add_argument("--commit-s", type=float, default=8.0)
    g.add_argument("--commit-max", type=int, default=2,
                   help="max consecutive same-side escapes before forcing a fresh left/right re-check")
    g = ap.add_argument_group("active close-obstacle inspection (backup-for-FOV)")
    g.add_argument("--inspect-cm", type=float, default=0.0,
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
    g.add_argument("--check-diff-cm", type=float, default=10,
                   help="left/right sonar difference needed to override the camera's choice")
    g.add_argument("--settle-s", type=float, default=0.2, help="ignore pings this soon after a servo move")
    g.add_argument("--sonar-offset-cm", type=float, default=5.5,
                   help="measured distance from ultrasonic sonar face to front bumper (cm)")
    g = ap.add_argument_group("Dijkstra path planner (--planner dijkstra, the default)")
    g.add_argument("--bc-path-wheelbase-cm", type=float, default=45.0,
                   help="effective wheelbase for drawing BC's predicted path (measured: the car turns ~3x wider "
                        "than its 15 cm geometric wheelbase gives, the wheels scrub)")
    g.add_argument("--no-navigator", action="store_true",
                   help="turn off the trail + course memory (navigator.py; needs the camera heading)")
    g.add_argument("--trail-weight", type=float, default=1.5,
                   help="--fusion mppi: cost per step on floor the car drove over recently (navigator.py)")
    g.add_argument("--lock-min-cm", type=float, default=45.0,
                   help="--fusion lock: shortest Dijkstra path (cm along the path) that is locked")
    g.add_argument("--lock-s", type=float, default=1.8, help="--fusion lock: a lock is let go after this long")
    g.add_argument("--lock-turn-deg", type=float, default=60.0,
                   help="--fusion lock: ... or once the car has turned this much since locking (camera heading)")
    g.add_argument("--fusion", choices=("gate", "check", "blend", "lock", "mppi"), default="gate",
                   help="behaviour cloning + Dijkstra (--planner dijkstra + --model <BC model.onnx>): check = BC decides; if Dijkstra finds BC's direction safe (reachable floor that way and BC's heading clear) BC steers, otherwise Dijkstra's own path takes over (fallback); blend = "
                        "Dijkstra --dijkstra-weight : BC the rest, Dijkstra alone on open floor or when the blended "
                        "heading is not clear; gate = BC picks the direction, Dijkstra vetoes; lock = BC picks which "
                        "Dijkstra path (>= --lock-min-cm) to lock and the car follows it until it is gone, "
                        "--lock-s passed or the car turned --lock-turn-deg; mppi = MPPI optimises the steering around BC's "
                        "predicted path on Dijkstra's map (mppi.py) (hybrid.py)")
    g.add_argument("--course-weight", type=float, default=0.0,
                   help="anti-circling: once the car has turned more than --course-free-deg away from the direction it "
                        "faced at GO (dead reckoning), Dijkstra prefers goals that turn it back (try 6). OFF by default: "
                        "on the round-2 runs the dead-reckoned heading drifted by 1-2 full turns per run (full-lock "
                        "turns at speed 30 scrub, the car moves less than the model assumes), so the rule acted on a "
                        "wrong heading")
    g.add_argument("--heading", choices=("camera", "odometry"), default="camera",
                   help="where the course rule's heading comes from: camera = sideways image shift between frames "
                        "(camera_heading.py), odometry = dead reckoning from the motor commands (drifted badly)")
    g.add_argument("--course-free-deg", type=float, default=45.0,
                   help="heading change from the start that is free (normal avoidance) before the course rule acts")
    g.add_argument("--course-override", type=float, default=0.75,
                   help="BC + Dijkstra: when the course pull (0..1, full at course-free-deg + 90) is at least this and "
                        "BC would turn the car further from the course, Dijkstra steers ('back to course')")
    g.add_argument("--explore", type=float, default=0.0,
                   help="self-learning runs: chance per decision to start a small steering offset (try 0.05); it is "
                        "held ~1 s and only used where the offset heading is clear on the map")
    g.add_argument("--explore-deg", type=float, default=12.0, help="size of the exploration offset (deg)")
    g.add_argument("--match", choices=("safe", "direction"), default="safe",
                   help="check: when BC's decision counts as matching Dijkstra. safe = Dijkstra finds BC's "
                        "direction collision-free; direction = also the same right/straight/left as Dijkstra")
    g.add_argument("--dijkstra-weight", type=float, default=0.75,
                   help="blend: Dijkstra's share of the steering (0.75 = Dijkstra 75 : BC 25)")
    g.add_argument("--free-space-frac", type=float, default=0.5,
                   help="blend: Dijkstra steers alone when at least this share of the cone 1 m ahead "
                        "(+/-30 deg) is seen free floor and the path reaches 60 cm (> 1 = off)")
    g.add_argument("--hybrid-align-deg", type=float, default=15.0,
                   help="gate: BC's own angle is used when reachable floor lies within this many degrees of its heading")
    g.add_argument("--planner", choices=["dijkstra", "none"], default="dijkstra",
                   help="path planner: 'dijkstra' (default) plans with Dijkstra on the floor/obstacle NETWORK "
                        "(--seg-model) or the v5 CNN (--v5-encoder), with the 29x20 cm safety box; 'none' keeps the "
                        "older floor/CNN modes without a planner. (The A* planner was removed: it needs a goal "
                        "point, and the arena has none.)")
    g.add_argument("--seg-model", default=None,
                   help="floor/obstacle network model.onnx from train_seg.py (for --planner dijkstra)")
    g.add_argument("--v5-encoder", default=None,
                   help="robot_lab_v5 model folder (encoder_heads.onnx + encoder_meta.json) to feed --planner dijkstra")
    g.add_argument("--v5-thresh", type=float, default=0.50,
                   help="obstacle probability threshold for robot_lab_v5 bins")
    g.add_argument("--v5-thresh-adj", type=float, default=0.25,
                   help="neighbor-bin hysteresis threshold beside a strong obstacle bin (catches split-bin cards)")
    g.add_argument("--v5-lens-offset-cm", type=float, default=14.0,
                   help="measured distance from camera lens to front bumper (cm) for v5 distance projection")
    g.add_argument("--v5-pitch-deg", type=float, default=0.0,
                   help="camera pitch (deg, negative = tilted up) for v5 overlay lines")
    g.add_argument("--min-gap-cm", type=float, default=24.0,
                   help="minimum passable gap width in cm from CNN bins (18 cm robot + 3 cm/side margin)")
    g.add_argument("--grid-rows", type=int, default=40, help="occupancy grid rows ahead (default 40 = 2.0 m at 5 cm/cell)")
    g.add_argument("--grid-cols", type=int, default=32, help="occupancy grid cols wide (default 32 = 1.6 m at 5 cm/cell)")
    g.add_argument("--cell-cm", type=float, default=5.0, help="occupancy grid resolution in cm/cell")
    g.add_argument("--lookahead-cm", type=float, default=30.0, help="nominal Pure Pursuit lookahead distance (cm)")
    g.add_argument("--wheelbase-cm", type=float, default=15.0, help="car wheelbase for Pure Pursuit steering (cm)")
    g.add_argument("--planner-steer-gain", type=float, default=1.25, help="steering gain applied to Pure Pursuit angle")
    g.add_argument("--planner-block-frames", type=int, default=6,
                   help="consecutive blocked planner frames required before entering CHECK/REVERSE/TURN recovery")
    g.add_argument("--planner-close-block-frames", type=int, default=2,
                   help="fast consecutive blocked frames when planner depth <= 25 cm (stops rolling into close obstacles)")
    g.add_argument("--turn-settle-s", type=float, default=0.35,
                   help="brief post-TURN stop (s) to take a blur-free camera frame + centered sonar ping before driving")
    g.add_argument("--ir-exit-stop", action=argparse.BooleanOptionalAction, default=True,
                   help="when the downward IR sensors see black: drive straight --ir-exit-run-s more, then stop "
                        "(default on; --no-ir-exit-stop to turn off)")
    g.add_argument("--ir-exit-run-s", type=float, default=1.0,
                   help="seconds to keep driving straight after the IR sensors see black, before stopping")
    g.add_argument("--ir-exit-count", type=int, default=3,
                   help="number of IR sensors (1..3) required to detect black tape for --ir-exit-stop")
    g.add_argument("--ir-exit-frames", type=int, default=1,
                   help="control steps in a row that must see the black reading (tape passes under the car in "
                        "about 0.1 s, i.e. one or two IR readings, so 1)")
    g.add_argument("--ir-exit-grace-s", type=float, default=2.0,
                   help="seconds after startup before IR exit detection can trigger (works from both start and center)")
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
    if a.v5_encoder and a.planner == "none":
        a.planner = "dijkstra"
    if a.planner == "dijkstra":
        nn_raw = True                         # both seg_final and v5 see the whole 16:9 raw view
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
    planner, seg_net, v5_enc = None, None, None
    if a.planner == "dijkstra":
        from dijkstra_planner import DijkstraConfig, DijkstraPlanner
        if a.v5_encoder:
            from planner_common import V5Encoder, draw_v5_on_frame
            v5_enc = V5Encoder(a.v5_encoder)
            v5_enc._ensure_session()
            dcfg = DijkstraConfig(rows=a.grid_rows, cols=a.grid_cols, cell_cm=a.cell_cm,
                                  inflate_cm=12.0, min_gap_cm=a.min_gap_cm,
                                  lookahead_cm=a.lookahead_cm,
                                  wheelbase_cm=a.wheelbase_cm, steer_limit=float(STEER_LIMIT),
                                  steer_gain=a.planner_steer_gain, stop_cm=a.stop_cm,
                                  right_bias=a.right_bias, course_weight=a.course_weight,
                                  course_free_deg=a.course_free_deg)
            planner = DijkstraPlanner(dcfg)
            log("Dijkstra planner ON (v5): encoder %s (%d bins, %.1fx%.1f deg) -> %dx%d grid (%.0f cm/cell), "
                "safety box %.0fx%.0f cm, inflate %.1f cm, min_gap %.0f cm"
                % (v5_enc.onnx_path, v5_enc.n_bins, v5_enc.hfov_deg, v5_enc.fovy_deg,
                   dcfg.rows, dcfg.cols, dcfg.cell_cm, planner.fp.box_len, planner.fp.box_wid,
                   dcfg.inflate_cm, dcfg.min_gap_cm))
        else:
            if not a.seg_model or not os.path.isfile(os.path.expanduser(a.seg_model)):
                sys.exit("--planner dijkstra needs --v5-encoder <models/v5> or --seg-model <model.onnx>")
            seg_path = os.path.expanduser(a.seg_model)
            seg_meta_f = os.path.join(os.path.dirname(os.path.abspath(seg_path)), "meta.json")
            seg_meta = json.load(open(seg_meta_f)) if os.path.exists(seg_meta_f) else {}
            seg_size = (seg_meta.get("input", {}).get("width", 160), seg_meta.get("input", {}).get("height", 60))
            seg_net = cv2.dnn.readNetFromONNX(seg_path)
            dcfg = DijkstraConfig(rows=a.grid_rows, cols=a.grid_cols, cell_cm=a.cell_cm,
                                  lookahead_cm=a.lookahead_cm, wheelbase_cm=a.wheelbase_cm,
                                  steer_limit=float(STEER_LIMIT), steer_gain=a.planner_steer_gain,
                                  stop_cm=a.stop_cm, right_bias=a.right_bias, course_weight=a.course_weight,
                                  course_free_deg=a.course_free_deg)
            planner = DijkstraPlanner(dcfg)
            log("Dijkstra planner ON: network %s (%dx%d raw view) -> %dx%d grid (%.0f cm/cell), safety box %.0fx%.0f cm, "
                "inflate %.1f cm" % (seg_path, seg_size[0], seg_size[1], dcfg.rows, dcfg.cols, dcfg.cell_cm,
                                     planner.fp.box_len, planner.fp.box_wid, dcfg.inflate_cm))
        if net is not None:
            if meta.get("view") != "raw":
                sys.exit("--model with --planner dijkstra needs a behaviour-cloning model trained on the raw "
                         "view (its meta.json has \"view\": \"raw\"), e.g. models/bc_final/model.onnx")
            from hybrid import HybridArbiter
            brain.hybrid = HybridArbiter(planner, straight_bias=a.straight_bias, align_tol_deg=a.hybrid_align_deg,
                                         mode=a.fusion, dijkstra_weight=a.dijkstra_weight,
                                         free_space_frac=a.free_space_frac,
                                         temperature=float(meta.get("temperature", 1.0)), match=a.match,
                                         course_override=a.course_override, explore=a.explore,
                                         explore_deg=a.explore_deg, lock_min_cm=a.lock_min_cm, lock_s=a.lock_s,
                                         lock_turn_deg=a.lock_turn_deg,
                                         path_wheelbase_cm=a.bc_path_wheelbase_cm)
            if a.explore > 0:
                log("EXPLORATION ON: p=%.2f per decision, +/-%.0f deg held ~1 s, only where the heading is clear"
                    % (a.explore, a.explore_deg))
            if a.driver == "rules": log("BEHAVIOUR CLONING + DIJKSTRA (%s): %s%s; BC confidence temperature %.2f"
                % (a.fusion, a.model,
                   (", BC decides and steers when Dijkstra finds its choice safe (match: %s), otherwise "
                    "Dijkstra's own path is the fallback" % a.match) if a.fusion == "check" else
                   (", steering = %.0f%% Dijkstra + %.0f%% BC, Dijkstra alone on open floor (>= %.0f%% free) "
                    "or when the blend is unsafe" % (100 * a.dijkstra_weight, 100 - 100 * a.dijkstra_weight,
                                                     100 * a.free_space_frac)) if a.fusion == "blend" else
                   (", " + brain.hybrid.label()) if a.fusion in ("lock", "mppi") else
                   ", BC picks the direction, Dijkstra vetoes", float(meta.get("temperature", 1.0))))
    armed = threading.Event()
    if not a.wait_go:
        armed.set()
    if stream:
        def _set_floor():
            vision.relearn_req = True
            return "Floor colour will be taken from the box in front of the bumper on the next frame" \
                   " and saved - make sure the car is standing on clear floor."
        stream.actions["/set_floor"] = _set_floor
        if a.wait_go:
            def _api_go(_q):
                if not armed.is_set():
                    armed.set()
                    log("GO received -> starting autonomous drive!")
                return {"ok": True, "armed": True}
            stream.api["/api/go"] = _api_go
            stream.index = (
                b"<html><body style='background:#111;margin:0'>"
                b"<img src='/stream' style='width:100%;max-width:960px'><br>"
                b"<button id='go' onclick=\"fetch('/api/go').then(()=>{this.textContent='RUNNING';"
                b"this.disabled=true;this.style.background='#444'})\" "
                b"style='background:#2a9d3f;color:#fff;border:0;padding:8px 28px;font:bold 16px sans-serif;"
                b"border-radius:6px;margin:8px;cursor:pointer'>GO</button>"
                b"<a href='/raw.png' style='color:#6cf;font:16px sans-serif;margin:8px;"
                b"display:inline-block'>Save raw frame</a></body></html>"
            )

    rec, rec_dec = None, None
    if a.record:
        # Self-learning recording: frames + what the car did, so the BC network can be retrained on its
        # own driving, weighted by the rewards (the human's V/X marks, black line crossed, near-misses).
        import csv as _csv
        from collect_bridge import Recorder
        rec = Recorder(a.record, 90)
        rec_dec_f = open(os.path.join(rec.dir, "decisions.csv"), "w", newline="")
        rec_dec = _csv.writer(rec_dec_f)
        rec_dec.writerow(["frame_id", "state", "source", "bc_decision", "bc_steer", "dijkstra_decision",
                          "dijkstra_steer", "final_decision", "final_steer", "v", "plan_blocked", "why",
                          "heading_deg", "explore_deg", "lock", "lock_release", "bc_path_clear_cm", "mppi_fit_deg",
                          "pos_x_cm", "pos_y_cm"])

        def _on_stuck(why):                                   # automatic penalty, see reward_scoring.py
            if rec.active:
                rec.mark("stuck")
        brain.on_stuck = _on_stuck
        if stream:
            def _api_mark(q):
                kind = q.get("kind")
                if kind not in ("good", "bad"):
                    return {"ok": False, "why": "kind must be good or bad"}
                if not rec.active:
                    return {"ok": False, "why": "not recording yet - press GO first"}
                n = rec.mark(kind)
                if n is None:
                    return {"ok": False, "why": "kind must be good or bad"}
                log("MARK %s (%d so far) at frame %d" % ("GOOD" if kind == "good" else "BAD", n, rec.n - 1))
                return {"ok": True, "kind": kind, "count": n, "frame": rec.n - 1}
            stream.api["/api/mark"] = _api_mark
            keys = (b"<div style='color:#ddd;font:16px sans-serif;margin:8px'>Recording for self-learning: "
                    b"press <b>V</b> = good move, <b>X</b> = bad move (marks the last 2 s). "
                    b"<span id='mk' style='font-weight:bold'></span></div>"
                    b"<button onclick=\"mark('good')\" style='background:#2a9d3f;color:#fff;border:0;"
                    b"padding:8px 22px;font:bold 16px sans-serif;border-radius:6px;margin:8px'>V good</button>"
                    b"<button onclick=\"mark('bad')\" style='background:#c0392b;color:#fff;border:0;"
                    b"padding:8px 22px;font:bold 16px sans-serif;border-radius:6px;margin:8px'>X bad</button>"
                    b"<script>function mark(k){fetch('/api/mark?kind='+k).then(r=>r.json()).then(j=>{"
                    b"var e=document.getElementById('mk');if(j.ok){e.textContent=(k=='good'?'GOOD':'BAD')+"
                    b"' #'+j.count+' (frame '+j.frame+')';e.style.color=(k=='good'?'#4f4':'#f55');}"
                    b"else{e.textContent=j.why;e.style.color='#fc3';}})}"
                    b"document.addEventListener('keydown',function(ev){var k=ev.key.toLowerCase();"
                    b"if(k=='v')mark('good');if(k=='x')mark('bad');});</script>")
            if stream.index is None:
                stream.index = (b"<html><body style='background:#111;margin:0'>"
                                b"<img src='/stream' style='width:100%;max-width:960px'><br></body></html>")
            stream.index = stream.index.replace(b"</body></html>", keys + b"</body></html>")
        log("SELF-LEARNING recording ON: %s (starts at GO; V/X on the :8080 page)" % rec.dir)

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
    log("running%s - Ctrl-C to stop" % (
        " (DRY RUN, motors off)" if a.dry_run else (" (STANDBY - waiting for GO)" if a.wait_go else "")
    ))

    cam_heading = None
    if planner is not None and hasattr(planner, "reset_course") and a.heading == "camera":
        from camera_heading import CameraHeading
        cam_heading = CameraHeading()
        planner.external_heading = True
        if not a.no_navigator:
            from navigator import Navigator
            brain.nav = Navigator()
            if brain.hybrid is not None and getattr(brain.hybrid, "mppi", None) is not None:
                brain.hybrid.mppi.nav = brain.nav
                brain.hybrid.mppi.w_trail, brain.hybrid.mppi.w_course = a.trail_weight, 0.0
            log("navigator ON: trail (10 cm cells, fades over 60 s), no finish direction assumed; "
                "turns after a block go away from the trail")
        if a.driver in ("rl", "rl-mppi"):
            from rl_driver import RLDriver
            brain.rl = RLDriver(a.rl_policy, planner, human=a.rl_human, speed=a.speed)
            brain.rl.no_idle_cm = a.rl_no_idle_cm
            brain.rl.no_reverse_cm = a.rl_no_reverse_cm
            if a.driver == "rl-mppi":
                from mppi import MPPI
                brain.rl_mppi = MPPI(planner, wheelbase_cm=a.bc_path_wheelbase_cm, nav=brain.nav,
                                     w_trail=a.trail_weight, w_course=0.0, w_away=a.away_weight)
                log("MPPI-RL hybrid: RL proposes, MPPI refines (lookahead waypoint, rate cost, servo delay, "
                    "sonar barrier), Dijkstra if no safe arc")
                if net is not None and a.bc_weight > 0:
                    log("BEHAVIOUR CLONING in the loop: %s - MPPI reference = %.0f%% RL + %.0f%% BC steering; "
                        "MPPI samples around RL, BC, Dijkstra and its last plan" % (a.model, 100 * (1 - a.bc_weight),
                                                                                   100 * a.bc_weight))
            log("RL DRIVER ON: %s (%d actions, human flags: %s); sonar veto < %.0f cm, IR finish, Pico guard stay on"
                % (a.rl_policy, len(brain.rl.actions), a.rl_human, a.stop_cm))
        log("course heading from the CAMERA (image shift between frames)%s"
            % ("; course rule OFF (--course-weight 0), heading shown only" if a.course_weight <= 0 else ""))
    period, ping_period = 1.0 / a.hz, 1.0 / a.ping_hz
    next_ping, last_n, fps, t_last, last_log = 0.0, -1, 0.0, time.time(), 0.0
    last_v, last_steer, last_plan_t = 0, 0, 0.0          # dead reckoning for the blind-spot memory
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
            # fresh reading taken at the servo's current angle, referenced to the front bumper
            # (subtracting measured --sonar-offset-cm so sonar and camera share the exact same bumper origin)
            fresh = time.time() - sonar["t"] < 0.5 and sonar["angle"] == servo["angle"]
            s_raw = sonar["cm"] if fresh else None
            s = max(0.0, float(s_raw) - a.sonar_offset_cm) if s_raw is not None else None
            reading = (s, sonar["angle"]) if fresh else None
            standby = a.wait_go and not armed.is_set()
            if planner is not None and hasattr(planner, "reset_course") and (standby or not getattr(brain, "_course_set", False)):
                planner.reset_course()                 # the course is the direction the car faces at GO
                if cam_heading is not None:
                    cam_heading.reset()
                if getattr(brain, "nav", None) is not None:
                    brain.nav.reset()
                if getattr(brain, "rl", None) is not None:
                    brain.rl.reset()
                    if getattr(brain, "rl_mppi", None) is not None:
                        brain.rl_mppi.reset()
                brain._course_set = not standby
            if cam_heading is not None and planner is not None:
                hraw = cam.read_raw()[0]
                # integrate only while the car is driving (people moving in view while it is stopped would
                # add drift); in a dry run always, so the heading can be checked by turning the car by hand
                cam_heading.update(frame if hraw is None else hraw, moving=a.dry_run or last_v != 0)
                brain.heading = cam_heading.heading_deg            # unwrapped, for the recovery turn
                # heading = camera turn since GO (+ = left); no finish direction is assumed
                fin_heading = cam_heading.heading_deg
                planner.heading_deg = (fin_heading + 180.0) % 360.0 - 180.0
                if getattr(brain, "nav", None) is not None:
                    nav_dt = t0 - getattr(brain, "_nav_t", t0)
                    brain._nav_t = t0
                    brain.nav.update(fin_heading, 0 if (a.dry_run or standby) else last_v, nav_dt, t0)
            drive = (not standby) and (brain.state == "DRIVE")
            if v5_enc is not None:                   # Dijkstra on robot_lab_v5 10-bin CNN (whole 16:9 raw view)
                rawf = cam.read_raw()[0]
                rawf = frame if rawf is None else rawf
                if standby or brain.state in ("REVERSE", "CHECK", "BACKOFF"):
                    planner.reset_memory()
                v5_head, v5_ms = v5_enc.infer_bgr(rawf)
                dt_plan, last_plan_t = (t0 - last_plan_t if last_plan_t else 0.0), t0
                motion = None if (a.dry_run or standby) else (last_v, last_steer, dt_plan)
                plan_res, free_32, side_bg, front_min_cm = planner.plan_from_v5(
                    v5_head, sonar=reading, motion=motion, hfov_deg=v5_enc.hfov_deg,
                    thresh=a.v5_thresh, lens_offset_cm=a.v5_lens_offset_cm, enc_ms=v5_ms,
                    thresh_adj=a.v5_thresh_adj,
                )
                mgray = cv2.resize(
                    cv2.cvtColor(rawf[rawf.shape[0] // 2 :], cv2.COLOR_BGR2GRAY),
                    (80, 30), interpolation=cv2.INTER_AREA,
                )
                vis = {
                    "free": free_32,
                    "obst": np.zeros((1, 1), np.uint8),
                    "y0": rawf.shape[0] // 2,
                    "patch": (0, 0, 0),
                    "patch_ok": front_min_cm >= a.stop_cm + 5.0,
                    "patch_dev": 0.0 if front_min_cm >= a.stop_cm + 5.0 else 2.5,
                    "bw": 10,
                    "side_bg": side_bg,
                    "motion_gray": mgray,
                    "plan": plan_res,
                    "v5_ms": v5_ms,
                }
                if stream:
                    sv = rawf.copy()
                    draw_v5_on_frame(
                        sv, v5_head, fovy_deg=v5_enc.fovy_deg, cam_height_m=planner.fp.h / 100.0,
                        pitch_deg=a.v5_pitch_deg, thresh=a.v5_thresh,
                        crop_top_frac=v5_enc.crop_rows[0] / float(v5_enc.size[1]),
                        sensor_mask=v5_enc.sensor_mask, thresh_adj=a.v5_thresh_adj,
                    )
                    planner.fp.draw(sv, 100)
                    planner.draw_path(sv, plan_res)
                    vis["seg_view"] = sv
            else:
                vis = vision.analyse(frame, may_learn=(s is None or s > a.slow_cm) and drive,
                                     may_relearn=(s is None or s > a.stop_cm + 15) and drive)
                if seg_net is not None:                   # Dijkstra on the floor/obstacle network
                    rawf = cam.read_raw()[0]
                    rawf = frame if rawf is None else rawf
                    if standby or brain.state in ("REVERSE", "CHECK", "BACKOFF"):
                        planner.reset_memory()
                    xs = cv2.resize(rawf, seg_size, interpolation=cv2.INTER_AREA)
                    seg_net.setInput(xs.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
                    prob = 1.0 / (1.0 + np.exp(-seg_net.forward()[0, 0]))
                    dt_plan, last_plan_t = (t0 - last_plan_t if last_plan_t else 0.0), t0
                    motion = None if (a.dry_run or standby) else (last_v, last_steer, dt_plan)
                    vis["plan"] = planner.plan(prob, reading, motion)
                    vis["floor_edge"] = floor_edge(prob)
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
            if standby:
                plan_s = vis.get("plan")
                src_s = ("%s %s %.1fms d=%.0fcm" % (_pname(plan_s), plan_s.goal_type, plan_s.latency_ms,
                                                    plan_s.max_depth_cm)) if plan_s is not None else None
                v, steer, look = 0, 0, 0
                info = {"centre": 0.0, "left": 0.0, "right": 0.0, "state": "STANDBY",
                        "why": "waiting for GO", "src": src_s, "nn": vis.get("nn"),
                        "plan": plan_s, "ir": ir_val, "side_bg": vis.get("side_bg")}
            else:
                v, steer, look, info = brain.step(vis, reading, t0, ir=ir_val)
            send_steer = steer
            if a.dry_run or standby:
                v = 0
                if standby or not getattr(a, "dry_run_steer", False):
                    send_steer = 0
            pico.write(json.dumps({"cmd": "drive", "v": v, "steer": send_steer}))
            last_v, last_steer = v, send_steer
            if rec is not None and not standby:
                rec.start()
                rawf_rec = cam.read_raw()[0]
                rawf_rec = frame if rawf_rec is None else rawf_rec
                ir3 = list(ir_val[:3]) if ir_val else [None, None, None]
                # same columns as a manual session: the label is what the car actually did
                rec.add(rawf_rec, time.time(), {
                    "phase": "drive", "steer_cmd_deg": send_steer, "steering_servo_deg": send_steer,
                    "steer_norm": round(send_steer / STEER_LIMIT, 4), "speed_pct": v,
                    "speed_norm": round(v / 100.0, 4),
                    "direction": "forward" if v > 0 else "reverse" if v < 0 else "stopped",
                    "sonar_servo_deg": servo["angle"], "sonar_cm": s_raw,
                    "sonar_age_s": round(time.time() - sonar["t"], 3) if sonar["t"] else None,
                    "ir_l": ir3[0], "ir_m": ir3[1], "ir_r": ir3[2]})
                d = getattr(brain, "decision", None)
                pl = info.get("plan")
                rec_dec.writerow([rec.n - 1, info["state"], d.source if d else "",
                                  d.bc_decision if d else "", "%.1f" % d.bc_steer if d else "",
                                  d.dijkstra_decision if d else "", "%.1f" % d.dj_steer if d else "",
                                  d.final_decision if d else "", send_steer, v,
                                  bool(pl.blocked) if pl is not None else "", info.get("why", ""),
                                  "%.1f" % planner.heading_deg if hasattr(planner, "heading_deg") else "",
                                  "%.0f" % d.explore if d else "",
                                  d.lock if d else "", d.release if d else "",
                                  "%.0f" % d.bc_clear_cm if d else "",
                                  "%.1f" % d.fit_dev if d and d.source == "MPPI" else "",
                                  "%.0f" % brain.nav.x if getattr(brain, "nav", None) is not None else "",
                                  "%.0f" % brain.nav.y if getattr(brain, "nav", None) is not None else ""])
            # move the sonar servo (not more often than every 0.25 s, except during CHECK / SETTLE)
            if can_look and look != servo["angle"] and (t0 - servo["t"] > 0.25 or info["state"] in ("CHECK", "SETTLE")):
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
                log("%-7s v=%3d steer=%+3d  %s  sonar=%s@%+d  patch=%.1f%s  %.0ffps%s"
                    % (info["state"], v, steer, info.get("src") or "free L%.2f C%.2f R%.2f"
                       % (info["left"], info["centre"], info["right"]),
                       "--" if s is None else "%.0f" % s, servo["angle"], vis["patch_dev"],
                       "" if vis["patch_ok"] else "(BAD)", fps,
                       ("  course %+.0f" % planner.heading_deg if hasattr(planner, "heading_deg") else "")
                       + ("  pos %+.0f,%+.0f cm" % (brain.nav.x, brain.nav.y) if getattr(brain, "nav", None) is not None else "")))
            time.sleep(max(0.0, period - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        pico.write('{"cmd": "drive", "v": 0, "steer": 0}')
        if rec is not None:
            rec_dec_f.close()
            rec.close({"source": "autonomous (self-learning)", "view": "raw", "planner": "dijkstra",
                       "fusion": a.fusion, "seg_model": a.seg_model, "bc_model": a.model,
                       "exit_crossed": brain.state == "EXIT_DONE"})
            log("session saved: %s (%d frames, marks %s, exit crossed: %s)"
                % (rec.dir, rec.n, rec.marks, brain.state == "EXIT_DONE"))
        if can_look:
            pico.write('{"cmd": "look", "a": 0}')
        pico.close()
        log("stopped")


if __name__ == "__main__":
    main()
