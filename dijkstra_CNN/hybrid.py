#!/usr/bin/env python3
"""Behaviour cloning + Dijkstra: the learned driver decides, the planner checks and executes.

  1. The behaviour-cloning (BC) network (train.py, learned from the team's own driving) looks at
     the camera image and outputs P(right), P(straight), P(left) and P(blocked). Its choice of
     direction is the DECISION.
  2. The Dijkstra planner (dijkstra_planner.py) has already searched a top-down map built by the
     floor/obstacle network, with every obstacle grown by 12 cm (half the 18 cm robot + 3 cm margin) for the 29 x 21 cm safety box, and knows
     the cheapest collision-free cost to every cell it can reach.
  3. This module asks the planner: "is there reachable floor, at least --min-frontier-cm ahead, in
     the direction BC chose?" (right = bearings -90..-10 deg, straight = -20..+20, left = +10..+90;
     + = left).
       yes -> BC's decision stands. If that floor lies within 15 deg of the heading BC asked
              for and the straight line along that heading is clear of (inflated) obstacles, BC's own
              steering angle drives ("BC"); if the way is open but only at a gentler
              angle, the car follows the planner's path in that direction
              ("BC direction, Dijkstra path")
       no  -> the planner overrides with its own best path in any direction ("Dijkstra override")
       planner finds no path at all -> "blocked": the controller stops, checks with the sonar and
              escapes

Why not check BC's exact steering arc? With the camera 15 cm up, the floor closer than about
38 cm in front of the safety box is never visible, and a sharp turn's arc lies almost entirely in
that blind zone, so such a check would pass anything. Checking the DIRECTION against cells the
camera has actually seen is the honest test; the planner then supplies the exact, clear path.

Three ways to combine them (--fusion in avoid_bridge.py):

  check - strict version of gate: BC decides, Dijkstra checks, Dijkstra is the fallback:
       * BC's decision MATCHES Dijkstra when the planner has reachable floor in BC's direction
         (at least --min-frontier-cm ahead, inside that direction's sector) AND the heading BC's own
         steering angle aims at is clear on the inflated map. Then BC's own angle drives ("BC").
       * Otherwise Dijkstra overrides with its own best path ("Dijkstra fallback").
       * No path at all -> "blocked".
       Why "matches" means "Dijkstra finds BC's choice safe", not "Dijkstra would have chosen the
       same": there is no goal point, so Dijkstra's own choice is just the cheapest open floor, and
       in a cluster of obstacles that is often back towards the empty area the car came from. Making
       BC copy that would throw away BC's decision; checking it keeps BC's decision whenever it is
       safe. --match direction gives the strict reading instead (BC must also pick the same
       right/straight/left as Dijkstra).

  blend (default) - weighted vote, Dijkstra 75 : BC 25 (--dijkstra-weight 0.75):
       steer = 0.75 x Dijkstra's steering + 0.25 x BC's steering
       * open floor: when at least --free-space-frac (50%) of the cone 1 m ahead, +/-30 deg, that the
         camera sees is free and the path reaches at least 60 cm, Dijkstra steers alone
         ("Dijkstra, open floor"): with that much room the planner's path is the right answer.
       * The blended heading is then checked on the map like any other; if it is not clear (for
         example BC pulls the car towards a box edge), Dijkstra's own steering is used instead
         ("Dijkstra, blend unsafe"). So BC can only bend the planner's path, never push it into an
         obstacle the camera has seen.
       BC's probabilities are first softened by the model's fitted temperature (meta.json
       "temperature", from train.py): the raw network is over-confident (85% average confidence at
       55-74% accuracy), so an unsure BC now asks for a gentler turn.
  gate (default) - the rules above: BC chooses the direction, Dijkstra checks it. If Dijkstra has a
       safe path in BC's direction, BC's decision is executed (BC's own angle when that heading is
       clear, else Dijkstra's path inside BC's direction); only when no safe route exists that way
       does Dijkstra's own best path take over (fallback). On the round-2 test frames this kept BC's
       direction on 50% of frames with a path (strict check: 19%), so BC really makes the decisions
       while Dijkstra cannot circle back to empty floor unless BC's way is unsafe.

Every frame records BC's decision, Dijkstra's decision, the final decision and which source
steered, so overrides can be counted (eval_hybrid.py writes them per frame) and shown live.
Used by avoid_bridge.py (--planner dijkstra --seg-model ... --model ...).
"""
import math
from dataclasses import dataclass, field

import numpy as np

STEER_LIMIT = 35.0
CLASS_NAMES = ("right", "straight", "left")
# bearing sectors (deg, + = left) that count as "going that way"
SECTORS = {0: (-90.0, -10.0), 1: (-20.0, 20.0), 2: (10.0, 90.0)}


def bc_steer(p_r, p_s, p_l, straight_bias=0.10, steer_limit=STEER_LIMIT):
    """Steering angle (+ = left) from the BC class probabilities: straight unless a turn clearly
    wins, then proportional to how sure the network is (the rule avoid_bridge.py uses for the CNN
    on its own)."""
    if max(p_l, p_r) < p_s + straight_bias:
        return 0.0
    return (p_l - p_r) / max(p_l + p_r, 1e-6) * steer_limit * min(1.0, max(p_l, p_r) / 0.6)


def calibrate(p_r, p_s, p_l, temperature=1.0):
    """Temperature scaling on probabilities: softmax(logits / T) == p**(1/T) renormalised."""
    if temperature is None or abs(temperature - 1.0) < 1e-6:
        return p_r, p_s, p_l
    q = np.power(np.maximum([p_r, p_s, p_l], 1e-12), 1.0 / float(temperature))
    q = q / q.sum()
    return float(q[0]), float(q[1]), float(q[2])


def free_space(plan, cfg, reach_cm=100.0, half_angle_deg=30.0):
    """Share of the cone in front of the car (out to reach_cm, +/- half_angle_deg) that the camera
    sees AND is free on the inflated map. 0 when nothing in the cone is seen."""
    if plan is None or getattr(plan, "inflated_occ", None) is None or getattr(plan, "fov_grid", None) is None:
        return 0.0
    rows, cols = plan.inflated_occ.shape
    r0, c0 = getattr(plan, "start", None) or (rows - 1, cols // 2)
    rr, cc = np.mgrid[0:rows, 0:cols]
    fwd = (r0 - rr) * cfg.cell_cm
    lat = np.abs(cc - c0) * cfg.cell_cm
    cone = (plan.fov_grid > 0) & (fwd > 0) & (fwd <= reach_cm) & (np.degrees(np.arctan2(lat, np.maximum(fwd, 1e-3))) <= half_angle_deg)
    n = int(cone.sum())
    return float(((plan.inflated_occ == 0) & cone).sum()) / n if n else 0.0


def steer_to_bearing(steer_deg, lookahead_cm=40.0, wheelbase_cm=14.0, gain=1.25):
    """Inverse of Pure Pursuit (path_planner.pure_pursuit_steer): the bearing (deg, + = left) of the
    look-ahead point that would make the planner steer `steer_deg`. Lets BC's steering angle be
    compared with, and handed to, the planner as a heading."""
    t = math.tan(math.radians(steer_deg / gain)) * lookahead_cm / (2.0 * wheelbase_cm)
    return math.degrees(math.asin(max(-1.0, min(1.0, t))))


def ray_clear(infl, start, bearing_deg, length_cells):
    """True if the straight line from `start` at `bearing_deg` (+ = left) crosses no inflated
    obstacle cell for `length_cells` cells (leaving the grid counts as clear)."""
    rows, cols = infl.shape
    b = math.radians(bearing_deg)
    for k in range(1, 2 * int(length_cells) + 1):
        d = 0.5 * k
        r = int(round(start[0] - d * math.cos(b)))
        c = int(round(start[1] - d * math.sin(b)))
        if not (0 <= r < rows and 0 <= c < cols):
            return True
        if infl[r, c]:
            return False
    return True


def heading_clear(plan, steer_deg, cfg):
    """Is the heading this steering angle aims at clear on the planner's inflated map? Checked from
    the safety box out to 40 cm past the first row the camera can see (blind-zone cells hold only
    sonar, so a check that stopped there would pass anything)."""
    if plan is None or plan.blocked or getattr(plan, "inflated_occ", None) is None:
        return False
    start = getattr(plan, "start", None) or (plan.inflated_occ.shape[0] - 1, plan.inflated_occ.shape[1] // 2)
    seen_rows = np.nonzero(plan.fov_grid.any(axis=1))[0]
    first_seen = (start[0] - seen_rows.max()) if len(seen_rows) else 0
    b = steer_to_bearing(steer_deg, cfg.lookahead_cm, cfg.wheelbase_cm, cfg.steer_gain)
    return ray_clear(plan.inflated_occ, start, b, first_seen + 40.0 / cfg.cell_cm)


BC_PATH_WHEELBASE_CM = 45.0
# effective wheelbase for drawing BC's path: measured with the camera heading on 4 self-learning runs
# (2026-11-14), forward at speed 30-36: steering +/-22 deg turned on a ~120-130 cm radius (effective
# wheelbase ~50 cm), +/-26 deg on ~45-65 cm (~21-32 cm). The geometric 15 cm wheelbase turns far
# tighter than the car does (the wheels scrub). Assumes the 0.72 cm/s per motor % speed scale.


def bc_path(planner, steer_deg, plan=None, length_cm=80.0, step_cm=2.5, wheelbase_cm=BC_PATH_WHEELBASE_CM):
    """The path BC's steering angle predicts: where the front of the safety box goes if the car keeps
    that steering (kinematic bicycle model, rear axle half a wheelbase behind the camera). Returns
    (cells, hit): grid cells (row, col floats, the planner's grid) and the index of the first cell inside
    an inflated obstacle on `plan`'s map (None = the path stays clear). wheelbase_cm is the EFFECTIVE
    wheelbase measured on the car (BC_PATH_WHEELBASE_CM), not the geometric one."""
    cfg, fp = planner.cfg, planner.fp
    rows, cols, cell = cfg.rows, cfg.cols, float(cfg.cell_cm)
    L = max(5.0, float(wheelbase_cm if wheelbase_cm else cfg.wheelbase_cm))
    k = math.tan(math.radians(float(np.clip(steer_deg, -STEER_LIMIT, STEER_LIMIT)))) / L   # + = left
    z_rear = -L / 2.0
    d = fp.front - z_rear                                  # rear axle -> front of the box
    infl = getattr(plan, "inflated_occ", None) if plan is not None else None
    pts, hit = [], None
    for i in range(int(length_cm / step_cm) + 1):
        sd = i * step_cm
        if abs(k) < 1e-6:
            th, xr, zr = 0.0, 0.0, z_rear + sd
        else:
            th = k * sd
            xr, zr = -(1.0 - math.cos(th)) / k, z_rear + math.sin(th) / k
        xb, zb = xr - d * math.sin(th), zr + d * math.cos(th)          # X right, Z forward (camera)
        c = xb / cell + cols / 2.0 - 0.5
        r = rows - 1 - (zb - fp.front) / cell
        if not (-0.5 <= c <= cols - 0.5 and -0.5 <= r <= rows - 0.5):
            break
        pts.append((r, c))
        if hit is None and infl is not None and infl[min(rows - 1, max(0, int(round(r)))),
                                                     min(cols - 1, max(0, int(round(c))))]:
            hit = len(pts) - 1
    return pts, hit


def steer_class(steer_deg, deadband=10.0):
    """-35..35 degrees -> 0 right / 1 straight / 2 left (train.py's class order)."""
    return 1 if abs(steer_deg) < deadband else (2 if steer_deg > 0 else 0)


SOURCES = ("BC", "BC direction, Dijkstra path", "Dijkstra override",       # gate mode (+ "BC" in check)
           "Dijkstra fallback",                                               # check mode
           "Dijkstra, back to course",                                        # anti-circling (gate/check)
           "blend", "Dijkstra, blend unsafe", "Dijkstra, open floor",         # blend mode
           "BC pick, locked", "Dijkstra pick, locked", "locked path",        # lock mode
           "MPPI", "Dijkstra, MPPI unsafe",                                   # mppi mode
           "blocked")
SHORT = {"MPPI": "MPPI", "Dijkstra, MPPI unsafe": "MPPI unsafe", "BC pick, locked": "BC lock", "Dijkstra pick, locked": "Dijkstra lock", "locked path": "locked",
         "BC": "BC", "BC direction, Dijkstra path": "BC dir+path", "Dijkstra override": "override",
         "blend": "blend", "Dijkstra, blend unsafe": "blend unsafe", "Dijkstra, open floor": "open floor",
         "blocked": "blocked", "Dijkstra fallback": "fallback",
         "Dijkstra, back to course": "back to course"}


@dataclass
class Decision:
    steer: float                 # degrees, + = left: what the car does
    source: str                  # one of SOURCES
    bc_class: int                # direction BC chose: 0 right / 1 straight / 2 left
    bc_steer: float              # BC's own steering angle, before checking
    path: list = field(default_factory=list)   # grid path the car follows (empty when blocked)
    depth_cm: float = 0.0        # how far ahead that path reaches
    dj_steer: float = 0.0        # Dijkstra's own steering angle (0 when blocked)
    dj_blocked: bool = False
    free: float = 0.0            # free share of the cone ahead (free_space)
    explore: float = 0.0         # exploration offset added to the steering (deg, 0 = none)
    lock: str = ""               # lock mode: "<who picked> <side>" of the path being followed, "" = none
    release: str = ""            # lock mode: why the previous lock was let go (on the frame it happened)
    bc_path: list = field(default_factory=list)   # BC's predicted path (bc_path), grid cells
    bc_hit: object = None        # index in bc_path where it first enters an obstacle (None = clear)
    bc_clear_cm: float = 0.0     # how far along BC's predicted path it stays clear
    fit_dev: float = 0.0         # mppi mode: mean |MPPI steering - BC steering| over the horizon (deg)

    # the three decision columns, as words: what BC wanted, what Dijkstra wanted, what the car does
    @property
    def bc_decision(self):
        return CLASS_NAMES[self.bc_class]

    @property
    def dijkstra_decision(self):
        return "blocked" if self.dj_blocked else CLASS_NAMES[steer_class(self.dj_steer)]

    @property
    def final_decision(self):
        return "stop" if self.source == "blocked" else CLASS_NAMES[steer_class(self.steer)]

    def columns(self):
        return "BC %s %+.0f%s | Dijkstra %s %+.0f | final %s %+.0f (%s%s%s)" % (
            self.bc_decision, self.bc_steer,
            (" path clear %.0fcm" % self.bc_clear_cm) if self.bc_path else "",
            self.dijkstra_decision, self.dj_steer,
            self.final_decision, self.steer, SHORT[self.source],
            ", explore %+.0f" % self.explore if self.explore else "",
            ", lock %s" % self.lock if self.lock else "") + (
            " fit %.0f" % self.fit_dev if self.source == "MPPI" else "")


class HybridArbiter:
    """decide(nn, plan) once per frame; keeps running totals of who steered."""

    def __init__(self, planner, straight_bias=0.10, align_tol_deg=15.0, mode="gate", dijkstra_weight=0.75,
                 free_space_frac=0.5, free_space_depth_cm=60.0, temperature=1.0, match="safe",
                 course_override=0.75, explore=0.0, explore_deg=12.0, explore_frames=10, seed=None,
                 lock_min_cm=45.0, lock_s=1.8, lock_turn_deg=60.0, lock_window_deg=20.0,
                 path_wheelbase_cm=BC_PATH_WHEELBASE_CM, nav=None, trail_weight=1.5, course_weight=0.0):
        self.path_wheelbase_cm = float(path_wheelbase_cm)
        if mode not in ("check", "blend", "gate", "lock", "mppi"):
            raise ValueError("mode must be 'check', 'blend', 'gate', 'lock' or 'mppi'")
        self.mppi = None
        if mode == "mppi":
            from mppi import MPPI
            self.mppi = MPPI(planner, wheelbase_cm=path_wheelbase_cm, seed=seed, nav=nav,
                             w_trail=trail_weight, w_course=course_weight)
        # lock mode: once a Dijkstra path at least lock_min_cm long is chosen (BC picks which side),
        # follow it - kept as a direction relative to the course heading, re-found each frame within
        # +/-lock_window_deg - until it is shorter than lock_min_cm / blocked, lock_s has passed, or the
        # car has turned lock_turn_deg since locking. Short paths: gate mode decides.
        self.lock_min_cm, self.lock_s = float(lock_min_cm), float(lock_s)
        self.lock_turn_deg, self.lock_window_deg = float(lock_turn_deg), float(lock_window_deg)
        self._lock = None              # dict(world_deg, side, by, t0, h0) while locked
        self.last_release = ""
        if match not in ("safe", "direction"):
            raise ValueError("match must be 'safe' or 'direction'")
        self.match = match
        # anti-circling: when the planner's course pull (0..1, see DijkstraPlanner.course_pull) is at
        # least this and BC would turn the car further away from the course, Dijkstra steers
        self.course_override = float(course_override)
        # exploration for self-learning runs: with probability `explore` per decision (when none is
        # running) start a +/-explore_deg steering offset held for explore_frames decisions, applied
        # only while the offset heading is clear on the planner's map
        import random as _random
        self.explore_p, self.explore_deg, self.explore_frames = float(explore), float(explore_deg), int(explore_frames)
        self._rng = _random.Random(seed)
        self._exp_left, self._exp_off = 0, 0.0
        self.planner = planner
        self.straight_bias = straight_bias
        self.align_tol_deg = align_tol_deg
        self.mode = mode
        self.w = float(np.clip(dijkstra_weight, 0.0, 1.0))
        self.free_frac = float(free_space_frac)            # > 1 turns the open-floor rule off
        self.free_depth = float(free_space_depth_cm)
        self.temperature = float(temperature or 1.0)
        self.counts = {k: 0 for k in SOURCES}

    # ------------------------------------------------------------------ lock mode
    def _path_cm(self, path):
        cell = self.planner.cfg.cell_cm
        return sum(math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
                   for i in range(len(path) - 1)) * cell

    def _heading(self):
        return float(getattr(self.planner, "heading_deg", 0.0))

    def release_lock(self, why):
        if self._lock is not None:
            self._lock, self.last_release = None, why

    def _decide_lock(self, cls, prop, plan, t):
        """Follow the locked path if it still holds; otherwise lock a new one (BC picks the side)."""
        cfg, dj = self.planner.cfg, float(plan.steer_deg)
        release = ""
        lk = self._lock
        if lk is not None:
            h = self._heading()
            turned = abs(((h - lk["h0"]) + 180.0) % 360.0 - 180.0)
            if t - lk["t0"] >= self.lock_s:
                release = "time"
            elif turned >= self.lock_turn_deg:
                release = "turned"
            else:
                tgt = float(np.clip(((lk["world"] - h) + 180.0) % 360.0 - 180.0, -80.0, 80.0))
                got = self.planner.plan_in_sector(plan, tgt - self.lock_window_deg, tgt + self.lock_window_deg,
                                                  target_deg=tgt)
                if got is not None and self._path_cm(got[1]) >= self.lock_min_cm:
                    return Decision(got[0], "locked path", cls, prop, got[1], float(got[3]), dj,
                                    lock="%s %s" % (lk["by"], CLASS_NAMES[lk["side"]]))
                release = "path gone"
            self._lock, self.last_release = None, release

        def lock_on(got, by, side):
            r0, c0 = plan.start
            goal = got[2]
            gb = math.degrees(math.atan2(-(goal[1] - c0), max(r0 - goal[0], 0.5)))
            self._lock = {"world": self._heading() + gb, "side": side, "by": by, "t0": t, "h0": self._heading()}
            src = "BC pick, locked" if by == "BC" else "Dijkstra pick, locked"
            return Decision(got[0], src, cls, prop, got[1], float(got[3]), dj,
                            lock="%s %s" % (by, CLASS_NAMES[side]), release=release)

        # the side BC picks - unless the course rule says BC is turning the car further away
        away = False
        if hasattr(self.planner, "course_pull") and self.planner.course_pull() >= self.course_override:
            h = self._heading()
            away = (cls == 2 and h > 0) or (cls == 0 and h < 0)
        if not away:
            lo, hi = SECTORS[cls]
            target = steer_to_bearing(prop, cfg.lookahead_cm, cfg.wheelbase_cm, cfg.steer_gain)
            got = self.planner.plan_in_sector(plan, lo, hi, target_deg=float(np.clip(target, lo, hi)))
            if got is not None and self._path_cm(got[1]) >= self.lock_min_cm:
                return lock_on(got, "BC", cls)
        # BC's side has no long path: lock Dijkstra's own best path if it is long enough
        if len(plan.path) >= 2 and self._path_cm(plan.path) >= self.lock_min_cm and plan.goal is not None:
            return lock_on((dj, list(plan.path), plan.goal, float(plan.max_depth_cm)), "Dijkstra", steer_class(dj))
        return None                                    # no path long enough to lock: gate mode decides

    def decide(self, nn, plan, t=None, may_lock=True):
        """nn = (P right, P straight, P left, P blocked) from the BC network; plan = the Dijkstra
        planner's PlanResult for the same frame; t = time in seconds (lock mode; default: now);
        may_lock=False (lock mode) while the car is not driving forward: any lock is let go and
        nothing new is locked (gate mode decides)."""
        import time as _time
        t = _time.monotonic() if t is None else float(t)
        p_r, p_s, p_l = calibrate(*nn[:3], temperature=self.temperature)    # BC's P(blocked) is not used
        prop = bc_steer(p_r, p_s, p_l, self.straight_bias)
        cls = steer_class(prop)
        d = None
        if self.mode == "mppi":
            if not may_lock:
                self.mppi.reset()                      # reversing / checking: start fresh from BC next time
            if plan is not None and not plan.blocked:
                st, cells, info = self.mppi.solve(plan, prop, float(plan.steer_deg))
                dj = float(plan.steer_deg)
                if info["collides"]:
                    d = Decision(dj, "Dijkstra, MPPI unsafe", cls, prop, list(plan.path), float(plan.max_depth_cm), dj)
                    self.mppi.reset()
                else:
                    d = Decision(st, "MPPI", cls, prop, cells, info["clear_cm"], dj, fit_dev=info["dev_from_bc"])
        if self.mode == "lock":
            if not may_lock:
                self.release_lock("stopped")
            elif plan is None or plan.blocked:
                self.release_lock("blocked")
            else:
                d = self._decide_lock(cls, prop, plan, t)
        if d is not None:
            pass
        elif plan is None or plan.blocked:
            d = Decision(0.0, "blocked", cls, prop, dj_blocked=True)
        elif self.mode == "check":
            cfg = self.planner.cfg
            dj = float(plan.steer_deg)
            lo, hi = SECTORS[cls]
            target = steer_to_bearing(prop, cfg.lookahead_cm, cfg.wheelbase_cm, cfg.steer_gain)
            got = self.planner.plan_in_sector(plan, lo, hi, target_deg=float(np.clip(target, lo, hi)))
            ok = got is not None and heading_clear(plan, prop, cfg)       # BC's choice is safe
            if self.match == "direction":
                ok = ok and steer_class(dj) == cls                        # ... and Dijkstra agrees on L/S/R
            if ok:
                d = Decision(prop, "BC", cls, prop, got[1], float(got[3]), dj)
            else:
                d = Decision(dj, "Dijkstra fallback", cls, prop, list(plan.path), float(plan.max_depth_cm), dj)
        elif self.mode == "blend":
            dj = float(plan.steer_deg)
            cfg = self.planner.cfg
            free = free_space(plan, cfg)
            path, depth = list(plan.path), float(plan.max_depth_cm)
            mix = float(np.clip(self.w * dj + (1.0 - self.w) * prop, -STEER_LIMIT, STEER_LIMIT))
            if free >= self.free_frac and depth >= self.free_depth:
                # plenty of open floor ahead: the planner alone
                d = Decision(dj, "Dijkstra, open floor", cls, prop, path, depth, dj, free=free)
            elif heading_clear(plan, mix, cfg):
                d = Decision(mix, "blend", cls, prop, path, depth, dj, free=free)
            else:
                # BC's share would bend the car towards an obstacle the camera has seen
                d = Decision(dj, "Dijkstra, blend unsafe", cls, prop, path, depth, dj, free=free)
        else:
            lo, hi = SECTORS[cls]
            cfg = self.planner.cfg
            target = steer_to_bearing(prop, cfg.lookahead_cm, cfg.wheelbase_cm, cfg.steer_gain)
            got = self.planner.plan_in_sector(plan, lo, hi, target_deg=float(np.clip(target, lo, hi)))
            if got is not None:
                steer, path, goal, depth = got
                r0, c0 = plan.start
                gb = math.degrees(math.atan2(-(goal[1] - c0), max(r0 - goal[0], 0.5)))
                reach = (r0 - goal[0]) + 1                     # check the heading out to the goal row
                dj = float(plan.steer_deg)
                cfg = self.planner.cfg
                # headings are checked past the camera's blind zone (heading_clear), not only to the
                # goal: a goal 30 cm ahead lies in the blind zone and would pass anything
                if abs(gb - target) <= self.align_tol_deg and heading_clear(plan, prop, cfg):
                    # reachable floor close to the heading BC asked for: BC's own angle drives
                    d = Decision(prop, "BC", cls, prop, path, depth, dj)
                elif heading_clear(plan, steer, cfg):
                    # that way is open, but not as sharply as BC asked: follow the planner's path there
                    d = Decision(steer, "BC direction, Dijkstra path", cls, prop, path, depth, dj)
                else:
                    d = Decision(dj, "Dijkstra override", cls, prop, list(plan.path), float(plan.max_depth_cm), dj)
            else:
                d = Decision(float(plan.steer_deg), "Dijkstra override", cls, prop,
                             list(plan.path), float(plan.max_depth_cm), float(plan.steer_deg))
        if self.mode == "lock" and not d.release and d.source not in ("locked path",):
            d.release, self.last_release = self.last_release, ""
        if (d.source not in ("blocked", "BC pick, locked", "Dijkstra pick, locked", "locked path", "MPPI",
                             "Dijkstra, MPPI unsafe")
                and self.mode in ("gate", "check", "lock") and d.source not in ("Dijkstra override", "Dijkstra fallback")
                and hasattr(self.planner, "course_pull") and self.planner.course_pull() >= self.course_override):
            h = self.planner.heading_deg
            away = (cls == 2 and h > 0) or (cls == 0 and h < 0)      # BC turning further from the course
            if away:
                d = Decision(float(plan.steer_deg), "Dijkstra, back to course", cls, prop,
                             list(plan.path), float(plan.max_depth_cm), float(plan.steer_deg))
        if self.explore_p > 0 and d.source not in ("blocked", "locked path", "BC pick, locked", "Dijkstra pick, locked",
                                                   "MPPI", "Dijkstra, MPPI unsafe"):
            if self._exp_left <= 0 and self._rng.random() < self.explore_p:
                self._exp_left = self.explore_frames
                self._exp_off = self._rng.choice((-1.0, 1.0)) * self.explore_deg
            if self._exp_left > 0:
                self._exp_left -= 1
                s2 = float(np.clip(d.steer + self._exp_off, -STEER_LIMIT, STEER_LIMIT))
                if heading_clear(plan, s2, self.planner.cfg):
                    d.steer, d.explore = s2, self._exp_off
                else:
                    self._exp_left = 0                  # not safe: stop this exploration
        if plan is not None and hasattr(self.planner, "fp"):
            d.bc_path, d.bc_hit = bc_path(self.planner, prop, plan, wheelbase_cm=self.path_wheelbase_cm)
            d.bc_clear_cm = 2.5 * (d.bc_hit if d.bc_hit is not None else max(0, len(d.bc_path) - 1))
        self.counts[d.source] += 1
        return d

    def summary(self):
        """Running shares of who steered, e.g. 'blend 70% | blend unsafe 10% | blocked 20%'."""
        n = max(1, sum(self.counts.values()))
        keys = {"check": ("BC", "Dijkstra fallback", "Dijkstra, back to course", "blocked"),
                "blend": ("blend", "Dijkstra, open floor", "Dijkstra, blend unsafe", "blocked"),
                "gate": ("BC", "BC direction, Dijkstra path", "Dijkstra override", "Dijkstra, back to course",
                         "blocked"),
                "mppi": ("MPPI", "Dijkstra, MPPI unsafe", "blocked"),
                "lock": ("BC pick, locked", "Dijkstra pick, locked", "locked path", "BC",
                         "BC direction, Dijkstra path", "Dijkstra override", "Dijkstra, back to course",
                         "blocked")}[self.mode]
        return " | ".join("%s %.0f%%" % (SHORT[k], 100 * self.counts[k] / n) for k in keys)

    def label(self):
        if self.mode == "check":
            return "BC decides, Dijkstra checks (match: %s)" % self.match
        if self.mode == "mppi":
            return "MPPI from BC's path: %d samples x %d steps of %.0f cm, effective wheelbase %.0f cm" % (
                self.mppi.K, self.mppi.H, self.mppi.step, self.mppi.L)
        if self.mode == "lock":
            return "BC picks a Dijkstra path >= %.0f cm and locks it (%.1f s / %.0f deg)" % (
                self.lock_min_cm, self.lock_s, self.lock_turn_deg)
        return ("BC+Dijkstra blend D%d:BC%d" % (round(100 * self.w), round(100 * (1 - self.w)))
                if self.mode == "blend" else "BC+Dijkstra gate")


def draw_decision(img, planner, d):
    """Path the decision rests on: green when BC's input was used, orange when Dijkstra overrode it."""
    import cv2
    h, w = img.shape[:2]
    col = (255, 160, 0) if d.source in ("BC pick, locked", "locked path") else \
        (0, 140, 255) if d.source in ("Dijkstra override", "Dijkstra pick, locked", "Dijkstra, MPPI unsafe", "Dijkstra fallback", "Dijkstra, back to course", "Dijkstra, blend unsafe", "Dijkstra, open floor") else (0, 220, 0)
    pts = [planner.cell_to_pixel(r, c, w, h) for r, c in d.path]
    pts = [p for p in pts if p is not None and 0 <= p[0] < w and 0 <= p[1] < h]
    if len(pts) >= 2:
        cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, col, 2, cv2.LINE_AA)
    return img


BC_PATH_COL, BC_HIT_COL = (255, 120, 0), (40, 40, 255)        # BGR: blue clear part, red after a hit


def bc_path_segments(d):
    """(clear part, part after the first obstacle) of BC's predicted path, as grid cells."""
    if not d.bc_path:
        return [], []
    if d.bc_hit is None:
        return list(d.bc_path), []
    return list(d.bc_path[:d.bc_hit + 1]), list(d.bc_path[d.bc_hit:])


def draw_bc_path(img, planner, d, thickness=2):
    """BC's predicted path on the camera image: blue while clear, red from where it hits an obstacle."""
    import cv2
    h, w = img.shape[:2]
    for seg, col in zip(bc_path_segments(d), (BC_PATH_COL, BC_HIT_COL)):
        pts = [planner.cell_to_pixel(r, c, w, h) for r, c in seg]
        pts = [p for p in pts if p is not None and 0 <= p[0] < w and 0 <= p[1] < h]
        if len(pts) >= 2:
            cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, col, thickness, cv2.LINE_AA)
    return img
