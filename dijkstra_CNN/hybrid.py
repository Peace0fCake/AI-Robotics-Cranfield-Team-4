#!/usr/bin/env python3
"""Behaviour cloning + Dijkstra: the learned driver decides, the planner checks and executes.

  1. The behaviour-cloning (BC) network (train.py, learned from the team's own driving) looks at
     the camera image and outputs P(right), P(straight), P(left) and P(blocked). Its choice of
     direction is the DECISION.
  2. The Dijkstra planner (dijkstra_planner.py) has already searched a top-down map built by the
     floor/obstacle network, with every obstacle grown by half the 29 x 20 cm safety box, and knows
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
    """Inverse of Pure Pursuit (planner_common.pure_pursuit_steer): the bearing (deg, + = left) of the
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


def steer_class(steer_deg, deadband=10.0):
    """-35..35 degrees -> 0 right / 1 straight / 2 left (train.py's class order)."""
    return 1 if abs(steer_deg) < deadband else (2 if steer_deg > 0 else 0)


SOURCES = ("BC", "BC direction, Dijkstra path", "Dijkstra override",       # gate mode (+ "BC" in check)
           "Dijkstra fallback",                                               # check mode
           "blend", "Dijkstra, blend unsafe", "Dijkstra, open floor",         # blend mode
           "blocked")
SHORT = {"BC": "BC", "BC direction, Dijkstra path": "BC dir+path", "Dijkstra override": "override",
         "blend": "blend", "Dijkstra, blend unsafe": "blend unsafe", "Dijkstra, open floor": "open floor",
         "blocked": "blocked", "Dijkstra fallback": "fallback"}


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
        return "BC %s %+.0f | Dijkstra %s %+.0f | final %s %+.0f (%s)" % (
            self.bc_decision, self.bc_steer, self.dijkstra_decision, self.dj_steer,
            self.final_decision, self.steer, SHORT[self.source])


class HybridArbiter:
    """decide(nn, plan) once per frame; keeps running totals of who steered."""

    def __init__(self, planner, straight_bias=0.10, align_tol_deg=15.0, mode="gate", dijkstra_weight=0.75,
                 free_space_frac=0.5, free_space_depth_cm=60.0, temperature=1.0, match="safe"):
        if mode not in ("check", "blend", "gate"):
            raise ValueError("mode must be 'check', 'blend' or 'gate'")
        if match not in ("safe", "direction"):
            raise ValueError("match must be 'safe' or 'direction'")
        self.match = match
        self.planner = planner
        self.straight_bias = straight_bias
        self.align_tol_deg = align_tol_deg
        self.mode = mode
        self.w = float(np.clip(dijkstra_weight, 0.0, 1.0))
        self.free_frac = float(free_space_frac)            # > 1 turns the open-floor rule off
        self.free_depth = float(free_space_depth_cm)
        self.temperature = float(temperature or 1.0)
        self.counts = {k: 0 for k in SOURCES}

    def decide(self, nn, plan):
        """nn = (P right, P straight, P left, P blocked) from the BC network; plan = the Dijkstra
        planner's PlanResult for the same frame."""
        p_r, p_s, p_l = calibrate(*nn[:3], temperature=self.temperature)    # BC's P(blocked) is not used
        prop = bc_steer(p_r, p_s, p_l, self.straight_bias)
        cls = steer_class(prop)
        if plan is None or plan.blocked:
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
        self.counts[d.source] += 1
        return d

    def summary(self):
        """Running shares of who steered, e.g. 'blend 70% | blend unsafe 10% | blocked 20%'."""
        n = max(1, sum(self.counts.values()))
        keys = {"check": ("BC", "Dijkstra fallback", "blocked"),
                "blend": ("blend", "Dijkstra, open floor", "Dijkstra, blend unsafe", "blocked"),
                "gate": ("BC", "BC direction, Dijkstra path", "Dijkstra override", "blocked")}[self.mode]
        return " | ".join("%s %.0f%%" % (SHORT[k], 100 * self.counts[k] / n) for k in keys)

    def label(self):
        if self.mode == "check":
            return "BC decides, Dijkstra checks (match: %s)" % self.match
        return ("BC+Dijkstra blend D%d:BC%d" % (round(100 * self.w), round(100 * (1 - self.w)))
                if self.mode == "blend" else "BC+Dijkstra gate")


def draw_decision(img, planner, d):
    """Path the decision rests on: green when BC's input was used, orange when Dijkstra overrode it."""
    import cv2
    h, w = img.shape[:2]
    col = (0, 140, 255) if d.source in ("Dijkstra override", "Dijkstra fallback", "Dijkstra, blend unsafe", "Dijkstra, open floor") else (0, 220, 0)
    pts = [planner.cell_to_pixel(r, c, w, h) for r, c in d.path]
    pts = [p for p in pts if p is not None and 0 <= p[0] < w and 0 <= p[1] < h]
    if len(pts) >= 2:
        cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, col, 2, cv2.LINE_AA)
    return img
