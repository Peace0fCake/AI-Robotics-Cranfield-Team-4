"""Navigation environment for reinforcement learning, on the team's MuJoCo arena (sim/arena.py).

The policy sees what the real car's pipeline produces, not pixels, so a policy trained here can run on the
car unchanged (rl/nav/policy.py builds the same observation from the real top-down map):

  * depth along N_RAYS rays fanned across the camera's horizontal field of view (64.2 deg), measured from
    the camera; the camera cannot see the floor closer than BLIND_CM to the bumper, so a nearer obstacle reads
    as BLIND_CM (its top is still in view); clipped at MAX_RANGE (the real map is 2 m deep)
  * per ray: 1 if the ray hit a human picture (class-aware clearance, brief section 1.2)
  * the forward sonar (dropouts and noise as on the real car)
  * odometry from GO: where the start is, in the car's frame (dead reckoning, with drift)
  * the previous action, the previous rays
  * a short-term obstacle memory (rl/nav/ray_memory.py, same code on the car): nearest remembered obstacle
    in 13 directions -90..+90 deg - covers the camera's blind zone and the car's sides while turning

The car (kinematic bicycle, car-like, cannot turn on the spot) is driven in decision steps of DT_DECIDE.
Per episode everything uncertain on the real car is randomised: effective wheelbase (0.15-0.50 m: the camera
heading measured ~0.45 m, the geometry says 0.15 m), speed at 30 % power, steering offset, sensor noise,
odometry scale. Obstacles: the arena's printed panes (sim/randomize.py, 1-2 per class) plus 0-4 random
generic obstacles (boxes / cylinders / thin boards of random size and pose), so the policy is not tied to the
three picture types.

Actions (discrete): forward with steering -26, -13, 0, +13, +26 deg (+ = left), reverse with +-20 deg, stop.
Reward: progress towards the finish line, +20 for crossing it, -20 for a collision (episode ends), a
clearance penalty (wider around humans), small costs for time and reversing.
"""

import math
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sim.arena import build_arena, geom_classes, load_config          # noqa: E402
from sim.layout import all_layouts                                     # noqa: E402
from sim.randomize import EpisodeRandomizer                            # noqa: E402
from rl.nav.ray_memory import CAP as MEM_CAP, SECTORS as MEM_SECTORS, RayMemory   # noqa: E402

N_RAYS = 15
HFOV_DEG = 64.2
MAX_RANGE = 2.0          # m, from the camera
BLIND_CM = 38.0          # floor closer than this to the bumper is not seen
CAM_BACK = 0.13          # camera behind the front bumper (measured)
REAR_BACK = 0.19         # rear axle behind the bumper
ENV_LEN, ENV_WID = 0.29, 0.21   # safety box: 26 x 18 cm car (17 cm + 1 cm steer swing) + 1.5 cm per side,
                                # same as the car's footprint.py; from the bumper backwards
RAY_Z = 0.08
DT_SIM, DT_DECIDE = 0.05, 0.2
MAX_T = 120.0
STEERS = (-26.0, -13.0, 0.0, 13.0, 26.0)
ACTIONS = [(1, s) for s in STEERS] + [(-1, 20.0), (-1, -20.0), (0, 0.0)]   # (direction, steer deg); last = stop
N_ACT = len(ACTIONS)
N_GENERIC = 4          # random generic obstacles per episode: 0..n_generic (default 4, up to N_GENERIC_MAX)
N_GENERIC_MAX = 8
N_MEM = len(MEM_SECTORS)
OBS_DIM = 2 * N_RAYS + N_RAYS + N_MEM + 2 + 6 + N_ACT + 1
# Delta steering (steer_mode="delta"): the policy changes the steering by a step instead of picking an angle;
# the driver keeps the running angle (clamped to +-26 deg), so the wheels can't flip lock-to-lock in 0.2 s.
DSTEER = 6.5                                          # deg per 0.2 s decision (full lock from centre in 0.8 s)
DACTIONS = [(1, -2 * DSTEER), (1, -DSTEER), (1, 0.0), (1, DSTEER), (1, 2 * DSTEER),
            (-1, 2 * DSTEER), (-1, -2 * DSTEER), (0, 0.0)]          # (direction, change of steer deg)
STEER_MAX = 26.0
OBS_DIM_DELTA = OBS_DIM + 1                            # + current steering angle / 26


def _rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


class CarNavEnv:
    def __init__(self, seed=0, cfg_path="configs/arena.yaml", generic=True, start_yaw="any",
                 human_flags=True, randomize_dynamics=True, noise="sim", n_generic=N_GENERIC, wheelbase=None,
                 steer_mode="abs", w_jerk=0.05, shield=False, servo_delay=False,
                 scenario_mix=None, w_straight=0.0):
        self.servo_delay = bool(servo_delay)
        self.steer_mode, self.w_jerk, self.shield = steer_mode, float(w_jerk), bool(shield)
        # training curriculum: {"normal": p, "straight": p, "centre": p}. None = always normal arenas.
        #   straight: empty arena, start roughly facing the line -> learn to drive straight to the finish
        #   centre:   no pictures, 2-4 random obstacles on the arena centre line -> learn to go round them
        self.scenario_mix = dict(scenario_mix) if scenario_mix else None
        self.w_straight = float(w_straight)   # penalty for steering when the way ahead is clear
        self.scenario = "normal"
        self.actions = DACTIONS if steer_mode == "delta" else ACTIONS
        self.obs_dim = OBS_DIM_DELTA if steer_mode == "delta" else OBS_DIM
        self.steer_cmd, self.prev_dsteer = 0.0, 0.0
        self.cfg = load_config(cfg_path)
        self.layout = all_layouts(self.cfg)[0]                     # the straight 1.5 m x 3 m arena
        model, data, spec = self._build(generic)
        self.m, self.d = model, data
        self.rand = EpisodeRandomizer(model, self.cfg, self.layout)
        self.cls = geom_classes(model)
        self.rng = np.random.default_rng(seed)
        self.generic, self.start_yaw, self.human_flags = generic, start_yaw, human_flags
        self.randomize_dynamics = randomize_dynamics
        self.n_generic, self.fixed_wheelbase = n_generic, wheelbase
        # map noise: "sim" (v1) or "real" - matched to the real map vs the sonar on 120 recorded frames
        # (centre-ray error: median +2 cm, mean abs 20 cm)
        self.noise = {"sim": (0.05, 0.0, 0.03, 0.02), "real": (0.10, 0.06, 0.05, 0.04)}[noise]
        self.finish_x = float(self.cfg["layout"]["finish_line_x"])
        # rays: everything but the robot (group 3) and the floor/carpet planes (horizontal rays never hit them)
        self.geomgroup = np.array([1, 1, 1, 0, 1, 1], np.uint8)
        self.ray_ang = np.radians(np.linspace(-HFOV_DEG / 2, HFOV_DEG / 2, N_RAYS))
        # collision probe points: perimeter of the envelope (bumper frame: x forward, y left)
        pts = []
        for x in np.linspace(0, -ENV_LEN, 7):
            pts += [(x, ENV_WID / 2), (x, -ENV_WID / 2)]
        for y in np.linspace(-ENV_WID / 2, ENV_WID / 2, 5)[1:-1]:
            pts += [(0.0, y), (-ENV_LEN, y)]
        self.probe = np.array(pts)
        self.probe_c = np.array([-ENV_LEN / 2, 0.0])                   # envelope centre
        self._gid = np.zeros(1, np.int32)
        self.paper_pane = {}                     # paper sheet geom -> pane index (its class is set per episode)
        for g in range(model.ngeom):
            nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith("pane_") and nm.endswith("_paper"):
                self.paper_pane[g] = int(nm.split("_")[1])
        self.pane_cls = {}

    # ------------------------------------------------------------------ model
    def _build(self, generic):
        import sim.arena as A
        layout = self.layout
        spec = mujoco.MjSpec()
        spec.modelname = "nav"
        A.add_floor(spec, self.cfg, layout)
        A.add_walls(spec, self.cfg, layout)
        A.add_room(spec, self.cfg, layout)
        A.add_panes(spec, self.cfg)
        A.add_robot_camera(spec, self.cfg)
        if generic:                              # random generic obstacles, parked below the floor when unused
            for i in range(N_GENERIC_MAX):
                b = spec.worldbody.add_body(name=f"generic_{i}", mocap=True, pos=[0, 0, -10])
                b.add_geom(name=f"generic_{i}_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.1],
                           rgba=[0.6, 0.5, 0.3, 1])
        model = spec.compile()
        sides = self.cfg["walls"].get("sides", {})
        for k, seg in enumerate(layout.segments):
            if not seg.finish:
                kind = sides.get(seg.side, "boxes")
                A.set_segment(model, self.cfg, layout, k, "boxes" if kind == "open" else kind)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        return model, data, spec

    def _place_centre(self):
        """2-4 random obstacles on the arena centre line (|y| < 0.10 m), spaced along x."""
        m, d = self.m, self.d
        self.generic_info = []
        n = int(self.rng.integers(2, 5))
        xs = []
        for _ in range(n):
            for _try in range(100):
                x = self.rng.uniform(-0.35, 1.2)
                if all(abs(x - a) > 0.40 for a in xs):
                    xs.append(x)
                    break
        for i in range(N_GENERIC_MAX):
            mid = m.body(f"generic_{i}").mocapid[0]
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"generic_{i}_box")
            if i >= len(xs):
                d.mocap_pos[mid] = [0, 0, -10]
                continue
            x, y = xs[i], self.rng.uniform(-0.10, 0.10)
            kind = self.rng.choice(["box", "cyl", "board"])
            if kind == "box":
                sx, sy = self.rng.uniform(0.06, 0.18, 2)
                m.geom_type[g], m.geom_size[g] = mujoco.mjtGeom.mjGEOM_BOX, [sx, sy, 0.12]
            elif kind == "cyl":
                r = self.rng.uniform(0.05, 0.13)
                m.geom_type[g], m.geom_size[g] = mujoco.mjtGeom.mjGEOM_CYLINDER, [r, 0.12, 0]
            else:
                m.geom_type[g], m.geom_size[g] = mujoco.mjtGeom.mjGEOM_BOX, [0.005, self.rng.uniform(0.10, 0.22), 0.12]
            m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
            d.mocap_pos[mid] = [x, y, 0.12]
            yaw = self.rng.uniform(0, math.pi)
            d.mocap_quat[mid] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            self.generic_info.append({"kind": str(kind), "x": x, "y": y})

    def _clear_generic(self):
        self.generic_info = []
        if not self.generic:
            return
        for i in range(N_GENERIC_MAX):
            self.d.mocap_pos[self.m.body(f"generic_{i}").mocapid[0]] = [0, 0, -10]

    def _place_generic(self, panes):
        m, d = self.m, self.d
        placed = [(p["x"], p["y"]) for p in panes]
        self.generic_info = []
        if not self.generic:                     # built without generic obstacle bodies
            return
        n = self.rng.integers(0, self.n_generic + 1) if self.generic else 0
        for i in range(N_GENERIC_MAX):
            mid = m.body(f"generic_{i}").mocapid[0]
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"generic_{i}_box")
            if i >= n:
                d.mocap_pos[mid] = [0, 0, -10]
                continue
            kind = self.rng.choice(["box", "cyl", "board"])
            for _ in range(100):
                x, y = self.rng.uniform(-0.45, 1.3), self.rng.uniform(-0.6, 0.6)
                if all(math.hypot(x - a, y - b) > 0.32 for a, b in placed):
                    break
            if kind == "box":
                sx, sy = self.rng.uniform(0.03, 0.15, 2)
                m.geom_type[g], m.geom_size[g] = mujoco.mjtGeom.mjGEOM_BOX, [sx, sy, 0.12]
            elif kind == "cyl":
                r = self.rng.uniform(0.03, 0.10)
                m.geom_type[g], m.geom_size[g] = mujoco.mjtGeom.mjGEOM_CYLINDER, [r, 0.12, 0]
            else:
                m.geom_type[g], m.geom_size[g] = mujoco.mjtGeom.mjGEOM_BOX, [0.005, self.rng.uniform(0.08, 0.2), 0.12]
            m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
            d.mocap_pos[mid] = [x, y, 0.12]
            yaw = self.rng.uniform(0, math.pi)
            d.mocap_quat[mid] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            placed.append((x, y))
            self.generic_info.append({"kind": str(kind), "x": x, "y": y})

    # ------------------------------------------------------------------ sensing
    def _ray(self, p, ang):
        """distance from p (x, y) along world angle ang to the first obstacle, and that geom's class."""
        dist = mujoco.mj_ray(self.m, self.d, np.array([p[0], p[1], RAY_Z]),
                             np.array([math.cos(ang), math.sin(ang), 0.0]), self.geomgroup, 1, -1, self._gid)
        g = int(self._gid[0])
        c = self.cls.get(g, "") if g >= 0 else ""
        if c == "paper":
            c = self.pane_cls.get(self.paper_pane.get(g), "paper")
        return (dist if dist >= 0 else 99.0), c

    def _pose_points(self):
        """bumper (x, y), camera (x, y), heading"""
        h = self.yaw
        f = np.array([math.cos(h), math.sin(h)])
        bumper = self.rear + f * REAR_BACK
        return bumper, bumper - f * CAM_BACK, f

    def _collides(self):
        bumper, _, f = self._pose_points()
        R = _rot(self.yaw)
        c = bumper + R @ self.probe_c
        for q in self.probe:
            w = bumper + R @ q
            v = w - c
            L = float(np.hypot(*v))
            dist, cl = self._ray(c, math.atan2(v[1], v[0]))
            if dist < L:
                self.coll_cls, self.coll_pt = cl, tuple(q)
                return True
        return False

    def _sense(self):
        _, cam, _ = self._pose_points()
        depth, human = np.zeros(N_RAYS), np.zeros(N_RAYS)
        for i, a in enumerate(self.ray_ang):
            dist, c = self._ray(cam, self.yaw + a)
            # camera cannot see floor within BLIND_CM of the bumper: a nearer obstacle reads as that distance
            blind = (CAM_BACK + BLIND_CM / 100.0) / max(0.3, math.cos(a))
            dist = max(dist, blind) if dist < 98 else MAX_RANGE
            depth[i] = min(MAX_RANGE, dist)
            human[i] = 1.0 if (c == "human" and dist < MAX_RANGE) else 0.0
        # map errors on the real car: noise, occasional missed / phantom obstacles
        rel, add, p_miss, p_ghost = self.noise
        hit = depth < MAX_RANGE - 1e-6
        depth = depth * self.rng.normal(1.0, rel, N_RAYS) + hit * self.rng.normal(0.0, add, N_RAYS)
        miss = self.rng.random(N_RAYS) < p_miss
        depth[miss] = MAX_RANGE
        ghost = self.rng.random(N_RAYS) < p_ghost
        depth[ghost] = self.rng.uniform(0.5, MAX_RANGE, ghost.sum())
        depth = np.clip(depth, 0.0, MAX_RANGE)
        # sonar: straight ahead from the bumper, 15 % dropouts (angled panes), ~1 cm noise
        bumper, _, _ = self._pose_points()
        s, _ = self._ray(bumper, self.yaw)
        sonar = s + self.rng.normal(0, 0.01) if (s < 2.5 and self.rng.random() > 0.15) else None
        mode = getattr(self, "flag_mode", "true")
        if mode == "all":
            human = (depth < MAX_RANGE - 1e-6).astype(float)
        elif mode == "none":
            human = np.zeros(N_RAYS)
        return depth, human, sonar

    # ------------------------------------------------------------------ episode
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        info = self.rand.reset(self.d, self.rng)
        self.scenario = "normal"
        if self.scenario_mix:
            names = list(self.scenario_mix)
            pr = np.array([self.scenario_mix[k] for k in names], float)
            self.scenario = str(self.rng.choice(names, p=pr / pr.sum()))
        if self.scenario in ("straight", "centre"):        # remove the picture obstacles
            from sim.arena import set_pane
            for k in range(self.cfg["panes"]["max_count"]):
                set_pane(self.m, self.d, self.cfg, k, None)
            info["panes"] = []
        self.panes = info["panes"]
        self.pane_cls = {p["pane"]: p["class"] for p in self.panes}
        if self.scenario == "centre":
            self._place_centre()
        elif self.scenario == "straight":
            self._clear_generic()
        else:
            self._place_generic(self.panes)
        mujoco.mj_forward(self.m, self.d)
        r = info["robot"]
        yaw = math.radians(r["yaw_deg"])
        if self.scenario == "straight":
            yaw = math.radians(self.rng.uniform(-90, 90))
        elif self.scenario == "centre":
            yaw = math.radians(self.rng.uniform(-90, 90))
        elif self.start_yaw == "any":
            yaw = self.rng.uniform(-math.pi, math.pi)
        self.yaw = yaw
        f = np.array([math.cos(yaw), math.sin(yaw)])
        self.rear = np.array([r["x"], r["y"]]) - f * REAR_BACK
        rd = self.randomize_dynamics
        self.wheelbase = self.rng.uniform(0.15, 0.50) if rd else 0.45
        if self.fixed_wheelbase:
            self.wheelbase = self.fixed_wheelbase
        self.speed = self.rng.uniform(0.15, 0.28) if rd else 0.216      # m/s at 30 % power
        self.steer_off = self.rng.normal(0, 2.0) if rd else 0.0
        # servo + command latency: the wheels follow the commanded angle with a first-order lag (time constant
        # 0.05-0.2 s per episode) and at most ~300 deg/s, so a steering command takes effect gradually
        self.servo_tau = self.rng.uniform(0.05, 0.20) if (rd and self.servo_delay) else 0.0
        self.steer_act = 0.0
        self.odo_scale = self.rng.uniform(0.75, 1.25) if rd else 1.0
        self.odo_drift = self.rng.normal(0, 0.03) if rd else 0.0        # rad/m heading drift
        self.t, self.prev_a = 0.0, 2
        self.steer_cmd, self.prev_dsteer = 0.0, 0.0
        self.odo = np.zeros(2)                                          # estimated position from GO (start frame)
        self.odo_yaw = 0.0
        self.start_yaw0 = yaw
        self.x_best = self._bumper_x()
        # a start that already collides (random yaw against a wall): nudge until free
        for _ in range(20):
            if not self._collides():
                break
            self.rear += self.rng.normal(0, 0.05, 2)
        # how "human" obstacles are flagged on the car varies: a detector (true flags), the safe default
        # --rl-human all (every obstacle flagged), or none - train on all three
        self.flag_mode = self.rng.choice(["true", "all", "none"], p=[0.5, 0.3, 0.2]) if self.human_flags else "none"
        self.depth, self.human, self.sonar = self._sense()
        self.prev_depth = self.depth.copy()
        self.mem = RayMemory()
        self.mem.add(self.depth, self.ray_ang, MAX_RANGE, self._odo_pose(), self.t)
        self.n_rev, self.n_coll_near = 0, 0
        return self._obs()

    def _odo_pose(self):
        return (float(self.odo[0]), float(self.odo[1]), float(self.odo_yaw))

    def _bumper_x(self):
        return float(self._pose_points()[0][0])

    def _obs(self):
        a = np.zeros(N_ACT)
        a[self.prev_a] = 1.0
        # vector from the car back to the start, in the car's (estimated) frame
        R = _rot(-self.odo_yaw)
        back = R @ (-self.odo)
        dist = float(np.hypot(*self.odo))
        son = (self.sonar / 2.0, 1.0) if self.sonar is not None else (1.25, 0.0)
        odo = [back[0] / 3.0, back[1] / 3.0, dist / 3.0, math.cos(self.odo_yaw), math.sin(self.odo_yaw),
               min(1.0, self.t / MAX_T)]
        mem = self.mem.query(self._odo_pose()) / MEM_CAP
        o = np.concatenate([self.depth / MAX_RANGE, self.prev_depth / MAX_RANGE, self.human, mem,
                            np.array(son), np.array(odo), a, [min(1.0, self.n_rev / 20.0)]])
        if self.steer_mode == "delta":
            o = np.append(o, self.steer_cmd / STEER_MAX)
        return o.astype(np.float32)

    def allowed(self, obs):
        from rl.nav.shield import allowed
        if not self.shield:
            return np.ones(len(self.actions), bool)
        return allowed(obs, self.actions, self.steer_mode == "delta",
                       rear_m=self.mem.rear_clearance(self._odo_pose()))

    def step(self, act):
        direction, steer = self.actions[act]
        dsteer = 0.0
        if self.steer_mode == "delta":            # the driver accumulates and clamps the steering angle
            dsteer = steer if direction != 0 else 0.0
            self.steer_cmd = float(np.clip(self.steer_cmd + dsteer, -STEER_MAX, STEER_MAX))
            steer = self.steer_cmd
        if direction > 0 and self.sonar is not None and self.sonar < 0.10:
            direction = 0                        # the car's hard safety veto (RLDriver.step, --stop-cm 10)
        self.applied_steer = float(steer) if direction != 0 else getattr(self, "applied_steer", 0.0)
        x0 = self._bumper_x()
        n = int(round(DT_DECIDE / DT_SIM))
        collided = False
        for _ in range(n):
            v = direction * self.speed * self.rng.normal(1.0, 0.05)
            if self.servo_tau > 0:
                tgt = steer if direction != 0 else self.steer_act
                step_ = (tgt - self.steer_act) * (1.0 - math.exp(-DT_SIM / self.servo_tau))
                self.steer_act += float(np.clip(step_, -300.0 * DT_SIM, 300.0 * DT_SIM))
            else:
                self.steer_act = steer
            delta = math.radians(self.steer_act + self.steer_off)
            ds = v * DT_SIM
            dyaw = ds / self.wheelbase * math.tan(delta)
            self.rear = self.rear + ds * np.array([math.cos(self.yaw + dyaw / 2), math.sin(self.yaw + dyaw / 2)])
            self.yaw = (self.yaw + dyaw + math.pi) % (2 * math.pi) - math.pi
            # dead reckoning as on the car: commanded speed x scale error, heading from the camera (drift)
            dso = direction * 0.216 * DT_SIM * self.odo_scale
            self.odo_yaw += dyaw + self.odo_drift * abs(dso)
            self.odo += dso * np.array([math.cos(self.odo_yaw), math.sin(self.odo_yaw)])
            self.t += DT_SIM
            if self._collides():
                collided = True
                break
        self.prev_depth = self.depth
        self.depth, self.human, self.sonar = self._sense()
        self.mem.add(self.depth, self.ray_ang, MAX_RANGE, self._odo_pose(), self.t)
        x1 = self._bumper_x()
        # ---- reward
        r = 0.0
        if x1 > self.x_best:                     # progress: only new ground counts (no farming back and forth)
            r += 10.0 * (x1 - self.x_best)
            self.x_best = x1
        r -= 0.02                                # time
        if direction == 0:
            r -= 0.02
        if direction < 0:
            r -= 0.03
            self.n_rev += 1
        else:
            self.n_rev = max(0, self.n_rev - 1)
        if act != self.prev_a and self.actions[act][0] != self.actions[self.prev_a][0]:
            r -= 0.02                            # direction changes (smoothness)
        if self.steer_mode == "delta":           # steering jerk: change of the steering rate
            r -= self.w_jerk * ((dsteer - self.prev_dsteer) / (2 * DSTEER)) ** 2
            self.prev_dsteer = dsteer
        if self.w_straight > 0 and direction > 0:   # steering with a clear way ahead = wandering
            front = self.depth[np.abs(self.ray_ang) < math.radians(30)]
            if front.size and front.min() > 0.6:
                r -= self.w_straight * (self.applied_steer / STEER_MAX) ** 2
        near = self._clearance()
        for cls_, (d_lim, w) in {"human": (0.35, 0.6), "other": (0.15, 0.3)}.items():
            dmin = near.get(cls_, 9.0)
            if dmin < d_lim:
                r -= w * (d_lim - dmin) / d_lim
        self.prev_a = act
        done, success = False, False
        if collided:
            r -= 20.0
            done = True
        elif x1 >= self.finish_x:
            r += 20.0
            done, success = True, True
        elif self.t >= MAX_T:
            done = True
        info = {"success": success, "collision": collided, "t": self.t, "x": x1}
        return self._obs(), r, done, info

    def _clearance(self):
        """closest obstacle distance to the envelope, by class (human / other), from 12 rays around it."""
        bumper, _, _ = self._pose_points()
        R = _rot(self.yaw)
        c = bumper + R @ self.probe_c
        out = {}
        for k in range(16):
            ang = self.yaw + k * math.pi / 8
            dist, cl = self._ray(c, ang)
            # distance from the centre to the envelope edge along this direction
            la, lb = abs(math.cos(k * math.pi / 8)), abs(math.sin(k * math.pi / 8))
            edge = min(ENV_LEN / 2 / max(la, 1e-6), ENV_WID / 2 / max(lb, 1e-6))
            gap = dist - edge
            key = "human" if cl == "human" else "other"
            out[key] = min(out.get(key, 9.0), gap)
        return out

    # ------------------------------------------------------------------ helpers
    def state(self):
        b, cam, f = self._pose_points()
        return {"bumper": b.tolist(), "yaw_deg": math.degrees(self.yaw), "t": self.t}
