"""Gymnasium environment: drive from the start plaque across the finish line past the sheets.

Each step (dt, 10 Hz by default):
  action [steer, speed] in [-1, 1], as the robot's Pico drive command:
    steer * 35 -> steering servo degrees (+ = left); speed * power_max -> motor power % (+ = forward,
    - = reverse, 0 = stop; below power_min the car does not move)
    -> steering servo (rate-limited) and motor (first-order lag), with per-episode gain/bias
       errors the robot does not know about, and sometimes one extra step of latency
    -> the Pico's sonar guard: a forward command is refused if the sonar reads under guard_cm
    -> kinematic bicycle model about the rear axle (low speed, no slip)
    -> robot camera render (sensor turned with the steering, blurred) -> frozen encoder -> head_obs
       -> encoder-error model (HeadNoise)
    -> ultrasonic (HC-SR04 on a servo): aimed along the steering in 15 deg steps (max +-30 deg,
       moved at most every 0.25 s), pinged at ping_hz, held between pings, invalid right after
       the servo moved; noise, dropouts, no echo from paper at a steep angle
    -> reward, termination

Observations (Dict):
  actor   what the robot has (rl/obs.py), `stack` frames
  critic  actor + privileged state for the value function only: true pose, speed, steering,
          a 15-ray scan with the class of what each ray hits, the per-episode error draws

Robot pose state: rear-axle centre (x, y) and heading psi. Offsets along the robot axis are
taken from configs/arena.yaml (robot frame origin at the front bumper).

Starts (env.start in the training config; without it, the older starts of configs/arena_v4.yaml):
  test      as in the test (configs/arena.yaml layout.start): anywhere on the first plaque, at any
            heading except towards the exit; the robot is not told its heading (obs.heading since_start)
  anywhere  anywhere the robot fits before the finish, mostly facing the finish (training only)
  A share `test_like_prob` of training episodes use test starts; rl/evaluate.py uses only test starts.

The scene (walls, boxes, sheet sizes, floor marks, light) is rebuilt every `episodes_per_scene`
episodes, as a new renderer costs about 0.4 s; in between, the sheets are moved to new
positions by editing the compiled model.

Curriculum (`curriculum:` in the training config, D-032): every scene holds max_per_class sheets of
each class, and each episode uses only some of them, picked at random (so random classes, at most
max_per_class of each); the rest are parked under the floor, out of the camera's view, the rays and
the collision checks. The number of sheets follows the level that rl/ppo.py sets with set_level():
levels[level], or with probability easier_prob a lower level's count; at the last level a mix
(final_counts, final_weights).
"""

import copy
import math
from collections import deque

import sim  # noqa: F401  (selects the GL backend before mujoco is imported)
import gymnasium as gym
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from rl import geometry as geo
from rl.obs import Encoder, HeadNoise, actor_frame, apply_encoder_meta, frame_size, frames_back
from sim.arena import (CLASSES, PANE_GROUP, arena_bounds, axis_quat, build_scene, face_quat, geom_classes,
                       load_config, pane_face, pane_of_geom, pane_pitch, qmul, set_robot_pose)



def three_state_power(ts, speed_action, steer_deg, max_steer_deg):
    """env.robot.speed_mode three_state (D-041): the speed action picks reverse, stop or forward, at the
    powers measured to give about ts['speed'] m/s on the car. |action| < threshold = stop. Forward power
    rises linearly with the steering from forward_power[0] (straight) to forward_power[1] (full lock), as
    the car needs more in turns. deploy/pi/run_policy.py does the same from the policy spec."""
    th = ts["threshold"]
    if speed_action >= th:
        lo, hi = ts["forward_power"]
        return int(round(lo + (hi - lo) * min(1.0, abs(steer_deg) / max_steer_deg)))
    if speed_action <= -th:
        return -int(ts["reverse_power"])
    return 0


LIDAR_KINDS = ("solid", "human", "car", "building")      # one-hot of what a critic ray hits
PARK_Z = -50.0          # height of sheets not used in an episode: under the floor, which hides them


def _u(rng, r):
    return float(rng.uniform(r[0], r[1])) if isinstance(r, (list, tuple)) else float(r)


class ArenaNavEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg, seed=0, arena_cfg=None, encoder=None):
        """cfg: the training config dict (configs/train_policy.yaml). encoder: an object mapping a
        rendered RGB frame to 48 head_obs values (default: ONNX from cfg['encoder'])."""
        if "n_bins" not in cfg.get("obs", {}):
            apply_encoder_meta(cfg)                    # bins / distance range of the encoder in use
        self.cfg = cfg
        self.ec, self.oc, self.rw = cfg["env"], cfg["obs"], cfg["reward"]
        self.acfg = arena_cfg or load_config(cfg.get("arena_config", "configs/arena.yaml"))
        self.cur = cfg.get("curriculum") or {}
        if not self.cur.get("enabled"):
            self.cur = {}
        self.n_levels = len(self.cur["levels"]) if self.cur else 1
        self.level = 0
        if self.cur:                                   # every scene holds the most sheets an episode can use
            self.acfg = copy.deepcopy(self.acfg)
            k = int(self.cur.get("max_per_class", 2))
            self.acfg["panes"]["count_per_class"] = [k, k]
        self.rng = np.random.default_rng(seed)
        cam = self.acfg["camera"]
        self.crop = tuple(cam["crop_rows"])
        self.W, self.H = cam["render_width"], cam["render_height"]
        self.encoder = encoder or Encoder(cfg["encoder"], self.crop)
        self.noise = HeadNoise(self.ec.get("encoder_noise"), self.rng)

        r = self.acfg["robot"]
        self.L = r["wheelbase"]
        rear_x = r["front_axle_x"] - r["wheelbase"]                       # rear axle, from the bumper
        self.off_bumper = -rear_x                                           # rear axle -> bumper
        self.off_cam = r["camera_x"] - rear_x
        self.off_centre = -r["length"] / 2 - rear_x
        self.off_pivot = r["ultrasonic"]["pivot_x"] - rear_x                # rear axle -> servo pivot
        self.half_len, self.half_wid = r["collision_length"] / 2, r["collision_width"] / 2
        self.max_steer = math.atan(r["wheelbase"] / r["min_turn_radius"])
        rc = self.ec["robot"]
        tab = np.array(rc["speed_at_power"], float)
        self.pow_tab, self.speed_tab = tab[:, 0], tab[:, 1]
        self.v_max = float(np.interp(rc["power_max"], self.pow_tab, self.speed_tab))
        self.three = rc.get("three_state") if rc.get("speed_mode") == "three_state" else None   # D-041
        if self.three:
            self.v_max = float(self.three["speed"])
        self.us = r["ultrasonic"]
        self.bounds = arena_bounds(self.acfg)
        self.finish_x = self.acfg["layout"]["finish_line_x"]

        self.back = frames_back(self.oc)                  # steps back of each actor frame, oldest first
        self.stack = len(self.back)
        fs = frame_size(self.oc)
        self.n_lidar = int(self.oc.get("lidar_rays", 15))
        n_priv = 7 + self.n_lidar * (1 + len(LIDAR_KINDS)) + 5
        # obs.actor_privileged (D-045, diagnostic only, not deployable): the actor also gets the critic's
        # privileged inputs (true pose, 180 deg range scan with classes), as an upper bound on what better
        # perception could give
        self.actor_priv = bool(self.oc.get("actor_privileged", False))
        n_act = fs * self.stack + (n_priv if self.actor_priv else 0)
        self.observation_space = gym.spaces.Dict(dict(
            actor=gym.spaces.Box(-np.inf, np.inf, (n_act,), np.float32),
            critic=gym.spaces.Box(-np.inf, np.inf, (n_act + n_priv,), np.float32)))
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

        self.scene = None
        self.cam = None
        self.episodes_in_scene = 0

    # ------------------------------------------------------------------ scene

    def _new_scene(self):
        if self.cam is not None:
            self.cam.close()
        self.scene = build_scene(self.acfg, self.rng, offscreen=(self.W, self.H))
        m = self.scene.model
        self.cam = mujoco.Renderer(m, self.H, self.W)
        self.sensor_geom = m.geom("ultrasonic").id
        self.cam_id = m.camera(self.acfg["camera"]["name"]).id
        self.f_px = 0.5 * self.H / math.tan(math.radians(m.cam_fovy[self.cam_id]) / 2)
        self._signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        self.sensor_body = m.body("sensor").id
        labels = geom_classes(m)
        self.floorlike = np.array([labels[g] in ("floor", "carpet") for g in range(m.ngeom)])
        pog = pane_of_geom(m)
        panes = self.scene.layout["panes"]
        kind = np.zeros(m.ngeom, np.int32)                               # index into LIDAR_KINDS
        for g in range(m.ngeom):
            if pog[g] >= 0:
                kind[g] = LIDAR_KINDS.index(panes[pog[g]]["cls"])
        self.geom_kind, self.pane_of_geom = kind, pog
        self.pane_body = [m.body(f"pane_{j}").id for j in range(len(panes))]
        self.pane_strips = []                                             # contact-shadow geoms per pane
        for j in range(len(panes)):
            strips = []
            for side in "fb":
                for layer in range(3):
                    name = f"decal_cs_pane_{j}{side}_{layer}"
                    try:
                        strips.append((side, m.geom(name).id))
                    except KeyError:
                        pass
            self.pane_strips.append(strips)
        self.strip_z = {g: float(m.geom_pos[g][2]) for strips in self.pane_strips for _, g in strips}
        self.active = list(range(len(panes)))                            # sheets used in this episode
        self.pane_cls = [p["cls"] for p in panes]                         # their classes, as pane_polys
        self.box_polys = []
        for b in self.scene.layout["boxes"]:
            n = np.array([math.cos(b["face"]), math.sin(b["face"])])
            t = np.array([-n[1], n[0]])
            c = np.array(b["pos"][:2])
            hx, hz = b["half"][0], b["half"][2]
            self.box_polys.append(np.array([c + t * hx + n * hz, c - t * hx + n * hz,
                                            c - t * hx - n * hz, c + t * hx - n * hz]))
        self.episodes_in_scene = 0

    def _place_panes(self, poses):
        """Move the sheets (and their contact shadows) to new floor poses without recompiling.
        A pose of None parks that sheet under the floor (not used in this episode)."""
        m = self.scene.model
        for j, pose in enumerate(poses):
            if pose is None:
                m.body_pos[self.pane_body[j]] = [0.0, 0.0, PARK_Z]
                for _, g in self.pane_strips[j]:
                    m.geom_pos[g][2] = PARK_Z
                continue
            x, y, face, pitch, roll = pose
            p = self.scene.layout["panes"][j]
            p.update(x=x, y=y, face=face, pitch=pitch, roll=roll)
            b = self.pane_body[j]
            m.body_pos[b] = [x, y, p["base"]]
            m.body_quat[b] = qmul(qmul(face_quat(face), axis_quat((1, 0, 0), -pitch)), axis_quat((0, 0, 1), roll))
            for side, g in self.pane_strips[j]:
                f = face if side == "f" else face + math.pi
                w = 2 * m.geom_size[g][1]
                m.geom_pos[g] = [x + math.cos(f) * w / 2, y + math.sin(f) * w / 2, self.strip_z[g]]
                m.geom_quat[g] = axis_quat((0, 0, 1), f + math.pi / 2)

    def _sample_pane_poses(self):
        """New floor poses for the sheets in self.active, None for the others.
        With env.sheet_gaps (D-040), every gap between two sheets, and between a sheet and the nearer side
        of the arena, is either open (>= `open`, wide enough for the car) or closed (<= `closed`): no gaps
        that look passable but are not. Without it: pane centres min_spacing apart, as before."""
        sg = self.ec.get("sheet_gaps")
        if sg:
            return self._sample_pane_poses_gaps(sg)
        pc = self.acfg["panes"]
        xn, xp, yn, yp = self.bounds
        pl = pc["placement"]
        x_lo, x_hi = xn + self.acfg["layout"]["clear_zone"], min(self.finish_x, xp) - pl["wall_margin"]
        y_lo, y_hi = yn + pl["wall_margin"], yp - pl["wall_margin"]
        out, pts = [], []
        pose = pc["pose"]
        active = set(self.active)
        for j in range(len(self.scene.layout["panes"])):
            if j not in active:
                out.append(None)
                continue
            for _try in range(200):
                q = np.array([self.rng.uniform(x_lo, x_hi), self.rng.uniform(y_lo, y_hi)])
                if all(np.linalg.norm(q - p) >= pl["min_spacing"] for p in pts):
                    break
            pts.append(q)
            out.append((float(q[0]), float(q[1]), pane_face(pose, self.rng), pane_pitch(pose, self.rng),
                        math.radians(_u(self.rng, pose["roll_deg"]))))
        return out

    def _sample_pane_poses_gaps(self, sg):
        """Sheets placed one by one (sg['tries'] each) so that each gap is open or closed (see above). If a
        sheet finds no place, the whole layout starts again (sg['layouts'] times); after that the layout with
        the fewest bad gaps is used and counted in self.gap_fallbacks."""
        pc, rng = self.acfg["panes"], self.rng
        xn, xp, yn, yp = self.bounds
        pl, pose = pc["placement"], pc["pose"]
        x_lo, x_hi = xn + self.acfg["layout"]["clear_zone"], min(self.finish_x, xp) - pl["wall_margin"]
        y_lo, y_hi = yn + pl["wall_margin"], yp - pl["wall_margin"]
        g_open, g_closed = sg["open"], sg.get("closed", 0.0)
        walls = sg.get("walls", True)
        panes = self.scene.layout["panes"]

        def bad(g):                                           # closed 0: only open gaps (no overlapping sheets)
            return g < g_open and not (g_closed > 0 and g <= g_closed)

        best, best_bad = None, None
        for _layout in range(sg.get("layouts", 20)):
            poses, polys, n_bad = {}, [], 0
            for j in self.active:
                cand, cand_bad = None, None
                for _try in range(sg.get("tries", 100)):
                    ps = (float(rng.uniform(x_lo, x_hi)), float(rng.uniform(y_lo, y_hi)), pane_face(pose, rng),
                          pane_pitch(pose, rng), math.radians(_u(rng, pose["roll_deg"])))
                    poly = self._footprint(panes[j], np.array([ps[0], ps[1], panes[j]["base"]]), self._pose_mat(ps))
                    nb = sum(bad(geo.gap(poly, q)) for q in polys)
                    if walls:
                        nb += bad(min((poly[:, 1] - yn).min(), (yp - poly[:, 1]).min()))
                    if cand_bad is None or nb < cand_bad:
                        cand, cand_bad = (ps, poly), nb
                    if nb == 0:
                        break
                poses[j] = cand[0]
                polys.append(cand[1])
                n_bad += cand_bad
                if cand_bad and _layout < sg.get("layouts", 20) - 1:
                    break                                     # start the layout again
            if len(poses) == len(self.active) and (best_bad is None or n_bad < best_bad):   # the last try is
                best, best_bad = poses, n_bad                                              # always complete
            if best_bad == 0:
                break
        if best_bad:
            self.gap_fallbacks = getattr(self, "gap_fallbacks", 0) + 1
        return [best.get(j) for j in range(len(panes))]

    @staticmethod
    def _pose_mat(ps):
        """World rotation of a sheet body at pose (x, y, face, pitch, roll), as _place_panes sets it."""
        _, _, face, pitch, roll = ps
        q = qmul(qmul(face_quat(face), axis_quat((1, 0, 0), -pitch)), axis_quat((0, 0, 1), roll))
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        return R.reshape(3, 3)

    @staticmethod
    def _footprint(p, o, R):
        """Floor footprint of sheet p with its body at o, rotation R: its bottom edge and its top edge
        projected down (lean), widened by any cardboard sticking out at the sides."""
        bk = p.get("backing") or {}
        xl, xr = -p["paper_w"] / 2 - max(0.0, bk.get("l", 0.0)), p["paper_w"] / 2 + max(0.0, bk.get("r", 0.0))
        pts = [o + R @ np.array([x, sy * p["paper_h"], 0.0]) for sy in (0, 1) for x in (xl, xr)]
        q = np.array([pt[:2] for pt in pts])
        q = q[[0, 1, 3, 2]]                                            # convex order
        if np.ptp(q[:, 0]) < 1e-6 and np.ptp(q[:, 1]) < 1e-6:
            q = q + np.array([[1e-4, 0], [-1e-4, 0], [0, 1e-4], [0, -1e-4]])
        return q

    def _pane_polys(self):
        """Floor footprint of each sheet in this episode (self.active), from the simulated poses."""
        d = self.scene.data
        return [self._footprint(self.scene.layout["panes"][j], d.xpos[self.pane_body[j]],
                                d.xmat[self.pane_body[j]].reshape(3, 3)) for j in self.active]

    def _path_exists(self, start_xy):
        """Coarse check that a robot-wide corridor leads from the start to the finish line."""
        res, r = 0.025, self.ec.get("path_clearance", 0.11)
        xn, xp, yn, yp = self.bounds
        xs = np.arange(xn + res / 2, self.finish_x, res)
        ys = np.arange(yn + res / 2, yp, res)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        P = np.stack([X.ravel(), Y.ravel()], 1)
        free = (P[:, 1] > yn + r) & (P[:, 1] < yp - r)
        for poly in self.pane_polys + self.box_polys:
            c, rad = geo.radius(poly)
            near = np.linalg.norm(P - c, axis=1) < rad + r
            if not near.any():
                continue
            dmin = np.full(near.sum(), np.inf)
            for i in range(len(poly)):
                dmin = np.minimum(dmin, geo._seg_point_dist(P[near], poly[i], poly[(i + 1) % len(poly)]))
            idx = np.flatnonzero(near)
            free[idx[dmin < r]] = False
        free = free.reshape(X.shape)
        i0 = int(np.clip((start_xy[0] - xn) / res, 0, len(xs) - 1))
        j0 = int(np.clip((start_xy[1] - yn) / res, 0, len(ys) - 1))
        if not free[i0, j0]:
            return False
        seen = np.zeros_like(free)
        seen[i0, j0] = True
        q = deque([(i0, j0)])
        goal_i = len(xs) - 3
        while q:
            i, j = q.popleft()
            if i >= goal_i:
                return True
            for di, dj in ((1, 0), (0, 1), (0, -1), (-1, 0)):
                a, b = i + di, j + dj
                if 0 <= a < len(xs) and 0 <= b < len(ys) and free[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    q.append((a, b))
        return False

    def _fits(self, cx, cy, psi, clearance):
        """Robot collision box centred at (cx, cy), heading psi: on the floor and clear of the boxes
        and sheets by `clearance` metres."""
        body = geo.rect(cx, cy, psi, self.half_len, self.half_wid)
        xn, xp, yn, yp = self.bounds
        if (body[:, 0] < xn + clearance).any() or (body[:, 0] > xp - clearance).any() or \
                (body[:, 1] < yn + clearance).any() or (body[:, 1] > yp - clearance).any():
            return False
        bc, br = geo.radius(body)
        for poly in self.pane_polys + self.box_polys:
            c, r = geo.radius(poly)
            if np.linalg.norm(c - bc) < r + br + clearance and geo.gap(body, poly) < clearance:
                return False
        return True

    def _sample_start(self, mode):
        """Robot centre and heading for a start of type 'test' or 'anywhere' (see the module
        docstring), or None if no pose fits."""
        rng, st, sc = self.rng, self.acfg["layout"]["start"], self.ec.get("start", {})
        xn, xp, yn, yp = self.bounds
        for _ in range(100):
            if mode == "test":                       # put down on the first plaque, not facing the exit
                cx, cy = rng.uniform(xn, xn + self.acfg["layout"]["clear_zone"]), rng.uniform(yn, yp)
                cone = math.radians(st.get("exit_cone_deg", 60.0))
                psi = float(rng.uniform(cone, 2 * math.pi - cone))
                clr = st.get("clearance", 0.08)
            else:                                    # training: anywhere before the finish, mostly forwards
                cx = rng.uniform(xn, self.finish_x - sc.get("finish_margin", 0.35))
                cy = rng.uniform(yn, yp)
                fwd = sc.get("forward_deg", 45.0)
                psi = math.radians(rng.uniform(-fwd, fwd)) if rng.random() < sc.get("forward_prob", 0.7) \
                    else float(rng.uniform(-math.pi, math.pi))
                clr = sc.get("clearance", 0.05)
            if self._fits(cx, cy, psi, clr):
                return float(cx), float(cy), psi
        return None

    # ------------------------------------------------------------------ curriculum

    def set_level(self, level):
        """Curriculum level (index into curriculum.levels), used from the next episode on."""
        self.level = int(np.clip(level, 0, self.n_levels - 1))

    def _episode_sheets(self):
        """(number of sheets, easier) for the next episode: None without a curriculum (every sheet
        of the scene, as before); easier = drawn from a lower level than the current one."""
        if not self.cur:
            return None, False
        cur, rng = self.cur, self.rng
        levels = cur["levels"]
        if self.level >= self.n_levels - 1:                 # last level: a mix, weighted to the most sheets
            counts = cur.get("final_counts", [levels[-1]])
            w = np.asarray(cur.get("final_weights", [1] * len(counts)), float)
            return int(rng.choice(counts, p=w / w.sum())), False
        if self.level > 0 and rng.random() < cur.get("easier_prob", 0.0):
            return int(levels[int(rng.integers(self.level))]), True
        return int(levels[self.level]), False

    # ------------------------------------------------------------------ gym API

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.noise.rng = self.rng
        if self.scene is None or self.episodes_in_scene >= self.ec.get("episodes_per_scene", 8):
            self._new_scene()
        self.episodes_in_scene += 1
        ec, rng = self.ec, self.rng
        n_sheets, self.easier = self._episode_sheets()
        self.ep_level = self.level                        # set_level() during an episode applies to the next one
        panes = self.scene.layout["panes"]
        if n_sheets is None:
            self.active = list(range(len(panes)))
        else:                                             # random classes, at most max_per_class of each
            self.active = sorted(int(j) for j in rng.choice(len(panes), min(n_sheets, len(panes)), replace=False))
        self.pane_cls = [panes[j]["cls"] for j in self.active]
        st = self.acfg["layout"]["start"]
        sc = ec.get("start")
        mode = (options or {}).get("start")
        if sc is not None and mode is None:
            mode = "test" if rng.random() < sc.get("test_like_prob", 0.0) else "anywhere"
        xn = self.bounds[0]
        cx, cy, psi, nominal = xn + self.acfg["layout"]["clear_zone"] / 2, 0.0, math.pi, math.pi   # fallback

        for _try in range(30):
            if self.episodes_in_scene > 1 or _try > 0 or n_sheets is not None:
                self._place_panes(self._sample_pane_poses())
            mujoco.mj_forward(self.scene.model, self.scene.data)
            self.pane_polys = self._pane_polys()
            if mode is None:                         # older training configs: start plaque centre, 0 or 180 deg
                cx = st["x"] + _u(rng, st["x_jitter"])
                cy = _u(rng, st["y_jitter"])
                nominal = math.pi if rng.random() < st.get("facing_back_prob", 0.0) else 0.0
                psi = nominal + math.radians(_u(rng, st["yaw_deg"]))
            else:
                pose = self._sample_start(mode)
                if pose is None:
                    continue
                cx, cy, psi = pose
                nominal = psi
            if not ec.get("ensure_path", True) or self._path_exists((cx, cy)):
                break
        self.start_mode = mode or "v4"
        self.x, self.y = cx - self.off_centre * math.cos(psi), cy - self.off_centre * math.sin(psi)
        self.psi = psi
        self.v, self.delta, self.delta_cmd, self.v_cmd = 0.0, 0.0, 0.0, 0.0
        if self.oc.get("heading", "dead_reckoning") == "since_start":
            self.psi_ref, self.psi_est = psi, 0.0    # not told which way it faces: turned-since-start only
        else:
            self.psi_ref, self.psi_est = 0.0, nominal   # told how it was put down (v4: 0 or 180, not the error)

        rr = ec.get("randomise", {})
        self.speed_gain = _u(rng, rr.get("speed_gain", 1.0))
        self.steer_gain = _u(rng, rr.get("steer_gain", 1.0))
        self.steer_bias = math.radians(_u(rng, rr.get("steer_bias_deg", 0.0)))
        self.delay = rng.random() < rr.get("action_delay_prob", 0.0)
        cam = self.acfg["camera"]
        self.tilt = cam.get("tilt_deg", 0.0) + _u(rng, cam.get("tilt_range_deg", 0.0))
        self.roll = _u(rng, cam.get("roll_range_deg", 0.0))
        self.us_gain = 1.0 + rng.normal(0, self.ec["ultrasonic"].get("gain_sigma", 0.0))
        self.noise.reset()

        self.prev_action = np.zeros(2, np.float32)
        self.pending = np.zeros(2, np.float32)
        self.t = 0
        self.time = 0.0
        self.steer_cmd_deg = 0
        self.sonar_deg, self.sonar_moved = 0, -1e9          # sonar servo angle (deg, + = left)
        self.next_ping, self.us_read = 0.0, None            # held reading: (distance m or None, angle, time)
        self.guard_stops = 0
        self.ep_return = 0.0
        self.min_gap = {c: np.inf for c in CLASSES}
        self.front_x = self._front_x()
        self.traj = [(self.x, self.y, self.psi)]
        self.frames = deque(maxlen=self.back[0] + 1)      # every step back to the oldest frame used
        f = self._actor_frame()
        for _ in range(self.back[0] + 1):
            self.frames.append(f)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, np.float32), -1, 1)
        applied = self.pending if self.delay else a
        self.pending = a
        self._drive(applied)
        self.t += 1
        self.time = self.t * self.ec["dt"]
        self.traj.append((self.x, self.y, self.psi))

        reward, terminated, reason = 0.0, False, None
        rw = self.rw
        fx = self._front_x()
        reward += rw["progress"] * (fx - self.front_x)
        self.front_x = fx
        reward += rw.get("time", 0.0)
        reward += rw.get("steer_change", 0.0) * float((a[0] - self.prev_action[0]) ** 2)
        if rw.get("reverse"):                         # D-044: per step driven backwards (blind: no rear sensor)
            backwards = applied[1] <= -self.three["threshold"] if self.three else applied[1] < 0
            reward += rw["reverse"] * float(backwards)

        body = self._robot_poly()
        hit = self._collision(body)
        if hit:
            terminated, reason = True, f"collision_{hit}"
            reward += rw["collision"] * rw.get("collision_scale", {}).get(hit, 1.0)
        elif self._out_of_bounds(body):
            terminated, reason = True, "out_of_bounds"
            reward += rw["out_of_bounds"]
        elif fx >= self.finish_x:
            terminated, reason = True, "success"
            reward += rw["success"]
        for j, poly in enumerate(self.pane_polys):                    # class-dependent clearance
            cls = self.pane_cls[j]
            g = geo.gap(body, poly)
            self.min_gap[cls] = min(self.min_gap[cls], g)
            rad = rw["clearance"][cls]
            if g < rad:
                reward -= rw["clearance_weight"] * (1 - g / rad)
        truncated = (not terminated) and self.t >= self.ec["max_steps"]
        if truncated:
            reason = "timeout"
            reward += rw.get("timeout", 0.0)          # D-043; the value is still bootstrapped at the limit

        self.prev_action = a
        self.ep_return += reward
        self.frames.append(self._actor_frame())
        info = {}
        if terminated or truncated:
            info["episode"] = dict(r=self.ep_return, l=self.t, reason=reason, success=reason == "success",
                                   guard_stops=self.guard_stops, start=self.start_mode, sheets=len(self.active),
                                   **{f"gap_{c}": (self.min_gap[c] if np.isfinite(self.min_gap[c]) else np.nan)
                                      for c in CLASSES})
            if self.cur:
                info["episode"].update(level=self.ep_level, easier=self.easier)
            if self.cfg.get("episode_log"):              # layout and path, for rl/ppo.py's episode log (D-040)
                info["episode_snap"] = self.snapshot_compact()
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ dynamics

    def _drive(self, a):
        ec, rc = self.ec, self.ec["robot"]
        dt = ec["dt"]
        rate = math.radians(rc.get("steer_rate_deg_s", 300)) * dt
        self.steer_cmd_deg = int(round(float(a[0]) * math.degrees(self.max_steer)))   # Pico takes whole degrees
        target = math.radians(self.steer_cmd_deg)
        self.delta_cmd += float(np.clip(target - self.delta_cmd, -rate, rate))
        self._aim_sonar()
        if self.three:
            power = three_state_power(self.three, float(a[1]), self.steer_cmd_deg, math.degrees(self.max_steer))
        else:
            power = int(round(float(a[1]) * rc["power_max"]))                        # motor power %
        guard = self.ec["ultrasonic"].get("guard_cm", 0)
        if power > 0 and guard:                       # the Pico pings before every forward command
            d = self._ping()
            if d is not None and d * 100 < guard:
                power = 0
                self.guard_stops += 1
        p = abs(power)
        if self.three:                                # one measured speed, forward or back, whatever the power
            v_target = math.copysign(float(self.three["speed"]), power) if power else 0.0
        else:
            v_target = 0.0 if p < rc["power_min"] else math.copysign(float(np.interp(p, self.pow_tab,
                                                                                      self.speed_tab)), power)
        k = 1 - math.exp(-dt / max(rc.get("speed_tau", 0.15), 1e-3))
        self.v_cmd += (v_target - self.v_cmd) * k
        self.delta = float(np.clip(self.delta_cmd * self.steer_gain + self.steer_bias, -1.2 * self.max_steer,
                                   1.2 * self.max_steer))
        self.v = self.v_cmd * self.speed_gain
        n = 4
        h = dt / n
        slip = ec.get("randomise", {}).get("yaw_noise_deg", 0.0)
        for _ in range(n):
            self.psi += self.v * math.tan(self.delta) / self.L * h
            self.x += self.v * math.cos(self.psi) * h
            self.y += self.v * math.sin(self.psi) * h
        if slip:
            self.psi += math.radians(self.rng.normal(0, slip))
        self.psi_est += self.v_cmd * math.tan(self.delta_cmd) / self.L * dt   # dead reckoning, nominal model

    def _front_x(self):
        return self.x + self.off_bumper * math.cos(self.psi)

    def _robot_poly(self):
        c = (self.x + self.off_centre * math.cos(self.psi), self.y + self.off_centre * math.sin(self.psi))
        return geo.rect(c[0], c[1], self.psi, self.half_len, self.half_wid)

    def _collision(self, body):
        bc, br = geo.radius(body)
        for j, poly in enumerate(self.pane_polys):
            c, r = geo.radius(poly)
            if np.linalg.norm(c - bc) < r + br and geo.overlap(body, poly):
                return self.pane_cls[j]
        for poly in self.box_polys:
            c, r = geo.radius(poly)
            if np.linalg.norm(c - bc) < r + br and geo.overlap(body, poly):
                return "box"
        return None

    def _out_of_bounds(self, body):
        xn, xp, yn, yp = self.bounds
        return bool((body[:, 1] < yn).any() or (body[:, 1] > yp).any() or (body[:, 0] < xn).any()
                    or ((body[:, 0] > xp).any() and self._front_x() < self.finish_x))

    # ------------------------------------------------------------------ sensors

    def _aim_sonar(self):
        """Sonar servo as in the robot code: steering command x gain, rounded to 15 deg steps,
        limited to +-30 deg, moved at most every 0.25 s."""
        us = self.us
        if not us.get("yaw_follows_steering", False):
            return
        step, mx = us.get("yaw_step_deg", 15), us.get("yaw_max_deg", 30)
        target = int(np.clip(round(self.steer_cmd_deg * us.get("yaw_gain", 1.0) / step) * step, -mx, mx))
        if target != self.sonar_deg and self.time - self.sonar_moved >= us.get("yaw_min_interval_s", 0.25):
            self.sonar_deg, self.sonar_moved = target, self.time

    def _sensor_yaw(self):
        return math.radians(self.sonar_deg)

    def _render_head(self):
        m, d = self.scene.model, self.scene.data
        jit = self.acfg["camera"].get("tilt_jitter_deg", 0.0)
        cx, cy = self.x + self.off_cam * math.cos(self.psi), self.y + self.off_cam * math.sin(self.psi)
        set_robot_pose(m, d, self.acfg, cx, cy, self.psi, tilt_deg=self.tilt + self.rng.normal(0, jit),
                       roll_deg=self.roll, sensor_yaw=self._sensor_yaw())
        r = self.cam
        r.update_scene(d, camera=self.acfg["camera"]["name"])
        rgb = r.render().copy()
        r0, r1 = self.crop
        mask = self._sensor_mask()[r0:r1]
        if mask.any():                                          # out-of-focus sensor, as in RobotCamera.render
            rad = self.W / 40
            band = Image.fromarray(rgb[r0:r1])
            soft = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3)) \
                .filter(ImageFilter.GaussianBlur(rad))
            soft = np.clip(np.asarray(soft, np.float32) * 2 / 255, 0, 1)[..., None]
            blurred = np.asarray(band.filter(ImageFilter.GaussianBlur(rad)), np.float32)
            rgb[r0:r1] = (rgb[r0:r1] * (1 - soft) + blurred * soft).astype(np.uint8)
        self.last_rgb = rgb
        return self.noise(self.encoder(rgb))

    def _sensor_mask(self):
        """Pixels of the ultrasonic sensor, by projecting its box into the camera (it is the closest
        thing to the lens, so nothing hides it). Saves a segmentation render per step."""
        m, d = self.scene.model, self.scene.data
        g = self.sensor_geom
        corners = d.geom_xpos[g] + (self._signs * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
        cid = self.cam_id
        pc = (corners - d.cam_xpos[cid]) @ d.cam_xmat[cid].reshape(3, 3)     # camera frame, looking along -z
        mask = Image.new("L", (self.W, self.H), 0)
        if (pc[:, 2] < -1e-3).all():
            u = self.W / 2 + self.f_px * pc[:, 0] / -pc[:, 2]
            v = self.H / 2 - self.f_px * pc[:, 1] / -pc[:, 2]
            hull = geo.convex_hull(np.stack([u, v], 1))
            ImageDraw.Draw(mask).polygon([tuple(q) for q in hull], fill=1)
        return np.asarray(mask, bool)

    def _ultrasonic(self):
        """Observation [distance / max_range, valid]. A new ping every 1/ping_hz s, held in between;
        invalid if the servo has moved since the ping or the reading is older than 0.5 s (as the
        robot code does)."""
        uc = self.ec["ultrasonic"]
        if self.oc.get("ultrasonic", "sensor") == "noise":
            return np.array([self.rng.random(), float(self.rng.random() < 0.5)], np.float32)
        if self.time >= self.next_ping:
            self.next_ping = self.time + 1.0 / uc.get("ping_hz", 10)
            self.us_read = (self._ping(), self.sonar_deg, self.time)
        d, ang, t0 = self.us_read
        mx = uc["max_range"]
        if d is None or ang != self.sonar_deg or self.time - t0 > 0.5:
            return np.array([1.0, 0.0], np.float32)
        return np.array([min(d, mx) / mx, 1.0], np.float32)

    def _ping(self):
        """One HC-SR04 reading in metres along the sonar's current direction, or None (no echo)."""
        uc = self.ec["ultrasonic"]
        m, d = self.scene.model, self.scene.data
        yaw = self.psi + self._sensor_yaw()
        piv = self.off_pivot
        px = self.x + piv * math.cos(self.psi) + self.us["radius"] * math.cos(yaw)
        py = self.y + piv * math.sin(self.psi) + self.us["radius"] * math.sin(yaw)
        pnt = np.array([px, py, self.us["height"]])
        half = math.radians(uc.get("cone_half_deg", 0))
        nh, nv = uc.get("rays_h", 1), uc.get("rays_v", 1)
        best, gid = np.inf, np.zeros(1, np.int32)
        for h in (np.linspace(-half, half, nh) if nh > 1 else [0.0]):          # 1 ray = straight ahead
            for v in (np.linspace(-half, half, nv) if nv > 1 else [0.0]):
                vec = np.array([math.cos(yaw + h) * math.cos(v), math.sin(yaw + h) * math.cos(v), math.sin(v)])
                dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, self.sensor_body, gid)
                g = int(gid[0])
                if dist < 0 or g < 0 or self.floorlike[g]:
                    continue
                if self.pane_of_geom[g] >= 0:                    # paper at a grazing angle reflects sound away
                    nrm = d.geom_xmat[g].reshape(3, 3)[:, 2]
                    cos_inc = abs(float(nrm @ vec))
                    if cos_inc < math.cos(math.radians(uc.get("grazing_deg", 45))) and \
                            self.rng.random() < uc.get("grazing_dropout", 0.7):
                        continue
                best = min(best, dist)
        if not np.isfinite(best) or best > uc["max_range"] or self.rng.random() < uc.get("dropout", 0.0):
            return None
        best = best * self.us_gain + self.rng.normal(0, uc.get("noise", 0.0) + uc.get("noise_rel", 0.0) * best)
        return None if best < uc.get("min_range", 0.02) else float(best)

    def _lidar(self):
        """Privileged scan for the critic: rays at 3 cm height across +-90 deg, distance and kind."""
        m, d = self.scene.model, self.scene.data
        cx, cy = self.x + self.off_centre * math.cos(self.psi), self.y + self.off_centre * math.sin(self.psi)
        pnt = np.array([cx, cy, 0.03])
        out = np.zeros((self.n_lidar, 1 + len(LIDAR_KINDS)), np.float32)
        gid = np.zeros(1, np.int32)
        for i, a in enumerate(np.linspace(-math.pi / 2, math.pi / 2, self.n_lidar)):
            vec = np.array([math.cos(self.psi + a), math.sin(self.psi + a), 0.0])
            dist = mujoco.mj_ray(m, d, pnt, vec, None, 1, self.sensor_body, gid)
            g = int(gid[0])
            if dist < 0 or g < 0 or dist > 3.0:
                out[i, 0] = 1.0
                continue
            out[i, 0] = dist / 3.0
            out[i, 1 + self.geom_kind[g]] = 1.0
        return out.ravel()

    # ------------------------------------------------------------------ observations

    def _actor_frame(self):
        head = self._render_head()
        ultra = self._ultrasonic() if self.oc.get("ultrasonic", "sensor") != "none" else None
        mode = self.oc.get("heading", "dead_reckoning")
        heading = self.psi if mode == "true" else self.psi_est
        return actor_frame(self.oc, head, ultra, self.prev_action, heading)

    def _obs(self):
        actor = np.concatenate([self.frames[-1 - b] for b in self.back]).astype(np.float32)
        xn, xp, yn, yp = self.bounds
        priv = np.concatenate([
            [self.x / (xp - xn) * 2, self.y / (yp - yn) * 2, math.cos(self.psi), math.sin(self.psi),
             self.v / max(self.v_max, 1e-6), self.delta / self.max_steer,
             (self.finish_x - self._front_x()) / (xp - xn)],
            self._lidar(),
            [self.speed_gain - 1, self.steer_gain - 1, self.steer_bias, float(self.delay),
             math.sin(self.psi - self.psi_ref - self.psi_est)]]).astype(np.float32)
        if self.actor_priv:                           # diagnostic only (D-045): the robot cannot compute these
            actor = np.concatenate([actor, priv]).astype(np.float32)
        return dict(actor=actor, critic=np.concatenate([actor, priv]).astype(np.float32))

    # ------------------------------------------------------------------ for evaluation

    def snapshot(self):
        """Static picture of the episode for plots: box and sheet footprints, start, finish, path."""
        return dict(boxes=[p.copy() for p in self.box_polys], panes=[p.copy() for p in self.pane_polys],
                    pane_cls=list(self.pane_cls), bounds=self.bounds,
                    finish_x=self.finish_x, traj=np.array(self.traj), robot=self._robot_poly())

    def snapshot_compact(self):
        """snapshot() as plain lists rounded to 1 mm (path every 2nd step), small enough to send from the
        worker processes after every episode and to keep as JSON. rl.evaluate.load_snapshot turns it back."""
        r = lambda a: np.round(np.asarray(a, float), 3).tolist()  # noqa: E731
        traj = np.array(self.traj)
        traj = np.concatenate([traj[:-1:2], traj[-1:]]) if len(traj) > 2 else traj
        return dict(boxes=[r(p) for p in self.box_polys], panes=[r(p) for p in self.pane_polys],
                    pane_cls=list(self.pane_cls), bounds=r(self.bounds), finish_x=round(float(self.finish_x), 3),
                    traj=r(traj), robot=r(self._robot_poly()))

    def close(self):
        if self.cam is not None:
            self.cam.close()
            self.cam = None
