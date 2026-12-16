"""The current hand-written controller (dijkstra_CNN/avoid_bridge.py, 2026-12-15 version), reduced to the same
observation the RL policy gets, for a like-for-like comparison in the simulator:
  DRIVE: steer towards the deepest ray (Dijkstra's frontier goal); blocked when the central rays read < 0.5 m
         (a wall 50-60 cm ahead leaves almost no floor on the real map) or the sonar < 0.15 m
  stuck: wait 0.4 s, reverse 0.75 s with counter-steer, then turn to the side with the deeper view until the
         centre is clear for 0.8 m or the car has turned 90 deg (at most 4 reverse+turn legs)."""
import math

import numpy as np

from rl.nav.car_env import ACTIONS, DT_DECIDE, MAX_RANGE, N_RAYS

FWD = {s: i for i, (d, s) in enumerate(ACTIONS) if d == 1}
REV_L = [i for i, (d, s) in enumerate(ACTIONS) if d == -1 and s > 0][0]
REV_R = [i for i, (d, s) in enumerate(ACTIONS) if d == -1 and s < 0][0]
STOP = [i for i, (d, s) in enumerate(ACTIONS) if d == 0][0]


class HandController:
    def __init__(self):
        self.reset()

    def reset(self):
        self.mode, self.k, self.side, self.legs, self.turned = "drive", 0, 1, 0, 0.0

    def act(self, obs, env):
        depth = obs[:N_RAYS] * MAX_RANGE
        # the real planner grows obstacles by 10 cm: a ray is only as deep as its neighbours
        depth = np.minimum(depth, np.minimum(np.r_[depth[1:], depth[-1]], np.r_[depth[0], depth[:-1]]))
        mid = depth[N_RAYS // 2 - 2:N_RAYS // 2 + 3].min()
        sonar = obs[3 * N_RAYS] * 2.0 if obs[3 * N_RAYS + 1] > 0 else 9.0
        blocked = mid < 0.5 or sonar < 0.15
        if self.mode == "drive":
            if blocked:
                self.mode, self.k, self.legs, self.yaw0 = "wait", 2, 0, env.odo_yaw
                left, right = depth[N_RAYS // 2 + 1:].mean(), depth[:N_RAYS // 2].mean()
                self.side = 1 if left >= right else -1
            else:
                i = int(np.argmax(depth - 0.02 * np.abs(np.arange(N_RAYS) - N_RAYS // 2)))
                ang = math.degrees(env.ray_ang[i])
                steer = min(FWD, key=lambda s: abs(s - ang))
                return FWD[steer]
        if self.mode == "wait":
            self.k -= 1
            if self.k <= 0:
                self.mode, self.k = "reverse", int(round(0.75 / DT_DECIDE))
            return STOP
        if self.mode == "reverse":
            self.k -= 1
            if self.k <= 0:
                self.mode, self.k = "turn", int(round(3.7 / DT_DECIDE))
            return REV_R if self.side > 0 else REV_L          # counter-steer swings the nose to `side`
        if self.mode == "turn":
            turned = abs(math.degrees(env.odo_yaw - self.yaw0))
            self.k -= 1
            if (mid > 0.8 and sonar > 0.25) or turned >= 90 or self.k <= 0:
                self.mode = "drive"
                return FWD[0.0]
            if mid < 0.42 or sonar < 0.12:                    # wall close again: another leg
                if self.legs < 4:
                    self.legs += 1
                    self.mode, self.k = "wait", 2
                    return STOP
                self.mode, self.side = "wait", -self.side
                self.k, self.legs = 2, 0
                return STOP
            return FWD[26.0 if self.side > 0 else -26.0]
        return STOP
