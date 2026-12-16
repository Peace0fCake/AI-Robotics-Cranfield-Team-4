"""Safety shield for the RL policy ("shielded RL"): a fixed rule, computed from the observation alone, that
removes forward actions heading into something the car already knows is close. The policy picks the best
ALLOWED action. The same function runs in training, in the simulator evaluation and on the car (the car folder
has an identical copy), because it only uses inputs the car has: the obstacle memory and the sonar.

Observation layout (car_env._obs / rl_driver.obs):
    0-14 depth, 15-29 previous depth, 30-44 human flags, 45-57 memory sectors (-90..+90 deg, + = left, metres
    from the camera, capped at 1.0), 58 sonar/2 m, 59 sonar valid, 60-65 odometry, 66-73 previous action,
    74 reverse counter, [75 steering/26 in delta mode]
"""
import numpy as np

SECTORS_DEG = np.arange(-90, 91, 15)
MEM_STOP_M = 0.35          # remembered obstacle closer than this (from the camera) in the swept directions
SONAR_STOP_M = 0.18        # sonar (from the bumper) closer than this blocks the straighter forward actions
MARGIN_DEG = 15.0          # sectors within this of the swept range count
SWEEP_DEG = 45.0           # nose direction swept by a full-lock turn over the next ~0.4 s
REAR_STOP_M = 0.15         # remembered obstacle closer than this behind the car blocks reversing
MAX_REV_STEPS = 5          # at most ~1 s of reversing in a row (no rear sensor)


def allowed(obs, actions, delta=False, steer_max=26.0, rear_m=None):
    """obs: (D,) or (B, D) -> bool mask (N_ACT,) or (B, N_ACT). Stop is always allowed.
    Forward: blocked if a remembered obstacle is within MEM_STOP_M anywhere the nose sweeps (from straight
    ahead to the turn direction, +-MARGIN_DEG), or the sonar is close for the straighter actions.
    Reverse: blocked after MAX_REV_STEPS in a row, or if rear_m (from RayMemory.rear_clearance) is small."""
    o = np.atleast_2d(np.asarray(obs, np.float32))
    B = len(o)
    act = np.asarray(actions, np.float32)                    # (N, 2): direction, steer (or steer change)
    mem = o[:, 45:58]
    son = np.where(o[:, 59] > 0.5, o[:, 58] * 2.0, 9.0)
    steer_now = o[:, 75] * steer_max if (delta and o.shape[1] > 75) else np.zeros(B, np.float32)
    st = np.clip(steer_now[:, None] + act[None, :, 1], -steer_max, steer_max) if delta else \
        np.broadcast_to(act[None, :, 1], (B, len(act)))
    hd = SWEEP_DEG * st / steer_max                          # (B, N) final nose direction, deg (+ = left)
    lo, hi = np.minimum(0.0, hd) - MARGIN_DEG, np.maximum(0.0, hd) + MARGIN_DEG
    sec = SECTORS_DEG[None, None, :]
    near = (sec >= lo[:, :, None]) & (sec <= hi[:, :, None])
    mmin = np.where(near, mem[:, None, :], 9.0).min(2)       # (B, N)
    bad_f = (mmin < MEM_STOP_M) | ((np.abs(hd) < 25.0) & (son[:, None] < SONAR_STOP_M))
    n_rev = np.round(o[:, 74] * 20.0)
    rear = np.full(B, 9.0) if rear_m is None else np.broadcast_to(np.asarray(rear_m, float), (B,))
    bad_r = (n_rev >= MAX_REV_STEPS) | (rear < REAR_STOP_M)
    fwd, rev = act[None, :, 0] > 0, act[None, :, 0] < 0
    mask = ~((bad_f & fwd) | (bad_r[:, None] & rev))
    return mask[0] if np.ndim(obs) == 1 else mask
