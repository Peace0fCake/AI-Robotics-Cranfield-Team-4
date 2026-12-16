"""Watch a policy (or the hand-written controller) drive the MuJoCo arena.

Live window (interactive MuJoCo viewer, drag to orbit):
    python3 -m rl.nav.watch rl/nav/runs/dqn5/best.pt --mode delta+shield --live --episodes 5
Videos for the report (top-down + onboard camera side by side, mp4):
    MUJOCO_GL=glfw python3 -m rl.nav.watch rl/nav/runs/dqn5/best.pt --mode delta+shield --video out.mp4 --episodes 4
    python3 -m rl.nav.watch hand --video hand.mp4 --episodes 4        # the rule-based baseline, same arenas
"""
import argparse
import math
import time

import numpy as np


def make_policy(weights, mode, env):
    if weights == "hand":
        from rl.nav.baseline import HandController
        hc = HandController()
        return (lambda o: hc.act(o, env)), hc.reset
    import torch
    from rl.nav.car_env import N_ACT
    from rl.nav.train_dqn import make_net
    net = make_net(env.obs_dim, N_ACT)
    net.load_state_dict(torch.load(weights))
    net.eval()

    def act(o):
        with torch.no_grad():
            q = net(torch.as_tensor(o[None])).numpy()[0]
        return int(np.argmax(np.where(env.allowed(o), q, -1e9)))
    return act, (lambda: None)


def place_robot(env):
    """Move the robot's mocap body (box + camera) to the simulated pose."""
    import mujoco
    mid = env.m.body("robot").mocapid[0]
    f = np.array([math.cos(env.yaw), math.sin(env.yaw)])
    centre = env.rear + f * 0.06                       # body origin ~ camera position used by the arena config
    env.d.mocap_pos[mid] = [centre[0], centre[1], 0.0]
    env.d.mocap_quat[mid] = [math.cos(env.yaw / 2), 0, 0, math.sin(env.yaw / 2)]
    mujoco.mj_forward(env.m, env.d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", help="policy .pt, or 'hand' for the rule-based controller")
    ap.add_argument("--mode", default="delta+shield", help="abs | delta, optionally +shield")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=900000, help="first arena seed (900000+ = held-out test arenas)")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--video", default=None)
    ap.add_argument("--n-generic", type=int, default=4)
    a = ap.parse_args()
    import mujoco
    from rl.nav.car_env import CarNavEnv
    mode = a.mode.replace("+shield", "")
    env = CarNavEnv(seed=1, noise="real", steer_mode="abs" if a.weights == "hand" else mode,
                    shield=("+shield" in a.mode and a.weights != "hand"), n_generic=a.n_generic)
    act, reset_pol = make_policy(a.weights, mode, env)
    top = mujoco.MjvCamera()
    top.type = mujoco.mjtCamera.mjCAMERA_FREE
    top.lookat[:] = [0.0, 0.0, 0.0]
    top.distance, top.elevation, top.azimuth = 2.8, -90.0, 90.0
    frames, viewer, rnd_top, rnd_cam = [], None, None, None
    if a.live:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.m, env.d)
        viewer.cam.lookat[:], viewer.cam.distance = [0, 0, 0], 3.6
        viewer.cam.elevation, viewer.cam.azimuth = -60.0, 90.0
        # the car body lives in geom group 3 (kept out of the camera rays), which the viewer hides by default
        with viewer.lock():
            viewer.opt.geomgroup[3] = 1
    if a.video:
        rnd_top = mujoco.Renderer(env.m, 360, 640)          # (height, width)
        rnd_cam = mujoco.Renderer(env.m, 360, 480)
    import cv2
    for ep in range(a.episodes):
        o = env.reset(seed=a.seed0 + ep)
        reset_pol()
        done, trail = False, []
        while not done:
            a_ = act(o)
            o, r, done, info = env.step(a_)
            place_robot(env)
            trail.append(env.rear.copy())
            if viewer is not None:
                with viewer.lock():
                    # driven path as small yellow dots (user scene geoms; capped by maxgeom)
                    scn = viewer.user_scn
                    if len(trail) == 1:
                        scn.ngeom = 0
                    if scn.ngeom < scn.maxgeom and len(trail) % 2 == 0:
                        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                            np.array([0.015, 0, 0]), np.array([trail[-1][0], trail[-1][1], 0.01]),
                                            np.eye(3).flatten(), np.array([1.0, 0.85, 0.0, 1.0], np.float32))
                        scn.ngeom += 1
                viewer.sync()
                time.sleep(0.2 / 2)                       # 2x real time
                if not viewer.is_running():
                    return
            if a.video:
                rnd_top.update_scene(env.d, camera=top)
                img_t = rnd_top.render().copy()
                # draw the driven path (world -> pixel: top-down camera, 3.6 m distance)
                h, w = img_t.shape[:2]
                sc = h / (2 * top.distance * math.tan(math.radians(env.m.vis.global_.fovy / 2)))
                pts = np.array([[w / 2 + p[0] * sc, h / 2 - p[1] * sc] for p in trail], np.int32)
                if len(pts) > 1:
                    cv2.polylines(img_t, [pts], False, (255, 220, 0), 2)
                # the car's padded outline (30 x 20 cm) in red, finish line in green
                f_ = np.array([math.cos(env.yaw), math.sin(env.yaw)])
                l_ = np.array([-f_[1], f_[0]])
                bump = env.rear + f_ * 0.19
                box = [bump + l_ * 0.10, bump - l_ * 0.10, bump - f_ * 0.30 - l_ * 0.10, bump - f_ * 0.30 + l_ * 0.10]
                bp = np.array([[w / 2 + p[0] * sc, h / 2 - p[1] * sc] for p in box], np.int32)
                cv2.fillPoly(img_t, [bp], (220, 40, 40))
                fx = int(w / 2 + env.finish_x * sc)
                cv2.line(img_t, (fx, 0), (fx, h), (40, 200, 40), 2)
                try:
                    rnd_cam.update_scene(env.d, camera=env.cfg["camera"]["name"])
                    img_c = rnd_cam.render().copy()
                except Exception:
                    img_c = np.zeros((360, 480, 3), np.uint8)
                frame = np.hstack([img_t, img_c])
                status = "arena %d  t %.1f s  %s" % (a.seed0 + ep, info["t"],
                                                    "FINISH" if info["success"] else "COLLISION" if info["collision"]
                                                    else "")
                cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, a.weights.split("/")[-2] if "/" in a.weights else a.weights, (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                frames.append(frame)
                if done:
                    frames += [frame] * 10                # hold the last frame for 2 s
        print("arena %d: %s in %.1f s" % (a.seed0 + ep, "FINISH" if info["success"] else
                                          "COLLISION" if info["collision"] else "timeout", info["t"]), flush=True)
    if a.video and frames:
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(a.video, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))   # 2x real time
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        print("wrote", a.video, len(frames), "frames")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
