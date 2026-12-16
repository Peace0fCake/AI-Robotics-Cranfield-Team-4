"""Stage 2: PPO policy trained in the MuJoCo arena with the frozen encoder in the loop.

    rl/geometry.py   2D footprints, collision and clearance tests
    rl/obs.py        observation layout (shared with the robot), encoder wrapper, encoder-error model
    rl/env.py        Gymnasium environment (dynamics, sensors, reward, termination)
    rl/vec_env.py    environments in worker processes
    rl/policy.py     actor architectures, critic, ONNX export
    rl/ppo.py        PPO training loop
    rl/evaluate.py   held-out evaluation, trajectory plots, rollout animations
    rl/eval_snapshots.py  evaluates a run's kept snapshots per sheet count, to choose the policy for the robot
"""
