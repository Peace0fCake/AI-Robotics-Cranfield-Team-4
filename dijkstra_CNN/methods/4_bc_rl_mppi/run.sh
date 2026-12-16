#!/bin/bash
# Method 4 (final): behaviour cloning + RL + MPPI - run from the laptop after ../deploy.sh. Extra arguments are passed on (e.g. --dry-run).
PI=${PI:-adeept@10.42.0.1}
ssh "$PI" "cd ~/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py --wait-go --driver rl-mppi --seg-model models/seg_r2/model.onnx --rl-policy models/rl_policy_realft/policy.npz --model models/bc_rl2/model.onnx --record ~/car_dataset_raw1 $*"
