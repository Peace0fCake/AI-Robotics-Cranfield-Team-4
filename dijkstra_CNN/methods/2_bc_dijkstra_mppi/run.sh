#!/bin/bash
# Method 2: behaviour cloning + Dijkstra + MPPI - run from the laptop after ../deploy.sh. Extra arguments are passed on (e.g. --dry-run).
PI=${PI:-adeept@10.42.0.1}
ssh "$PI" "cd ~/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py --wait-go --planner dijkstra --fusion mppi --seg-model models/seg_r2/model.onnx --model models/bc_rl2/model.onnx --record ~/car_dataset_raw1 $*"
