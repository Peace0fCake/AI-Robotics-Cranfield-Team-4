#!/bin/bash
# Method 1: behaviour cloning + Dijkstra (FUSION=gate|check|lock) - run from the laptop after ../deploy.sh. Extra arguments are passed on (e.g. --dry-run).
PI=${PI:-adeept@10.42.0.1}
ssh "$PI" "cd ~/dijkstra_nav && ~/venv-robot/bin/python -u avoid_bridge.py --wait-go --planner dijkstra --seg-model models/seg_r2/model.onnx --model models/bc_rl2/model.onnx --fusion ${FUSION:-gate} --record ~/car_dataset_raw1 $*"
