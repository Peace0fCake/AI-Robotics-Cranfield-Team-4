#!/bin/bash
# Copy the driver and every method's models to the Pi (run from the laptop, inside dijkstra_CNN/).
set -e
cd "$(dirname "$0")/.."
PI=${PI:-adeept@10.42.0.1}
ssh "$PI" "mkdir -p ~/dijkstra_nav/models"
scp avoid_bridge.py collect_bridge.py rl_driver.py ray_memory.py shield.py mppi.py hybrid.py navigator.py \
    planner_common.py dijkstra_planner.py camera_heading.py footprint.py "$PI":~/dijkstra_nav/
scp -r models/seg_r2 models/bc_rl2 models/rl_policy models/rl_policy_realft models/rl_policy_dqn6ft "$PI":~/dijkstra_nav/models/
echo "deployed to $PI:~/dijkstra_nav"
