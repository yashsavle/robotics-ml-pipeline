#!/bin/bash
set -e

# Helper script to record rosbag with timeout
# Usage: bash scripts/record_rosbag.sh data/bags/my_run

if [ -z "$1" ]; then
    echo "Error: provide bag directory path"
    echo "Usage: bash scripts/record_rosbag.sh <bag_path>"
    exit 1
fi

BAG_DIR="$1"
BAG_PARENT=$(dirname "$BAG_DIR")

# Setup environment
source /opt/ros/humble/setup.bash
cd /workspace/ros2_ws && source install/setup.bash
cd /workspace

# Create directory
mkdir -p "$BAG_PARENT"

# Start recording in background
echo "Starting rosbag record to: $BAG_DIR"
ros2 bag record -o "$BAG_DIR" /sim/rgb /sim/depth /sim/imu > /tmp/bag_record.log 2>&1 &
REC_PID=$!
echo "Rosbag PID: $REC_PID"

# Wait 20 seconds
sleep 20

# Stop recording
echo "Stopping rosbag recording (PID: $REC_PID)..."
kill $REC_PID 2>/dev/null || true
sleep 1
wait $REC_PID 2>/dev/null || true

# Verify
if [ -d "$BAG_DIR" ]; then
    echo "✓ Rosbag recorded successfully"
    ls -lah "$BAG_DIR"
else
    echo "Error: Rosbag was not created!"
    cat /tmp/bag_record.log
    exit 1
fi
