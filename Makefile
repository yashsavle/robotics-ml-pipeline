# Robotics ML Pipeline - Comprehensive Makefile
# Full orchestration: from simulation to training to deployment
#
# Start dev container: docker compose -f docker/docker-compose.yml up -d dev mlflow

# Use bash for shell commands so we can source setup files
SHELL := /bin/bash
# Enter container:     docker compose -f docker/docker-compose.yml exec dev bash
# Then run:            make <target>
#
# Examples:
#   make help                       # Print all targets
#   make build                      # Build ROS2 packages
#   make run-publishers             # Start simulated sensors
#   make record BAG=data/bags/run_01 # Record rosbag2
#   make export BAG=data/bags/run_01 OUT=data/dataset_01
#   make validate DATASET=data/dataset_01
#   make train DATASET=data/dataset_01
#   make eval
#   make promote
#   make install-deps               # Install Python dependencies in container
#   make full-pipeline              # Build -> Publishers -> Record -> Export -> Train -> Auto-Promote

# ============================================================================
# Configuration
# ============================================================================

ROS_SETUP = source /opt/ros/humble/setup.bash
WS = /workspace/ros2_ws
WS_SOURCE = $(ROS_SETUP) && cd $(WS) && source install/setup.bash

DATASET ?= /workspace/data/dataset_balanced
LR ?= 0.001
BATCH_SIZE ?= 32
EPOCHS ?= 5
SEED ?= 42
BAG ?= data/bags/run_01
OUT ?= data/dataset_balanced
SYNC_TOLERANCE ?= 20

# ============================================================================
# Phony Targets
# ============================================================================

.PHONY: help info build clean run-publishers record-bag record-bag-bg \
        export export-live validate train eval promote inspect-runs \
        mlflow-status docker-build docker-dev docker-stop full-pipeline

# ============================================================================
# HELP & INFO
# ============================================================================

help:
	@echo ""
	@echo "╔════════════════════════════════════════════════════════════════╗"
	@echo "║     Robotics ML Data Pipeline - Complete Orchestration         ║"
	@echo "╚════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "QUICK START:"
	@echo "  docker compose -f docker/docker-compose.yml up -d dev mlflow"
	@echo "  docker compose -f docker/docker-compose.yml exec dev bash"
	@echo "  make full-pipeline  # One-shot: build → sim → record → export → train → auto-promote"
	@echo ""
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "BUILD & SETUP"
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "  make build            Build ROS2 packages (sim_sensors, sync_logger)"
	@echo "  make docker-build     Build Docker image from Dockerfile"
	@echo "  make docker-dev       Start dev container (interactive bash)"
	@echo "  make docker-stop      Stop and remove dev container"
	@echo "  make mlflow-status    Check MLflow server status"
	@echo ""
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "DATA COLLECTION"
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "  make run-publishers   Start sim_sensors (RGB, Depth, IMU) at 10Hz"
	@echo "  make record-bag       Record rosbag from topics (BAG=data/bags/run_01)"
	@echo "  make record-bag-bg    Record in background terminal"
	@echo ""
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "DATA EXPORT & VALIDATION"
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "  make export           Export rosbag to dataset (BAG=... OUT=...)"
	@echo "  make export-live      Run sync_logger for live export (OUT=...)"
	@echo "  make validate         Validate dataset integrity (DATASET=...)"
	@echo "  make inspect-bag      Inspect rosbag metadata (BAG=...)"
	@echo ""
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "ML TRAINING & EVALUATION"
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "  make train            Train position classifier (DATASET=...) & auto-promote best model"
	@echo "                        Optional: LR=0.0005 EPOCHS=20 SEED=123"
	@echo "  make eval             Evaluate best model (run after training)"
	@echo "  make promote          Promote best MLflow run to /models/"
	@echo "  make inspect-runs     Print all MLflow runs and their metrics"
	@echo ""
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "ORCHESTRATION"
	@echo "═══════════════════════════════════════════════════════════════════"
	@echo "  make full-pipeline    Complete flow: build → sim → record → export → train → auto-promote"
	@echo ""
	@echo "VARIABLES:"
	@echo "  DATASET=<path>        Dataset directory (default: $(DATASET))"
	@echo "  BAG=<path>            Rosbag path (default: $(BAG))"
	@echo "  OUT=<path>            Export output directory (default: $(OUT))"
	@echo "  LR=<float>            Learning rate (default: $(LR))"
	@echo "  EPOCHS=<int>          Epochs (default: $(EPOCHS))"
	@echo "  BATCH_SIZE=<int>      Batch size (default: $(BATCH_SIZE))"
	@echo "  SEED=<int>            Random seed (default: $(SEED))"
	@echo ""

info:
	@echo "Container Environment:"
	@echo "  ROS_SETUP: $(ROS_SETUP)"
	@echo "  ROS2_WS: $(WS)"
	@echo "  Current DATASET: $(DATASET)"
	@echo ""
	@ls -lah /workspace/data/bags/ 2>/dev/null || echo "No rosbags found"
	@echo ""
	@ls -lah /workspace/data/dataset* 2>/dev/null || echo "No exported datasets found"

# ============================================================================
# ENVIRONMENT & DEPENDENCIES
# ============================================================================

install-deps:
	@echo "Installing Python dependencies (requires network)"
	pip install -r /workspace/requirements.txt

# ============================================================================
# BUILD & DOCKER
# ============================================================================

build:
	@echo "Building ROS2 packages..."
	@if [ ! -f /opt/ros/humble/setup.bash ]; then \
		echo "⚠️  ROS2 not found on host. Make sure you're inside the dev container (run 'docker compose ... exec dev bash')."; \
		exit 1; \
	fi
	$(ROS_SETUP) && cd $(WS) && colcon build --packages-select sim_sensors sync_logger ml_inference
	@echo "✓ Build complete"

clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(WS)/build $(WS)/install $(WS)/log
	@echo "✓ Clean complete"

docker-build:
	@echo "Building Docker image..."
	docker compose -f docker/docker-compose.yml build dev

docker-dev:
	@echo "Starting dev container..."
	docker compose -f docker/docker-compose.yml up -d dev mlflow
	@echo "✓ Dev container running"
	@echo "Enter with: docker compose -f docker/docker-compose.yml exec dev bash"

docker-stop:
	@echo "Stopping containers..."
	docker compose -f docker/docker-compose.yml down
	@echo "✓ Containers stopped"

# ============================================================================
# DATA COLLECTION (Simulation + Rosbag Recording)
# ============================================================================

run-publishers:
	@echo "Starting simulated sensors (RGB, Depth, IMU) at 10Hz..."
	@echo "Press Ctrl+C to stop"
	$(WS_SOURCE) && ros2 run sim_sensors sim_sensors_node

run-rgb:
	@echo "Starting RGB publisher only..."
	$(WS_SOURCE) && ros2 run sim_sensors rgb_publisher

run-depth:
	@echo "Starting Depth publisher only..."
	$(WS_SOURCE) && ros2 run sim_sensors depth_publisher

run-imu:
	@echo "Starting IMU publisher only..."
	$(WS_SOURCE) && ros2 run sim_sensors simple_imu_publisher

inspect-bag:
	@echo "Inspecting rosbag: $(BAG)"
	$(ROS_SETUP) && ros2 bag info $(BAG)
# historic shorthand used in docs/README; kept for compatibility
# make record will now invoke the same logic as record-bag
record: record-bag
record-bag:
	@echo "Recording rosbag topics..."
	@echo "TARGET: $(BAG)"
	@echo "TOPICS: /sim/rgb /sim/depth /sim/imu at 10Hz"
	@echo "Press Ctrl+C to stop recording"
	$(ROS_SETUP) && ros2 bag record -o $(BAG) /sim/rgb /sim/depth /sim/imu

record-bag-bg:
	@echo "Starting background rosbag recording..."
	@echo "TARGET: $(BAG)"
	$(ROS_SETUP) && ros2 bag record -o $(BAG) /sim/rgb /sim/depth /sim/imu &
	@echo "Recording in background. Check with: ros2 bag info $(BAG)"

# ============================================================================
# DATA EXPORT & VALIDATION
# ============================================================================

export:
	@echo "Exporting rosbag to dataset..."
	@echo "  BAG: $(BAG)"
	@echo "  OUT: $(OUT)"
	# verify bag directory exists before invoking the script
	@if [ ! -d "$(BAG)" ]; then \
		echo "ERROR: rosbag path '$(BAG)' not found."; \
		echo "Run 'make record' to create one or specify the correct BAG variable."; \
		exit 1; \
	fi
	$(ROS_SETUP) && python3 tools/export_bag_rgb_to_dataset.py \
		--bag $(BAG) \
		--out $(OUT) \
		--topic /sim/rgb
	@echo "✓ Export complete: $(OUT)"

export-live:
	@echo "Starting live export (sync_logger)..."
	@echo "  OUT: $(OUT)"
	@echo "  SYNC_TOLERANCE: $(SYNC_TOLERANCE)ms"
	@echo "Press Ctrl+C to stop"
	$(WS_SOURCE) && ros2 run sync_logger sync_logger \
		--ros-args \
		-p output_dir:=$(OUT) \
		-p sync_tolerance_ns:=$(shell echo $(SYNC_TOLERANCE) | awk '{print int($$1 * 1e6)}')

validate:
	@echo "Validating dataset: $(DATASET)"
	python3 tools/dataset_validator.py $(DATASET)

# ============================================================================
# ML TRAINING & EVALUATION
# ============================================================================

train:
	@echo "Training position classifier..."
	@echo "  DATASET: $(DATASET)"
	@echo "  LR: $(LR), EPOCHS: $(EPOCHS), BATCH_SIZE: $(BATCH_SIZE), SEED: $(SEED)"
	# ensure dataset exists and is valid
	@if [ ! -d "$(DATASET)" ]; then \
		echo "ERROR: Dataset not found at $(DATASET)"; \
		echo "Run 'make export' first or set DATASET to a valid path."; \
		exit 1; \
	fi
	python3 tools/dataset_validator.py $(DATASET)
	python3 ml/train_position_classifier.py \
		--dataset $(DATASET) \
		--lr $(LR) \
		--batch-size $(BATCH_SIZE) \
		--epochs $(EPOCHS) \
		--seed $(SEED)
	@echo "Training complete. Automatically promoting best model..."
	$(MAKE) promote

eval:
	@echo "Evaluating model..."
	python3 ml/eval_confusion_matrix.py

promote:
	@echo "Promoting best model from MLflow..."
	python3 tools/promote_best_model.py \
		--experiment robotics_ml_pipeline_position \
		--metric val_acc \
		--artifact position_cnn.pt \
		--output best_position_cnn.pt

inspect-runs:
	@echo "MLflow Runs:"
	python3 -c " \
	import mlflow; \
	mlflow.set_tracking_uri('sqlite:////workspace/mlflow.db'); \
	exp = mlflow.get_experiment_by_name('robotics_ml_pipeline_position'); \
	if exp: \
		runs = mlflow.search_runs(experiment_ids=[exp.experiment_id]); \
		print(runs[['run_id', 'metrics.val_acc', 'metrics.val_loss', 'start_time']].to_string()); \
	else: \
		print('No experiment found'); \
	"

mlflow-status:
	@echo "MLflow Server Status:"
	@curl -s http://localhost:5001/health || echo "MLflow not running. Start with: docker compose -f docker/docker-compose.yml up -d mlflow"
	@echo "Navigate to: http://localhost:5001"

run-dashboard:
	@echo "Installing Python dependencies (if not already done)"
	@$(MAKE) install-deps
	@echo "Killing any existing dashboard processes"
	@bash -lc "pkill -f 'streamlit run tools/dashboard.py' || true"
	@echo "Launching metrics & registry dashboard (port 8501)"
	# use proper Streamlit command to avoid runtime warnings
	@bash -lc 'source /opt/ros/humble/setup.bash && cd $(WS) && source install/setup.bash && cd - >/dev/null && streamlit run tools/dashboard.py --server.port 8501 --server.address 0.0.0.0'

run-live-viz:
	@echo "Installing Python dependencies (if not already done)"
	@$(MAKE) install-deps
	@echo "Killing any existing live viz processes"
	@bash -lc "pkill -f 'streamlit run tools/live_sensor_viz.py' || true"
	@echo "Launching live sensor visualizer (port 8502)"
	# rclpy is provided by ROS, so make sure workspace is sourced
	@bash -lc 'source /opt/ros/humble/setup.bash && cd $(WS) && source install/setup.bash && cd - >/dev/null && streamlit run tools/live_sensor_viz.py --server.port 8502 --server.address 0.0.0.0'

# ============================================================================
# FULL PIPELINE (One-Shot)
# ============================================================================

full-pipeline: build
	@echo ""
	@echo "╔════════════════════════════════════════════════════════════════╗"
	@echo "║              FULL ML PIPELINE: Data → Train → Deploy           ║"
	@echo "╚════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "STEP 1: Starting simulated sensors (background)..."
	$(WS_SOURCE) && ros2 run sim_sensors sim_sensors_node > /tmp/sensors.log 2>&1 &
	@sleep 3
	@echo "✓ Sensors publishing on /sim/rgb, /sim/depth, /sim/imu"
	@echo ""
	@echo "STEP 2: Recording rosbag (20 seconds)..."
	@bash scripts/record_rosbag.sh data/bags/run_01
	@echo ""
	@echo "STEP 3: Exporting dataset..."
	$(ROS_SETUP) && python3 tools/export_bag_rgb_to_dataset.py --bag data/bags/run_01 --out data/dataset_balanced
	@echo "✓ Dataset exported to: data/dataset_balanced"
	@echo ""
	@echo "STEP 4: Training model (this takes 2-5 minutes)..."
	$(ROS_SETUP) && python3 ml/train_position_classifier.py --dataset data/dataset_balanced --epochs 5 --lr 0.001 --batch-size 16 --seed 42
	@echo "✓ Training complete. Auto-promoting best model..."
	$(ROS_SETUP) && python3 tools/promote_best_model.py
	@echo "✓ Model promoted to /workspace/models/best_position_cnn.pt"
	@echo ""
	@echo "STEP 5: Starting inference node (background)..."
	$(WS_SOURCE) && ros2 run ml_inference position_infer > /tmp/inference.log 2>&1 &
	@sleep 2
	@echo "✓ Inference node running"
	@echo ""
	@echo "STEP 6: Starting dashboards (background)..."
	@bash -c 'pip install plotly -q &'
	@bash -c '$(WS_SOURCE) && streamlit run tools/live_sensor_viz.py --server.port 8502 --server.address 0.0.0.0 > /tmp/live_viz.log 2>&1 &'
	@sleep 2
	@bash -c '$(WS_SOURCE) && streamlit run tools/dashboard.py --server.port 8501 --server.address 0.0.0.0 > /tmp/metrics.log 2>&1 &'
	@sleep 2
	@echo "✓ Dashboards launched"
	@echo ""
	@echo "╔════════════════════════════════════════════════════════════════╗"
	@echo "║                   PIPELINE COMPLETE!                          ║"
	@echo "╚════════════════════════════════════════════════════════════════╝"
	@echo ""
	@ls -lah /workspace/models/best_position_cnn.pt
	@echo ""
	@echo " All services running:"
	@echo "  • Sensors: /sim/rgb, /sim/depth, /sim/imu"
	@echo "  • Inference: /eval/position_pred"
	@echo "  • Trained Model: /workspace/models/best_position_cnn.pt"
	@echo ""
	@echo " DASHBOARDS NOW OPEN AND LOADING:"
	@echo "  • Live predictions: http://localhost:8502"
	@echo "  • Training metrics: http://localhost:8501"
	@echo "  • MLflow tracking:  http://localhost:5001"
	@echo ""
	@echo "Refreshing in 5 seconds... dashboards should be ready!"
