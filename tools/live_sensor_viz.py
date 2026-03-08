"""
Live sensor visualization for ROS2 topics.
Shows real-time RGB, Depth, and IMU data in a simple web interface.

Run with: streamlit run tools/live_sensor_viz.py

Or directly with ROS2:
  source /workspace/ros2_ws/install/setup.bash
  ros2 run sim_sensors sim_sensors_node &
  streamlit run tools/live_sensor_viz.py
"""

import streamlit as st
import numpy as np
import cv2
import torch
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import threading
import time
from collections import deque
from datetime import datetime
import plotly.graph_objects as go

# If available, reuse TinyCNN definition from training script.  ml is not
# necessarily a package, so we fall back to defining the class inline if import
# fails or if the module isn't on sys.path.
try:
    from ml.train_position_classifier import TinyCNN
except Exception:
    TinyCNN = None


def _fallback_tinycnn():
    """Return a TinyCNN class matching the one used during training."""
    import torch.nn as nn

    class TinyCNN(nn.Module):
        def __init__(self, num_classes: int = 3):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveMaxPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(32, num_classes),
            )

        def forward(self, x):
            return self.net(x)

    return TinyCNN

# helper for model inference
def load_classifier(model_path="/workspace/models/best_position_cnn.pt"):
    """Attempt to load a PyTorch model or state dict from disk.

    The saved file might be a full model object (torch.save(model)) or just a
    state dictionary (torch.save(model.state_dict())).  The latter is what the
    training script produces, so we handle both cases gracefully by instantiating
    TinyCNN if necessary.
    """
    try:
        data = torch.load(model_path, map_location="cpu")
        if isinstance(data, dict):
            # state dictionary case
            cls = TinyCNN
            if cls is None:
                # fall back to inline definition
                cls = _fallback_tinycnn()
            model = cls()
            model.load_state_dict(data)
        else:
            model = data
        model.eval()
        return model
    except Exception as e:
        st.warning(f"Could not load classifier: {e}")
        return None


def predict_position(model, rgb_image):
    # rgb_image: numpy array HxWx3 rgb8
    if model is None or rgb_image is None:
        return None, None
    try:
        # preprocess similar to training
        img = cv2.resize(rgb_image, (32, 32))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        tensor = torch.from_numpy(img).unsqueeze(0)  # 1x3x32x32
        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1).cpu().numpy().flatten()
            idx = int(probs.argmax())
            label = ["left", "middle", "right"][idx]
            return label, float(probs[idx])
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None

st.set_page_config(
    page_title="Live Sensor Visualization",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Live Sensor Data Visualization")
st.markdown("Real-time monitoring of simulated robot sensors (RGB, Depth, IMU)")
st.markdown("***\nShapes in the RGB stream are produced by the `sim_sensors` node; they may overlap as they move.\nThe pipeline includes an ML classifier that labels each frame as left/middle/right -- see the sidebar prediction below the image.***")
st.markdown("---")


@st.cache_resource
def init_ros_and_viewer():
    """Initialize ROS2 and sensor viewer once, cached across reruns."""
    if not rclpy.ok():
        rclpy.init()
    viewer = SensorViewer()
    
    # Spin in background thread
    def spin_ros():
        while rclpy.ok():
            rclpy.spin_once(viewer, timeout_sec=0.1)
    
    thread = threading.Thread(target=spin_ros, daemon=True)
    thread.start()
    time.sleep(0.5)  # Give it a moment to initialize
    return viewer


class SensorViewer(Node):
    """ROS2 node to subscribe to and buffer sensor data."""
    
    def __init__(self):
        super().__init__('sensor_viewer_node')
        
        self._last_rgb = None
        self._last_depth = None
        self._last_imu = None
        self._imu_buffer = deque(maxlen=100)  # Last 100 IMU readings
        self._lock = threading.Lock()
        
        # Create subscriptions
        self._sub_rgb = self.create_subscription(Image, '/sim/rgb', self._cb_rgb, 10)
        self._sub_depth = self.create_subscription(Image, '/sim/depth', self._cb_depth, 10)
        self._sub_imu = self.create_subscription(Imu, '/sim/imu', self._cb_imu, 10)
        
        self.get_logger().info("Sensor viewer initialized, subscribed to /sim/rgb, /sim/depth, /sim/imu")
    
    def _cb_rgb(self, msg):
        with self._lock:
            self._last_rgb = msg
    
    def _cb_depth(self, msg):
        with self._lock:
            self._last_depth = msg
    
    def _cb_imu(self, msg):
        with self._lock:
            self._last_imu = msg
            self._imu_buffer.append({
                'timestamp': datetime.now(),
                'lin_acc': [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z],
                'ang_vel': [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z]
            })
    
    def get_rgb(self):
        with self._lock:
            if self._last_rgb is None:
                return None
            msg = self._last_rgb
            h, w = msg.height, msg.width
            if msg.encoding != 'rgb8':
                return None
            rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, 3))
            return rgb
    
    def get_depth(self):
        with self._lock:
            if self._last_depth is None:
                return None
            msg = self._last_depth
            h, w = msg.height, msg.width
            if msg.encoding != '16UC1':
                return None
            depth = np.frombuffer(msg.data, dtype=np.uint16).reshape((h, w))
            return depth
    
    def get_imu(self):
        with self._lock:
            if self._last_imu is None:
                return None
            return {
                'lin_acc': [self._last_imu.linear_acceleration.x,
                           self._last_imu.linear_acceleration.y,
                           self._last_imu.linear_acceleration.z],
                'ang_vel': [self._last_imu.angular_velocity.x,
                           self._last_imu.angular_velocity.y,
                           self._last_imu.angular_velocity.z]
            }
    
    def get_imu_history(self):
        with self._lock:
            return list(self._imu_buffer)


# Initialize viewer node using cached function
try:
    viewer = init_ros_and_viewer()
except Exception as e:
    st.error(f"Failed to initialize ROS2 node: {e}")
    viewer = None

# UI Layout
if viewer:
    # Initialize session state for update timing
    if 'last_update' not in st.session_state:
        st.session_state.last_update = time.time()
    
    # Control Panel
    with st.sidebar:
        st.header("Settings")
        
        refresh_rate = st.slider(
            "Refresh Rate (Hz)",
            min_value=1,
            max_value=30,
            value=10,
            help="How fast to update the visualization"
        )
        
        show_colormap = st.checkbox("Apply Depth Colormap", value=True)
        show_histogram = st.checkbox("Show IMU History", value=True)
        show_stats = st.checkbox("Show Stats", value=True)
    
    # Main viewing area
    col_rgb, col_depth = st.columns(2)
    
    with col_rgb:
        st.subheader("🎥 RGB Camera")
        rgb_placeholder = st.empty()
        rgb_status = st.empty()
    
    with col_depth:
        st.subheader("📏 Depth Sensor")
        depth_placeholder = st.empty()
        depth_status = st.empty()
    
    st.markdown("---")
    
    # IMU Data
    col_imu_left, col_imu_right = st.columns(2)
    
    with col_imu_left:
        st.subheader("⚡ IMU - Linear Acceleration")
        imu_lin_placeholder = st.empty()
    
    with col_imu_right:
        st.subheader("🔄 IMU - Angular Velocity")
        imu_ang_placeholder = st.empty()
    
    # History
    if show_histogram:
        st.markdown("---")
        st.subheader("📈 IMU History (Last 100 Readings)")
        imu_history_placeholder = st.empty()
    
    # Statistics
    if show_stats:
        st.markdown("---")
        st.subheader("📊 Statistics")
        stats_col1, stats_col2, stats_col3 = st.columns(3)
        stats_rgb = stats_col1.empty()
        stats_depth = stats_col2.empty()
        stats_imu = stats_col3.empty()
    
    # load classifier once
    classifier = load_classifier()
    if classifier is None:
        st.sidebar.warning("ML classifier not available – run training/promote or check /workspace/models/")
    
    # Get latest data
    rgb = viewer.get_rgb()
    depth = viewer.get_depth()
    imu = viewer.get_imu()
    imu_history = viewer.get_imu_history() if show_histogram else []
    
    # Display RGB
    prediction = None
    if rgb is not None:
        # annotate with prediction if available
        temp = rgb.copy()
        label, prob = predict_position(classifier, rgb)
        prediction = None
        if label is not None:
            prediction = label
            cv2.putText(temp,
                        f"Pred: {label} ({prob:.2f})",
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 0),
                        2)
            st.sidebar.markdown(f"### ML Prediction: **{label.upper()}** ({prob:.2f})")
        rgb_placeholder.image(temp, caption="RGB Image (320x240)", use_column_width=True)
        with rgb_status:
            st.caption(f"✓ Received | Shape: {rgb.shape} | Encoding: rgb8")
    else:
        with rgb_status:
            st.caption("⏳ Waiting for RGB data...")
    
    # Display Depth
    if depth is not None:
        if show_colormap:
            # Apply Turbo colormap
            depth_normalized = (depth.astype(np.float32) - depth.min()) / (depth.max() - depth.min() + 1e-6)
            depth_colored = cv2.applyColorMap((depth_normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            depth_rgb = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
        else:
            # Grayscale
            depth_normalized = (depth.astype(np.float32) - depth.min()) / (depth.max() - depth.min() + 1e-6)
            depth_rgb = np.stack([depth_normalized] * 3, axis=2)
        
        depth_placeholder.image(depth_rgb, caption="Depth Image (16UC1, colorized)", use_column_width=True)
        with depth_status:
            st.caption(f"✓ Received | Min: {depth.min()}, Max: {depth.max()} | Encoding: 16UC1")
    else:
        with depth_status:
            st.caption("⏳ Waiting for Depth data...")
    
    # Display IMU
    if imu is not None:
        lin_acc = imu['lin_acc']
        ang_vel = imu['ang_vel']
        
        with imu_lin_placeholder:
            col1, col2, col3 = st.columns(3)
            col1.metric("X", f"{lin_acc[0]:.3f} m/s²")
            col2.metric("Y", f"{lin_acc[1]:.3f} m/s²")
            col3.metric("Z", f"{lin_acc[2]:.3f} m/s²")
        
        with imu_ang_placeholder:
            col1, col2, col3 = st.columns(3)
            col1.metric("Roll", f"{ang_vel[0]:.3f} rad/s")
            col2.metric("Pitch", f"{ang_vel[1]:.3f} rad/s")
            col3.metric("Yaw", f"{ang_vel[2]:.3f} rad/s")
    else:
        with imu_lin_placeholder:
            st.write("⏳ Waiting for IMU data...")
        with imu_ang_placeholder:
            st.write("⏳ Waiting for IMU data...")
    
    # IMU History Plot
    if show_histogram and len(imu_history) > 5:
        with imu_history_placeholder:
            # Create plot
            times = [h['timestamp'] for h in imu_history]
            lin_accs = [h['lin_acc'] for h in imu_history]
            ang_vels = [h['ang_vel'] for h in imu_history]
            
            lin_acc_x = [a[0] for a in lin_accs]
            lin_acc_y = [a[1] for a in lin_accs]
            lin_acc_z = [a[2] for a in lin_accs]
            
            ang_vel_x = [v[0] for v in ang_vels]
            ang_vel_y = [v[1] for v in ang_vels]
            ang_vel_z = [v[2] for v in ang_vels]
            
            fig = go.Figure()
            
            # Linear acceleration
            fig.add_trace(go.Scatter(y=lin_acc_x, name="Lin Acc X", mode='lines'))
            fig.add_trace(go.Scatter(y=lin_acc_y, name="Lin Acc Y", mode='lines'))
            fig.add_trace(go.Scatter(y=lin_acc_z, name="Lin Acc Z", mode='lines'))
            
            fig.update_layout(
                title="Linear Acceleration",
                xaxis_title="Sample",
                yaxis_title="m/s²",
                hovermode='x unified',
                height=300
            )
            
            # draw using the placeholder with a unique key to prevent
            # StreamlitDuplicateElementKey errors when the figure is
            # recreated multiple times.
            import uuid
            imu_history_placeholder.plotly_chart(
                fig,
                use_container_width=True,
                key=f"imu_history_{uuid.uuid4()}"
            )
    
    # Statistics
    if show_stats:
        if rgb is not None:
            with stats_rgb:
                st.metric("RGB Mean", f"{rgb.mean():.1f}")
        
        if depth is not None:
            with stats_depth:
                st.metric("Depth Stats", f"Min:{depth.min()} Max:{depth.max()}")
        
        if imu is not None:
            lin_norm = np.linalg.norm(imu['lin_acc'])
            with stats_imu:
                st.metric("Lin Acc Norm", f"{lin_norm:.3f} m/s²")
    
    # Auto-refresh with timer (only rerun after delay, not every execution)
    if 'last_rerun' not in st.session_state:
        st.session_state.last_rerun = time.time()
    
    now = time.time()
    refresh_interval = 1.0 / refresh_rate
    if now - st.session_state.last_rerun >= refresh_interval:
        st.session_state.last_rerun = now
        time.sleep(0.1)  # Small delay before rerun
        st.rerun()
    else:
        # Just sleep the remainder of the interval
        wait_time = refresh_interval - (now - st.session_state.last_rerun)
        if wait_time > 0:
            time.sleep(min(wait_time, 0.5))

else:
    st.error("Failed to initialize ROS2 sensor viewer. Make sure:")
    st.error("1. ROS2 is properly sourced")
    st.error("2. Sensor nodes are running (make run-publishers)")
    st.error("3. Topics /sim/rgb, /sim/depth, /sim/imu are available")
    
    st.code("""
# From /workspace inside container:
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 run sim_sensors sim_sensors_node
    """)
