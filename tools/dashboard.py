"""
Real-time visualization dashboard for Robotics ML Pipeline.
Displays:
- MLflow experiment runs and metrics
- Dataset information and statistics
- Model registry and promotion history
- Training progress (if training is ongoing)

Run with: streamlit run tools/dashboard.py
"""

import os
import sys
import json
import pandas as pd
import plotly.express as px
import time
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from pathlib import Path
from datetime import datetime

import threading

# simple ROS2 prediction subscriber (live inference data)
try:
    import rclpy
    from std_msgs.msg import String
except ImportError:
    rclpy = None

# global container for the last received prediction
_latest_prediction = None

def _pred_callback(msg):
    global _latest_prediction
    _latest_prediction = msg.data


def _start_prediction_listener():
    """Spawn a background ROS node subscribing to /eval/position_pred_text."""
    global _latest_prediction
    if rclpy is None:
        return
    try:
        if not rclpy.ok():
            rclpy.init()
        node = rclpy.create_node('dashboard_pred_listener')
        node.create_subscription(String, '/eval/position_pred_text', _pred_callback, 10)

        def spin_fn():
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.1)
                time.sleep(0.01)

        thread = threading.Thread(target=spin_fn, daemon=True)
        thread.start()
    except Exception as e:
        st.warning(f"Prediction listener failed: {e}")

# kick off listener immediately when module is imported
_start_prediction_listener()

# Add tools to path
sys.path.insert(0, '/workspace/tools')
try:
    from promote_best_model import ModelRegistry
    from dataset_utils import read_dataset_info
except ImportError:
    pass


# ============================================================================
# Page Configuration
# ============================================================================

st.set_page_config(
    page_title="Robotics ML Pipeline",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# Helper Functions
# ============================================================================

@st.cache_data(ttl=30)  # Refresh every 30 seconds
def load_mlflow_runs():
    """Load runs from MLflow tracking server."""
    try:
        import mlflow
        mlflow.set_tracking_uri('sqlite:////workspace/mlflow.db')
        
        exp = mlflow.get_experiment_by_name('robotics_ml_pipeline_position')
        if not exp:
            return pd.DataFrame()
        
        runs = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=['start_time DESC'],
            max_results=50
        )
        return runs
    except Exception as e:
        st.error(f"Failed to load MLflow runs: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=30)
def load_model_registry():
    """Load model registry."""
    try:
        registry = ModelRegistry()
        return registry
    except Exception as e:
        st.warning(f"Could not load model registry: {e}")
        return None


def load_dataset_info(dataset_path):
    """Load dataset_info.json if it exists."""
    info_path = os.path.join(dataset_path, 'dataset_info.json')
    if os.path.exists(info_path):
        try:
            return read_dataset_info(dataset_path)
        except:
            return None
    return None


def get_latest_dataset():
    """Find the latest dataset directory."""
    data_dir = '/workspace/data'
    if not os.path.isdir(data_dir):
        return None
    
    datasets = []
    for item in os.listdir(data_dir):
        path = os.path.join(data_dir, item)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, 'metadata.parquet')):
            datasets.append((item, path, os.path.getmtime(path)))
    
    if datasets:
        datasets.sort(key=lambda x: x[2], reverse=True)
        return datasets[0][1]
    return None


# ============================================================================
# Dashboard Layout
# ============================================================================

st.title("🤖 Robotics ML Data Pipeline Dashboard")
st.markdown("---")

# Sidebar Navigation
with st.sidebar:
    st.header("Navigation")
    page = st.radio("Select View:", [
        "📊 Overview",
        "🎯 MLflow Runs",
        "📦 Model Registry",
        "📈 Dataset Stats",
        "⚙️ System Info"
    ])

# ============================================================================
# PAGE: OVERVIEW
# ============================================================================

if page == "📊 Overview":
    st.header("Pipeline Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        runs_df = load_mlflow_runs()
        st.metric("Total Runs", len(runs_df), help="MLflow training runs")
    
    with col2:
        if len(runs_df) > 0:
            best_acc = runs_df['metrics.val_acc'].max()
            st.metric("Best Val Acc", f"{best_acc:.4f}", help="Highest validation accuracy")
        else:
            st.metric("Best Val Acc", "N/A")
    
    with col3:
        registry = load_model_registry()
        if registry and registry.get_latest_model():
            st.metric("Promoted Models", len(registry._registry.get('history', [])))
        else:
            st.metric("Promoted Models", "0")
    
    with col4:
        dataset_path = get_latest_dataset()
        if dataset_path and os.path.exists(os.path.join(dataset_path, 'metadata.parquet')):
            df = pd.read_parquet(os.path.join(dataset_path, 'metadata.parquet'))
            st.metric("Latest Dataset Size", len(df), help="Frames in latest dataset")
        else:
            st.metric("Latest Dataset Size", "0")

    # show most recent inference prediction if available
    if _latest_prediction is not None:
        st.markdown("---")
        st.subheader("🧠 Latest ML Inference")
        st.write(f"{_latest_prediction}")
    
    st.markdown("---")
    
    # Quick Stats Row
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Recent Training Progress")
        runs_df = load_mlflow_runs()
        if len(runs_df) > 0:
            # Get most recent run
            latest_run = runs_df.iloc[0]
            run_id = latest_run['run_id']
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.write(f"**Latest Run ID:** `{run_id[:8]}...`")
                st.write(f"**Train Loss:** {latest_run['metrics.train_loss']:.4f}")
                st.write(f"**Val Loss:** {latest_run['metrics.val_loss']:.4f}")
            with col_b:
                st.write(f"**Train Acc:** {latest_run['metrics.train_acc']:.4f}")
                st.write(f"**Val Acc:** {latest_run['metrics.val_acc']:.4f}")
        else:
            st.info("No training runs yet. Start training to see metrics.")
    
    with col2:
        st.subheader("📦 Model Registry Status")
        registry = load_model_registry()
        if registry:
            latest = registry.get_latest_model()
            if latest:
                st.success("✓ Model registry initialized")
                st.write(f"**Latest Model:** {latest['model_file']}")
                st.write(f"**Promoted:** {latest['promoted_time']}")
                st.write(f"**Val Acc:** {latest['metrics'].get('val_acc', 'N/A')}")
            else:
                st.info("No models promoted yet. Run training and promotion to populate registry.")
        else:
            st.warning("Could not load model registry")
    
    st.markdown("---")
    
    # Metrics Trend
    st.subheader("📊 Training Metrics Trend")
    runs_df = load_mlflow_runs()
    if len(runs_df) > 0:
        # Create time series
        plot_df = runs_df[['start_time', 'metrics.val_acc', 'metrics.val_loss']].copy()
        plot_df['timestamp'] = pd.to_datetime(plot_df['start_time'])
        plot_df = plot_df.sort_values('timestamp')
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Validation Accuracy", "Validation Loss")
        )
        
        fig.add_trace(
            go.Scatter(x=plot_df['timestamp'], y=plot_df['metrics.val_acc'], 
                      name='Val Acc', mode='lines+markers'),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(x=plot_df['timestamp'], y=plot_df['metrics.val_loss'],
                      name='Val Loss', mode='lines+markers'),
            row=1, col=2
        )
        
        fig.update_layout(height=400, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No metrics to display yet.")


# ============================================================================
# PAGE: MLFLOW RUNS
# ============================================================================

elif page == "🎯 MLflow Runs":
    st.header("MLflow Experiment Tracking")
    
    runs_df = load_mlflow_runs()
    
    if len(runs_df) == 0:
        st.warning("No training runs found. Start training to see runs here.")
    else:
        st.subheader(f"All Runs ({len(runs_df)})")
        
        # Select which metrics to display
        cols = st.columns([1, 1, 1])
        with cols[0]:
            show_params = st.checkbox("Show Parameters", value=True)
        with cols[1]:
            show_metrics = st.checkbox("Show Metrics", value=True)
        with cols[2]:
            sort_by = st.selectbox("Sort by", [
                "metrics.val_acc DESC",
                "metrics.val_loss ASC",
                "start_time DESC"
            ])
        
        # Re-fetch with sorting
        try:
            import mlflow
            mlflow.set_tracking_uri('sqlite:////workspace/mlflow.db')
            exp = mlflow.get_experiment_by_name('robotics_ml_pipeline_position')
            if exp:
                runs_df = mlflow.search_runs(
                    experiment_ids=[exp.experiment_id],
                    order_by=[sort_by],
                    max_results=50
                )
        except:
            pass
        
        # Display table
        display_cols = ['run_id', 'status', 'start_time']
        
        if show_params:
            param_cols = [col for col in runs_df.columns if col.startswith('params.')][:5]
            display_cols.extend(param_cols)
        
        if show_metrics:
            metric_cols = [col for col in runs_df.columns if col.startswith('metrics.')][:5]
            display_cols.extend(metric_cols)
        
        st.dataframe(runs_df[display_cols], width='stretch')
        
        # Best run highlight
        best_idx = runs_df['metrics.val_acc'].idxmax()
        best_run = runs_df.loc[best_idx]
        
        st.markdown("---")
        st.subheader("🏆 Best Run (by Val Acc)")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Run ID", best_run['run_id'][:8] + "...")
        with col2:
            st.metric("Val Acc", f"{best_run['metrics.val_acc']:.4f}")
        with col3:
            st.metric("Val Loss", f"{best_run['metrics.val_loss']:.4f}")
        with col4:
            st.metric("Epochs", int(best_run['params.epochs']) if 'params.epochs' in best_run else 'N/A')


# ============================================================================
# PAGE: MODEL REGISTRY
# ============================================================================

elif page == "📦 Model Registry":
    st.header("Model Registry & Promotion History")
    
    registry = load_model_registry()
    
    if registry is None:
        st.error("Could not load model registry")
    else:
        latest = registry.get_latest_model()
        
        if latest:
            st.subheader("✅ Latest Promoted Model")
            col1, col2 = st.columns(2)
            
            with col1:
                st.write(f"**File:** {latest['model_file']}")
                st.write(f"**Path:** `{latest['model_path']}`")
                st.write(f"**Promoted:** {latest['promoted_time']}")
                st.write(f"**Run ID:** `{latest['run_id'][:8]}...`")
            
            with col2:
                if latest.get('metrics'):
                    st.write("**Metrics:**")
                    for key, val in latest['metrics'].items():
                        if isinstance(val, float):
                            st.write(f"  {key}: `.4f`" % val)
                        else:
                            st.write(f"  {key}: {val}")
        else:
            st.info("No models have been promoted yet.")
        
        # Promotion History
        if 'history' in registry._registry and registry._registry['history']:
            st.markdown("---")
            st.subheader("📜 Promotion History")
            
            history = registry._registry['history']
            history_df = pd.DataFrame([
                {
                    'Model': entry['model_file'],
                    'Run ID': entry['run_id'][:8] + '...',
                    'Val Acc': entry['metrics'].get('val_acc', 'N/A'),
                    'Promoted': entry['promoted_time']
                }
                for entry in reversed(history[-10:])
            ])
            
            st.dataframe(history_df, width='stretch')


# ============================================================================
# PAGE: DATASET STATS
# ============================================================================

elif page == "📈 Dataset Stats":
    st.header("Dataset Information & Statistics")
    
    dataset_path = get_latest_dataset()
    
    if dataset_path is None:
        st.warning("No datasets found in /workspace/data/")
    else:
        st.success(f"✓ Found dataset: `{dataset_path}`")
        
        # Load metadata
        parquet_path = os.path.join(dataset_path, 'metadata.parquet')
        df = pd.read_parquet(parquet_path)
        
        # Dataset info
        dataset_info = load_dataset_info(dataset_path)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Frames", len(df))
        with col2:
            if 'image_file' in df.columns:
                img_count = len(df)
                st.metric("Images", img_count)
        with col3:
            if 'depth_file' in df.columns:
                depth_count = df['depth_file'].notna().sum()
                st.metric("Depth", int(depth_count))
        with col4:
            if dataset_info:
                st.metric("Export Date", dataset_info.get('export_time', 'N/A')[:10])
        
        st.markdown("---")
        
        # Dataset info JSON
        if dataset_info:
            st.subheader("📄 Dataset Info")
            with st.expander("View Full Info"):
                st.json(dataset_info)
        
        # For a single-class dataset (auto-labeled)
        if 'label' in df.columns:
            st.subheader("📊 Label Distribution")
            label_counts = df['label'].value_counts().sort_index()
            
            fig = px.bar(
                x=[f"Class {i}" for i in label_counts.index],
                y=label_counts.values,
                labels={'x': 'Class', 'y': 'Count'},
                title="Samples per Class"
            )
            st.plotly_chart(fig, width='stretch', key='run_details_plot')
        
        # Frame timestamps
        st.subheader("⏱️ Temporal Stats")
        if 't_ns' in df.columns:
            df['t_s'] = df['t_ns'] / 1e9
            duration_s = (df['t_s'].max() - df['t_s'].min())
            fps = len(df) / duration_s if duration_s > 0 else 0
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Duration", f"{duration_s:.1f}s")
            with col2:
                st.metric("Avg FPS", f"{fps:.1f}")
            with col3:
                st.metric("Timestamp Range", f"{df['t_ns'].min()} to {df['t_ns'].max()}")


# ============================================================================
# PAGE: SYSTEM INFO
# ============================================================================

elif page == "⚙️ System Info":
    st.header("System Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📂 Directory Structure")
        
        dirs_to_check = {
            'Workspace': '/workspace',
            'Data (bags)': '/workspace/data/bags',
            'Datasets': '/workspace/data/dataset*',
            'Models': '/workspace/models',
            'MLflow': '/workspace/mlruns',
            'ROS2 WS': '/workspace/ros2_ws'
        }
        
        for name, path in dirs_to_check.items():
            if '*' in path:
                # Glob pattern
                from glob import glob
                matches = glob(path)
                exists = len(matches) > 0
            else:
                exists = os.path.exists(path)
            
            status = "✓" if exists else "✗"
            st.write(f"{status} {name}: `{path}`")
    
    with col2:
        st.subheader("🔧 Pipeline Components")
        
        components = {
            'Python 3': 'python3 --version',
            'PyTorch': 'python3 -c "import torch; print(torch.__version__)"',
            'MLflow': 'python3 -c "import mlflow; print(mlflow.__version__)"',
            'ROS 2': 'source /opt/ros/humble/setup.bash && ros2 --version',
        }
        
        for name, cmd in components.items():
            try:
                import subprocess
                result = subprocess.check_output(cmd, shell=True, text=True, timeout=5)
                version = result.strip().split()[-1]
                st.write(f"✓ {name}: {version}")
            except:
                st.write(f"✗ {name}: Not found or error")
    
    st.markdown("---")
    st.subheader("📊 Quick Stats")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        bags_dir = '/workspace/data/bags'
        if os.path.isdir(bags_dir):
            bags = [d for d in os.listdir(bags_dir) if os.path.isdir(os.path.join(bags_dir, d))]
            st.metric("Rosbags", len(bags))
        else:
            st.metric("Rosbags", "0")
    
    with col2:
        datasets_dir = '/workspace/data'
        if os.path.isdir(datasets_dir):
            datasets = [d for d in os.listdir(datasets_dir) 
                       if os.path.isdir(os.path.join(datasets_dir, d)) and 
                       os.path.exists(os.path.join(datasets_dir, d, 'metadata.parquet'))]
            st.metric("Datasets", len(datasets))
        else:
            st.metric("Datasets", "0")
    
    with col3:
        models_dir = '/workspace/models'
        if os.path.isdir(models_dir):
            models = [f for f in os.listdir(models_dir) if f.endswith('.pt')]
            st.metric("Models", len(models))
        else:
            st.metric("Models", "0")
    
    st.markdown("---")
    st.info("""
    **How to use this dashboard:**
    - Select a view from the sidebar
    - Metrics refresh every 30 seconds
    - Open MLflow UI: http://localhost:5001 (if running)
    """)


# ============================================================================
# Footer
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 12px;'>
    <p>Robotics ML Data Pipeline Dashboard | Last updated: {}</p>
    <p><a href='https://github.com' target='_blank'>GitHub</a> | 
       <a href='http://localhost:5001' target='_blank'>MLflow UI</a></p>
</div>
""".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S")), unsafe_allow_html=True)
