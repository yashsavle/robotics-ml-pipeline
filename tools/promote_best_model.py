"""
Model promotion and registry management.
Selects best model from MLflow runs, promotes to /workspace/models/,
and maintains a registry.json file for inference nodes.
"""

import os
import sys
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict

import mlflow
from mlflow.entities import Run


class ModelRegistry:
    """Manages model registry and promotion."""
    
    DEFAULT_REGISTRY_PATH = "/workspace/models/registry.json"
    DEFAULT_MODEL_DIR = "/workspace/models"
    
    def __init__(self, registry_path: str = None, model_dir: str = None):
        self.registry_path = registry_path or self.DEFAULT_REGISTRY_PATH
        self.model_dir = model_dir or self.DEFAULT_MODEL_DIR
        
        # Ensure model directory exists
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Load or initialize registry
        self._registry = self._load_registry()
    
    def _load_registry(self) -> Dict:
        """Load registry from file or initialize empty."""
        if os.path.exists(self.registry_path):
            try:
                with open(self.registry_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"WARNING: Failed to load registry: {e}")
                return {}
        return {}
    
    def _save_registry(self):
        """Save registry to file."""
        with open(self.registry_path, 'w') as f:
            json.dump(self._registry, f, indent=2)
        print(f"Registry saved to {self.registry_path}")
    
    def promote_model(
        self,
        run_id: str,
        src_artifact_path: str,
        dst_filename: str = "model.pt",
        metrics: Dict = None,
        run_params: Dict = None,
        tags: Dict = None
    ) -> bool:
        """
        Promote a model to the registry.
        
        Args:
            run_id: MLflow run ID
            src_artifact_path: Path to artifact (absolute or relative to run's artifact dir)
            dst_filename: Name of file in models/ directory
            metrics: Dict of metrics to store in registry
            run_params: Dict of parameters to store in registry
            tags: Dict of tags to store in registry
        
        Returns:
            True if promotion successful, False otherwise
        """
        try:
            # Get MLflow run
            run = mlflow.get_run(run_id)
            
            # Construct full artifact path
            if os.path.isabs(src_artifact_path):
                src_full_path = src_artifact_path
            else:
                artifact_dir = run.info.artifact_uri.replace("file://", "")
                src_full_path = os.path.join(artifact_dir, src_artifact_path)
            
            if not os.path.exists(src_full_path):
                print(f"ERROR: Source artifact not found: {src_full_path}")
                return False
            
            # Copy to models directory
            dst_path = os.path.join(self.model_dir, dst_filename)
            shutil.copy2(src_full_path, dst_path)
            print(f"Promoted model: {src_full_path} -> {dst_path}")
            
            # Update registry
            entry = {
                "run_id": run_id,
                "promoted_time": datetime.now().isoformat(),
                "model_file": dst_filename,
                "model_path": os.path.abspath(dst_path),
                "metrics": metrics or {},
                "params": run_params or {},
                "tags": tags or {}
            }
            
            self._registry["latest"] = entry
            self._registry["history"] = self._registry.get("history", [])
            self._registry["history"].append(entry)
            
            # Keep only last 10 promotions
            if len(self._registry["history"]) > 10:
                self._registry["history"] = self._registry["history"][-10:]
            
            self._save_registry()
            return True
            
        except Exception as e:
            print(f"ERROR during promotion: {e}")
            return False
    
    def get_latest_model(self) -> Optional[Dict]:
        """Get the latest promoted model entry."""
        return self._registry.get("latest")
    
    def get_model_path(self) -> Optional[str]:
        """Get path to latest promoted model."""
        latest = self.get_latest_model()
        if latest:
            return latest.get("model_path")
        return None
    
    def print_registry(self):
        """Print registry contents."""
        if "latest" in self._registry:
            latest = self._registry["latest"]
            print("\n" + "="*60)
            print("Latest Promoted Model")
            print("="*60)
            print(f"Run ID: {latest['run_id']}")
            print(f"Model: {latest['model_file']}")
            print(f"Path: {latest['model_path']}")
            print(f"Promoted: {latest['promoted_time']}")
            
            if latest.get("metrics"):
                print("\nMetrics:")
                for key, val in latest["metrics"].items():
                    print(f"  {key}: {val:.4f}")
            
            print("="*60 + "\n")
        else:
            print("No models in registry yet.")


def promote_best_model_by_metric(
    experiment_name: str = "robotics_ml_pipeline_position",
    metric_name: str = "val_acc",
    artifact_name: str = "position_cnn.pt",
    dst_filename: str = "best_position_cnn.pt",
    mlflow_uri: str = "sqlite:////workspace/mlflow.db"
) -> bool:
    """
    Find best run by metric and promote its model artifact.
    
    Args:
        experiment_name: MLflow experiment name
        metric_name: Metric to sort by (ascending=False)
        artifact_name: Name of artifact file in run
        dst_filename: Destination filename in /workspace/models/
        mlflow_uri: MLflow tracking URI
    
    Returns:
        True if promotion successful
    """
    mlflow.set_tracking_uri(mlflow_uri)
    
    # Get experiment
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if not experiment:
        print(f"ERROR: Experiment '{experiment_name}' not found")
        return False
    
    # Search for best run
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric_name} DESC"],
        max_results=1
    )
    
    if len(runs) == 0:
        print(f"ERROR: No runs found in experiment '{experiment_name}'")
        return False
    
    best_run = runs.iloc[0]
    run_id = best_run['run_id']
    best_metric = best_run[f'metrics.{metric_name}']
    
    print(f"\nBest run found:")
    print(f"  Run ID: {run_id}")
    print(f"  Metric ({metric_name}): {best_metric:.4f}")
    
    # Promote model
    registry = ModelRegistry()
    
    # Collect metrics and params for registry
    metrics_dict = {}
    params_dict = {}
    
    run = mlflow.get_run(run_id)
    for key, val in run.data.metrics.items():
        metrics_dict[key] = val
    for key, val in run.data.params.items():
        params_dict[key] = val
    
    success = registry.promote_model(
        run_id=run_id,
        src_artifact_path=artifact_name,
        dst_filename=dst_filename,
        metrics=metrics_dict,
        run_params=params_dict
    )
    
    if success:
        registry.print_registry()
    
    return success


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Promote best model from MLflow to models/ registry."
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="robotics_ml_pipeline_position",
        help="MLflow experiment name"
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="val_acc",
        help="Metric to optimize (default: val_acc)"
    )
    parser.add_argument(
        "--artifact",
        type=str,
        default="position_cnn.pt",
        help="Artifact name in MLflow run"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="best_position_cnn.pt",
        help="Destination filename in /workspace/models/"
    )
    parser.add_argument(
        "--mlflow-uri",
        type=str,
        default="sqlite:////workspace/mlflow.db",
        help="MLflow tracking URI"
    )
    
    args = parser.parse_args()
    
    success = promote_best_model_by_metric(
        experiment_name=args.experiment,
        metric_name=args.metric,
        artifact_name=args.artifact,
        dst_filename=args.output,
        mlflow_uri=args.mlflow_uri
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
