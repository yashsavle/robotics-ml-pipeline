"""
Shared utilities for dataset export and validation.
Ensures consistent metadata tracking across export methods.
"""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path


def get_git_info():
    """
    Retrieve git commit hash if in a git repo, otherwise None.
    """
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True
        ).strip()
        return commit
    except Exception:
        return None


def create_dataset_info(
    output_dir: str,
    bag_path: str = None,
    num_frames: int = 0,
    image_size: tuple = None,  # (height, width)
    label_distribution: dict = None,
    camera_info: dict = None
):
    """
    Generate and save dataset_info.json alongside metadata.parquet.
    
    Args:
        output_dir: Dataset output directory
        bag_path: Source rosbag path (if exported from bag)
        num_frames: Total frames in dataset
        image_size: Tuple of (height, width)
        label_distribution: Dict of label -> count
        camera_info: Optional dict with camera calibration/metadata
    
    Returns:
        dict: The dataset info that was written
    """
    dataset_info = {
        "export_time": datetime.now().isoformat(),
        "num_frames": num_frames,
        "image_size": image_size,
        "bag_source": bag_path,
        "label_distribution": label_distribution or {},
        "git_commit": get_git_info(),
        "camera_info": camera_info or {}
    }
    
    info_path = os.path.join(output_dir, "dataset_info.json")
    with open(info_path, "w") as f:
        json.dump(dataset_info, f, indent=2)
    
    return dataset_info


def read_dataset_info(dataset_dir: str) -> dict:
    """
    Read dataset_info.json from a dataset directory.
    Returns empty dict if file doesn't exist.
    """
    info_path = os.path.join(dataset_dir, "dataset_info.json")
    if not os.path.exists(info_path):
        return {}
    
    with open(info_path, "r") as f:
        return json.load(f)
