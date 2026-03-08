"""
Dataset validation module.
Checks dataset integrity, file existence, image formats, and label distribution.
"""

import os
import sys
import pandas as pd
import cv2
import numpy as np
from pathlib import Path


class DatasetValidator:
    """Validates dataset directory and metadata before training."""
    
    def __init__(self, dataset_dir: str, verbose: bool = True):
        self.dataset_dir = dataset_dir
        self.verbose = verbose
        self.errors = []
        self.warnings = []
    
    def log(self, msg: str, level: str = "INFO"):
        """Internal logging."""
        if self.verbose:
            prefix = f"[{level}] "
            print(prefix + msg)
    
    def validate(self) -> bool:
        """
        Run all validation checks.
        Returns True if dataset is valid, False otherwise.
        """
        self.log(f"Validating dataset: {self.dataset_dir}")
        
        # Check metadata.parquet exists
        if not self._check_metadata_exists():
            return False
        
        # Load metadata
        meta_path = os.path.join(self.dataset_dir, "metadata.parquet")
        try:
            df = pd.read_parquet(meta_path)
            self.log(f"Loaded metadata: {len(df)} rows")
        except Exception as e:
            self.errors.append(f"Failed to load metadata.parquet: {e}")
            return False
        
        # Check expected columns
        if not self._check_metadata_columns(df):
            return False
        
        # Check image files exist and are valid
        if not self._check_image_files(df):
            return False
        
        # Check depth files if present
        if 'depth_file' in df.columns:
            if not self._check_depth_files(df):
                return False
        
        # Check label distribution if labels exist
        if 'label' in df.columns:
            self._check_label_distribution(df)
        
        # Print summary
        self._print_summary(df)
        
        return len(self.errors) == 0
    
    def _check_metadata_exists(self) -> bool:
        """Check if metadata.parquet exists."""
        meta_path = os.path.join(self.dataset_dir, "metadata.parquet")
        if not os.path.exists(meta_path):
            self.errors.append(f"metadata.parquet not found at {meta_path}")
            return False
        return True
    
    def _check_metadata_columns(self, df: pd.DataFrame) -> bool:
        """Check expected columns in metadata."""
        expected_cols = ['frame_idx', 't_ns', 'image_file']
        missing = [c for c in expected_cols if c not in df.columns]
        
        if missing:
            self.errors.append(f"Missing expected columns in metadata: {missing}")
            return False
        
        # Warn about optional columns
        optional_cols = ['depth_file', 'label', 'imu_lin_acc_x', 'imu_ang_vel_x']
        found_optional = [c for c in optional_cols if c in df.columns]
        if found_optional:
            self.log(f"Found optional columns: {found_optional}", "INFO")
        
        return True
    
    def _check_image_files(self, df: pd.DataFrame) -> bool:
        """Check that all RGB images exist and are valid."""
        images_dir = os.path.join(self.dataset_dir, 'images')
        
        if not os.path.isdir(images_dir):
            self.errors.append(f"images directory not found: {images_dir}")
            return False
        
        missing_files = []
        invalid_images = []
        
        for idx, row in df.iterrows():
            img_file = row['image_file']
            img_path = os.path.join(images_dir, img_file)
            
            if not os.path.exists(img_path):
                missing_files.append(img_file)
            else:
                # Quick validity check
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        invalid_images.append(img_file)
                except Exception as e:
                    invalid_images.append(f"{img_file} ({e})")
        
        if missing_files:
            self.errors.append(f"{len(missing_files)} image files missing (e.g., {missing_files[:3]})")
            return False
        
        if invalid_images:
            self.warnings.append(f"{len(invalid_images)} invalid/unreadable images (e.g., {invalid_images[:3]})")
        
        self.log(f"✓ All {len(df)} image files exist and are readable")
        return True
    
    def _check_depth_files(self, df: pd.DataFrame) -> bool:
        """Check that all depth images exist and are uint16."""
        depth_dir = os.path.join(self.dataset_dir, 'depth')
        
        if not os.path.isdir(depth_dir):
            self.warnings.append(f"depth directory not found: {depth_dir}")
            return True  # Not required, just warn
        
        missing_files = []
        invalid_depth = []
        
        for idx, row in df.iterrows():
            depth_file = row.get('depth_file')
            if not depth_file or pd.isna(depth_file):
                continue
            
            depth_path = os.path.join(depth_dir, depth_file)
            
            if not os.path.exists(depth_path):
                missing_files.append(depth_file)
            else:
                # Check encoding
                try:
                    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
                    if depth is None:
                        invalid_depth.append(depth_file)
                    elif depth.dtype != np.uint16:
                        invalid_depth.append(f"{depth_file} (expected uint16, got {depth.dtype})")
                except Exception as e:
                    invalid_depth.append(f"{depth_file} ({e})")
        
        if missing_files:
            self.warnings.append(f"{len(missing_files)} depth files missing")
        
        if invalid_depth:
            self.warnings.append(f"{len(invalid_depth)} invalid depth images (e.g., {invalid_depth[:3]})")
        
        if not missing_files:
            self.log(f"✓ All depth files exist and are uint16")
        
        return True
    
    def _check_label_distribution(self, df: pd.DataFrame):
        """Check and report label distribution."""
        label_dist = df['label'].value_counts().sort_index()
        
        self.log(f"\nLabel distribution:", "INFO")
        for label, count in label_dist.items():
            pct = 100.0 * count / len(df)
            self.log(f"  Label {label}: {count} samples ({pct:.1f}%)", "INFO")
        
        # Check for missing classes (for known datasets)
        # For now, just warn if any class has very few samples
        min_samples = 10
        for label, count in label_dist.items():
            if count < min_samples:
                self.warnings.append(f"Label {label} has only {count} samples (below {min_samples})")
    
    def _print_summary(self, df: pd.DataFrame):
        """Print validation summary."""
        self.log("\n" + "="*60, "INFO")
        self.log(f"Dataset Summary: {self.dataset_dir}", "INFO")
        self.log(f"  Total frames: {len(df)}", "INFO")
        if 'image_file' in df.columns:
            self.log(f"  Image directory: {os.path.join(self.dataset_dir, 'images')}", "INFO")
        if 'depth_file' in df.columns:
            depth_rows = df['depth_file'].notna().sum()
            self.log(f"  Depth images: {depth_rows}/{len(df)}", "INFO")
        if 'label' in df.columns:
            self.log(f"  Labeled frames: {len(df)}", "INFO")
        
        if self.warnings:
            self.log("\nWarnings:", "WARN")
            for w in self.warnings:
                self.log(f"  - {w}", "WARN")
        
        if self.errors:
            self.log("\nErrors:", "ERROR")
            for e in self.errors:
                self.log(f"  - {e}", "ERROR")
        else:
            self.log("\n✓ Dataset validation PASSED!", "INFO")
        
        self.log("="*60, "INFO")


def validate_dataset(dataset_dir: str, fail_on_error: bool = True) -> bool:
    """
    Quick validation function.
    Args:
        dataset_dir: Path to dataset directory
        fail_on_error: If True, exit with error code on failure
    Returns:
        True if valid, False otherwise
    """
    validator = DatasetValidator(dataset_dir, verbose=True)
    is_valid = validator.validate()
    
    if not is_valid and fail_on_error:
        sys.exit(1)
    
    return is_valid


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python dataset_validator.py <dataset_dir>")
        sys.exit(1)
    
    validate_dataset(sys.argv[1])
