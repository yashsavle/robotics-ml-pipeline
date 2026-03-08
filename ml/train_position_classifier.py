import os
import sys
import argparse
import numpy as np
import pandas as pd
import cv2
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import mlflow
from sklearn.metrics import confusion_matrix, classification_report
import json

# Add tools to path for imports
sys.path.insert(0, '/workspace/tools')
from dataset_validator import DatasetValidator
from dataset_utils import read_dataset_info

mlflow.set_tracking_uri("sqlite:////workspace/mlflow.db")


class PositionDataset(Dataset):
    def __init__(self, parquet_path: str):
        self.df = pd.read_parquet(parquet_path)
        self.base_dir = os.path.dirname(parquet_path)

    def __len__(self):
        return len(self.df)

    def _auto_label(self, rgb: np.array) -> int:
        """
        Automatically label the position of the Red Box in the image.
        0: left, 1: center, 2: right
        """
        # Split channels (image is RGB)
        r = rgb[:, :, 0].astype(np.int32)
        g = rgb[:, :, 1].astype(np.int32)
        b = rgb[:, :, 2].astype(np.int32)

        # Detect red-ish pixels (R > G+B)
        mask = (r > 140) & (g < 120) & (b < 120)

        # if detection fails, default to center
        if mask.sum() < 20:
            return 1

        # Compute x for detected red pixels
        ys, xs = np.where(mask)
        x_mean = float(xs.mean())

        w = rgb.shape[1]

        # Bucket into 3 regions
        if x_mean < w / 3:
            return 0
        elif x_mean > 2 * w / 3:
            return 2
        else:
            return 1

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.base_dir, "images", row["image_file"])

        # Load Image (OpenCV loads BGR)
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to load image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Auto-label
        y = self._auto_label(rgb)

        # Resize image for training on light machine
        rgb_small = cv2.resize(rgb, (120, 120), interpolation=cv2.INTER_AREA)

        # Convert to tensor
        x = torch.tensor(rgb_small, dtype=torch.float32).permute(2, 0, 1) / 255.0
        y = torch.tensor(y, dtype=torch.long)

        return x, y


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


def split_indices(n: int, train_ratio: float = 0.8, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    k = int(n * train_ratio)
    return idx[:k], idx[k:]


def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return float((pred == y).float().mean().item())


def compute_confusion_matrix(model, dataloader, device='cpu'):
    """
    Compute confusion matrix for the model on a dataloader.
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    return cm, np.array(all_preds), np.array(all_labels)


def save_confusion_matrix(cm, output_path, class_names=None):
    """
    Save confusion matrix as text file.
    """
    if class_names is None:
        class_names = [str(i) for i in range(len(cm))]

    with open(output_path, 'w') as f:
        f.write("Confusion Matrix\n")
        f.write("=" * 50 + "\n")
        f.write("Labels: " + ", ".join(class_names) + "\n\n")

        # Header
        f.write("Predicted / Actual |")
        for name in class_names:
            f.write(f" {name:>8} |")
        f.write("\n")
        f.write("-" * (20 + len(class_names) * 11) + "\n")

        # Rows
        for i, row in enumerate(cm):
            f.write(f"{class_names[i]:>18} |")
            for val in row:
                f.write(f" {val:>8} |")
            f.write("\n")


def main():
    parser = argparse.ArgumentParser(
        description="Train position classifier on dataset."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=os.environ.get("DATASET_PATH", "/workspace/data/dataset_balanced"),
        help="Path to dataset directory (default: /workspace/data/dataset_balanced)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=float(os.environ.get("LR", "0.001")),
        help="Learning rate (default: 0.001)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("BATCH_SIZE", "32")),
        help="Batch size (default: 32)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=int(os.environ.get("EPOCHS", "5")),
        help="Number of epochs (default: 5)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(os.environ.get("SEED", "42")),
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to use: 'cpu' or 'mps' for Apple Neural Engine (default: cpu)"
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="robotics_ml_pipeline_position",
        help="MLflow experiment name"
    )

    args = parser.parse_args()

    # Validate dataset
    print(f"\n{'='*60}")
    print("STAGE 1: Dataset Validation")
    print(f"{'='*60}")
    
    parquet_path = os.path.join(args.dataset, "metadata.parquet")
    if not os.path.exists(parquet_path):
        print(f"ERROR: Dataset not found at {args.dataset}")
        sys.exit(1)

    validator = DatasetValidator(args.dataset, verbose=True)
    if not validator.validate():
        print("\nDataset validation failed. Aborting training.")
        sys.exit(1)

    # Load dataset
    print(f"\n{'='*60}")
    print("STAGE 2: Loading Dataset")
    print(f"{'='*60}")
    
    full_ds = PositionDataset(parquet_path)
    print(f"Loaded {len(full_ds)} samples from {args.dataset}")

    train_idx, val_idx = split_indices(len(full_ds), train_ratio=0.8, seed=args.seed)
    print(f"Train/Val split: {len(train_idx)}/{len(val_idx)}")

    train_ds = torch.utils.data.Subset(full_ds, train_idx)
    val_ds = torch.utils.data.Subset(full_ds, val_idx)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Device setup
    device = args.device
    if device != "cpu" and not torch.backends.mps.is_available():
        print(f"WARNING: {device} not available, falling back to CPU")
        device = "cpu"
    print(f"Using device: {device}")

    # Model setup
    print(f"\n{'='*60}")
    print("STAGE 3: Model Training")
    print(f"{'='*60}")
    
    model = TinyCNN(num_classes=3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    # Log metadata
    dataset_info = read_dataset_info(args.dataset)

    # MLflow setup
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run():
        # Log all hyperparameters
        mlflow.log_param("lr", args.lr)
        mlflow.log_param("batch_size", args.batch_size)
        mlflow.log_param("epochs", args.epochs)
        mlflow.log_param("seed", args.seed)
        mlflow.log_param("device", device)
        mlflow.log_param("dataset_path", os.path.abspath(args.dataset))
        mlflow.log_param("dataset_rows", len(full_ds))
        mlflow.log_param("train_rows", len(train_ds))
        mlflow.log_param("val_rows", len(val_ds))

        # Log dataset info if available
        if dataset_info:
            mlflow.log_param("dataset_num_frames", dataset_info.get("num_frames"))
            mlflow.log_param("dataset_export_time", dataset_info.get("export_time"))
            if dataset_info.get("bag_source"):
                mlflow.log_param("dataset_bag_source", dataset_info.get("bag_source"))

        # Training loop
        print("\nStarting training...")
        for epoch in range(args.epochs):
            model.train()
            train_loss_sum = 0.0
            train_n = 0
            train_acc_sum = 0.0

            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = loss_fn(logits, y)

                opt.zero_grad()
                loss.backward()
                opt.step()

                train_loss_sum += float(loss.item()) * x.size(0)
                train_acc_sum += accuracy(logits, y) * x.size(0)
                train_n += x.size(0)

            train_loss = train_loss_sum / train_n
            train_acc = train_acc_sum / train_n

            # Validation
            model.eval()
            val_loss_sum = 0.0
            val_n = 0
            val_acc_sum = 0.0

            with torch.no_grad():
                for x, y in val_dl:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    loss = loss_fn(logits, y)

                    val_loss_sum += float(loss.item()) * x.size(0)
                    val_acc_sum += accuracy(logits, y) * x.size(0)
                    val_n += x.size(0)

            val_loss = val_loss_sum / val_n
            val_acc = val_acc_sum / val_n

            # Print and log metrics
            log_msg = (f"epoch={epoch} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                      f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            print(log_msg)

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("train_acc", train_acc, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)

        # Compute confusion matrix on validation set
        print(f"\n{'='*60}")
        print("STAGE 4: Evaluation")
        print(f"{'='*60}")
        
        cm, pred, labels = compute_confusion_matrix(model, val_dl, device=device)
        
        print("\nConfusion Matrix:")
        print(cm)
        
        class_names = ["Left (0)", "Center (1)", "Right (2)"]
        num_classes = cm.shape[0]
        
        # Handle case where not all classes are present in validation set
        for i in range(min(len(class_names), num_classes)):
            if i < cm.shape[0] and i < cm.shape[1]:
                tp = cm[i, i]
                fp = cm[:, i].sum() - tp
                fn = cm[i, :].sum() - tp
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                
                print(f"{class_names[i]}: precision={precision:.3f}, recall={recall:.3f}, f1={f1:.3f}")
                mlflow.log_metric(f"val_f1_{i}", f1)
            else:
                print(f"{class_names[i]}: not present in validation set")

        # Save confusion matrix
        artifacts_dir = "/workspace/ml/artifacts"
        os.makedirs(artifacts_dir, exist_ok=True)
        
        cm_path = os.path.join(artifacts_dir, "confusion_matrix.txt")
        save_confusion_matrix(cm, cm_path, class_names)
        mlflow.log_artifact(cm_path)
        print(f"Confusion matrix saved to {cm_path}")

        # Save model artifact
        model_path = os.path.join(artifacts_dir, "position_cnn.pt")
        torch.save(model.state_dict(), model_path)
        mlflow.log_artifact(model_path)
        print(f"Model saved to {model_path}")

        # Save training metadata
        training_info = {
            "model": "TinyCNN",
            "num_classes": 3,
            "class_names": class_names,
            "dataset_path": os.path.abspath(args.dataset),
            "total_epochs_trained": args.epochs,
            "final_val_acc": float(val_acc),
            "final_val_loss": float(val_loss),
            "timestamp": pd.Timestamp.now().isoformat()
        }
        
        info_path = os.path.join(artifacts_dir, "training_info.json")
        with open(info_path, "w") as f:
            json.dump(training_info, f, indent=2)
        mlflow.log_artifact(info_path)

        print(f"\n{'='*60}")
        print("Training Complete!")
        print(f"{'='*60}")
        print(f"Final Val Accuracy: {val_acc:.4f}")
        print(f"MLflow Run ID: {mlflow.active_run().info.run_id}")


if __name__ == "__main__":
    main()
