import os
import numpy as np
import pandas as pd
import cv2
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import mlflow


class PositionDataset(Dataset):
    def __init__(self, parquet_path: str):
        self.df = pd.read_parquet(parquet_path)
        self.base_dir = os.path.dirname(parquet_path)

    def __len__(self):
        return len(self.df)

    def _auto_label(self, rgb: np.ndarray) -> int:
        r = rgb[:, :, 0].astype(np.int32)
        g = rgb[:, :, 1].astype(np.int32)
        b = rgb[:, :, 2].astype(np.int32)
        mask = (r > 140) & (g < 120) & (b < 120)
        if mask.sum() < 20:
            return 1
        xs = np.where(mask)[1]
        x_mean = float(xs.mean())
        w = rgb.shape[1]
        if x_mean < w / 3:
            return 0
        elif x_mean < 2 * w / 3:
            return 1
        else:
            return 2

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.base_dir, "images", row["image_file"])
        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        y = self._auto_label(rgb)
        rgb_small = cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA)
        x = torch.tensor(rgb_small, dtype=torch.float32).permute(2, 0, 1) / 255.0
        return x, int(y)


class TinyCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def main():
    parquet_path = "/workspace/data/dataset_balanced/metadata.parquet"
    model_path = "/workspace/models/best_position_cnn.pt"

    mlflow.set_tracking_uri("sqlite:////workspace/mlflow.db")
    mlflow.set_experiment("robotics_ml_pipeline_position")

    ds = PositionDataset(parquet_path)
    dl = DataLoader(ds, batch_size=64, shuffle=False)

    model = TinyCNN(num_classes=3)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()

    cm = np.zeros((3, 3), dtype=np.int64)

    with torch.no_grad():
        for x, y in dl:
            logits = model(x)
            pred = logits.argmax(dim=1).cpu().numpy()
            y = np.array(y)
            for t, p in zip(y, pred):
                cm[int(t), int(p)] += 1

    # Save artifact
    os.makedirs("/workspace/ml/artifacts", exist_ok=True)
    out = "/workspace/ml/artifacts/confusion_matrix.txt"
    with open(out, "w") as f:
        f.write("rows=true (0=L,1=C,2=R), cols=pred\n")
        f.write(str(cm) + "\n")

    print("Confusion matrix:\n", cm)

    # Log artifact to a new MLflow run
    with mlflow.start_run(run_name="eval_confusion_matrix"):
        mlflow.log_artifact(out)


if __name__ == "__main__":
    main()