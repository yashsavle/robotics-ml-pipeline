import os
import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import Int32, String

import torch
from torch import nn


class TinyCNN(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class PositionInferenceNode(Node):
    def __init__(self):
        super().__init__("position_inference_node")

        # Parameters / paths
        self.model_path = os.environ.get("MODEL_PATH", "/workspace/models/best_position_cnn.pt")

        # Load model
        self.model = TinyCNN(num_classes=3)
        self.model.load_state_dict(torch.load(self.model_path, map_location="cpu"))
        self.model.eval()

        # Subscriber to RGB topic
        self.sub = self.create_subscription(Image, "/sim/rgb", self.on_image, 10)

        # Publishers for predictions
        self.pub_pred = self.create_publisher(Int32, "/eval/position_pred", 10)
        self.pub_pred_text = self.create_publisher(String, "/eval/position_pred_text", 10)

        self.frame_count = 0
        self.get_logger().info(f"Loaded model weights from: {self.model_path}")

    def on_image(self, msg: Image):
        self.frame_count += 1

        # Convert ROS Image -> numpy RGB image
        # msg.data is bytes in rgb8 format, shape = (H, W, 3)
        h = msg.height
        w = msg.width
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, 3))

        # Resize to match training preprocessing (160x120)
        # Keep it simple using numpy slicing / nearest neighbor via indexing
        # We'll do a basic downsample using strides (fast + no extra deps)
        img_small = img[::2, ::2, :]  # approx 240x320 -> 120x160

        # Convert to tensor (C,H,W), normalize 0..1
        x = torch.tensor(img_small, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0

        # Run inference
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0)
            pred = int(torch.argmax(probs).item())
            conf = float(probs[pred].item())

        # Publish int prediction
        out = Int32()
        out.data = pred
        self.pub_pred.publish(out)

        # Publish human-readable prediction
        names = ["LEFT", "CENTER", "RIGHT"]
        txt = String()
        txt.data = f"{names[pred]} (conf={conf:.2f})"
        self.pub_pred_text.publish(txt)

        # Log occasionally
        if self.frame_count % 20 == 0:
            self.get_logger().info(f"pred={names[pred]} conf={conf:.2f} frame={self.frame_count}")


def main(args=None):
    rclpy.init(args=args)
    node = PositionInferenceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()