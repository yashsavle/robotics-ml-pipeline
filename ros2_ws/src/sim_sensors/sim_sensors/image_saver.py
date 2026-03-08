import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

import numpy as np
import cv2


class ImageSaver(Node):
    def __init__(self):
        super().__init__("image_saver")

        # Subscribe to /sim/rgb topic
        self.subscription = self.create_subscription(
            Image,
            "/sim/rgb",
            self.callback,
            10
        )

        # Create output directory
        self.output_dir = "/workspace/data/frames"
        os.makedirs(self.output_dir, exist_ok=True)

        self.frame_count = 0

    def callback(self, msg: Image):
        """
        Called every time a new image message is received.
        """

        # Convert ROS Image message (raw bytes) into numpy array
        img = np.frombuffer(msg.data, dtype=np.uint8)
        img = img.reshape((msg.height, msg.width, 3))

        # Save only 1 frame every 10 messages (avoid saving 10 FPS)
        if self.frame_count % 10 == 0:
            filename = os.path.join(
                self.output_dir,
                f"frame_{self.frame_count:04d}.png"
            )

            # Convert RGB -> BGR for OpenCV
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            cv2.imwrite(filename, img_bgr)

            self.get_logger().info(f"Saved {filename}")

        self.frame_count += 1


def main():
    rclpy.init()
    node = ImageSaver()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()