import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class DepthPublisher(Node):
    def __init__(self):
        super().__init__('depth_publisher')
        self.publisher = self.create_publisher(Image, '/sim/depth', 10)
        self.timer = self.create_timer(0.1, self.publish_frame)

        self.h = 240
        self.w = 320
        self.t = 0

        # Depth in mm (uint16): wall, floor, objects
        self.DEPTH_WALL = 2000
        self.DEPTH_FLOOR = 3000
        self.DEPTH_OBJECT = 2500

    def _section_center_x(self, section: int) -> int:
        if section == 0:
            return int(self.w * 0.20)
        if section == 1:
            return int(self.w * 0.50)
        return int(self.w * 0.80)

    def publish_frame(self):
        self.t += 1
        h, w = self.h, self.w

        # Background: wall + floor
        depth = np.zeros((h, w), dtype=np.uint16)
        horizon = int(h * 0.4)
        depth[:horizon, :] = self.DEPTH_WALL
        depth[horizon:, :] = self.DEPTH_FLOOR

        mode = (self.t // 60) % 3
        jitter = int(6 * np.sin(self.t * 0.2))
        red_x = max(30, min(w - 30, self._section_center_x(mode) + jitter))
        green_x = max(30, min(w - 30, self._section_center_x(mode) + int(jitter * 0.5)))
        blue_x = max(30, min(w - 30, self._section_center_x(mode) - int(jitter * 0.5)))

        # Red box
        y_base = int(h * 0.80)
        box_w, box_h = 50, 35
        x1 = red_x - box_w // 2
        x2 = red_x + box_w // 2
        y1 = y_base - box_h
        y2 = y_base
        depth[y1:y2, x1:x2] = self.DEPTH_OBJECT

        # Green circle
        cy = int(h * 0.75)
        radius = 18
        yy, xx = np.ogrid[:h, :w]
        circle_mask = (xx - green_x) ** 2 + (yy - cy) ** 2 <= radius ** 2
        depth[circle_mask] = self.DEPTH_OBJECT

        # Blue triangle
        top_y = int(h * 0.62)
        base_y = int(h * 0.78)
        for y in range(top_y, base_y):
            alpha = (y - top_y) / max(1, (base_y - top_y))
            half_width = int(alpha * 25)
            x1 = max(0, blue_x - half_width)
            x2 = min(w, blue_x + half_width)
            depth[y:y + 1, x1:x2] = self.DEPTH_OBJECT

        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'sim_cam'
        msg.width = w
        msg.height = h
        msg.encoding = '16UC1'
        msg.step = w * 2
        msg.data = depth.tobytes()
        self.publisher.publish(msg)

        if self.t % 20 == 0:
            section_name = ["LEFT", "CENTER", "RIGHT"][mode]
            self.get_logger().info(f"Published depth frame t={self.t} mode={section_name}")


def main(args=None):
    rclpy.init(args=args)
    node = DepthPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
