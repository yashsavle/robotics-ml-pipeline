"""
Single node that publishes /sim/rgb, /sim/depth, /sim/imu at 10 Hz.
Alternative to running rgb_publisher, depth_publisher, simple_imu_publisher separately.
"""
import math
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu


class SimSensorsNode(Node):
    def __init__(self):
        super().__init__('sim_sensors_node')
        self.pub_rgb = self.create_publisher(Image, '/sim/rgb', 10)
        self.pub_depth = self.create_publisher(Image, '/sim/depth', 10)
        self.pub_imu = self.create_publisher(Imu, '/sim/imu', 10)
        self.timer = self.create_timer(0.1, self.publish_all)

        self.h, self.w = 240, 320
        self.t = 0
        self.DEPTH_WALL = 2000
        self.DEPTH_FLOOR = 3000
        self.DEPTH_OBJECT = 2500

    def _section_center_x(self, section: int) -> int:
        if section == 0:
            return int(self.w * 0.20)
        if section == 1:
            return int(self.w * 0.50)
        return int(self.w * 0.80)

    def publish_all(self):
        self.t += 1
        h, w = self.h, self.w
        horizon = int(h * 0.4)
        mode = (self.t // 60) % 3
        # place each shape in a distinct third of the image to avoid overlap
        # red always uses section 0, green section 1, blue section 2; jitter applied separately
        jitter_red = int(6 * np.sin(self.t * 0.2))
        jitter_green = int(6 * np.sin(self.t * 0.2 + 1.0))
        jitter_blue = int(6 * np.sin(self.t * 0.2 + 2.0))
        red_x = max(30, min(w - 30, self._section_center_x(0) + jitter_red))
        green_x = max(30, min(w - 30, self._section_center_x(1) + jitter_green))
        blue_x = max(30, min(w - 30, self._section_center_x(2) + jitter_blue))
        y_base = int(h * 0.80)
        box_w, box_h = 50, 35
        cy = int(h * 0.75)
        radius = 18
        top_y, base_y = int(h * 0.62), int(h * 0.78)

        # RGB
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:horizon, :, :] = [225, 230, 160]
        img[horizon:, :, :] = [50, 50, 50]
        for i in range(0, w, 40):
            img[horizon:, i:i + 2, :] = [120, 120, 120]
        x1, x2 = red_x - box_w // 2, red_x + box_w // 2
        y1, y2 = y_base - box_h, y_base
        img[y1:y2, x1:x2, :] = [200, 60, 60]
        yy, xx = np.ogrid[:h, :w]
        circle_mask = (xx - green_x) ** 2 + (yy - cy) ** 2 <= radius ** 2
        img[circle_mask] = [60, 200, 60]
        for y in range(top_y, base_y):
            alpha = (y - top_y) / max(1, base_y - top_y)
            hw = int(alpha * 25)
            x1, x2 = max(0, blue_x - hw), min(w, blue_x + hw)
            img[y:y + 1, x1:x2, :] = [60, 120, 220]

        msg_rgb = Image()
        msg_rgb.header.stamp = self.get_clock().now().to_msg()
        msg_rgb.header.frame_id = 'sim_cam'
        msg_rgb.width = w
        msg_rgb.height = h
        msg_rgb.encoding = 'rgb8'
        msg_rgb.step = w * 3
        msg_rgb.data = img.tobytes()
        self.pub_rgb.publish(msg_rgb)

        # Depth
        depth = np.zeros((h, w), dtype=np.uint16)
        depth[:horizon, :] = self.DEPTH_WALL
        depth[horizon:, :] = self.DEPTH_FLOOR
        x1, x2 = red_x - box_w // 2, red_x + box_w // 2
        depth[y_base - box_h:y_base, x1:x2] = self.DEPTH_OBJECT
        circle_mask = (xx - green_x) ** 2 + (yy - cy) ** 2 <= radius ** 2
        depth[circle_mask] = self.DEPTH_OBJECT
        for y in range(top_y, base_y):
            alpha = (y - top_y) / max(1, base_y - top_y)
            hw = int(alpha * 25)
            x1, x2 = max(0, blue_x - hw), min(w, blue_x + hw)
            depth[y:y + 1, x1:x2] = self.DEPTH_OBJECT

        msg_depth = Image()
        msg_depth.header.stamp = msg_rgb.header.stamp
        msg_depth.header.frame_id = 'sim_cam'
        msg_depth.width = w
        msg_depth.height = h
        msg_depth.encoding = '16UC1'
        msg_depth.step = w * 2
        msg_depth.data = depth.tobytes()
        self.pub_depth.publish(msg_depth)

        # IMU
        t_sec = self.t * 0.1
        A, f = 0.5, 0.3
        msg_imu = Imu()
        msg_imu.header.stamp = msg_rgb.header.stamp
        msg_imu.header.frame_id = 'imu_frame'
        msg_imu.linear_acceleration.x = float(A * math.sin(2 * math.pi * f * t_sec))
        msg_imu.linear_acceleration.y = float(A * math.sin(2 * math.pi * f * t_sec + 0.7))
        msg_imu.linear_acceleration.z = 9.81
        self.pub_imu.publish(msg_imu)

        if self.t % 20 == 0:
            section_name = ["LEFT", "CENTER", "RIGHT"][mode]
            self.get_logger().info(f"Published rgb+depth+imu t={self.t} mode={section_name}")


def main(args=None):
    rclpy.init(args=args)
    node = SimSensorsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
