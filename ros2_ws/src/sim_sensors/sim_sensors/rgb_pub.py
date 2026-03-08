import numpy as np  # For image creation and math
import rclpy  # ROS 2 python
from rclpy.node import Node  # Base node class
from sensor_msgs.msg import Image  # ROS image message


class RGBPublisher(Node):
    def __init__(self):
        super().__init__('rgb_publisher')  # Node name in ROS graph

        self.publisher = self.create_publisher(Image, '/sim/rgb', 10)  # Publish /sim/rgb
        self.timer = self.create_timer(0.1, self.publish_frame)  # 10 Hz timer

        self.h = 240  # image height
        self.w = 320  # image width
        self.t = 0    # frame counter

    def _section_center_x(self, section: int) -> int:
        """
        Returns a safe x-center for a given section:
          section 0 => left
          section 1 => center
          section 2 => right
        """
        if section == 0:
            return int(self.w * 0.20)  # left
        if section == 1:
            return int(self.w * 0.50)  # center
        return int(self.w * 0.80)      # right

    def publish_frame(self):
        self.t += 1  # increment frame count

        h, w = self.h, self.w  # local vars

        # ----------------------------
        # 1) Background: wall + floor
        # ----------------------------
        img = np.zeros((h, w, 3), dtype=np.uint8)  # black canvas

        horizon = int(h * 0.4)  # wall/floor boundary
        img[:horizon, :, :] = [225, 230, 160]  # wall
        img[horizon:, :, :] = [50, 50, 50]     # floor

        # Floor tiles
        for i in range(0, w, 40):
            img[horizon:, i:i + 2, :] = [120, 120, 120]

        # ----------------------------------------
        # 2) Choose section mode (L/C/R) over time
        # ----------------------------------------
        # At 10 Hz, 60 frames = ~6 seconds
        mode = (self.t // 60) % 3  # cycles: 0 -> 1 -> 2 -> 0 ...

        # Small jitter inside the same section (keeps it realistic but balanced)
        jitter = int(6 * np.sin(self.t * 0.2))  # small horizontal oscillation

        # Base x positions for each object in the chosen section
        red_x = self._section_center_x(mode) + jitter
        green_x = self._section_center_x(mode) + int(jitter * 0.5)
        blue_x = self._section_center_x(mode) - int(jitter * 0.5)

        # Keep inside bounds (safety clamp)
        red_x = max(30, min(w - 30, red_x))
        green_x = max(30, min(w - 30, green_x))
        blue_x = max(30, min(w - 30, blue_x))

        # ----------------------------
        # 3) Draw Object A: RED BOX
        # ----------------------------
        y_base = int(h * 0.80)  # floor area
        box_w, box_h = 50, 35   # size
        x1 = red_x - box_w // 2
        x2 = red_x + box_w // 2
        y1 = y_base - box_h
        y2 = y_base
        img[y1:y2, x1:x2, :] = [200, 60, 60]  # red rectangle

        # ----------------------------
        # 4) Draw Object B: GREEN CIRCLE
        # ----------------------------
        cy = int(h * 0.75)  # circle center y
        radius = 18
        yy, xx = np.ogrid[:h, :w]
        circle_mask = (xx - green_x) ** 2 + (yy - cy) ** 2 <= radius ** 2
        img[circle_mask] = [60, 200, 60]  # green fill

        # ----------------------------
        # 5) Draw Object C: BLUE TRIANGLE
        # ----------------------------
        top_y = int(h * 0.62)
        base_y = int(h * 0.78)
        for y in range(top_y, base_y):
            alpha = (y - top_y) / max(1, (base_y - top_y))
            half_width = int(alpha * 25)
            x1 = max(0, blue_x - half_width)
            x2 = min(w, blue_x + half_width)
            img[y:y + 1, x1:x2, :] = [60, 120, 220]  # blue

        # ----------------------------
        # 6) Publish ROS Image message
        # ----------------------------
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'sim_cam'
        msg.width = w
        msg.height = h
        msg.encoding = 'rgb8'
        msg.step = w * 3
        msg.data = img.tobytes()

        self.publisher.publish(msg)

        # Log occasionally
        if self.t % 20 == 0:
            section_name = ["LEFT", "CENTER", "RIGHT"][mode]
            self.get_logger().info(f"Published frame t={self.t} mode={section_name}")


def main(args=None):
    rclpy.init(args=args)
    node = RGBPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()