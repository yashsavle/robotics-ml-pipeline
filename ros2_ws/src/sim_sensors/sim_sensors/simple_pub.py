import math
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Imu


class SimpleImuPublisher(Node):
    def __init__(self):
        super().__init__('simple_imu_publisher')
        self.publisher = self.create_publisher(Imu, '/sim/imu', 10)
        self.timer = self.create_timer(0.1, self.publish_imu)
        self.t = 0.0

    def publish_imu(self):
        self.t += 0.1

        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'imu_frame'

        # Simple synthetic motion: bounded sine waves for linear acceleration
        A = 0.5
        f = 0.3
        msg.linear_acceleration.x = float(A * math.sin(2 * math.pi * f * self.t))
        msg.linear_acceleration.y = float(A * math.sin(2 * math.pi * f * self.t + 0.7))
        msg.linear_acceleration.z = 9.81

        self.publisher.publish(msg)

        if int(self.t * 10) % 50 == 0:
            self.get_logger().info(f"Published IMU sample t={self.t:.1f}")


def main(args=None):
    rclpy.init(args=args)
    node = SimpleImuPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.destroy_node()
        rclpy.shutdown()
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()



