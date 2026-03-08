import os
import threading
import numpy as np
import cv2
import pandas as pd
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu


class SyncLoggerNode(Node):
    def __init__(self):
        super().__init__('sync_logger_node')
        # Default under /workspace so files appear in the mounted project (Docker)
        self.declare_parameter('output_dir', '/workspace/data/dataset_live')
        self.declare_parameter('max_frames', 0)  # 0 = no limit
        self.declare_parameter('sync_tolerance_ns', 20_000_000)  # 20ms in nanoseconds
        
        out_dir = self.get_parameter('output_dir').get_parameter_value().string_value
        self.max_frames = self.get_parameter('max_frames').get_parameter_value().integer_value
        self.sync_tolerance_ns = self.get_parameter('sync_tolerance_ns').get_parameter_value().integer_value
        
        self.out_dir = os.path.abspath(out_dir)
        self.images_dir = os.path.join(self.out_dir, 'images')
        self.depth_dir = os.path.join(self.out_dir, 'depth')
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.depth_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._last_rgb = None
        self._last_depth = None
        self._last_imu = None
        self._last_rgb_time = None
        self._rows = []
        self._frame_idx = 0
        
        # Sync statistics
        self._sync_stats = {
            'total_messages': 0,
            'synced_frames': 0,
            'dropped_rgb': 0,
            'dropped_depth': 0,
            'dropped_imu': 0,
            'sync_lag_rgb_depth_ns': [],
            'sync_lag_rgb_imu_ns': []
        }

        self._sub_rgb = self.create_subscription(Image, '/sim/rgb', self._cb_rgb, 10)
        self._sub_depth = self.create_subscription(Image, '/sim/depth', self._cb_depth, 10)
        self._sub_imu = self.create_subscription(Imu, '/sim/imu', self._cb_imu, 10)

        self.get_logger().info(
            f'Sync logger initialized: {self.out_dir} '
            f'(max_frames={self.max_frames}, sync_tolerance={self.sync_tolerance_ns}ns)'
        )

    def _msg_timestamp_ns(self, msg) -> int:
        """Extract timestamp from ROS message header in nanoseconds."""
        return msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

    def _is_synchronized(self) -> bool:
        """
        Check if RGB, Depth, and IMU messages are synchronized within tolerance.
        Returns True if all three are present and within sync_tolerance_ns of RGB timestamp.
        """
        if self._last_rgb is None or self._last_depth is None or self._last_imu is None:
            return False
        
        rgb_t = self._msg_timestamp_ns(self._last_rgb)
        depth_t = self._msg_timestamp_ns(self._last_depth)
        imu_t = self._msg_timestamp_ns(self._last_imu)
        
        # Check time differences
        rgb_depth_lag = abs(rgb_t - depth_t)
        rgb_imu_lag = abs(rgb_t - imu_t)
        
        is_synced = (rgb_depth_lag <= self.sync_tolerance_ns and 
                     rgb_imu_lag <= self.sync_tolerance_ns)
        
        if is_synced:
            self._sync_stats['sync_lag_rgb_depth_ns'].append(rgb_depth_lag)
            self._sync_stats['sync_lag_rgb_imu_ns'].append(rgb_imu_lag)
        
        return is_synced

    def _cb_rgb(self, msg):
        with self._lock:
            self._last_rgb = msg
            self._last_rgb_time = self._msg_timestamp_ns(msg)
            self._sync_stats['total_messages'] += 1
            self._maybe_write_frame()

    def _cb_depth(self, msg):
        with self._lock:
            self._last_depth = msg
            self._sync_stats['total_messages'] += 1

    def _cb_imu(self, msg):
        with self._lock:
            self._last_imu = msg
            self._sync_stats['total_messages'] += 1

    def _maybe_write_frame(self):
        """
        Attempt to write a synchronized frame if all sensors are ready and synchronized.
        Prevents double-writing by clearing the message after write.
        """
        if not self._is_synchronized():
            return
        
        if self.max_frames > 0 and self._frame_idx >= self.max_frames:
            return

        try:
            idx = self._frame_idx
            self._frame_idx += 1
            self._sync_stats['synced_frames'] += 1

            # RGB
            h, w = self._last_rgb.height, self._last_rgb.width
            if self._last_rgb.encoding != 'rgb8':
                self.get_logger().warn(f'Unsupported RGB encoding {self._last_rgb.encoding}')
                return
            rgb = np.frombuffer(self._last_rgb.data, dtype=np.uint8).reshape((h, w, 3))
            rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            rgb_path = f'rgb_{idx:06d}.png'
            cv2.imwrite(os.path.join(self.images_dir, rgb_path), rgb_bgr)

            # Depth
            depth_path = ''
            if self._last_depth.encoding == '16UC1':
                depth = np.frombuffer(self._last_depth.data, dtype=np.uint16).reshape(
                    (self._last_depth.height, self._last_depth.width)
                )
                depth_path = f'depth_{idx:06d}.png'
                cv2.imwrite(os.path.join(self.depth_dir, depth_path), depth)
            else:
                self.get_logger().warn(f'Unsupported depth encoding {self._last_depth.encoding}')

            # Metadata
            t_ns = self._last_rgb_time
            imu = self._last_imu
            row = {
                'frame_idx': idx,
                't_ns': t_ns,
                'image_file': rgb_path,
                'depth_file': depth_path,
                'imu_lin_acc_x': float(imu.linear_acceleration.x),
                'imu_lin_acc_y': float(imu.linear_acceleration.y),
                'imu_lin_acc_z': float(imu.linear_acceleration.z),
                'imu_ang_vel_x': float(imu.angular_velocity.x),
                'imu_ang_vel_y': float(imu.angular_velocity.y),
                'imu_ang_vel_z': float(imu.angular_velocity.z),
            }
            self._rows.append(row)
            
            # Clear last messages to avoid re-syncing with stale data
            self._last_rgb = None
            self._last_depth = None
            self._last_imu = None

            if idx > 0 and idx % 100 == 0:
                self._flush_parquet()
                self._log_sync_stats()
            
            if idx % 50 == 0:
                self.get_logger().info(
                    f'Synced frame {idx} (synced={self._sync_stats["synced_frames"]}, '
                    f'total_msgs={self._sync_stats["total_messages"]})'
                )
        except Exception as e:
            self.get_logger().error(f'Error writing frame: {e}')

    def _log_sync_stats(self):
        """Log synchronization statistics."""
        stats = self._sync_stats
        synced = stats['synced_frames']
        total = stats['total_messages']
        
        msg = f"Sync stats: {synced} synced frames from {total} total messages"
        if stats['sync_lag_rgb_depth_ns']:
            avg_lag = np.mean(stats['sync_lag_rgb_depth_ns']) / 1_000_000
            msg += f" | RGB-Depth lag: {avg_lag:.2f}ms avg"
        if stats['sync_lag_rgb_imu_ns']:
            avg_lag = np.mean(stats['sync_lag_rgb_imu_ns']) / 1_000_000
            msg += f" | RGB-IMU lag: {avg_lag:.2f}ms avg"
        
        self.get_logger().info(msg)

    def _flush_parquet(self):
        if not self._rows:
            return
        path = os.path.join(self.out_dir, 'metadata.parquet')
        df = pd.DataFrame(self._rows)
        df.to_parquet(path, index=False)
        self.get_logger().info(f'Wrote {path} ({len(self._rows)} rows)')

    def destroy_node(self):
        self._flush_parquet()
        self._log_sync_stats()
        self.get_logger().info(f'Sync logger shutdown complete. Stats: {self._sync_stats}')
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SyncLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
