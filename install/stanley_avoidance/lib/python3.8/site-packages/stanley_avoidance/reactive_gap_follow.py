#!/usr/bin/env python3
import math
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped
from tf2_msgs.msg import TFMessage

class ReactiveFollowGap(Node):
    def __init__(self):
        super().__init__('reactive_follow_gap')
        
        # Topics & Subscriptions, Publishers
        lidarscan_topic = '/scan'
        drive_topic = '/drive'
        tf_topic = '/tf'  # Using /tf for position tracking

        # Subscribe to LiDAR
        self.lidar_sub = self.create_subscription(
            LaserScan, lidarscan_topic, self.lidar_callback, 10)
        
        # Subscribe to TF
        self.tf_sub = self.create_subscription(
            TFMessage, tf_topic, self.tf_callback, 10)

        # Publish to drive
        self.drive_pub = self.create_publisher(AckermannDriveStamped, drive_topic, 10)

        # Initialize state variables
        self.angles = None
        self.angles_initialized = False

    def preprocess_lidar(self, data, window_size=7):
        """Preprocess the LiDAR scan array."""
        steering_viewport = 70  # in degrees
        ranges = np.array(data.ranges)
        if not self.angles_initialized:
            min_angle = data.angle_min
            max_angle = data.angle_max
            self.angles = np.linspace(min_angle, max_angle, ranges.shape[0])
            self.angles_initialized = True
            self.good_angle_idx = np.where(np.logical_and(
                self.angles > np.radians(-steering_viewport),
                self.angles < np.radians(steering_viewport)))
            self.angles = self.angles[self.good_angle_idx]

        # Handle NaNs and Infs
        ranges[np.isnan(ranges)] = 0
        good_idx = np.isfinite(ranges)
        ranges[~good_idx] = 5  # Replace Inf with 5

        # Smooth ranges
        kernel = np.ones((1, window_size)) / window_size
        smoothed_ranges = np.convolve(ranges, kernel[0], 'same')
        smoothed_ranges[~good_idx] = 0
        smoothed_ranges = np.clip(smoothed_ranges, 0, 3)
        smoothed_ranges = smoothed_ranges[self.good_angle_idx]
        return smoothed_ranges

    def find_max_gap(self, free_space_ranges):
        temp_arr = np.copy(free_space_ranges)
        temp_arr[np.nonzero(temp_arr)] = 2
        split = np.split(np.arange(free_space_ranges.shape[0]),
                         np.where(np.abs(np.diff(temp_arr)) >= 1)[0] + 1)
        sorted_split = sorted(split, key=len, reverse=True)
        for segment in sorted_split:
            if np.any(free_space_ranges[segment]):
                return np.min(segment), np.min(segment) + len(segment) - 1
        return 0, 0

    def find_best_point(self, start_i, end_i, ranges):
        return self.angles[np.argmax(ranges[start_i:end_i]) + start_i]

    def set_bubble(self, ranges, closest_point_idx, rb=0.6):
        angle = self.angles[closest_point_idx]
        dtheta = np.arctan2(rb, ranges[closest_point_idx])
        bubble_idx = np.where(
            np.logical_and(self.angles > angle - dtheta, self.angles < angle + dtheta))
        ranges[bubble_idx] = 0
        return ranges

    def compute_speed(self, gap_size, min_gap=1.5, max_gap=3.0, min_speed=1.5, max_speed=3.2):
        gap_size = np.clip(gap_size, min_gap, max_gap)
        return min_speed + (max_speed - min_speed) * ((gap_size - min_gap) / (max_gap - min_gap))

    def lidar_callback(self, data):
        proc_ranges = self.preprocess_lidar(data)
        closest_point_idx = np.argmin(proc_ranges[np.nonzero(proc_ranges)])
        self.get_logger().info(f"Closest Point Index: {closest_point_idx}")
        bubbled_ranges = self.set_bubble(proc_ranges, closest_point_idx)
        gap_start, gap_end = self.find_max_gap(bubbled_ranges)
        if gap_start >= len(self.angles) or gap_end >= len(self.angles):
            self.get_logger().error("Gap indices out of bounds!")
            return
        max_distance = np.max(bubbled_ranges[gap_start:gap_end])
        speed = self.compute_speed(max_distance)
        desired_angle = self.find_best_point(gap_start, gap_end, bubbled_ranges)
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = "laser"
        drive_msg.drive.steering_angle = desired_angle
        drive_msg.drive.speed = speed
        self.get_logger().info(f"Desired Angle: {desired_angle}, Speed: {speed}")
        self.drive_pub.publish(drive_msg)
    
    def tf_callback(self, msg):
        for transform in msg.transforms:
            if transform.header.frame_id == 'ego_racecar/odom' and transform.child_frame_id == 'ego_racecar/base_link':
                x = transform.transform.translation.x
                y = transform.transform.translation.y
                self.get_logger().info(f"TF Position: x={x}, y={y}")

def main(args=None):
    rclpy.init(args=args)
    reactive_follow_gap = ReactiveFollowGap()
    try:
        rclpy.spin(reactive_follow_gap)
    except KeyboardInterrupt:
        reactive_follow_gap.get_logger().info("Node interrupted by user.")
    finally:
        reactive_follow_gap.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
