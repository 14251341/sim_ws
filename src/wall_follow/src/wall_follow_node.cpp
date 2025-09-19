#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"
#include "ackermann_msgs/msg/ackermann_drive_stamped.hpp"
#include <cmath>
#include <algorithm>

using std::placeholders::_1;

class WallFollow : public rclcpp::Node
{
public:
  WallFollow() : Node("wall_follow_node")
  {
    subscription_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan", 10, std::bind(&WallFollow::scan_callback, this, _1));

    publisher_ = this->create_publisher<ackermann_msgs::msg::AckermannDriveStamped>(
      "/drive", 10);

    // PID gains
    kp = 1.0;
    ki = 0.0;
    kd = 0.2;

    desired_dist = 0.1;             // target distance from the left wall
    error_threshold = 0.03;         // ignore <5 cm
    prev_error = 0.0;
    integral = 0.0;

    max_speed = 0.5;
    min_speed = 0.1;
  }

private:
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr subscription_;
  rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr publisher_;

  // PID vars
  double kp, ki, kd;
  double desired_dist, prev_error, integral, error_threshold;
  double max_speed, min_speed;

  void scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg)
  {
    // get indices for  0° (straight) and +45° (left)
    int b_idx = static_cast<int>((0.0      - msg->angle_min) / msg->angle_increment);
    int a_idx = static_cast<int>((M_PI/4.0 - msg->angle_min) / msg->angle_increment);

    if (b_idx<0 || b_idx>=int(msg->ranges.size()) ||
        a_idx<0 || a_idx>=int(msg->ranges.size()))
    {
      RCLCPP_WARN(this->get_logger(), "Laser indices out of range.");
      return;
    }

    float b = msg->ranges[b_idx];  // straight ahead
    float a = msg->ranges[a_idx];  // 45° to left

    if (!std::isfinite(a) || !std::isfinite(b)) {
      RCLCPP_WARN(this->get_logger(), "Invalid laser reading: a=%f, b=%f", a, b);
      return;
    }

    // compute wall bearing and perpendicular distance
    double theta = M_PI/4.0;  
    double alpha = std::atan2(b * std::cos(theta) - a,
                              b * std::sin(theta));
    double dist_to_wall = a * std::cos(alpha);

    // error positive means too far from left wall → steer left
    double error = dist_to_wall - desired_dist;
    if (std::fabs(error) < error_threshold) error = 0.0;

    // PID
    integral += error;
    double derivative = error - prev_error;
    double steering_angle = kp*error + ki*integral + kd*derivative;
    prev_error = error;

    // slow down when steering sharply
    double speed = max_speed - std::min(std::fabs(steering_angle), 1.0)*(max_speed - min_speed);

    // publish command
    ackermann_msgs::msg::AckermannDriveStamped drive_msg;
    drive_msg.header.stamp = this->now();
    drive_msg.header.frame_id = "base_link";
    drive_msg.drive.steering_angle = steering_angle;
    drive_msg.drive.speed          = speed;
    publisher_->publish(drive_msg);

    RCLCPP_INFO(this->get_logger(),
      "Left wall dist: %.3f m | Alpha: %.1f° | Error: %.3f m",
      dist_to_wall, alpha*180.0/M_PI, error);
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<WallFollow>());
  rclcpp::shutdown();
  return 0;
}
