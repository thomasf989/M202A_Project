"""Count delivered Go2 ROS messages in twelve consecutive five-second windows."""

import json
import time
from urllib.request import urlopen

import rclpy
from go2_interfaces.msg import IMU
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2


def main():
    rclpy.init()
    node = rclpy.create_node("go2_telemetry_probe")
    topics = {"/imu": IMU, "/odom": Odometry, "/point_cloud2": PointCloud2}
    counts = dict.fromkeys(topics, 0)

    def count(topic):
        counts[topic] += 1

    for topic, message_type in topics.items():
        node.create_subscription(
            message_type, topic, lambda _, topic=topic: count(topic),
            qos_profile_sensor_data,
        )

    started = time.monotonic()
    try:
        for window in range(1, 13):
            deadline = started + 5 * window
            while (remaining := deadline - time.monotonic()) > 0:
                rclpy.spin_once(node, timeout_sec=remaining)
            result = {"window": window, "received": counts.copy()}
            counts.update(dict.fromkeys(topics, 0))
            try:
                with urlopen("http://127.0.0.1:8080/state.json", timeout=0.5) as response:
                    state = json.load(response)
                result["dashboard_age"] = {
                    key: state.get("age", {}).get(key)
                    for key in ("imu", "odom", "camera", "cloud")
                }
                cloud = state.get("cloud")
                result["dashboard_cloud_present"] = bool(cloud)
                if isinstance(cloud, dict):
                    result["dashboard_cloud_age"] = cloud.get("age")
            except (OSError, ValueError) as exc:
                result["dashboard_error"] = str(exc)
            print(json.dumps(result), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
