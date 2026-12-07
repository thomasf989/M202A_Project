#!/usr/bin/python3
"""Temporary entry-point overlay for the existing Go2 ROS launch."""

import asyncio
import os
import time
from collections import Counter

from go2_robot_sdk.domain.constants import RTC_TOPIC
from go2_robot_sdk.infrastructure.webrtc.go2_connection import Go2Connection
from go2_robot_sdk.infrastructure.webrtc.webrtc_adapter import WebRTCAdapter
from go2_robot_sdk.main import main
from go2_robot_sdk.presentation.go2_driver_node import Go2DriverNode


MODE = os.environ["GO2_TELEMETRY_MODE"]
HEARTBEAT = MODE in {"heartbeat", "video-off", "traffic"}
TOPICS = {
    RTC_TOPIC["LF_SPORT_MOD_STATE"]: "imu-source",
    RTC_TOPIC["ROBOTODOM"]: "odom-source",
    RTC_TOPIC["ULIDAR_ARRAY"]: "lidar-source",
}


class DiagnosticConnection(Go2Connection):
    def __init__(self, *args, **kwargs):
        original_callback = kwargs["on_message"]
        self.counts = Counter()
        self.heartbeat = None

        def count_dispatch(raw, decoded, robot_id):
            if isinstance(decoded, dict):
                key = TOPICS.get(decoded.get("topic"))
                if key:
                    self.counts[key] += 1
                if decoded.get("type") == "heartbeat":
                    self.counts["heartbeat-replies"] += 1
                if decoded.get("type") in {"err", "error", "errors"}:
                    self.counts["protocol-errors"] += 1
                info = decoded.get("info")
                if isinstance(info, dict) and info.get("req_type") == "disable_traffic_saving":
                    print("go2 probe traffic-saving result", info.get("execution"), flush=True)
            original_callback(raw, decoded, robot_id)

        kwargs["on_message"] = count_dispatch
        super().__init__(*args, **kwargs)
        self.data_channel.on("close", self.stop_heartbeat)
        self.pc.on("iceconnectionstatechange", self.report_state)
        asyncio.create_task(self.report_windows())

    def report_state(self):
        print("go2 probe state", self.pc.iceConnectionState,
              self.pc.connectionState, self.data_channel.readyState, flush=True)

    def on_data_channel_message(self, message):
        self.counts["binary" if isinstance(message, bytes) else "text"] += 1
        super().on_data_channel_message(message)

    def validate_robot_conn(self, message):
        if MODE == "video-off" and message.get("data") == "Validation Ok.":
            original_publish = self.publish
            self.publish = lambda topic, data, kind: original_publish(
                topic, "off" if kind == "vid" else data, kind
            )
            try:
                super().validate_robot_conn(message)
            finally:
                self.publish = original_publish
        else:
            super().validate_robot_conn(message)
        if self.validation_result == "SUCCESS" and self.heartbeat is None and HEARTBEAT:
            self.schedule_heartbeat()
        if MODE == "traffic" and message.get("data") == "Validation Ok.":
            asyncio.create_task(self.disableTrafficSaving(True))

    def schedule_heartbeat(self):
        self.heartbeat = asyncio.get_running_loop().call_later(2, self.send_heartbeat)

    def send_heartbeat(self):
        self.heartbeat = None
        if self.data_channel.readyState != "open":
            return
        now = time.time()
        self.publish("", {
            "timeInStr": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "timeInNum": int(now),
        }, "heartbeat")
        self.counts["heartbeat-sends"] += 1
        self.schedule_heartbeat()

    def stop_heartbeat(self):
        if self.heartbeat is not None:
            self.heartbeat.cancel()
            self.heartbeat = None
        self.report_state()

    async def report_windows(self):
        for window in range(1, 19):
            await asyncio.sleep(5)
            print(f"go2 probe window={window} ice={self.pc.iceConnectionState} "
                  f"peer={self.pc.connectionState} channel={self.data_channel.readyState} "
                  f"received={dict(self.counts)}", flush=True)
            self.counts.clear()


if __name__ == "__main__":
    from go2_robot_sdk.infrastructure.webrtc import webrtc_adapter

    webrtc_adapter.Go2Connection = DiagnosticConnection
    # Keep the diagnostic stationary even if another ROS node sends a request.
    WebRTCAdapter.send_command = lambda self, robot_id, command: None
    if MODE == "video-off":
        configure = Go2DriverNode._setup_configuration

        def disable_video(node):
            config = configure(node)
            config.enable_video = False
            print("go2 probe effective enable_video=False decode_lidar="
                  f"{config.decode_lidar}", flush=True)
            return config

        Go2DriverNode._setup_configuration = disable_video
    main()
