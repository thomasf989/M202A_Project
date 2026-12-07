# Survey one access point with the Go2

This add-on uses an ordinary NESL dashboard recording. The offline interactive HTML shows a top-down Wi-Fi heatmap on scanned floor dots and measured diamonds at the estimated antenna positions. Hover over a colored marker for its label, RSSI and coordinates. Rotate the room with the mouse. Measurements collected at one stationary point can overlap. The JSON retains every accepted observation for AR integration.

## Dashboard installation (single NESL Go2)

On the Linux computer hosting the console, unzip this archive into the root of a checkout of nesl/nesl_go2_ros2_sdk. The patch targets upstream commit cb45c470d1ab7513a3e991f81920dabbd5c1cea4. A lab-local launcher in ~/oliver may use a different code revision. Use the matching checkout if the check fails. From the checkout root:

    git apply --check go2_wifi/nesl_wifi.patch
    git apply go2_wifi/nesl_wifi.patch
    GO2_IMAGE=go2:wifi ./controller/docker/build.sh

Arrange a driver handoff with the current operator while the robot is stationary. End the old dashboard/driver session before starting a new one; both use port 8080 and the same robot. If the old session uses the standard Docker container, stop it with docker stop go2_khang after the operator is finished. Leave its image and files in place. Start the updated image using a fresh container name:

    GO2_IMAGE=go2:wifi GO2_CONTAINER=go2_wifi_console ./start_console.sh

## Check the built-in radio from your browser

Open the usual dashboard and click Robot Wi-Fi → Read robot Wi-Fi. One click sends a ROS 2 String request on /go2/wifi/query. The driver wraps the request as rtc_inner_req/public_network_status on the existing authenticated WebRTC data channel. The reply goes to /go2/wifi/status. The dashboard displays the connection mode and available field names if there is no usable reading. No robot login or extra WebRTC connection is involved.

The upstream client documents the status enumeration only. Robot-side RSSI and BSSID are unverified. A real survey requires the robot to return valid explicit rssi_dbm, bssid, matching uuid and Wi-Fi status in the info object. This conditional parser does not establish hardware support. If a firmware reply lists different fields, verify their semantics and units before adapting the driver. A status-only response cannot populate a heatmap.

## Survey if the radio returns readings

Select Lidar and Robot pose and click Record. Stop at P1, enter P1 in the Robot Wi-Fi box, and click Read robot Wi-Fi. Repeat for multiple observations, then move to P2 and P3. The page confirms each saved value. The host saves one CSV per bag and access-point BSSID alongside the recording folder. Stop recording before export. In go2_wifi, install the offline graph dependencies:

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

## Generate the graph

Find the bag directory containing metadata.yaml, typically under the checkout's go2_recordings directory. From go2_wifi:

    ls ../go2_recordings
    .venv/bin/python map.py ../go2_recordings/YOUR_BAG ../go2_recordings/YOUR_WIFI_FILE.csv result01 --antenna 0 0 0

Replace YOUR_BAG with the actual directory name. Replace '0 0 0' with the antenna offset in meters from base_link: forward, left, up. Zero is an explicit body-origin approximation. Measure the lever arm before reporting accuracy. Use a new output directory per run. Open result01/room_wifi.html in a desktop browser (double-click or copy it to Windows). No web server or internet connection is needed. result01/wifi_points.json contains all accepted timestamps, XYZ, dBm, AP, receiver, query duration and frame information. Display colors saturate outside -90 to -35 dBm; the hover text and JSON keep the actual values. Only surveyed locations have RSSI measurements.

## How positions are assigned

The NESL driver timestamps /odom and /point_cloud2 using the dashboard host clock, with points already expressed in odom. Geometry is merged in 8 cm display voxels. The sampler timestamps each WebRTC query at its host-time midpoint, verifies the BSSID and rejects queries longer than one second. The radio's internal update time is unknown. The stop-and-sample procedure limits motion error. The exporter interpolates translation and applies quaternion SLERP between adjacent odometry timestamps, then rotates and adds the measured antenna offset. Samples outside the bag's pose interval or across pose gaps over 0.75 s are skipped and counted. Review skips and data quality before interpreting an overlay. If the driver publishes more slowly, inspect its actual pose rate before changing --max-gap.

The resulting coordinates belong to one odometry session. For an AR overlay, estimate the rigid transform from this frame into your existing room model with surveyed common landmarks, then apply it to the exported XYZ. Verify on independent landmarks and the slide's 2–3 m walking test. Display voxel size and RGB colors do not imply centimeter localization accuracy. This add-on displays the survey after recording and leaves driving to the existing dashboard.

Sources: https://github.com/nesl/nesl_go2_ros2_sdk/blob/main/go2_dashboard.py and https://github.com/nesl/nesl_go2_ros2_sdk/blob/main/controller/go2_robot_sdk/go2_robot_sdk/infrastructure/ros2/ros2_publisher.py

## Heatmap view

Open room_wifi.html and use Top view or 3D view. Smaller colored dots project estimated survey-height RSSI onto actual scanned floor returns. Diamonds are individual observations at antenna height. Cyan is strongest and red weakest. Gray points retain room geometry and indicate no estimate. No artificial grid fills holes in the LiDAR scan. Each stationary label gets one median location and strength; use a unique label each time you move. Estimates use inverse-distance-squared weighting of up to six stations within --radius (default 1.5 m). One nearby station produces a single-color patch; multiple stations with overlapping coverage produce a gradient. Heights within 15 cm of the estimated floor are included. Use --floor-z in odom meters if the fifth percentile of scan height misses the floor. This assumes a single flat floor; estimates may cross thin partitions. Survey each room separately. The method does not model signal attenuation through walls. preview.html is a synthetic example with invented geometry and readings.
