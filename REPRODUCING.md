# Reproducing Project P14

This document provides detailed technical instructions for reproducing and verifying the experimental results, including environment setup, commands, data splits, and evaluation settings. For a step-by-step walkthrough of installing and using the system, see the [web-based reproduction guide](https://thomasf989.github.io/M202A_Project/reproduction.html).

Start from a fresh clone of [M202A_Project](https://github.com/thomasf989/M202A_Project). The [final report](https://thomasf989.github.io/M202A_Project/) explains the methods and results. [Dataset sources and access](rooms/README.md) describes the inputs, and [saved evidence](artifacts/replay/) describes the checked-in tables.

## Audit the reported results

From the repository root, run:

```bash
mkdir -p outputs
python3 tools/reproduce_report.py > outputs/report-audit.json
cat outputs/report-audit.json
```

This takes under a second with Python 3.11 or newer. It needs no network, packages, or hardware.

| Report result | Source and method |
| --- | --- |
| Desktop median 19.7 → 2.3 s, pose passes 13 → 16 out of 22 | [Saved paired queries](artifacts/replay/desktop-polycam-batch.json) from desktop.11.5.7 and desktop.11.6.1. Recompute medians, linear p90, and pass counts. The Linux benchmark used an AMD EPYC 9V74 CPU, two Torch and OpenCV threads, 88 Polycam references, 22 chronological holdouts, and RGB queries with exported intrinsics. Pass required ≤10 cm and ≤5° relative to exported Polycam poses. Timing included image decoding and pose solving after room load. Versioned benchmark source snapshots and the private Polycam input set are needed to rerun inference. The runnable public Fire example below uses desktop.11.26.1. |
| Physical Go2 RSSI spread of 28 dB | [Later route trace](artifacts/replay/go2-later-route-trace.csv). Deduplicate radio measurement times across 343 recorder frames. The 327 unique readings span −51 to −23 dBm on 2417 MHz. |
| Go2 pose acceptance 6 → 9 of 16 | [Saved pose outcomes](artifacts/replay/go2-pose-replay.json) for the same held-out robot views with the first-route and combined maps. Summarize accepted counts and median translation discrepancy against odometry. This is a recorded-data replay and excludes rejected views from the medians. Reproducing the exact pose inference also requires both reference databases and original held-out robot photos. |
| Wi-Fi replay coverage 567 → 595 of 603 | [Processed samples](artifacts/replay/go2-wifi-samples.csv). Each route uses consecutive 30-second blocks and a five-second training exclusion on each side. Evaluate both maps at the same 603 held-out observations. The script reproduces coverage and shared-set MAE to the report's displayed precision. |
| iPhone walking and tap demo | [Phone setup](ios/WalkingBaseline/README.md), [lab bundle](ios/WalkingBaseline/DemoAssets/), and [recorded demo](https://thomasf989.github.io/M202A_Project/#iphone-demo). Live AR requires the physical lab. |

The November checkpoint's 7-Scenes Office and Pumpkin results are in the [checkpoint PDF](slides/midterm-checkpoint.pdf). The Fire example exercises the public pipeline on a separate scene.

## Desktop localization on a public room

The public version is RoomLocate Desktop 11.26.1. Use macOS with Python 3.11 or 3.12. A CPU is sufficient. The Python environment uses [requirements-enhanced.txt](RoomLocate_Desktop/requirements-enhanced.txt), which includes the base file. The launcher sets up the local environment, downloads ALIKED and LightGlue weights, and starts the local web app.

From the repository root, the interactive entry point is:

```bash
bash RoomLocate_Desktop/Start_on_Mac.command
```

See [Fire download and import instructions](rooms/README.md#7-scenes-fire-import-package). Choose **Add Room** and provide both matching release files. The Fire package supplies RGB, depth, and pose records for sequence 01 as the references and sequence 03 as held-out queries. Keep the published split files. After import, choose a held-out `.color.png` query from sequence 03. Review the pose or rejection reason, and download the JSON output. [Pose format](RoomLocate_Desktop/docs/POSE_OUTPUT.md)

The following commands build a smaller reference map and solve one held-out query with seed 42 and two OpenCV threads. Run them on macOS from the repository root. The first run needs internet access for dependencies, the public example, and model weights. Reserve a few minutes and a few GB of free disk space. The clean test completed on Apple Silicon macOS 27.2 with Python 3.11.12. Runtime varies with the CPU and cache.

```bash
cd RoomLocate_Desktop
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-enhanced.txt
mkdir -p outputs/fire-demo
curl -fL https://github.com/thomasf989/M202A_Project/releases/download/Sample_rooms/7Scenes_Fire.glb \
  -o outputs/fire-demo/fire.glb
curl -fL https://github.com/thomasf989/M202A_Project/releases/download/Sample_rooms/7Scenes_Fire_Reference_Data.zip \
  -o outputs/fire-demo/reference.zip
python -m wifi_localization prepare-7scenes --source outputs/fire-demo/reference.zip \
  --glb outputs/fire-demo/fire.glb --output outputs/fire-demo/prepared \
  --train-stride 2 --test-stride 1
python -m wifi_localization --threads 2 build --data outputs/fire-demo/prepared \
  --seed 42 --output outputs/fire-demo/database
python -m wifi_localization --threads 2 evaluate --data outputs/fire-demo/prepared \
  --db outputs/fire-demo/database --seed 42 --limit 1 --output outputs/fire-demo/evaluation
```

Read `outputs/fire-demo/evaluation/summary.json`, `results.csv`, and the per-query JSON in `queries/`. The preparation step samples only the supplied training sequence for mapping. With this command, the reference database has 50 sampled views. The evaluation takes its query from the supplied test sequence. The supplied GLB aligns to the same world frame. Pose accuracy against KinectFusion labels depends on approximate camera intrinsics and scene coverage. The tested query returned a pose with about 2.0 cm and 0.96° discrepancy. [Saved Fire output](artifacts/replay/fire-smoke-result.json). This single-query smoke test exercises the desktop workflow. Repeated runs are needed to assess accuracy or timing.

## Go2 capture and hardware

Use the [Go2 recorder guide](Go2_WiFi_Survey_Recorder/README.txt). The deployed setup used a Unitree Go2, a configured Ubuntu robot-control backend, a lab camera and LiDAR (Intel RealSense L515 for the room scan), a Raspberry Pi Wi-Fi receiver, and a Mac running the recorder with Python 3.9 or newer. The Pi needs Linux `iw`, its Wi-Fi interface associated with the surveyed AP, and SSH access from the Mac. The lab's backend and Pi accounts must be provisioned by the lab. Board revision, firmware build, and physical wiring details were not logged for the demonstration. The Pi operates as a separate network client and the recorder reads radio telemetry through the lab backend.

For a live run, open `Go2_WiFi_Survey_Recorder/Start.command` on the configured Mac. Check fresh pose, image, and Wi-Fi inputs. Start and stop the survey from the page. A session writes `samples.jsonl` with scheduled and observed timestamps, camera frames, pose, RSSI, and freshness flags under `Go2_WiFi_Survey_Recorder/recordings/`. The cadence is about 1 Hz. Survey one AP and band per route.

To inspect the interface without driving a robot, start `python3 Go2_WiFi_Survey_Recorder/serve.py 8766` and open `http://127.0.0.1:8766/`. Start or movement commands require the physical setup. For data without hardware use the [sanitized trace](artifacts/replay/go2-later-route-trace.csv), the [processed replay](artifacts/replay/go2-wifi-samples.csv), or the [available raw capture](rooms/README.md#go2-lab-survey). Room registration and derived assets use `tools/merge_go2_captures.py`, `tools/export_go2_iphone.py`, and `tools/prepare_detail_scan.py`; each takes the team's registered captures or feature export as input. The packaged lab bundle is ready for the demo without rebuilding that pipeline.

The team's earlier Go2 radio and ROS dashboard exploration is available in the [robot scanning branch](https://github.com/thomasf989/M202A_Project/tree/Robot-3D-room-Scanning-and-WIFI-Mapping/go2_wifi). The final RSSI capture used the Raspberry Pi survey path.

## Build and inspect the iPhone app

See the [iPhone build guide](ios/WalkingBaseline/README.md) for installation, code signing, and the walking procedure. In brief, install the archived lab resources with `bash tools/install_iphone_lab_demo.sh`, install the checksummed OpenCV dependency, generate the project with XcodeGen, then run on your signed development iPhone. The installer assembles the 124 MB archive automatically. Its two compiled models and Go2 lab room live under `ios/WalkingBaseline/Resources/Room/` after setup.

The arm64 iPhone build and eight simulator tests passed with Xcode 27.2. The two compiled Core ML models ran prediction smoke checks on macOS. A physical iPhone and a visit to the scanned lab are needed to exercise live camera alignment and walking. iOS 18 or later is needed for the detailed 3D scan view shown in the demo. Signal readings are historical survey estimates. Open the [recording](https://thomasf989.github.io/M202A_Project/#iphone-demo) to inspect the live demonstration remotely.

## Third-party components and data access

- Visual matching uses [ALIKED](https://github.com/Shiaoming/ALIKED) and [LightGlue](https://github.com/cvg/LightGlue). The original license notices accompany the [Core ML conversions](ios/WalkingBaseline/DemoAssets/). The desktop app also uses OpenCV and PyTorch.
- [Microsoft Research 7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) supplies the Kinect RGB-D sequences and pose labels. Follow its distribution terms and cite the listed publications when reusing it.
- Robot capture uses the [UCLA NESL Go2 SDK](https://github.com/nesl/nesl_go2_ros2_sdk), Unitree hardware, and a Raspberry Pi. Apple provides ARKit and Core ML. The team wrote the recorder integration, desktop and iPhone workflows, and study scripts.
- Some private Polycam and robot query images, intermediate reference databases, and historical app snapshots are outside the submission. The published evidence allows metric auditing, a full interpolation replay, the public Fire localization example, and the iPhone build with the derived lab data.
