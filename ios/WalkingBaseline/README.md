# Room Wi-Fi Explorer for iPhone

This branch contains the UCLA M202A P14 iPhone demo. It bundles the Go2 lab scan, its registered reference features, 603 Wi-Fi survey readings, and the two compiled Core ML models used by the app.

A single calibrated camera frame aligns the phone to the scan using ALIKED, LightGlue, and OpenCV pose estimation. ARKit tracks motion after alignment. Switch between Camera and 3D Map, walk with the floor heatmap, and tap a surface for an estimated reading. The heatmap button hides the colors while keeping tap and location estimates available. Localization and survey lookup run offline after installation.

[Watch the lab demo](https://thomasf989.github.io/M202A_Project/#iphone-demo)

## Build and install

You need a Mac with Xcode, [XcodeGen](https://github.com/yonaskolb/XcodeGen), and a physical iPhone that supports ARKit world tracking and runs iOS 16 or later. The detailed 3D scan shown in the demo requires iOS 18 or later. Xcode must support the version of iOS installed on your phone. Install XcodeGen with `brew install xcodegen` if you use Homebrew. Open Xcode once to finish installing its components.

Run these commands from Terminal.

```bash
git clone --single-branch --branch codex/iphone-lab-demo https://github.com/thomasf989/M202A_Project.git
cd M202A_Project
bash tools/install_iphone_lab_demo.sh
bash tools/install_opencv_ios.sh
cd ios/WalkingBaseline
xcodegen generate
open WalkingBaseline.xcodeproj
```

The lab installer reassembles and verifies the archive in [DemoAssets](DemoAssets). Its output goes into `Resources/Room`. Xcode embeds that folder in the app. Allow about 124 MB for the archive in the checkout, plus space for the unpacked assets and OpenCV. You can skip the lab installer if you plan to import your own RootSIFT room after installation. The OpenCV installer creates the resource folder and verifies the OpenCV 5.1.0 download.

1. Connect and unlock your iPhone. Trust the Mac when prompted, then select the phone as the run destination for the **WalkingBaseline** scheme.
2. Select the **WalkingBaseline** app target and open **Signing & Capabilities**. Enable automatic signing and choose your Apple development team. If Xcode reports a bundle identifier conflict, use a unique identifier such as `org.yourname.RoomWiFiExplorer`. Update it in `project.yml` before regenerating the project.
3. Enable [Developer Mode](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device) on the iPhone if Xcode asks. Run the app from Xcode and grant camera access.
4. The app appears as **Room Wi-Fi**. You can open it directly on the phone after installation while the development signature is valid.

## Try the lab demo

1. Stand inside the same scanned lab and select **Lab · Go2** in the room controls. A successful load shows **603 readings**.
2. Face recognizable furniture or corners, hold the phone steady, and tap **Locate me**. Once localized, point toward the floor to see the coverage colors.
3. Walk and turn. Tap a mapped surface to display its estimate in dBm. Switch to **3D Map** to inspect the same room and readings.
4. Use the heatmap button to hide or show the colors. **Hide details** collapses the readings panel. If tracking drifts or the app rejects the view, move to a clearer viewpoint and tap **Relocate** or **Locate me** again.

The survey shows historical signal estimates at mapped locations. Uncovered areas stay blank. Live localization requires camera views of the actual lab. The iOS simulator can exercise the interface and load the bundled room. Its localizer uses a stub, so AR camera localization and walking require a phone.

The lab bundle contains derived features and geometry, the detailed scan, and the survey. Its public network label is generic. The recorded sample coordinates, signal values, and coverage radius are preserved.

## Use another room

Prepare a room on a computer with Python 3.11 or 3.12. The exporter accepts supported Polycam or 7-Scenes inputs and other registered posed imagery accepted by the desktop importer. Reference camera poses, intrinsics, depth where used, and the GLB need a common metric frame. Use a separate work directory for every room version and reserve query images for evaluation.

```bash
python3.11 -m venv visual_localization/.venv
visual_localization/.venv/bin/python -m pip install -r visual_localization/requirements-iphone.txt
visual_localization/.venv/bin/python tools/prepare_iphone_room.py \
  --references /path/to/room_train.zip --model /path/to/registered_scan.glb \
  --name "Living room" --work outputs/living-room-v1
```

Send the resulting `outputs/living-room-v1/room.wifiroom` to the iPhone's Files app. In Room Wi-Fi, open the room controls and choose **Import room package**. These packages use the built-in RootSIFT path. The lab archive supplies the additional resources for the learned localizer and detailed scan.

Use the app's survey controls to export the selected map ID and import external readings in JSON. Each sample uses `position` as three room-frame coordinates in meters, `dbm` for signal strength, and `measuredAt` as a timestamp string. Include `mapID`, `network`, `radius` in meters, and the `samples` array. Keep each survey on the same access point and band. The app interpolates up to eight nearby readings within the survey radius.

## Model credits

- **RoomExtract** is the team's fixed-size Core ML conversion of [ALIKED](https://github.com/Shiaoming/ALIKED). [BSD 3-Clause license](DemoAssets/ALIKED-LICENSE.txt)
- **RoomMatch** is the team's fixed-size Core ML conversion of [LightGlue](https://github.com/cvg/LightGlue) with ALIKED features. [Apache 2.0 license](DemoAssets/LightGlue-LICENSE.txt)
- [OpenCV](https://opencv.org/) provides native image processing and pose estimation. [OpenCV license](Resources/OpenCV-LICENSE.txt)

## What was verified

This release compiled for a generic arm64 iPhone target with Xcode 27.2. All eight simulator tests passed, and both bundled Core ML models returned the expected output shapes in a CPU smoke test on macOS. Live AR alignment and walking require a separate test in the lab. See the [validation notes](VALIDATION.md) for the course evaluation.
