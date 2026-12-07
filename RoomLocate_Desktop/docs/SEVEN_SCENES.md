# 7-Scenes import

Supply a scene archive and a GLB model aligned to the same scene. Dataset images, models, precomputed databases, and evaluation results are not included in this source repository.

## Web app

Run `bash run_web.command`, select Add room, and upload the model and reference ZIP. The importer accepts the official outer scene ZIP, extracted scene data repacked as a ZIP, or a prepared archive containing `seven_scenes.json`.

With `TrainSplit.txt`, training and test frames follow the supplied split, and `TestSplit.txt` is optional for reference import. Without `TrainSplit.txt`, all uploaded raw RGB/pose frames are reference candidates, including any sequences named only in `TestSplit.txt`. Keep independent evaluation photos outside that uploaded reference ZIP. A bare `seq-XX.zip`, flat frames, and one layer of nested sequence ZIPs are accepted. Raw depth PNGs are optional. Default raw-reference import uses up to 120 photos, adjustable to 1000, with uniform sampling above the chosen limit. Command-line benchmark preparation still requires an explicit split and independent test frames.

Upload `.color.png` query images. Raw `.depth.png` files are not query photographs. The dataset camera mode expects 640 by 480 pixels and uses approximate RGB intrinsics. Other cameras should use automatic intrinsics or a calibrated profile.

## Command line

```bash
python -m wifi_localization prepare-7scenes \
  --source /path/to/scene.zip \
  --glb /path/to/scene.glb \
  --output data/seven_scenes/scene \
  --train-stride 10 --test-stride 50

python -m wifi_localization app \
  --data data/seven_scenes/scene \
  --output outputs/scene
```

The source can also be an extracted directory containing split files and `seq-XX/` directories or nested sequence ZIPs. Import into an empty output directory.

## Coordinate and depth conventions

By default, the importer transforms dataset world coordinates with `G = diag(1,-1,-1,1)` into a Y-up GLB frame. This requires a model transformed with the same convention. If the GLB retains the original world frame, provide an identity matrix with `--world-to-glb transform.json`; otherwise supply the known 4 by 4 rigid transform. Models use meters.

OpenCV camera axes are X right, Y down, and Z forward. The camera-to-world transform is `T_GLB_CV = G @ T_dataset_CV`.

7-Scenes is a test-data adapter for the shared desktop engine. Like every other room, it uses ALIKED features, LightGlue training/query matching, verified training multiview triangulation and AP3P/RANSAC with the same refinement and quality checks. Insufficient training parallax is a preparation error; the engine does not select mesh or sensor depth. Required models are installed by Start_on_Mac.command. The default `fx=fy=525, cx=320, cy=240` is approximate, not a measured calibration. `--rgb-focal` changes the imported focal length. Raw depth is stored in millimeters and 65535 denotes invalid depth.

The viewer always displays the room mesh. Monochrome and old vertex-colored meshes receive a separate full-resolution training-photo atlas; existing image textures are preserved. Unseen surfaces remain gray. Query images and their ground-truth poses never enter the map or texture cache. Camera calibration, limited reference coverage and repeated textures can still cause localization rejection.

Batch-test ZIPs can be dropped into the evaluation panel. After a completed or stopped test, changing error thresholds re-scores saved per-image errors and rewrites JSON/CSV without re-running localization. To reproduce a prepared room replay, run `python tests/benchmark_desktop.py --data /path/to/prepared-room --output /path/to/new-output`.

The display GLB may include geometry from other sequences. Localization landmarks are triangulated only from the selected training frames. Account for scan pose estimates and camera calibration when interpreting evaluation results.

## Dataset sources

- [Microsoft Research 7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)
- [Chess archive](https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/chess.zip)
- [TSDF models](https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8/tsdf.zip)

Follow the license distributed with the dataset and cite its associated publications when reporting results.

