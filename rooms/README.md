# Room datasets

This directory documents the Go2 lab survey and two resources for the same 7-Scenes Fire scene: the localization sequences and a ready-to-import room model and reference package. See [RoomLocate Desktop](../RoomLocate_Desktop/) for the localization application and [Go2 Wi-Fi Survey Recorder](../Go2_WiFi_Survey_Recorder/) for the survey recorder.

| Resource | What to download | What to use it for |
| --- | --- | --- |
| Go2 lab survey | [Go2 scanned lab on Google Drive](https://drive.google.com/drive/folders/1f0h0pK2XlsoVKP-a3BOkzqVWuzr-lAZr) · `20261130_165734_87dc52.zip` | Inspect photos, robot poses, and Wi-Fi readings from the robot's physical survey of the lab. |
| 7-Scenes Fire sequences | [Fire data on Google Drive](https://drive.google.com/drive/folders/12SUk1F719lGp1l3yPGPYQ3FQQsR97u8M) | Build a reference database from sequence 01 and test localization with sequence 03. |
| 7-Scenes Fire import package | [Sample Rooms release](https://github.com/thomasf989/M202A_Project/releases/tag/Sample_rooms) · GLB model and reference-data ZIP | Import a sample room into RoomLocate and localize a query photo in its 3D model. |

## Go2 lab survey

The data came from two physical routes on November 30, 2026. This repository includes the [registered iPhone lab bundle](../ios/WalkingBaseline/DemoAssets/), [later raw-trace excerpt](../artifacts/replay/go2-later-route-trace.csv), and [processed readings and validation outcomes](../artifacts/replay/). The bundle uses a local metric room frame and preserves signal strength in dBm. Public traces use elapsed seconds and a generic network label. The first visit supplies the baseline map. Both visits supply the combined map and the 603-query Wi-Fi replay. Sixteen independent robot views were held out of the pose comparison. Archived acceptance and errors are available even when original held-out frames and reference databases are unavailable.

Download and extract `20261130_165734_87dc52.zip`. Open the session's `samples.jsonl` alongside its recorded photos to inspect the robot pose and Wi-Fi signal strength (dBm) associated with a sample. You can inspect the saved session without lab hardware. This download covers the later route. Access to the Drive source is separate from access to the repository.

## 7-Scenes Fire sequences

The [Fire folder on Google Drive](https://drive.google.com/drive/folders/12SUk1F719lGp1l3yPGPYQ3FQQsR97u8M) contains five files.

| File | Role |
| --- | --- |
| `fire.glb` | 3D model of the Fire room. |
| `seq-01.zip` | Training sequence supplied for building the reference database. |
| `seq-03.zip` | Held-out test sequence. Extract it and use its color images as localization queries. |
| `TrainSplit.txt` | Lists sequences 1 and 2 for training. The folder supplies sequence 1. |
| `TestSplit.txt` | Lists sequences 3 and 4 for testing. The folder supplies sequence 3. |

To evaluate this split, build the Fire reference database using sequence 01 only, then localize images from sequence 03 against it.

## 7-Scenes Fire import package

Download both files from the [Sample Rooms release](https://github.com/thomasf989/M202A_Project/releases/tag/Sample_rooms), or use the direct links below.

| File | Purpose | Size |
| --- | --- | --- |
| [7Scenes_Fire.glb](https://github.com/thomasf989/M202A_Project/releases/download/Sample_rooms/7Scenes_Fire.glb) | 3D model of the Fire scene | 5.9 MB |
| [7Scenes_Fire_Reference_Data.zip](https://github.com/thomasf989/M202A_Project/releases/download/Sample_rooms/7Scenes_Fire_Reference_Data.zip) | Reference-data package for importing the room into the localization application | 68.0 MB |

Download the two named assets. GitHub's automatically generated **Source code (zip)** and **Source code (tar.gz)** archives are snapshots of the repository, and do not include the separately uploaded release attachments.

### Import the Fire room

1. Download `7Scenes_Fire.glb` and `7Scenes_Fire_Reference_Data.zip`.
2. Start the localization application. For the repository version, follow the [application setup instructions](https://github.com/thomasf989/M202A_Project/blob/main/README.md).
3. Open **Add Room**.
4. Select `7Scenes_Fire.glb` as the room model and `7Scenes_Fire_Reference_Data.zip` as the reference-data package. Upload the ZIP directly without extracting it.
5. Submit the room and wait for the application to finish preparing the reference database.
6. Select the imported room and upload a query photo for localization.

The GLB provides the 3D scene geometry. The reference package supplies the reference data used to build the localization database. Use the matching model and reference package together, and preserve their coordinate alignment. The reference ZIP also contains sampled sequence 03 color, depth, and pose files for held-out queries. Use its training split to keep those files out of the reference model. The RGB PNGs are 640 × 480, the depth PNGs store millimeters, and the pose files describe camera-to-world transforms. The GLB uses metric geometry. See the [Microsoft Research source and license](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) and the [reproduction guide](../REPRODUCING.md#desktop-localization-on-a-public-room) for the tested CLI example.

For supported formats and import options, see the [reference-data guide](../RoomLocate_Desktop/docs/WEB_UPLOAD.md).

## Private benchmark inputs

The Polycam benchmark used 88 posed reference photos and 22 chronological held-out views from the same room export. Camera labels and intrinsics came from the export. That capture and the historical desktop.11.5.7 and desktop.11.6.1 source snapshots are outside the grading tree. The saved timings and flags let you audit all reported benchmark counts. The public Fire example runs the current application on the separately available 7-Scenes data.

## Future rooms

Additional rooms can be listed here with links to their matching model and reference-data packages.
