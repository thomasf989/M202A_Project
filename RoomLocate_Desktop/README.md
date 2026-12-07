# Room Locate Desktop · desktop.11.26.1

All rooms use one localization engine. Polycam, posed-image packages and
7-Scenes are input formats, not algorithm choices. 7-Scenes serves as a test
dataset and uses the same mapping, matching, pose solver and quality checks.

The pose output contract and a synthetic example are in `docs/POSE_OUTPUT.md`
and `docs/RoomLocate_pose_example.json`.

## Faster localization (desktop.11.6.1)

When a room opens, the app builds a compact search index from its saved
training descriptors. A new photo first tries a smaller input image and up to
six likely reference views. The original ALIKED, LightGlue and PnP/RANSAC
pipeline returns early when the pose has strong geometric support. Harder
photos expand the orientation search and use full-resolution features. This
path includes the most common training orientation to retain coverage when
coarse retrieval is uncertain. Existing reference maps can be reused.

A comparison on the same Linux CPU and 88-photo Polycam reference map used
identical model weights and the original 10 cm / 5 degree thresholds.

| Workload | Previous median | New median | Passed before | Passed after |
|---|---:|---:|---:|---:|
| 22 batch photos with known intrinsics | 19.7 s | 2.3 s | 13/22 | 16/22 |
| 6 single photos with auto camera parameters | 20.9 s | 3.0 s | 3/6 | 4/6 |

Expanded searches still take longer. The slowest automatic sample took
17.9 seconds. The timings apply to the Linux benchmark.
Mac and iPhone timings require measurement on those devices. Full test details
are recorded in `VALIDATION_desktop.11.6.1.json`.

## RoomPlan-independent scoring (desktop.11.5.7)

`optimized_roomplan.json` is not required for query poses or accuracy evaluation.
Per-frame camera JSON already contains intrinsics and camera-to-world poses.
The shared-frame scoring protocol now accepts the numeric alignment from either
`optimized_roomplan.alignment_transform` or column-major
`mesh_info.alignmentTransform`, when it matches the training capture alignment.
The previous filename-only gate incorrectly rejected matching mesh metadata.
Reports identify the metadata source and state the shared-frame assumption.

This is scan-pose consistency scoring, not independently surveyed accuracy.
Numeric transform equality is a compatibility check, not proof that two separate
scan sessions share a world origin. Separately recorded train/test scans require
registration before pose errors are meaningful, regardless of RoomPlan usage.
Mismatched/missing alignment remains unscored; camera poses never enter the solver.
Validation: `VALIDATION_desktop.11.5.7.json`. Existing rooms need no rebuild.

## Faster photo results and photo browsing (desktop.11.5.6)

Photo poses now display before marked GLB and standalone HTML generation.
Those files are generated once on their first download/open request. The app
reuses reference tensors and keeps appearance features for the two most recent
photos in memory. Every request still performs retrieval, LightGlue matching,
PnP/RANSAC, geometric checks and optional depth checks with its own calibration.
All four orientation hypotheses and the existing acceptance settings remain.
No room rebuild is required by these performance changes. Actual latency depends
on hardware and reference-map size; no Mac speedup factor has been established.

Use the left/right arrows beneath an uploaded photo to rotate its **preview** by
90 degrees, or reset its display rotation. This affects CSS display only: upload
bytes, EXIF handling, intrinsics, depth and localization are unchanged. Selecting
a different photo or room resets the preview angle.

**Choose a sample photo** opens a thumbnail grid with photo-ID search and more
pages. Where a held-out test set exists, the picker uses it. Otherwise it shows
training references for demonstration, excluding the selected original from
matching as before. Clicking a thumbnail starts that sample's localization.

In **Per-image results**, click a thumbnail or photo ID to open that query's
preview, pose coordinates/quaternion, errors when scored, inlier count, time,
failure/depth diagnostics and optional matched-point overlay. Previous/Next
browse the run; **Show in room** displays the saved estimated pose in the main
viewer without solving again. Failed images have details but no estimated pose.
Stopped runs retain completed thumbnails/details; threshold changes use the
same saved poses. Existing old runs without saved previews require a new test
to get thumbnails. Previews are bounded JPEG copies stored with the result.

The Test ZIP drop area is wider. Photo count and both error thresholds are
stacked on the right, and move below the ZIP area on narrow screens.
Validation and limits: `VALIDATION_desktop.11.5.6.json`.

## Independent Polycam Test exports (desktop.11.5.5)

The batch panel also accepts a separate Polycam scan exported as `keyframes/`
plus `mesh_info.json`, without `optimized_roomplan.json`. Keep the full
`keyframes` tree and zip the export folder. Corrected image/camera pairs are
preferred; original `images/` + `cameras/` pairs are accepted as a fallback.
Each selected image must have its same-ID camera JSON with valid intrinsics.
Neither `polycam.mp4` nor `thumbnail.jpg` is used as test input.

Localization returns poses in the **training room's coordinate system**.
A second scan has its own world origin: `mesh_info.alignmentTransform` aligns
that scan to its mesh, not to the training scan. Independent scans without compatible alignment metadata
therefore show **Not scored**, with no accuracy or position/orientation errors.
JSON retains returned poses; CSV adds XYZ and quaternion columns. Threshold
changes cannot create missing aligned ground truth. Matching numeric alignment from either metadata format retains the existing
shared-frame evaluation protocol, with its explicit common-origin assumption. Cross-scan
registration is not implemented in this version. Test poses never reach the
solver or update the reference map; test depth remains optional.

This importer/UI change does not require rebuilding an already compatible
11.5.4 room map. Validation: `VALIDATION_desktop.11.5.5.json`.

## Reference depth and optional query depth

Add room still accepts GLB + a Train ZIP. Original 16-bit reference depth PNGs
are now used automatically when present, with optional confidence PNGs. For
Polycam, preserve `keyframes/depth/`, `keyframes/confidence/`, corrected images,
corrected camera JSONs and `optimized_roomplan.json`. Depth is in millimetres
by default. It is never inferred from an 8-bit preview, screenshot or display GLB.
Training depth is checked for invalid values, confidence, discontinuities and
agreement with matched training views. Consistent measurements can constrain
existing triangulated points or add independently verified landmarks. Photo-only
reference imports continue to use multi-view triangulation.

The localization interface remains **one photo at a time**. Its **Optional query
depth** section accepts a same-frame, RGB-aligned 16-bit PNG and optional confidence
PNG. Leave it empty for RGB-only localization. Use the matching calibration via
**Import calibration JSON**; automatic focal estimation keeps photo-only behavior
until matching calibration is imported. Polycam corrected-camera JSON can supply the six
intrinsic fields, while pose fields are discarded by calibration import.
Replacing the RGB clears previous depth/confidence selections. The unit selector
defaults to millimetres; depth and the oriented RGB must share field of view and
aspect ratio, though depth resolution may be lower. Distortion is remapped when
using saved camera parameters. ARKit floating-point depth should first be exported
as a 16-bit millimetre PNG.

**Batch accuracy test** now has **Use test depth when available**, off by default.
When enabled, matching depth/confidence members in a Polycam Test ZIP can constrain
the photo pose. Missing or unusable optional depth retains photo-only processing;
the report records the reason. Changing this option requires a new test. Threshold
changes still re-score the completed run without repeating localization.

Optional query depth checks and refines an already verified visual PnP pose.
An update must improve held-out depth residuals, retain image support, and pass
independent training-view image-ray checks. Inconsistent depth is skipped; a
rejected refinement retains the photo pose. Depth does not produce a pose after
visual matching fails, and cannot create appearance coverage for an unseen view.
JSON/CSV distinguish supplied depth, depth verification and accepted refinement.
No test depth or test pose is inserted into the reference map. All room adapters
still use the same ALIKED/LightGlue/AP3P engine, without RootSIFT fallback.

Raw **7-Scenes RGB and depth are uncalibrated**. The application does not silently
interpret its raw depth as RGB-aligned. Such depth remains unused unless a prepared
room's `seven_scenes.json` explicitly declares `"depth_registered_to_rgb": true`
after proper registration. See Microsoft's dataset documentation:
https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/
Posed-image packages can declare per-frame `depth`, optional `confidence`, and
`depth_scale` in `references.json`; these maps must already be RGB-aligned.

Existing saved rooms remain in RoomLocateData. On first opening, the application
builds a new compatible map in a separate cache directory so reference depth can
participate; old data and old maps are retained. The page reports how many frames
and landmarks actually used reference depth. No room re-upload is needed when the
original managed import already includes its depth files.

Validation scope and measured outcomes are in `VALIDATION_desktop.11.5.4.json`.
Depth is not assumed more accurate than multi-view geometry; no threshold accuracy
improvement or Mac latency is promised.

## Shared pipeline

1. Read selected training images, calibration and known camera poses.
2. Extract ALIKED features and match training views using LightGlue.
3. Triangulate and verify 3D landmarks across training views; constrain or supplement
   them with optional sensor depth only after confidence and multi-view checks.
4. Extract query ALIKED features, select references and match using LightGlue.
   Image orientation hypotheses use appearance only, never the query pose.
5. Estimate the pose with AP3P/RANSAC, refine with reprojection and training-view
   constraints, then apply shared support and quality checks.

There is no RootSIFT localization fallback. Missing required models, insufficient
training geometry and failed matching produce an explicit failure. Insufficient
geometry never selects GLB depth. Optional sensor depth passes the shared training
view checks described above. The GLB provides the display model
and room coordinate frame. Input adapters handle file paths, calibration,
coordinate conventions and evaluation records. Query images, test poses and
test depth do not enter the map. Evaluation poses are processed after solving.

## Start and upgrade

Double-click `Start_on_Mac.command`, or run `bash Start_on_Mac.command`.
Use Python 3.11 or 3.12. First setup installs `requirements-enhanced.txt` and
caches required ALIKED/LightGlue weights, so it needs internet. Cached weights
can then be reused offline. Keep the terminal open; press Control+C to stop.

Room data now has a fixed location independent of the program folder:

```text
~/Library/Mobile Documents/com~apple~CloudDocs/UCLA/2026 Fall/ECE M202A/Project/RoomLocateData
```

On your Mac this is the `RoomLocateData` subfolder of the iCloud Drive Project
folder you selected. Launching creates it automatically if needed. The page
footer and startup terminal show the actual absolute path. Room registration,
imported images/GLB, reference maps, calibration and results are stored there.
An empty data directory starts with no rooms. Old `outputs/` folders and bundled
rooms are not automatically imported or deleted. Add your new rooms once.

For later upgrades, stop the app, extract the new program anywhere and double-click
`Start_on_Mac.command`. It reopens the same data directory and saved rooms;
there is no outputs folder to carry between versions. Keep this data folder
downloaded in Finder for offline access. iCloud synchronization follows your
macOS settings; localization still runs locally. This package contains program
files, without datasets or weights. Advanced CLI use may override the data
location with `web --output "/absolute/path"`.

## Rooms and photos

Drop the GLB and training reference ZIP into Add room. Supported inputs are a
Polycam Train ZIP, a posed-image ZIP with `references.json`, or RGB/pose training
sequences. At least four overlapping training views from different positions
are required. Rotating in place alone cannot triangulate depth. Calibration,
metric scale and camera poses must be consistent with the room coordinates.
See `docs/WEB_UPLOAD.md` and `docs/SEVEN_SCENES.md` for formats.

Raw reference import defaults to at most 120 photos, adjustable to 1000. Example
test count only samples an explicit TestSplit; it does not change a later batch
ZIP. Prepared packages keep their frame lists. The interface starts in English;
use **Language / 语言** to switch. Selections, results and jobs survive language
changes. Names persist after restart. Selecting a room resets opacity to 100%.

## Batch evaluation

Default accuracy requires **position error <= 10 cm AND orientation error
<= 5 degrees**. Pose return rate is separate. Failures and input errors remain
in the accuracy denominator; exact training-image duplicates are excluded.

For your Polycam split, build with GLB + `10_9_2026_Train.zip`, then upload
`10_9_2026_Test.zip` in the batch panel. Select at least 18 photos to test all 18.
A Test ZIP needs `keyframes/corrected_images/` and same-ID JSON in
`keyframes/corrected_cameras/`. Matching numeric alignment from either metadata format retains shared-frame
pose scoring. Incompatible or missing alignment leaves evaluation unscored. Test depth/confidence is optional and read only when its checkbox is enabled.
A room built from the full unsplit scan needs a fresh Train-only import first.
7-Scenes test ZIPs need `.color.png` and matching `.pose.txt`, using the same
scene and coordinate settings. Both formats invoke the shared engine.

Stopping retains completed results. Changing thresholds re-scores saved errors
and updates JSON/CSV without rerunning localization.

## Version and validation

`VERSION` appears in the footer, title, startup message and JSON/CSV exports.
The rule is `desktop.month.day.daily_revision`, using the Los Angeles date.
Run `python tools/bump_desktop_version.py` when preparing a release. Each day
starts at revision 1; launching the app does not change it. Status, pose results
and batch JSON/CSV also record the pipeline ID.

The unchanged single-engine pipeline was replayed in desktop.11.3.2 with
73 training photos and 18 held-out Polycam photos:
11/18 returned poses and 5/18 passed 10 cm / 5 degrees. All failures counted;
the reference database remained unchanged. Polycam errors compare against
scan-estimated poses, not independent physical ground truth. The 7-Scenes
integration check uses synthetic held-out images through the actual adapter and
models, not an official dataset benchmark. Repeated textures, weak reference
coverage and calibration errors can still cause failures.

See `VALIDATION_desktop.11.5.4.json` for depth and optional-query validation.
`VALIDATION_desktop.11.3.3.json` records earlier storage/restart checks.
`VALIDATION_desktop.11.3.2.json` records the unchanged localization pipeline
replay and its limitations. Earlier reports describe earlier releases.
Chinese instructions: `README_先读我.txt`.
