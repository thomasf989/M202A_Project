"""Merge prepared Go2 captures in the first run's coordinate frame.

Pass a verified, row-major 4x4 transform from the second room to the first
(both Y-up, in meters). The output is a fresh RoomLocate capture with explicit
train/test membership and per-image provenance.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("first", type=Path)
parser.add_argument("second", type=Path)
parser.add_argument("transform", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
transform = np.array(json.loads(args.transform.read_text()), dtype=float)
if (transform.shape != (4, 4) or not np.allclose(transform[3], [0, 0, 0, 1])
        or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3))
        or not np.isclose(np.linalg.det(transform[:3, :3]), 1)):
    parser.error("Expected a rigid new-room to old-room transformation.")
args.output.mkdir(parents=True, exist_ok=False)
frames, clouds, samples = [], [], {}
networks = set()
for prefix, root, T in [('first', args.first, np.eye(4)), ('second', args.second, transform)]:
    data = root/'data'
    # Each input has its own numbering; the merged ids stay unambiguous.
    photo_names = {}
    for i, frame in enumerate(json.loads((data/'references.json').read_text())['frames']):
        source = data/frame['image']
        target = args.output/(prefix+'-'+source.name)
        shutil.copyfile(source, target)
        line = int(source.stem.removeprefix("photo-"))
        photo_names[f"{line-1:06d}.jpg"] = target.name
        frames.append(dict(frame, image=target.name, id=f'{prefix}-{i:06d}',
            camera_to_world=(T @ frame['camera_to_world']).tolist()))
    geom = trimesh.load_scene(data/'room.glb').dump()
    if len(geom) != 1 or not isinstance(geom[0], trimesh.points.PointCloud):
        raise ValueError("Expected a Go2 geometry-only point cloud")
    clouds.append(geom[0].vertices @ T[:3,:3].T + T[:3,3])
    survey = json.loads((data/'go2_room.json').read_text())
    for sample in survey['samples']:
        networks.add((sample['ssid'], sample['bssid']))
        key = sample['bssid'], sample['time']
        if key in samples and samples[key]['wifi_age_s'] <= sample['wifi_age_s']:
            continue
        pos = T[:3,:3] @ sample['position_m'] + T[:3,3]
        samples[key] = dict(sample, position_m=pos.tolist(), source_run=prefix,
            source_photo=sample.get("photo"), photo=photo_names.get(sample.get("photo")))
if len(networks) != 1:
    raise ValueError("Wi-Fi samples must belong to the same access point")
all_points = np.vstack(clouds)
_, indices = np.unique(np.round(all_points / .05).astype(int), axis=0, return_index=True)
points = all_points[np.sort(indices)]
trimesh.Scene(trimesh.points.PointCloud(points)).export(args.output/'room.glb')
def save(name, value):
    (args.output/name).write_text(json.dumps(value, allow_nan=False, separators=(',',':')))
save('references.json', dict(format='posed-images-v1', frames=frames))
save('go2_room.json', dict(bounds=[points.min(0).tolist(),points.max(0).tolist()], points=len(points),
    samples=sorted(samples.values(),key=lambda s:s['time']), reference_photos=len(frames)))
save('merge.json', dict(first=args.first.name, second=args.second.name, second_to_first=transform.tolist(),
    input_points=[len(c) for c in clouds], output_points=len(points), survey_count=len(samples),
    photos=len(frames), references=sum(f.get('split','reference')=='reference' for f in frames)))
