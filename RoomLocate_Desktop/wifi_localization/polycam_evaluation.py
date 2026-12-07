"""Read Polycam query RGB/calibration and optional scoring metadata."""
from contextlib import contextmanager
import json
import re
import zipfile

import numpy as np

from .polycam import CV_TO_POLYCAM, camera_matrix, rigid_matrix


def read_test_member(record, name, limit):
    archive = record['archive']
    try:
        info = archive.getinfo(name)
    except KeyError:
        raise ValueError('缺少对应文件：' + name)
    if info.file_size > limit:
        raise ValueError('测试文件超过大小限制：' + name)
    return archive.read(name)


@contextmanager
def polycam_test_sequence(archive, count, capture):
    """Select query frames; pose scoring is conditional on a shared scan frame."""
    from .rooms import safe_archive
    names = safe_archive(archive)
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError('测试 ZIP 中有重复文件路径。')
        # Capture formats differ: RoomPlan exports use optimized_roomplan,
        # while standard raw exports use mesh_info. Neither is required to
        # localize RGB; they only determine whether recorded poses can be scored.
        image_roots={name[:name.index('keyframes/'+folder+'/')] for folder in ['corrected_images','images']
                     for name in names if 'keyframes/'+folder+'/' in name and
                     (name.index('keyframes/'+folder+'/')==0 or name[name.index('keyframes/'+folder+'/')-1]=='/')}
        if len(image_roots)!=1:
            if any(name.endswith('.color.png') for name in names):
                raise ValueError('这是 7-Scenes 测试包，请先切换到对应的 7-Scenes 房间。')
            raise ValueError('Polycam 测试 ZIP 需包含一个房间的 keyframes 照片和相机 JSON。')
        root=next(iter(image_roots));metadata_source=None;raw=None
        has_roomplan=root+'optimized_roomplan.json' in names
        if has_roomplan:
            metadata_source='optimized_roomplan.json'
            metadata=json.loads(read_test_member(dict(archive=z),root+metadata_source,64*1024**2))
            alignment=metadata.get('alignment_transform')
            if alignment is not None:
                raw=rigid_matrix([[alignment[f't{i}{j}'] for j in range(4)] for i in range(4)],'alignment_transform')
        elif root+'mesh_info.json' in names:
            metadata_source='mesh_info.json'
            metadata=json.loads(read_test_member(dict(archive=z),root+metadata_source,64*1024**2))
            alignment=metadata.get('alignmentTransform')
            if alignment is not None:
                values=np.asarray(alignment,float)
                if values.size!=16:raise ValueError('mesh_info alignmentTransform must contain 16 column-major values.')
                raw=rigid_matrix(values.reshape(4,4,order='F'),'alignmentTransform')
        # Match the numeric transform, rather than requiring a particular
        # metadata filename. This preserves the existing same-frame scoring
        # assumption for both standard mesh and RoomPlan exports. Equality is
        # a compatibility check, not independent proof of a common scan origin.
        score_pose=bool(raw is not None and np.allclose(raw,capture.raw_alignment,atol=1e-5,rtol=0))
        scoring_note='matching_alignment_assumed_shared_frame' if score_pose else 'independent_or_unaligned_scan'
        folder='corrected_images' if any(name.startswith(root+'keyframes/corrected_images/') for name in names) else 'images'
        camera_folder='corrected_cameras' if folder=='corrected_images' else 'cameras'
        prefix=root+'keyframes/'+folder+'/'
        records = {}
        for name in names:
            if not name.startswith(prefix):
                continue
            match = re.fullmatch(r'(\d+)\.(?:jpe?g|png)', name[len(prefix):], re.I)
            if not match:
                continue
            frame_id = match.group(1)
            if frame_id in records:
                raise ValueError('测试照片编号重复：' + frame_id)
            records[frame_id] = dict(id=frame_id, archive=z, image=name,
                camera=root+f'keyframes/{camera_folder}/{frame_id}.json',score_pose=score_pose,scoring_note=scoring_note,metadata_source=metadata_source,alignment_matches_reference=score_pose,
                depth=root+f'keyframes/depth/{frame_id}.png',confidence=root+f'keyframes/confidence/{frame_id}.png')
        rows = [records[k] for k in sorted(records, key=lambda k: (int(k), k))]
        if not rows:
            raise ValueError('Polycam 测试 ZIP 中没有照片。请保留 keyframes 中配套的照片与相机 JSON。')
        chosen = np.linspace(0, len(rows) - 1, min(count, len(rows)), dtype=int)
        yield [rows[i] for i in chosen], len(rows)


def test_camera(record):
    """Only calibration is prepared before solving; pose validation is deferred."""
    camera = json.loads(read_test_member(record, record['camera'], 1024**2))
    if not isinstance(camera, dict):
        raise ValueError('Polycam 相机 JSON 格式不正确。')
    size = (camera['width'], camera['height'])
    if any(type(v) is not int or v <= 0 for v in size):
        raise ValueError('Polycam 相机照片尺寸无效。')
    return camera, camera_matrix(camera), size


def test_pose(camera, capture):
    """Called only after solve; use the reference room's axis/alignment choice."""
    source = np.eye(4)
    source[:3, :] = [[camera[f't_{i}{j}'] for j in range(4)] for i in range(3)]
    rigid_matrix(source, 'Polycam test camera pose')
    return capture.A @ source @ CV_TO_POLYCAM
