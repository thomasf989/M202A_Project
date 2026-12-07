"""Desktop reference import: raw sequences, optional splits, no depth required."""
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
import io
import re
import shutil
import tempfile
import zipfile
import numpy as np
from PIL import Image
from .polycam import rigid_matrix, write_json
from .seven_scenes import DEFAULT_WORLD_TO_GLB, dataset_pose, _split


def prepare_reference_scene(archive, glb, output, options):
    # safe_archive is also called on nested files before any member is read.
    from .rooms import safe_archive, MAX_EXPANDED_BYTES
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('请使用新的房间数据目录。')
    stride = int(options.get('train_stride', 1))
    test_stride = int(options.get('test_stride', 1 if 'max_test_frames' in options else 50))
    maximum = int(options.get('max_references', 120))
    max_test_frames=int(options.get('max_test_frames',20))
    focal = float(options.get('rgb_focal', 525))
    if not 1 <= stride <= 10000 or not 1 <= test_stride <= 10000 or not 4 <= maximum <= 1000 or not 0<=max_test_frames<=1000:
        raise ValueError('参考照片上限需为 4 到 1000 张，抽样间隔需为正整数。')
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError('RGB 焦距必须为正数。')
    G = rigid_matrix(options.get('world_to_glb', DEFAULT_WORLD_TO_GLB), 'world_to_glb')
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        outer = stack.enter_context(zipfile.ZipFile(archive))
        names = safe_archive(archive)
        train_files = [n for n in names if PurePosixPath(n).name == 'TrainSplit.txt']
        if len(train_files) > 1:
            raise ValueError('ZIP 中有多个房间划分文件，请每次只导入一个房间。')
        prefix = str(PurePosixPath(train_files[0]).parent) + '/' if train_files else ''
        if prefix == './':prefix = ''
        def read_small(z, name, maximum_bytes):
            if z.getinfo(name).file_size > maximum_bytes:
                raise ValueError('参考文件大小超出限制。')
            return z.read(name)
        if train_files:
            train = _split(read_small(outer, train_files[0], 65536).decode())
            test = _split(read_small(outer, prefix + 'TestSplit.txt', 65536).decode()) if prefix + 'TestSplit.txt' in names else []
            if set(train) & set(test):raise ValueError('训练和测试序列重叠。')
        else:
            train, test = [], []
        available = {};contents = {}
        def collect(z, entries, fallback=None):
            contents[z]=set(z.namelist())
            for name in entries:
                p = PurePosixPath(name)
                if not re.fullmatch(r'frame-\d+\.color\.png', p.name):continue
                sequence = next((part for part in reversed(p.parts[:-1]) if re.fullmatch(r'seq-\d+', part)), fallback or 'seq-00')
                if train_files and sequence not in train + test:continue
                stem = p.name[:-len('.color.png')]
                key = sequence + '_' + stem
                if key in available:raise ValueError('多个文件的参考编号重复：' + key)
                available[key] = (sequence, stem, z, name[:-len('.color.png')])
        source_sequence=options.get('source_sequence','seq-00')
        if not isinstance(source_sequence,str) or not re.fullmatch(r'seq-\d+',source_sequence):raise ValueError('Invalid source sequence name')
        collect(outer, [name for name in names if name.startswith(prefix)], source_sequence)
        expanded = sum(info.file_size for info in outer.infolist())
        for name in names:
            p = PurePosixPath(name)
            if not name.startswith(prefix) or not re.fullmatch(r'seq-\d+\.zip', p.name):continue
            seq = p.stem
            if train_files and seq not in train + test:continue
            if outer.getinfo(name).file_size > 2 * 1024**3:
                raise ValueError('嵌套参考序列超过 2 GiB 限制。')
            temp = stack.enter_context(tempfile.TemporaryFile())
            with outer.open(name) as source:shutil.copyfileobj(source, temp, 1024 * 1024)
            temp.seek(0)
            nested_names = safe_archive(temp)
            temp.seek(0)
            nested = stack.enter_context(zipfile.ZipFile(temp))
            expanded += sum(info.file_size for info in nested.infolist())
            if expanded > MAX_EXPANDED_BYTES:raise ValueError('累计参考数据解包超过 12 GiB 限制。')
            collect(nested, nested_names, seq)
        if not train_files:
            train = sorted({row[0] for row in available.values()})
        selected_train, selected_test = [], []
        for seq in train + test:
            rows = sorted((row for row in available.values() if row[0] == seq), key=lambda row: row[1])
            (selected_train if seq in train else selected_test).extend(rows[::stride if seq in train else test_stride])
        if len(selected_train) > maximum:
            selected_train = [selected_train[i * len(selected_train) // maximum] for i in range(maximum)]
        if len(selected_test)>max_test_frames:
            selected_test=[selected_test[i] for i in np.linspace(0,len(selected_test)-1,max_test_frames,dtype=int)] if max_test_frames else []
        records, skipped = [], []
        for seq, stem, z, base in selected_train + selected_test:
            id = seq + '_' + stem
            pose_path = base + '.pose.txt'
            if pose_path not in contents[z]:raise ValueError('参考照片缺少对应位姿：' + pose_path)
            pose_bytes = read_small(z, pose_path, 8192)
            T = np.loadtxt(io.BytesIO(pose_bytes))
            if not np.isfinite(T).all():
                skipped.append(id);continue
            dataset_pose(T, id)
            image_bytes = read_small(z, base + '.color.png', 64 * 1024 * 1024)
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.size != (640, 480):raise ValueError('原始 7-Scenes RGB 必须是未裁剪的 640×480 照片。')
            dest = output / seq;dest.mkdir(exist_ok=True)
            (dest / (stem + '.color.png')).write_bytes(image_bytes)
            (dest / (stem + '.pose.txt')).write_bytes(pose_bytes)
            # Sensor depth is optional and never indexed as registered RGB depth.
            if base + '.depth.png' in contents[z]:
                (dest / (stem + '.depth.png')).write_bytes(read_small(z, base + '.depth.png', 64 * 1024 * 1024))
            records.append(dict(id=id, sequence=seq, stem=stem, split='train' if seq in train else 'test'))
        if sum(row['split'] == 'train' for row in records) < 4:
            raise ValueError('至少需要 4 张有对应有效位姿的参考照片；请减小抽样间隔或增加参考数据。')
        shutil.copy2(glb, output / 'room.glb')
        profile = dict(width=640, height=480, fx=focal, fy=focal, cx=320., cy=240., distortion=[0] * 5)
        write_json(output / 'camera_intrinsics.json', profile)
        write_json(output / 'seven_scenes.json', dict(format='7-scenes-v1', scene=Path(glb).stem,
                   world_to_glb=G.tolist(), rgb_intrinsics=profile, depth_source='mesh_rendered_rgb',
                   reference_geometry='auto_multiview', train_sequences=train, test_sequences=test,
                   split_policy='provided-sequence-split' if train_files else 'all-uploaded-references',
                   split_description='Only uploaded/reference sequences; explicit splits are respected, not assumed to be an official benchmark',
                   frames=records, skipped_invalid_pose=skipped, localization_only=not any(r['split'] == 'test' for r in records)))
    return output
