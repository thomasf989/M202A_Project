"""Independent test ZIP evaluation. Test poses never enter the map or solver."""
from contextlib import ExitStack, contextmanager
import csv
import copy
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import time
import zipfile
import numpy as np
from PIL import Image
from .localization import pose_dict, pose_errors
from .polycam import write_json
from .seven_scenes import dataset_pose
from .version import APP_VERSION
from .pipeline import PIPELINE_ID,METHOD


def supports_evaluation(capture):
    return getattr(capture, 'dataset_format', 'polycam') in ('7-scenes', 'polycam')


def evaluation_options(value):
    if not isinstance(value,dict):raise ValueError('测试选项格式不正确。')
    count = value.get('count', 50)
    if type(count) is not int or not 1 <= count <= 1000:
        raise ValueError('测试照片数必须为 1 到 1000 的整数。')
    try:
        position = float(value.get('position_threshold_m', .10))
        rotation = float(value.get('rotation_threshold_deg', 5.))
    except (ValueError, TypeError, OverflowError):
        raise ValueError('请填写有效的误差门槛。')
    if not np.isfinite([position, rotation]).all() or not 0 < position <= 100 or not 0 < rotation <= 180:
        raise ValueError('位置门槛须为 0 到 100 米，方向门槛须为 0 到 180 度。')
    use_depth=value.get('use_depth',False)
    if type(use_depth) is not bool:raise ValueError('Use test depth must be true or false.')
    return dict(count=count, position_threshold_m=position, rotation_threshold_deg=rotation,use_depth=use_depth)


@contextmanager
def test_sequence(archive, count):
    """Read raw or one-level nested sequences without extracting sensor depth."""
    from .rooms import safe_archive, MAX_EXPANDED_BYTES
    with ExitStack() as stack:
        outer = stack.enter_context(zipfile.ZipFile(archive))
        names = safe_archive(archive)
        records = {}
        def collect(z, entries, fallback='seq-00'):
            # Duplicate member names can make image/pose pairing ambiguous.
            if len(z.namelist()) != len(set(z.namelist())):
                raise ValueError('测试 ZIP 中有重复文件路径。')
            for name in entries:
                p = PurePosixPath(name)
                if not re.fullmatch(r'frame-\d+\.color\.png', p.name):continue
                seq = next((s for s in reversed(p.parts[:-1]) if re.fullmatch(r'seq-\d+', s)), fallback)
                stem = p.name[:-len('.color.png')]
                id = seq + '_' + stem
                if id in records:raise ValueError('测试照片编号重复：' + id)
                records[id] = dict(id=id, archive=z, base=name[:-len('.color.png')])
        collect(outer, names)
        expanded = sum(i.file_size for i in outer.infolist())
        for name in names:
            p = PurePosixPath(name)
            if not re.fullmatch(r'seq-\d+\.zip', p.name):continue
            if outer.getinfo(name).file_size > 2 * 1024**3:raise ValueError('嵌套测试序列超过 2 GiB。')
            temp = stack.enter_context(tempfile.TemporaryFile())
            with outer.open(name) as source:shutil.copyfileobj(source, temp, 1024 * 1024)
            temp.seek(0);nested_names = safe_archive(temp);temp.seek(0)
            nested = stack.enter_context(zipfile.ZipFile(temp))
            expanded += sum(i.file_size for i in nested.infolist())
            if expanded > MAX_EXPANDED_BYTES:raise ValueError('测试数据累计解包超过 12 GiB。')
            collect(nested, nested_names, p.stem)
        rows = [records[id] for id in sorted(records)]
        if not rows:raise ValueError('测试 ZIP 中没有 frame-*.color.png 照片。请压缩测试 seq 文件夹。')
        n = min(count, len(rows))
        # Include both ends, uniformly across the uploaded sequence(s).
        chosen = np.linspace(0, len(rows)-1, n, dtype=int)
        yield [rows[i] for i in chosen], len(rows)


def read_member(row, suffix, limit):
    z = row['archive'];name = row['base'] + suffix
    try:info = z.getinfo(name)
    except KeyError:raise ValueError('缺少对应文件：' + name)
    if info.file_size > limit:raise ValueError('测试文件超过大小限制：' + name)
    return z.read(name)


def summarize(rows, options, selected_count, available_count, cancelled=False):
    # All completed, non-overlapping selections form the denominator. Bad input
    # and localization failures remain failures; they are never silently dropped.
    independent = [r for r in rows if not r.get('reference_overlap')]
    scored=[r for r in independent if r.get('score_pose',True)]
    good = [r for r in scored if r.get('success') and 'position_error_m' in r]
    accurate = [r for r in good if r['position_error_m'] <= options['position_threshold_m']
                and r['rotation_error_deg'] <= options['rotation_threshold_deg']]
    localized = [r for r in independent if r.get('success')]
    summary = dict(available_count=available_count, requested_count=options['count'], selected_count=selected_count,
        completed_count=len(rows), tested_count=len(independent), overlap_count=len(rows)-len(independent),
        input_error_count=sum(bool(r.get('input_error')) for r in independent),
        localized_count=len(localized), measured_count=len(good), accurate_count=len(accurate) if scored else None,
        scored_count=len(scored),unscored_count=len(independent)-len(scored),scoring_available=bool(scored),
        localization_rate=len(localized)/len(independent) if independent else None,
        accuracy_rate=len(accurate)/len(scored) if scored else None,
        cancelled=cancelled, **{k:options[k] for k in ['position_threshold_m','rotation_threshold_deg']})
    summary.update(use_depth=options.get('use_depth',False),
        depth_provided_count=sum(r.get('query_depth',{}).get('provided',False) for r in independent),
        depth_used_count=sum(r.get('query_depth',{}).get('used',False) for r in independent),
        depth_refined_count=sum(r.get('query_depth',{}).get('refinement_accepted',False) for r in independent))
    for key in ['position_error_m', 'rotation_error_deg']:
        values = [r[key] for r in good]
        summary[key] = dict(median=float(np.median(values)), mean=float(np.mean(values)),
                            p90=float(np.percentile(values, 90))) if values else None
    times = [r['seconds'] for r in independent if r.get('solver_attempted')]
    summary['mean_localization_seconds'] = float(np.mean(times)) if times else None
    return summary


def write_report(output, report):
    """Replace exported metrics without touching pose estimates or source inputs."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    temporary=output/'evaluation.json.tmp'
    write_json(temporary,report);temporary.replace(output/'evaluation.json')
    columns=['query_id','success','score_pose','scoring_note','scoring_metadata','x_m','y_m','z_m','qx','qy','qz','qw','accurate','reference_overlap','input_error','position_error_m','rotation_error_deg','inliers','seconds','reason','depth_provided','depth_used','depth_refined','depth_reason','app_version','pipeline_id']
    temporary=output/'evaluation.csv.tmp'
    with temporary.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader()
        for row in report['results']:
            pose = row.get('pose') or {}
            coordinates = list(pose.get('position_m', [None]*3)) + list(pose.get('quaternion_xyzw', [None]*4))
            depth = row.get('query_depth', {})
            writer.writerow(dict(row, **dict(zip(['x_m','y_m','z_m','qx','qy','qz','qw'], coordinates)),
                depth_provided=depth.get('provided',False), depth_used=depth.get('used',False),
                depth_refined=depth.get('refinement_accepted',False), depth_reason=depth.get('reason',''),
                app_version=report.get('app_version',''), pipeline_id=report.get('pipeline_id','')))
    temporary.replace(output/'evaluation.csv')


def rethreshold(report, value):
    """Re-score saved errors. This function has no capture, RGB or solver access."""
    if not isinstance(value,dict):raise ValueError('误差门槛格式不正确。')
    previous=report['summary']
    options=evaluation_options(dict(value,count=previous['requested_count'],use_depth=previous.get('use_depth',False)))
    updated=copy.deepcopy(report)
    for row in updated['results']:
        pe,re=row.get('position_error_m'),row.get('rotation_error_deg')
        row['accurate']=None if not row.get('score_pose',True) else bool(row.get('success') and not row.get('reference_overlap') and not row.get('input_error')
            and pe is not None and re is not None and np.isfinite([pe,re]).all()
            and pe<=options['position_threshold_m'] and re<=options['rotation_threshold_deg'])
    updated['summary']=summarize(updated['results'],options,previous['selected_count'],
        previous['available_count'],previous.get('cancelled',False))
    updated['summary']['total_seconds']=previous['total_seconds']
    updated.setdefault('original_thresholds',{k:previous[k] for k in ['position_threshold_m','rotation_threshold_deg']})
    return updated


def evaluate_archive(capture, db, archive, output, options, solve, progress=None, cancelled=None):
    """The solve callback gets RGB, K, and image hash, never test ground truth."""
    if not supports_evaluation(capture):
        raise ValueError('批量测试支持 7-Scenes 和 Polycam 房间。')
    seven = getattr(capture, 'dataset_format', 'polycam') == '7-scenes'
    output = Path(output);output.mkdir(parents=True, exist_ok=True)
    options = evaluation_options(options)
    references = set(db.meta['reference_image_hashes'].values())
    if seven:
        profile = capture.profile
        K = np.array([[profile['fx'], 0., profile['cx']], [0., profile['fy'], profile['cy']], [0., 0., 1.]])
        sequence = test_sequence(archive, options['count'])
    else:
        from .polycam_evaluation import polycam_test_sequence, read_test_member, test_camera, test_pose
        profile = dict(source='polycam_corrected_cameras', per_frame=True)
        sequence = polycam_test_sequence(archive, options['count'], capture)
    rows = [];start = time.perf_counter();was_cancelled = False
    with sequence as (selected, available):
        for frame_index,record in enumerate(selected):
            if cancelled and cancelled():was_cancelled = True;break
            started = time.perf_counter()
            result = dict(query_id=record['id'], success=False, accurate=False if record.get('score_pose',True) else None, solver_attempted=False,score_pose=record.get('score_pose',True),scoring_note=record.get('scoring_note','same_scan_alignment'),scoring_metadata=record.get('metadata_source'))
            stage='image';preview_rgb=None;preview_inliers=[]
            try:
                body = (read_member(record, '.color.png', 64 * 1024**2) if seven else
                        read_test_member(record, record['image'], 64 * 1024**2))
                digest = hashlib.sha256(body).hexdigest()
                result['image_sha256'] = digest
                with Image.open(io.BytesIO(body)) as preview:
                    preview_rgb=np.asarray(preview.convert('RGB')).copy()
                if digest in references:
                    result.update(reference_overlap=True, reason='reference_image_overlap')
                else:
                    if seven:
                        size = (profile['width'], profile['height'])
                    else:
                        # The JSON also contains pose fields. Only intrinsics
                        # are used here; pose conversion occurs after solving.
                        camera, K, size = test_camera(record)
                        result['rgb_intrinsics'] = {k:camera[k] for k in ['width','height','fx','fy','cx','cy']}
                    if (preview_rgb.shape[1],preview_rgb.shape[0]) != size:
                        raise ValueError('测试照片尺寸与对应相机内参不一致。')
                    rgb = preview_rgb
                    result['solver_attempted'] = True
                    stage='solver'
                    depth=None;depth_info=dict(provided=False,used=False,reason='disabled' if not options['use_depth'] else 'not_provided')
                    if options['use_depth']:
                        if seven and not capture.meta.get('depth_registered_to_rgb',False):
                            depth_info['reason']='unregistered_7scenes_depth'
                            depth_info['provided']=record['base']+'.depth.png' in record['archive'].namelist()
                        else:
                            try:
                                from .sensor_depth import read_depth
                                z=record['archive'];name=record['base']+'.depth.png' if seven else record['depth']
                                if name in z.namelist():
                                    if z.getinfo(name).file_size>32*1024**2:raise ValueError('Depth PNG exceeds 32 MB.')
                                    body_depth=z.read(name);body_conf=None;depth_info['provided']=True
                                    conf_name=record.get('confidence')
                                    if conf_name and conf_name in z.namelist():
                                        if z.getinfo(conf_name).file_size>16*1024**2:raise ValueError('Confidence PNG exceeds 16 MB.')
                                        body_conf=z.read(conf_name)
                                    depth=read_depth(body_depth,size,.001,body_conf,source='Registered test depth')
                            except (ValueError,OSError) as error:
                                depth_info.update(reason='invalid_optional_depth',warning=str(error));depth=None
                    estimate = solve(rgb, K.copy(), digest,depth) if depth is not None else solve(rgb,K.copy(),digest)
                    preview_inliers=estimate.get('inlier_query_pixels',[])
                    # Avoid inflating the report with thousands of match pixels.
                    result.update({k:v for k,v in estimate.items() if k not in
                        ['inlier_query_pixels','inlier_world_points','retrieval','matches','initial_attempt']})
                    if depth is None:result['query_depth']=depth_info
                    # Independent captures can localize in the reference map,
                    # but their recorded world poses are not aligned truth.
                    if record.get('score_pose',True):
                        stage='truth'
                        truth = (capture.A @ dataset_pose(np.loadtxt(io.BytesIO(read_member(record, '.pose.txt', 8192))), record['id'])
                                 if seven else test_pose(camera, capture))
                        result['ground_truth'] = pose_dict(truth)
                        if result.get('success'):
                            pe,re=pose_errors(np.asarray(result['pose']['T_world_camera_cv']),truth)
                            result.update(position_error_m=pe,rotation_error_deg=re,
                                accurate=pe<=options['position_threshold_m'] and re<=options['rotation_threshold_deg'])
            except Exception as e:
                # One corrupt frame must not abort the rest of a batch.
                result.update(accurate=False if result['score_pose'] else None, input_error=stage!='solver', reason=str(e))
                if stage!='truth':result['success']=False
            result['seconds'] = time.perf_counter()-started
            if preview_rgb is not None:
                from .result_assets import save_frame_images
                assets=save_frame_images(output,frame_index,preview_rgb,preview_inliers)
                result['urls']={key:f'/results/{output.name}/{name}' for key,name in assets.items()}
            result['detail_index']=frame_index
            detail_folder=output/'frames'/f'{frame_index:06d}';detail_folder.mkdir(parents=True,exist_ok=True)
            result.setdefault('urls',{})['pose']=f'/results/{output.name}/frames/{frame_index:06d}/pose.json'
            write_json(detail_folder/'pose.json',{k:v for k,v in result.items() if k!='accurate'})
            rows.append(result)
            if progress:progress(len(rows), len(selected), result)
        summary = summarize(rows, options, len(selected), available, was_cancelled)
    summary['total_seconds'] = time.perf_counter()-start
    report = dict(format='roomloc-evaluation-v1', app_version=APP_VERSION, pipeline_id=PIPELINE_ID, method=METHOD, dataset_format='7-scenes' if seven else 'polycam', summary=summary, results=rows,
        sampling='Uniform over sorted uploaded RGB frames, including sequence endpoints; no TrainSplit/TestSplit required.',
        coordinate_transform=capture.A.tolist(), rgb_intrinsics=profile,
        reference_ids=list(db.ids), map_geometry=db.meta.get('geometry'),
        notes=['Test RGB/poses/depth never update the reference database or model colors.',
               'Only RGB, intrinsics, image hash and explicitly enabled optional registered depth reach the solver. Test poses are processed after localization.',
               'Raw 7-Scenes depth is uncalibrated; it is ignored unless depth_registered_to_rgb is explicitly declared in the prepared room metadata.',
               'Missing optimized_roomplan.json does not prevent scoring: mesh_info.json with matching numeric alignment uses the same shared-frame scoring assumption. Transform equality is not independent proof that two separately captured scans share an origin.',
               'Independent or unaligned captures return reference-map poses without scoring accuracy; mesh alignment metadata is not cross-capture registration.',
               'Exact training-image duplicates are skipped and excluded from the denominator.',
               'All other completed selections, including failed localization and bad inputs, are in the denominator.',
               'Error median/mean/p90 use successfully localized frames with valid truth only.',
               ('7-Scenes RGB intrinsics are approximate. A supplied TSDF mesh may have used multiple sequences; this is a local diagnostic, not an official benchmark.' if seven else
                'Polycam uses each corrected photo\'s exported intrinsics and scan-estimated pose, transformed into the reference room coordinates. Errors measure agreement with that scan, not independently surveyed ground truth.')])
    write_report(output,report)
    return report
