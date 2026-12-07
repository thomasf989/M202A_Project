"""Local browser application with a persistent room-data directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import hashlib
import json
import mimetypes
from pathlib import Path
import re
import shutil
import threading
import time
import uuid
import webbrowser

import cv2
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from .features import Database
from .localization import pose_dict, pose_errors
from .photo import read_photo, intrinsics_for_photo, refine_focal, validate_calibration
from .polycam import read_json, write_json, sha256
from .capture import load_capture
from .version import APP_VERSION
from .pipeline import PIPELINE_ID, METHOD

ASSETS = Path(__file__).with_name('web')
MAX_UPLOAD = 40 * 1024 * 1024


def export_marked_glb(capture, result, path, reference_map=None, display_model=None):
    """Preserve the textured room and add a red camera center/frustum in GLB coordinates."""
    scene = trimesh.load_scene(reference_map or display_model or capture.glb)
    for geometry in scene.geometry.values():
        material = getattr(geometry.visual, 'material', None)
        if isinstance(material, trimesh.visual.material.PBRMaterial):
            # Room scans are diffuse surfaces, rather than unlit metal. Some
            # viewers otherwise render an unspecified metallic factor as white.
            material.metallicFactor = 0.
            material.roughnessFactor = .9
            material.doubleSided = True
    T = np.asarray(result['pose']['T_world_camera_cv'])
    color = [239, 68, 68, 255]
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=.045)
    sphere.visual.face_colors = color
    scene.add_geometry(sphere, geom_name='localized_camera_center', transform=T)
    corners = np.array([[-.13,-.10,.35],[.13,-.10,.35],[.13,.10,.35],[-.13,.10,.35]])
    lines = [(np.zeros(3), c) for c in corners] + list(zip(corners, np.roll(corners, -1, axis=0)))
    for i, (a, b) in enumerate(lines):
        segment = trimesh.creation.cylinder(radius=.007, segment=[a, b], sections=8)
        segment.visual.face_colors = color
        scene.add_geometry(segment, geom_name=f'localized_camera_frustum_{i}', transform=T)
    scene.metadata['localized_camera'] = result['pose']
    scene.export(path, file_type='glb')


class LocalApp:
    def __init__(self, data, output, db_path=None):
        self.capture = load_capture(data)
        if not self.capture.glb.is_file():
            raise ValueError('缺少 room.glb，请先导入房间模型。')
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path).resolve() if db_path else self.output / 'database'
        self.config_path = self.output / 'camera.json'
        self.calibration = validate_calibration(read_json(self.config_path)) if self.config_path.exists() else None
        self.lock = threading.RLock()
        self.state = dict(phase='starting', message='正在读取房间模型…', progress=0, ready=False)
        self.jobs = {}
        self.scene = None
        self.db = None
        self.learned = None
        self.matching_error = None
        self.export_lock = threading.RLock()
        self.sample_lock = threading.RLock()
        self.sample_asset_id = uuid.uuid4().hex
        self.heldout_hashes = None
        self.sample_index = 0
        self.cancellations = {}
        self.display_model = self.capture.glb
        self.appearance = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='room-localizer')
        self.initialization = None

    def start(self):
        self.initialization = self.worker.submit(self._initialize)

    def _state(self, **kwargs):
        with self.lock:
            self.state.update(kwargs)

    def _initialize(self):
        go2=getattr(self.capture,'dataset_format','')=='go2'
        survey={}
        try:
            if go2:
                survey=read_json(self.capture.root/'go2_room.json')
                from .go2 import heat_model
                self.display_model=heat_model(self.capture.glb,self.output/'wifi_heat_v1.glb',survey['samples'])
                self.display_asset_id=sha256(self.display_model)[:32]
                self.scene=json.dumps(dict(model_url=f'/models/{self.display_asset_id}.glb',bounds=survey['bounds'],
                    reference_centers=[],go2_samples=survey['samples']),allow_nan=False).encode()
                if not self.capture.ids:
                    self._state(phase='ready',ready=True,progress=1,localization_available=False,
                                message='Go2 点云已就绪。建立视觉定位参考库需要至少四张带里程计的录制照片。')
                    return
            from .unified import build_database,make_localizer
            from .reference_geometry import GEOMETRY_VERSION
            meta_path=self.db_path/'database.json'
            old=read_json(meta_path) if meta_path.is_file() else {}
            if old and (old.get('pipeline_id')!=PIPELINE_ID or old.get('descriptor')!='aliked' or
                        old.get('geometry_version')!=GEOMETRY_VERSION or
                        old.get('capture_fingerprint')!=self.capture.fingerprint()):
                key=hashlib.sha256((PIPELINE_ID+GEOMETRY_VERSION+self.capture.fingerprint()).encode()).hexdigest()[:12]
                self.db_path=self.output/('database-'+key)
            if not (self.db_path/'database.json').is_file():
                self._state(phase='building', message='首次使用：正在建立房间参考库…', progress=0)
                def progress(done, total):
                    self._state(progress=done/total, message=f'正在建立参考库和三维对应：{done}/{total} 张照片')
                build_database(self.capture,self.db_path,query_every=None,progress=progress)
            self._state(phase='loading', message='正在加载定位参考库…', progress=.98)
            self.db = Database(self.db_path, self.capture)
            def matching_progress(message,fraction):
                self._state(message=message)
            self.learned=make_localizer(self.capture,self.db,self.output/'learned_features',matching_progress)
            if getattr(self.capture,'dataset_format','')=='7-scenes':
                from .photo_texture import textured_display_model
                self._state(phase='coloring',message='正在准备模型纹理…')
                try:
                    def color_progress(done,total):
                        self._state(message=f'正在准备模型纹理：{done}/{total}')
                    self.display_model,self.appearance=textured_display_model(self.capture,self.db.ids,self.output/'display',color_progress)
                except Exception as e:
                    self.appearance=dict(source='original',warning=f'模型纹理生成失败：{e}')
            ids=list(self.db.ids)
            centers=[self.capture.frames[id].T_world_cv[:3,3].tolist() for id in ids]
            bounds=trimesh.load_scene(self.capture.glb).bounds
            self.reference_map=None
            self.display_asset_id=sha256(self.display_model)[:32]
            self.scene=json.dumps(dict(model_url=f'/models/{self.display_asset_id}.glb',
                bounds=bounds.tolist(),reference_centers=centers,**({'go2_samples':survey['samples']} if go2 else {})),allow_nan=False).encode()
            self._state(phase='ready', message='房间已就绪，可以放入照片', progress=1, ready=True)
        except Exception as e:
            if go2 and self.scene:
                self._state(phase='ready',ready=True,progress=1,localization_available=False,
                            message=f'Go2 点云已就绪，视觉定位参考库未就绪：{e}')
            else:self._state(phase='error', message=f'初始化失败：{e}', ready=False)

    def status(self):
        from .batch_evaluation import supports_evaluation
        with self.lock:
            return dict(self.state, app_version=APP_VERSION, pipeline_id=PIPELINE_ID, room_frames=len(self.capture.ids),
                references=len(self.db.ids) if self.db else 0, has_calibration=self.calibration is not None,
                dataset_format=getattr(self.capture, 'dataset_format', 'polycam'),
                batch_evaluation_supported=supports_evaluation(self.capture),
                geometry=self.db.meta.get('geometry') if self.db else None,
                appearance=self.appearance,
                scene_name=getattr(self.capture, 'meta', {}).get('scene', '你的房间'),
                test_frames=len(getattr(self.capture, 'query_ids', [])),
                calibration_size=([self.calibration['width'], self.calibration['height']] if self.calibration else None))

    def save_calibration(self, value):
        c = validate_calibration(value)
        with self.lock:
            write_json(self.config_path, c)
            self.calibration = c
        return {'saved': True, 'width': c['width'], 'height': c['height']}

    def submit(self, image_bytes=None, filename='photo', mode='auto', sample=False,depth_bytes=None,confidence_bytes=None,depth_scale=.001,sample_id=None):
        with self.lock:
            if self.state.get('localization_available') is False:raise ValueError(self.state['message'])
            if not self.state['ready']:
                raise ValueError('房间参考库还没准备好，请稍等。')
            if sum(j['status'] in ['queued', 'running'] for j in self.jobs.values()) >= 2:
                raise ValueError('已有定位任务正在处理，请等待完成。')
            if sample_id is not None and (not sample or sample_id not in self.sample_ids()):
                raise ValueError('找不到这张示例照片。')
            id = uuid.uuid4().hex
            folder = self.output/'queries'/id
            folder.mkdir(parents=True, exist_ok=True)
            if not sample:
                if not image_bytes:
                    raise ValueError('请先选择一张照片。')
                (folder/'source.image').write_bytes(image_bytes)
                if depth_bytes is not None:
                    from .sensor_depth import read_depth
                    rgb,metadata=read_photo(folder/'source.image')
                    read_depth(depth_bytes,(metadata['processing_width'],metadata['processing_height']),depth_scale,confidence_bytes)
                    (folder/'source.depth.png').write_bytes(depth_bytes)
                    if confidence_bytes is not None:(folder/'source.confidence.png').write_bytes(confidence_bytes)
                    write_json(folder/'depth_options.json',dict(scale=depth_scale))
                elif confidence_bytes is not None:raise ValueError('Confidence requires a matching depth PNG.')
            self.jobs[id] = dict(id=id, status='queued', message='等待定位…', progress=0,
                filename=Path(filename).name[:160], sample=sample, sample_id=sample_id)
            calibration = dict(self.calibration) if self.calibration else None
            self.worker.submit(self._process, id, mode, sample, calibration)
            return dict(self.jobs[id])

    def job(self, id):
        with self.lock:
            if id not in self.jobs:
                raise KeyError('找不到这次定位任务。')
            return dict(self.jobs[id])

    def _update_job(self, id, **kwargs):
        with self.lock:
            self.jobs[id].update(kwargs)

    def submit_evaluation(self, archive, options):
        from .batch_evaluation import evaluation_options, supports_evaluation
        options=evaluation_options(options)
        with self.lock:
            if not self.state['ready']:raise ValueError('请等待房间参考库准备完成。')
            if not supports_evaluation(self.capture):raise ValueError('批量测试支持 7-Scenes 和 Polycam 房间。')
            if any(j['status'] in ['queued','running'] for j in self.jobs.values()):raise ValueError('已有任务正在处理，请等待完成。')
            id=uuid.uuid4().hex
            self.cancellations[id]=threading.Event()
            self.jobs[id]=dict(id=id,status='queued',kind='evaluation',progress=0,message='正在检查测试序列…')
            self.worker.submit(self._evaluate,id,Path(archive),options)
            return dict(self.jobs[id])

    def cancel_job(self,id):
        with self.lock:
            if id not in self.cancellations:raise ValueError('这个任务不支持停止。')
            self.cancellations[id].set()
            if self.jobs[id]['status'] in ['queued','running']:
                self.jobs[id]['message']='将在当前照片处理完成后停止，并保留已完成结果。'
            return dict(self.jobs[id])

    def recalculate_evaluation(self,id,value):
        from .batch_evaluation import rethreshold,write_report
        with self.lock:
            job=self.jobs.get(id)
            if not job or job.get('kind')!='evaluation':raise ValueError('找不到这次批量测试。')
            if job['status']!='done':raise ValueError('请先等待测试完成或停止。')
            folder=self.output/'queries'/id
            report=rethreshold(read_json(folder/'evaluation.json'),value)
            write_report(folder,report)
            job['result']=dict(summary=report['summary'],results=report['results'],notes=report['notes'],
                urls=dict(json=f'/results/{id}/evaluation.json',csv=f'/results/{id}/evaluation.csv'))
            return dict(job['result'])

    def _evaluate(self,id,archive,options):
        from .batch_evaluation import evaluate_archive
        try:
            self._update_job(id,status='running',progress=.01,message='正在读取测试序列…')
            def progress(done,total,row):
                self._update_job(id,progress=done/max(total,1),completed=done,total=total,
                    message=f'正在测试 {done}/{total}：{row["query_id"]}')
            def solve(rgb,K,digest,depth=None):
                def solving_progress(message,fraction):
                    self._update_job(id,message=message)
                return self._solve_rgb(rgb,[K],set(getattr(self.capture,'query_ids',[])),digest,solving_progress,query_depth=depth)
            report=evaluate_archive(self.capture,self.db,archive,self.output/'queries'/id,options,
                solve,progress,self.cancellations[id].is_set)
            report['urls']=dict(json=f'/results/{id}/evaluation.json',csv=f'/results/{id}/evaluation.csv')
            # Per-frame details are available in JSON; keep job polling bounded.
            result=dict(summary=report['summary'],urls=report['urls'],notes=report['notes'],results=report['results'])
            self._update_job(id,status='done',progress=1,result=result,
                message='测试已停止，显示已完成结果。' if report['summary']['cancelled'] else '批量测试完成')
        except Exception as e:
            self._update_job(id,status='error',progress=1,message=f'批量测试失败：{e}')

    def _solve_rgb(self,rgb,candidates,excluded,query_hash,progress=None,query_depth=None):
        # One engine for every adapter. A missing model is an explicit failure,
        # never a reason to select a different feature method or pose pipeline.
        try:
            if self.learned is None:
                if self.matching_error:raise RuntimeError(self.matching_error)
                try:
                    from .unified import make_localizer
                    self.learned=make_localizer(self.capture,self.db,self.output/'learned_features',progress)
                except Exception as error:
                    self.matching_error=str(error)
                    raise
            self.learned.progress=progress or (lambda message,fraction:None)
            kwargs=dict(query_depth=query_depth) if query_depth is not None else {}
            result=self.learned.localize(rgb,candidates,excluded,query_hash,self.db.meta['reference_image_hashes'],**kwargs)
            result.update(pipeline_id=PIPELINE_ID,method=METHOD)
            return result
        except Exception as error:
            return dict(success=False,pipeline_id=PIPELINE_ID,method=METHOD,
                reason='matching_model_unavailable' if self.learned is None else 'matching_failed',
                matching_error=str(error),matching_help='请重新运行 Start_on_Mac.command，确认统一匹配模型已安装并缓存。')

    def _process(self, id, mode, sample, calibration):
        folder = self.output/'queries'/id
        started = time.perf_counter()
        try:
            self._update_job(id, status='running', progress=.1, message='正在读取照片…')
            excluded = set()
            seven = getattr(self.capture, 'dataset_format', '') == '7-scenes'
            benchmark_frame = None
            if sample:
                heldout=bool(getattr(self.capture,'query_ids',[]))
                if heldout:
                    frame_id=self.jobs[id].get('sample_id') or self.capture.query_ids[self.sample_index % len(self.capture.query_ids)]
                    self.sample_index+=1
                    benchmark_frame=self.capture.frames[frame_id]
                else:
                    frame_id = self.jobs[id].get('sample_id') or self.capture.ids[min(17, len(self.capture.ids)-1)]
                frame = self.capture.frames[frame_id]
                rgb, metadata = read_photo(frame.image)
                # Match intrinsics to the decoded sample's processing grid.
                K=frame.K.copy();sx,sy=rgb.shape[1]/frame.width,rgb.shape[0]/frame.height
                K[0,0]*=sx;K[1,1]*=sy
                K[0,2]=(K[0,2]+.5)*sx-.5;K[1,2]=(K[1,2]+.5)*sy-.5
                candidates, distortion = [K], np.zeros(5)
                camera = dict(source='7-scenes' if seven else 'sample',
                              label='7-Scenes RGB 近似参数' if seven else '示例照片的已知相机参数', estimated=False,approximate=seven,
                              note='示例来自独立测试照片，未加入参考库。' if heldout else '示例来自参考照片，仅用于演示；匹配时会排除这张原图。')
                query_hash = sha256(frame.image)
                # Interactive sample: reject the exact frame by hash, while using
                # neighboring references. Temporal exclusions belong to evaluation.
                self._update_job(id, filename=f'{frame_id}.color.png' if seven else f'{frame_id}.jpg')
            else:
                rgb, metadata = read_photo(folder/'source.image')
                if mode == 'dataset':
                    if not seven:raise ValueError('当前房间不是 7-Scenes，请选择自动估算或导入标定参数。')
                    if (metadata['width'],metadata['height'])!=(640,480):
                        raise ValueError('7-Scenes 参数只适用于未裁剪的 640×480 数据集照片。手机照片请选择自动估算或导入标定。')
                    candidates,distortion,_=intrinsics_for_photo(metadata,'saved',self.capture.profile)
                    camera=dict(source='7-scenes',label='7-Scenes RGB 近似参数',estimated=False,approximate=True,
                        note='RGB 焦距采用数据集常用近似值；不是实测相机标定。')
                else:
                    candidates, distortion, camera = intrinsics_for_photo(metadata, mode, calibration)
                query_hash = sha256(folder/'source.image')
            excluded.update(getattr(self.capture,'query_ids',[]))
            if np.any(distortion):
                rgb = cv2.undistort(rgb, candidates[0], distortion, None, candidates[0])
            Image.fromarray(rgb).save(folder/'query.jpg', quality=92)
            self._update_job(id, progress=.3, message='正在匹配房间特征并计算拍照位置…',
                preview_url=f'/results/{id}/query.jpg')
            def matching_progress(message, fraction):
                self._update_job(id, progress=fraction, message=message)
            depth=None
            if (folder/'source.depth.png').is_file():
                from .sensor_depth import read_depth
                depth=read_depth(folder/'source.depth.png',(rgb.shape[1],rgb.shape[0]),
                    read_json(folder/'depth_options.json')['scale'],
                    folder/'source.confidence.png' if (folder/'source.confidence.png').is_file() else None,
                    source='Uploaded registered query depth',K=candidates[0],distortion=distortion)
            depth_reason=None
            if depth is not None and camera['estimated']:depth_reason='camera_calibration_required'
            if depth is not None and mode=='dataset' and not getattr(self.capture,'meta',{}).get('depth_registered_to_rgb',False):
                depth_reason='unregistered_7scenes_depth'
            result = self._solve_rgb(rgb,candidates,excluded,query_hash,matching_progress,
                                     query_depth=depth if depth_reason is None else None)
            geometry=self.db.meta.get('geometry',{})
            if camera['estimated']:
                refine_focal(result, (rgb.shape[1], rgb.shape[0]))
            if depth_reason is not None:
                result['query_depth']=dict(depth.info(),provided=True,used=False,reason=depth_reason)
            # Adapter-provided held-out records are used only after solving.
            if benchmark_frame is None:
                if self.heldout_hashes is None:
                    self.heldout_hashes={sha256(self.capture.frames[qid].image):qid for qid in getattr(self.capture,'query_ids',[])}
                qid=self.heldout_hashes.get(query_hash)
                benchmark_frame=self.capture.frames[qid] if qid is not None else None
            result['dataset_format']=getattr(self.capture,'dataset_format','posed-images')
            result['depth_source']='training multiview geometry with verified optional sensor depth'
            result['map_diagnostics']=geometry
            if benchmark_frame is not None:
                result['ground_truth']=pose_dict(benchmark_frame.T_world_cv)
                result['evaluation_note']='Held-out recorded pose, used only after localization.'
                if result['success']:
                    pe,re=pose_errors(np.asarray(result['pose']['T_world_camera_cv']),benchmark_frame.T_world_cv)
                    result.update(position_error_m=pe,rotation_error_deg=re)
            result.update(query_id=self.jobs[id]['filename'], app_version=APP_VERSION, photo_metadata=metadata, camera=camera, sample=sample)
            result['model_appearance']=self.appearance
            result['urls'] = dict(preview=f'/results/{id}/query.jpg', pose=f'/results/{id}/pose.json')
            if result['success']:
                self._update_job(id, progress=.85, message='正在把拍照位置标到房间模型里…')
                overlay = Image.fromarray(rgb)
                draw = ImageDraw.Draw(overlay)
                for x, y in result.get('inlier_query_pixels', []):
                    draw.ellipse((x-3,y-3,x+3,y+3), outline='#22c55e', width=2)
                overlay.save(folder/'inliers.jpg', quality=90)
                result['urls'].update(model=f'/results/{id}/localized_room.glb',
                    viewer=f'/results/{id}/localization.html', inliers=f'/results/{id}/inliers.jpg')
            result['exports_on_demand'] = True
            result['total_seconds'] = time.perf_counter()-started
            write_json(folder/'pose.json', result)
            self._update_job(id, status='done', progress=1,
                message='已找到拍照位置' if result['success'] else '这张照片暂时无法可靠定位', result=result)
        except Exception as e:
            self._update_job(id, status='error', progress=1, message=f'处理失败：{e}')

    def close(self):
        for event in getattr(self,'cancellations',{}).values():event.set()
        self.worker.shutdown(wait=True, cancel_futures=True)

    def model_path(self,key):
        if key!=getattr(self,'display_asset_id',None):raise KeyError('Unknown model')
        return self.display_model

    def sample_ids(self):
        return list(getattr(self.capture,'query_ids',[]) or self.capture.ids)

    def samples(self):
        ids=self.sample_ids()
        return dict(held_out=bool(getattr(self.capture,'query_ids',[])),items=[dict(id=id,
            preview_url=f'/api/samples/{self.sample_asset_id}/{i}/query.jpg',
            thumbnail_url=f'/api/samples/{self.sample_asset_id}/{i}/thumb.jpg') for i,id in enumerate(ids)])

    def sample_image(self,key,index,kind):
        if key!=self.sample_asset_id or kind not in ('query','thumb'):raise KeyError('Unknown sample')
        ids=self.sample_ids()
        if not 0<=index<len(ids):raise KeyError('Unknown sample')
        path=self.output/'samples'/f'{index}-{kind}.jpg'
        with self.sample_lock:
            if not path.is_file():
                rgb,_=read_photo(self.capture.frames[ids[index]].image)
                image=Image.fromarray(rgb)
                if kind=='thumb':image.thumbnail((240,180))
                path.parent.mkdir(parents=True,exist_ok=True)
                image.save(path,quality=85)
        return path

    def result_path(self,id,name):
        from .result_assets import valid_result_name
        if not re.fullmatch(r'[0-9a-f]{32}',id) or not valid_result_name(name):raise KeyError('Unknown result')
        folder=self.output/'queries'/id;path=folder/name
        # A pose is ready before large GLB/HTML exports. Only a download request
        # performs this work; no query result or reference geometry is changed.
        if name in ('localized_room.glb','localization.html') and not path.is_file():
            with self.export_lock:
                if not path.is_file():
                    if not (folder/'pose.json').is_file():raise KeyError('Unknown result')
                    result=read_json(folder/'pose.json')
                    if not result.get('success'):raise KeyError('No camera pose')
                    temporary=path.with_name(path.name+'.tmp')
                    if name=='localized_room.glb':
                        export_marked_glb(self.capture,result,temporary,display_model=self.display_model)
                    else:
                        from .offline_viewer import save_viewer
                        save_viewer(self.display_model,temporary,result['pose'])
                    temporary.replace(path)
        return path


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, app):
        self.app = app
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        # Avoid logging file contents or browser tokens; leave terminal usable.
        if args and str(args[0]).startswith('POST'):
            print(fmt % args)

    def permitted(self):
        port = self.server.server_port
        allowed = {f'127.0.0.1:{port}', f'localhost:{port}'}
        if self.headers.get('Host') not in allowed:
            self.respond(403, {'error': 'Only local connections are supported.'})
            return False
        origin = self.headers.get('Origin')
        if origin and origin not in {f'http://{h}' for h in allowed}:
            self.respond(403, {'error': 'Cross-origin requests are not supported.'})
            return False
        return True

    def respond(self, code, obj, content_type='application/json; charset=utf-8'):
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode() if isinstance(obj, (dict, list)) else obj
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'SAMEORIGIN')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_path(self, path, mime=None):
        if not path.is_file():
            self.respond(404, {'error': 'File not found'})
            return
        self.respond(200, path.read_bytes(), mime or mimetypes.guess_type(path.name)[0] or 'application/octet-stream')

    def do_GET(self):
        if not self.permitted():return
        path = self.path.split('?', 1)[0]
        app = self.server.app
        if path == '/':self.send_path(ASSETS/'index.html', 'text/html; charset=utf-8')
        elif path in ['/app.js', '/i18n.js', '/viewer.js', '/style.css', '/reference-format.json', '/vendor/three.module.js', '/vendor/loaders/GLTFLoader.js', '/vendor/controls/OrbitControls.js', '/vendor/utils/BufferGeometryUtils.js']:
            self.send_path(ASSETS/path[1:])
        elif path == '/api/status':self.respond(200, app.status())
        elif path == '/api/rooms' and hasattr(app,'list_rooms'):self.respond(200,app.list_rooms())
        elif re.fullmatch(r'/api/rooms/[a-z0-9_-]{1,64}',path) and hasattr(app,'room_status'):
            try:self.respond(200,app.room_status(path.rsplit('/',1)[1]))
            except KeyError:self.respond(404,{'error':'Unknown room'})
        elif re.fullmatch(r'/api/uploads/[0-9a-f]{32}',path) and hasattr(app,'upload_status'):
            try:self.respond(200,app.upload_status(path.rsplit('/',1)[1]))
            except ValueError as e:self.respond(404,{'error':str(e)})
        elif re.fullmatch(r'/models/[0-9a-f]{32}\.glb',path):
            try:self.send_path(app.model_path(path.split('/')[-1][:-4]),'model/gltf-binary')
            except KeyError:self.respond(404,{'error':'Unknown model'})
        elif path == '/api/samples':
            try:self.respond(200,app.samples())
            except (ValueError,KeyError) as e:self.respond(400,{'error':str(e)})
        elif re.fullmatch(r'/api/samples/[0-9a-f]{32}/[0-9]{1,6}/(query|thumb)\.jpg',path):
            parts=path.split('/')
            try:self.send_path(app.sample_image(parts[3],int(parts[4]),parts[5][:-4]),'image/jpeg')
            except (ValueError,KeyError,OSError):self.respond(404,{'error':'Unknown sample'})
        elif path == '/api/scene':
            self.respond(200, app.scene, 'application/json') if app.scene else self.respond(503, {'error':'Room is loading'})
        elif re.fullmatch(r'/api/jobs/[0-9a-f]{32}', path):
            try:self.respond(200, app.job(path.rsplit('/', 1)[1]))
            except KeyError:self.respond(404, {'error':'Unknown job'})
        elif re.fullmatch(r'/results/[0-9a-f]{32}/(?:(?:query.jpg|pose.json|localized_room.glb|localization.html|inliers.jpg|evaluation.json|evaluation.csv)|frames/[0-9]{6}/(?:query.jpg|thumb.jpg|inliers.jpg|pose.json))', path):
            try:self.send_path(app.result_path(path.split('/')[2],'/'.join(path.split('/')[3:])))
            except KeyError:self.respond(404,{'error':'Unknown result'})
        else:self.respond(404, {'error':'Not found'})

    def read_body(self, maximum=MAX_UPLOAD):
        try:length = int(self.headers.get('Content-Length', 0))
        except ValueError:raise ValueError('Invalid content length')
        if not 0 < length <= maximum:
            raise ValueError('上传内容为空或超过 40 MB。请先把照片导出为 JPG。')
        body=self.rfile.read(length)
        if len(body)!=length:raise ValueError('上传中断，请重试。')
        return body

    def do_PUT(self):
        if not self.permitted():return
        if not re.fullmatch(r'/api/uploads/[0-9a-f]{32}',self.path) or not hasattr(self.server.app,'append_upload'):
            self.respond(404,{'error':'Not found'});return
        try:
            from .rooms import CHUNK_BYTES
            offset=int(self.headers.get('Upload-Offset','-1'))
            self.respond(200,self.server.app.append_upload(self.path.rsplit('/',1)[1],offset,self.read_body(CHUNK_BYTES)))
        except (ValueError,OSError) as e:self.respond(400,{'error':str(e)})

    def do_PATCH(self):
        if not self.permitted():return
        path=self.path.split('?',1)[0]
        if not re.fullmatch(r'/api/rooms/[a-z0-9_-]{1,64}',path) or not hasattr(self.server.app,'rename_room'):
            self.respond(404,{'error':'Not found'});return
        try:
            self.respond(200,self.server.app.rename_room(path.rsplit('/',1)[1],json.loads(self.read_body(4096))))
        except KeyError:self.respond(404,{'error':'找不到这个房间。'})
        except (ValueError,OSError,AttributeError) as e:self.respond(400,{'error':str(e)})

    def do_DELETE(self):
        if not self.permitted():return
        path=self.path.split('?',1)[0]
        if not re.fullmatch(r'/api/rooms/[a-z0-9_-]{1,64}',path) or not hasattr(self.server.app,'delete_room'):
            self.respond(404,{'error':'Not found'});return
        try:self.respond(200,self.server.app.delete_room(path.rsplit('/',1)[1]))
        except KeyError:self.respond(404,{'error':'找不到这个房间。'})
        except (ValueError,OSError) as e:self.respond(400,{'error':str(e)})

    def do_POST(self):
        if not self.permitted():return
        try:
            app = self.server.app
            body = self.read_body(89*1024**2 if self.path=='/api/localize' else MAX_UPLOAD)
            if self.path == '/api/uploads' and hasattr(app,'create_upload'):
                self.respond(201,app.create_upload(json.loads(body)))
            elif self.path == '/api/rooms' and hasattr(app,'create_room'):
                self.respond(202,app.create_room(json.loads(body)))
            elif self.path == '/api/rooms/select' and hasattr(app,'select_room'):
                self.respond(200,app.select_room(json.loads(body)['id']))
            elif self.path == '/api/calibration':
                self.respond(200, app.save_calibration(json.loads(body)))
            elif self.path == '/api/sample':
                self.respond(202, app.submit(sample=True, filename='示例照片',sample_id=json.loads(body).get('sample_id')))
            elif self.path == '/api/evaluate' and hasattr(app,'upload_status'):
                self.respond(202,app.submit_evaluation(json.loads(body)))
            elif re.fullmatch(r'/api/jobs/[0-9a-f]{32}/thresholds',self.path):
                self.respond(200,app.recalculate_evaluation(self.path.split('/')[3],json.loads(body)))
            elif re.fullmatch(r'/api/jobs/[0-9a-f]{32}/cancel',self.path) and hasattr(app,'cancel_job'):
                self.respond(200,app.cancel_job(self.path.split('/')[3]))
            elif self.path == '/api/localize':
                content_type = self.headers.get('Content-Type', '')
                if not content_type.startswith('multipart/form-data;'):
                    raise ValueError('请选择照片后再定位。')
                message = BytesParser(policy=email_policy).parsebytes(
                    f'Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n'.encode()+body)
                file, mode, filename = None, 'auto', 'photo'
                depth,confidence,depth_scale=None,None,.001
                if not message.is_multipart():raise ValueError('上传格式不正确。')
                for part in message.iter_parts():
                    name = part.get_param('name', header='content-disposition')
                    if name == 'image':
                        file=part.get_payload(decode=True);filename=part.get_filename() or filename
                        if len(file)>MAX_UPLOAD:raise ValueError('RGB photo exceeds 40 MB.')
                    elif name == 'mode':mode=part.get_payload(decode=True).decode()
                    elif name == 'depth':
                        depth=part.get_payload(decode=True)
                        if len(depth)>32*1024**2:raise ValueError('Depth PNG exceeds 32 MB.')
                    elif name == 'confidence':
                        confidence=part.get_payload(decode=True)
                        if len(confidence)>16*1024**2:raise ValueError('Confidence PNG exceeds 16 MB.')
                    elif name == 'depth_scale':depth_scale=float(part.get_payload(decode=True).decode())
                self.respond(202, app.submit(file, filename, mode,depth_bytes=depth,confidence_bytes=confidence,depth_scale=depth_scale))
            else:self.respond(404, {'error':'Not found'})
        except (ValueError, OSError, KeyError) as e:
            self.respond(400, {'error': str(e)})


def run_app(data='data/room', output='outputs/app', port=8765, open_browser=True):
    cv2.setNumThreads(2)
    app = LocalApp(data, output)
    server = None
    for candidate in range(port, port+10):
        try:
            server = LocalServer(('127.0.0.1', candidate), app)
            break
        except OSError:
            continue
    if server is None:
        app.close()
        raise OSError('端口不可用，请关闭旧程序或使用 --port 选择其他端口。')
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'\nRoom Locate {APP_VERSION}: {url}\nPhotos are processed locally. Press Control+C in this terminal to stop.\n', flush=True)
    app.start()
    if open_browser:
        threading.Timer(.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nClosing…', flush=True)
    finally:
        server.server_close()
        app.close()


def run_web(output=None,port=8765,open_browser=True,initial=None):
    from .rooms import RoomHub
    from .storage import storage_directory
    cv2.setNumThreads(2)
    # Default launches use only saved rooms in the chosen data directory.
    # Legacy bundled rooms require an explicit --room request.
    builtins={}
    if initial:
        project=Path(__file__).resolve().parent.parent
        options={
            'polycam':dict(name='我的房间 · Polycam',data=project/'data/room',output=project/'outputs/app'),
            'chess':dict(name='Chess · 7-Scenes',data=project/'data/seven_scenes/chess',output=project/'outputs/7scenes_chess')}
        builtins={initial:options[initial]}
    app=RoomHub(storage_directory(output),builtins,initial)
    server=None
    for candidate in range(port,port+10):
        try:server=LocalServer(('127.0.0.1',candidate),app);break
        except OSError:continue
    if server is None:app.close();raise OSError('端口不可用，请关闭旧程序或使用 --port 选择端口。')
    url=f'http://127.0.0.1:{server.server_port}'
    print(f'\nRoom Locate {APP_VERSION}: {url}\nRoom data: {app.root}\nAdd a GLB and reference ZIP in the page. Press Control+C to stop.\n',flush=True)
    app.start()
    if open_browser:threading.Timer(.8,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();app.close()

