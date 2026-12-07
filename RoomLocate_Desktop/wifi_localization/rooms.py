"""Persistent room registry and bounded, resumable browser uploads."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import hashlib
import json
import re
import shutil
import struct
import threading
import time
import uuid
import zipfile
import numpy as np
from .polycam import prepare_capture, read_json, write_json, sha256
from .capture import load_capture
from .version import APP_VERSION
from .pipeline import PIPELINE_ID

CHUNK_BYTES=4*1024*1024
MAX_MODEL_BYTES=512*1024*1024
MAX_ARCHIVE_BYTES=4*1024**3
MAX_EXPANDED_BYTES=12*1024**3
RESULT_FILES={'query.jpg','pose.json','localized_room.glb','localization.html','inliers.jpg','evaluation.json','evaluation.csv'}
IMPORT_REVISION='desktop-reference-import-v2'


def default_room_name(model_filename, capture=None, references_filename=''):
    """Source GLB stem plus sequences actually used as training references."""
    base=Path(str(model_filename).replace('\\','/')).stem.strip() or 'Room'
    base=''.join(c for c in base if ord(c)>=32)
    if capture is not None and getattr(capture,'dataset_format','')=='7-scenes':
        eligible=set(capture.reference_ids)
        sequences={r['sequence'] for r in capture.meta['frames'] if r['id'] in eligible}
    else:
        sequences={m.group(0).lower().replace('_','-') for m in re.finditer(r'seq[-_]\d+',references_filename,re.I)}
    numbers=sorted({int(s.split('-')[-1]) for s in sequences if re.fullmatch(r'seq-\d+',s) and int(s.split('-')[-1])>0})
    suffix='-seq-'+'-'.join(f'{n:02d}' for n in numbers) if numbers else ''
    return (base[:max(1,80-len(suffix))]+suffix)[:80]


def safe_archive(archive):
    """Reject traversal/symlinks and excessive expansion before extraction."""
    with zipfile.ZipFile(archive) as z:
        if len(z.infolist())>100000:raise ValueError('ZIP 文件条目过多。')
        if sum(i.file_size for i in z.infolist())>MAX_EXPANDED_BYTES:raise ValueError('ZIP 解压后超过 12 GB。')
        names=[]
        for info in z.infolist():
            p=PurePosixPath(info.filename)
            if '\\' in info.filename or p.is_absolute() or '..' in p.parts or (info.external_attr>>16)&0o170000==0o120000:
                raise ValueError('ZIP 包含不安全的文件路径。')
            if not info.is_dir() and not any(x.startswith('.') or x=='__MACOSX' for x in p.parts):names.append(info.filename)
        return names


def validate_glb(path):
    with Path(path).open('rb') as f:
        header=f.read(12)
        chunk_header=f.read(8)
        if len(chunk_header)!=8:raise ValueError('GLB 文件不完整。')
        json_length,json_type=struct.unpack('<II',chunk_header)
        if json_type!=0x4e4f534a or json_length>64*1024*1024:raise ValueError('GLB 头信息无效。')
        document=json.loads(f.read(json_length))
        for resource in document.get('buffers',[])+document.get('images',[]):
            uri=resource.get('uri')
            if uri is not None and (not isinstance(uri,str) or not uri.startswith('data:')):
                raise ValueError('GLB 必须内嵌几何和纹理，不能引用外部文件。')
    if len(header)!=12:raise ValueError('GLB 文件不完整。')
    magic,version,length=struct.unpack('<4sII',header)
    if magic!=b'glTF' or version!=2 or length!=Path(path).stat().st_size:raise ValueError('请选择有效的 GLB 2.0 模型。')
    import trimesh
    scene=trimesh.load_scene(path,file_type='glb')
    if not scene.geometry:raise ValueError('模型中没有可用的三维网格。')
    for mesh in scene.geometry.values():
        if not hasattr(mesh,'faces') or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError('模型包含无效网格。')


def prepare_room(archive, model, output, options):
    names=safe_archive(archive);validate_glb(model);output=Path(output)
    roots={}
    for kind,marker in [('polycam','optimized_roomplan.json'),('7-scenes','seven_scenes.json'),('posed-images','references.json')]:
        matches=[n[:-len(marker)] for n in names if PurePosixPath(n).name==marker]
        if matches:roots[kind]=matches
    if '7-scenes' not in roots:
        splits=[n[:-len('TrainSplit.txt')] for n in names if PurePosixPath(n).name=='TrainSplit.txt']
        raw=any(re.fullmatch(r'(frame-\d+\.color\.png|seq-\d+\.zip)',PurePosixPath(n).name) for n in names)
        if splits:roots['7-scenes']=splits
        elif raw:roots['7-scenes']=['']
    requested=options.get('format','auto')
    if requested=='auto':
        if len(roots)!=1:raise ValueError('无法唯一识别数据格式。请上传完整 Polycam 原始数据、7-Scenes 数据，或照片与 references.json。只有普通照片还缺少相机参数和位姿。')
        kind=next(iter(roots))
    else:kind=requested
    if kind not in roots or len(roots[kind])!=1:raise ValueError('ZIP 应只包含一个房间及其相机信息。')
    prefix=roots[kind][0]
    if kind=='polycam':
        prepare_capture(archive,model,output)
    elif kind=='7-scenes':
        if prefix+'seven_scenes.json' in names:
            with zipfile.ZipFile(archive) as z:
                for name in names:
                    if name.startswith(prefix):
                        rel=PurePosixPath(name[len(prefix):]);dest=output/str(rel);dest.parent.mkdir(parents=True,exist_ok=True)
                        with z.open(name) as src,dest.open('wb') as dst:shutil.copyfileobj(src,dst)
            shutil.copy2(model,output/'room.glb')
        else:
            from .seven_scenes_input import prepare_reference_scene
            prepare_reference_scene(archive,model,output,options)
    elif kind=='posed-images':
        with zipfile.ZipFile(archive) as z:
            for name in names:
                if name.startswith(prefix):
                    rel=PurePosixPath(name[len(prefix):])
                    dest=output/str(rel);dest.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(name) as src,dest.open('wb') as dst:shutil.copyfileobj(src,dst)
        shutil.copy2(model,output/'room.glb')
    else:raise ValueError('不支持的数据格式。')
    capture=load_capture(output)
    if len(getattr(capture,'reference_ids',capture.ids))<4:raise ValueError('至少需要 4 张有效参考照片。')
    # The display mesh is not a source of localization landmarks. Training
    # geometry and depth registration are checked independently during mapping.
    return kind


class RoomHub:
    def __init__(self, storage, builtins=None, initial=None):
        self.root=Path(storage).resolve();self.root.mkdir(parents=True,exist_ok=True)
        (self.root/'uploads').mkdir(exist_ok=True);(self.root/'rooms').mkdir(exist_ok=True)
        self.lock=threading.RLock();self.upload_lock=threading.RLock()
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='room-import')
        self.apps={};self.owners={};self.futures=[];self.builtins=builtins or {}
        index=self.root/'rooms.json';stored=read_json(index) if index.exists() else {}
        self.entries=stored.get('rooms',{});self.active=stored.get('active')
        self.hidden_builtins=set(stored.get('hidden_builtins',[]))
        for id,config in self.builtins.items():
            if id not in self.hidden_builtins and Path(config['data']).is_dir():
                name=self.entries.get(id,{}).get('name',config['name'])
                self.entries[id]=dict(id=id,name=name,builtin=True,phase='saved',message='选择后加载',created=0)
        for id,e in self.entries.items():
            if e.get('builtin'):continue
            if e.get('phase') in ['importing','building']:
                e.update(phase='saved' if self._data(id).exists() else 'error',message='可重新选择以继续准备房间')
        if initial in self.entries:self.active=initial
        if self.active not in self.entries:self.active=next(iter(self.entries),None)
        self._save()

    def _save(self):
        with self.lock:
            temp=self.root/'rooms.json.tmp';write_json(temp,dict(active=self.active,rooms=self.entries,hidden_builtins=sorted(self.hidden_builtins)));temp.replace(self.root/'rooms.json')

    def _data(self,id):return self.root/'rooms'/id/'data'

    def _paths(self,id):
        e=self.entries[id]
        if e.get('builtin'):
            config=self.builtins[id];return Path(config['data']),Path(config['output'])
        return self._data(id),self.root/'rooms'/id/'output'

    def start(self):
        if self.active:
            try:self.select_room(self.active)
            except ValueError:pass

    def _open(self,id):
        from .app import LocalApp
        if id not in self.apps:
            data,output=self._paths(id);app=LocalApp(data,output);self.apps[id]=app;app.start()
        return self.apps[id]

    def current(self):
        with self.lock:
            app=self.apps.get(self.active)
            if app is None:raise ValueError('请先添加或选择已准备好的房间。')
            return app

    @property
    def scene(self):
        with self.lock:
            app=self.apps.get(self.active);return app.scene if app else None

    def room_status(self,id):
        with self.lock:
            if id not in self.entries:raise KeyError('找不到这个房间。')
            e=dict(self.entries[id]);app=self.apps.get(id)
            if app:
                e.update(app.status());e['room_id']=id
            e.setdefault('ready',False);e.setdefault('progress',0.)
            return e

    def status(self):
        with self.lock:
            if not self.active:return dict(phase='empty',ready=False,progress=0,message='先上传模型与参考数据，建立你的第一个房间',room_id=None,room_frames=0,references=0,has_calibration=False,dataset_format=None,scene_name='尚未选择房间',app_version=APP_VERSION,pipeline_id=PIPELINE_ID,storage_directory=str(self.root))
            e=self.room_status(self.active)
            e.update(room_id=self.active,scene_name=self.entries[self.active]['name'],app_version=APP_VERSION,pipeline_id=PIPELINE_ID,storage_directory=str(self.root))
            e.setdefault('has_calibration',False);e.setdefault('references',0);e.setdefault('room_frames',0)
            return e

    def list_rooms(self):
        with self.lock:
            return dict(active=self.active,rooms=[self.room_status(id) for id,e in self.entries.items() if not e.get('reuse_id')])

    def select_room(self,id):
        with self.lock:
            if id not in self.entries:raise ValueError('找不到这个房间。')
            entry=self.entries[id]
            if entry.get('reuse_id'):return self.select_room(entry['reuse_id'])
            if entry.get('phase')=='importing':self.active=id;self._save();return self.status()
            if entry.get('phase')=='error':raise ValueError(entry.get('message','请重新上传房间数据。'))
            try:self._open(id)
            except Exception as e:
                entry.update(phase='error',message=f'房间准备未完成，请重新上传：{e}');self._save()
                raise ValueError(entry['message']) from e
            self.active=id;self._save();return self.status()

    def rename_room(self,id,value):
        name=value.get('name')
        if not isinstance(name,str) or not name.strip() or len(name.strip())>80 or any(ord(c)<32 for c in name):
            raise ValueError('房间名称需为 1 到 80 个字符，不能包含控制字符。')
        with self.lock:
            if id not in self.entries:raise KeyError('找不到这个房间。')
            old=dict(self.entries[id]);self.entries[id].update(name=name.strip(),auto_name=False)
            try:self._save()
            except OSError:
                self.entries[id]=old;raise
            return self.room_status(id)

    def delete_room(self,id):
        with self.lock:
            if id not in self.entries:raise KeyError('找不到这个房间。')
            entry=self.entries[id];app=self.apps.get(id)
            busy=entry.get('phase') in ['importing','building']
            if app:
                with app.lock:
                    busy |= bool(app.initialization and not app.initialization.done())
                    busy |= any(j['status'] in ['queued','running'] for j in app.jobs.values())
            if busy:raise ValueError('这个房间正在准备或处理定位任务，请完成后再删除。')
            # Only an imported room's managed directory may be removed.
            # Built-in source data and the user's original GLB/ZIP are retained.
            directory=self.root/'rooms'/id
            staged=None
            if not entry.get('builtin'):
                if len(id)!=32 or any(c not in '0123456789abcdef' for c in id):
                    raise ValueError('房间存储编号无效，已停止删除。')
                if directory.is_symlink():raise ValueError('房间目录不能是符号链接。')
                if directory.exists():
                    staged=self.root/('deleting-'+uuid.uuid4().hex)
                    directory.rename(staged)
            old_entries=dict(self.entries);old_active=self.active;old_hidden=set(self.hidden_builtins)
            aliases=[key for key,row in self.entries.items() if row.get('reuse_id')==id]
            uploads={u for key in [id]+aliases for u in self.entries[key].get('upload_ids',[])}
            for key in [id]+aliases:self.entries.pop(key,None)
            if entry.get('builtin'):self.hidden_builtins.add(id)
            if self.active in [id]+aliases:
                self.active=next((key for key,row in self.entries.items() if not row.get('reuse_id') and row.get('phase')!='error'),None)
            try:self._save()
            except OSError:
                self.entries=old_entries;self.active=old_active;self.hidden_builtins=old_hidden
                if staged:staged.rename(directory)
                raise
            self.apps.pop(id,None)
            self.owners={key:owner for key,owner in self.owners.items() if owner is not app}
            if app:app.close()
            if staged:shutil.rmtree(staged)
            shared={u for row in self.entries.values() for u in row.get('upload_ids',[])}
            for upload in uploads-shared:
                if re.fullmatch(r'[0-9a-f]{32}',upload):
                    for suffix in ('.part','.json'):
                        (self.root/'uploads'/(upload+suffix)).unlink(missing_ok=True)
            if self.active and self.active not in self.apps:
                try:self.select_room(self.active)
                except ValueError:pass
            return self.list_rooms()

    def create_upload(self,value):
        kind=value.get('kind');name=Path(str(value.get('filename',''))).name[:160];size=value.get('size')
        maximum=MAX_MODEL_BYTES if kind=='model' else MAX_ARCHIVE_BYTES
        if kind not in ['model','references','tests','go2'] or type(size) is not int or not 0<size<=maximum:raise ValueError('请选择 GLB（最大 512 MB）或参考 / 测试 ZIP（最大 4 GB）。')
        if not name.lower().endswith('.glb' if kind=='model' else ('.jsonl','.zip') if kind=='go2' else '.zip'):raise ValueError('文件类型不正确。')
        with self.upload_lock:
            id=uuid.uuid4().hex;meta=dict(id=id,kind=kind,filename=name,size=size,created=time.time())
            (self.root/'uploads'/f'{id}.part').touch();write_json(self.root/'uploads'/f'{id}.json',meta)
            return dict(meta,offset=0,complete=False,chunk_bytes=CHUNK_BYTES)

    def upload_status(self,id):
        if not isinstance(id,str) or len(id)!=32 or any(c not in '0123456789abcdef' for c in id):raise ValueError('无效上传编号。')
        with self.upload_lock:
            try:meta=read_json(self.root/'uploads'/f'{id}.json')
            except FileNotFoundError:raise ValueError('上传记录不存在，请重新选择文件。')
            offset=(self.root/'uploads'/f'{id}.part').stat().st_size
            return dict(meta,offset=offset,complete=offset==meta['size'],chunk_bytes=CHUNK_BYTES)

    def append_upload(self,id,offset,body):
        with self.upload_lock:
            row=self.upload_status(id)
            if offset!=row['offset']:raise ValueError('上传偏移不一致，请重试以续传。')
            if not 0<len(body)<=CHUNK_BYTES or offset+len(body)>row['size']:raise ValueError('上传分块大小不正确。')
            with (self.root/'uploads'/f'{id}.part').open('ab') as f:f.write(body)
            return self.upload_status(id)

    def create_room(self,value):
        is_go2=isinstance(value.get('options'),dict) and value['options'].get('format')=='go2'
        refs=self.upload_status(value.get('references_upload'))
        model=None if is_go2 and not value.get('model_upload') else self.upload_status(value.get('model_upload'))
        if refs['kind']!=('go2' if is_go2 else 'references') or not refs['complete']:
            raise ValueError('请先完成数据上传。')
        if model and (model['kind']!='model' or not model['complete']):
            raise ValueError('请先完成模型上传。')
        source_name=(model or refs)['filename']
        custom=str(value.get('name','')).strip()
        automatic=value.get('auto_name',not bool(custom)) is True
        name=default_room_name(source_name,references_filename=refs['filename']) if automatic or not custom else custom
        if len(name)>80 or any(ord(c)<32 for c in name):raise ValueError('房间名称需为 1 到 80 个字符，不能包含控制字符。')
        options=value.get('options',{})
        if not isinstance(options,dict):raise ValueError('导入选项格式不正确。')
        options={k:options[k] for k in ['format','train_stride','test_stride','max_references','max_test_frames','rgb_focal','world_to_glb'] if k in options}
        sequence=re.fullmatch(r'seq[-_](\d+)\.zip',refs['filename'],re.I)
        if sequence:options['source_sequence']='seq-'+sequence.group(1)
        with self.lock:
            if any(not f.done() for f in self.futures):raise ValueError('已有房间正在建库，请等待完成。')
            id=uuid.uuid4().hex
            self.entries[id]=dict(upload_ids=[u['id'] for u in (model,refs) if u],id=id,name=name,auto_name=automatic or not custom,model_filename=source_name,builtin=False,phase='importing',message='正在检查文件与相机信息…',progress=.02,created=time.time())
            self.active=id;self._save()
            self.futures.append(self.worker.submit(self._import,id,model['id'] if model else None,refs['id'],options))
            return self.room_status(id)

    def _import(self,id,model_id,refs_id,options):
        try:
            model=self.root/'uploads'/f'{model_id}.part';refs=self.root/'uploads'/f'{refs_id}.part'
            key=hashlib.sha256((IMPORT_REVISION+(sha256(model) if model_id else 'go2')+sha256(refs)+json.dumps(options,sort_keys=True)).encode()).hexdigest()
            with self.lock:
                same=next((eid for eid,e in self.entries.items() if eid!=id and e.get('source_key')==key and (self._paths(eid)[1]/'database/database.json').is_file()),None)
                if same:
                    self.entries[id].update(reuse_id=same,phase='saved',message='相同数据已有参考库，直接复用。')
                    self.select_room(same);return
            if options.get('format')=='go2':
                from .go2 import prepare_go2
                names=safe_archive(refs) if zipfile.is_zipfile(refs) else None
                if model_id:validate_glb(model)
                prepare_go2(refs,self._data(id),names,model if model_id else None)
                with self.lock:
                    self.entries[id].update(phase='building',format='go2',source_key=key)
                    app=self._open(id)
                    self._save()
                app.initialization.result()
                with self.lock:
                    status=app.status()
                    self.entries[id].update(phase=status['phase'],message=status['message'])
                    self._save()
                return
            kind=prepare_room(refs,model,self._data(id),options)
            # Reuse a validated, matching built-in map when available. Never
            # load uploaded feature files or pickle-based caches.
            capture=load_capture(self._data(id));fingerprint=capture.fingerprint()
            with self.lock:
                if self.entries[id].get('auto_name'):
                    self.entries[id]['name']=default_room_name(self.entries[id]['model_filename'],capture)
            expected=getattr(capture,'reference_ids',capture.ids)
            for config in self.builtins.values():
                source=Path(config['output']);meta_path=source/'database/database.json'
                if not meta_path.exists():continue
                meta=read_json(meta_path)
                if meta.get('capture_fingerprint')==fingerprint and meta.get('reference_ids')==expected:
                    dest=self._paths(id)[1];dest.mkdir(parents=True,exist_ok=True)
                    shutil.copytree(source/'database',dest/'database')
                    if (source/'learned_features').is_dir():shutil.copytree(source/'learned_features',dest/'learned_features')
                    break
            with self.lock:
                self.entries[id].update(phase='building',message='文件检查完成，正在建立参考库…',format=kind,source_key=key)
                app=self._open(id);self._save()
            app.initialization.result()
            with self.lock:
                state=app.status();self.entries[id].update(phase='ready' if state['ready'] else 'error',message=state['message']);self._save()
        except Exception as e:
            with self.lock:
                self.entries[id].update(phase='error',message=f'房间准备失败：{e}');self._save()

    def submit(self,*args,**kwargs):
        with self.lock:
            app=self.current();job=app.submit(*args,**kwargs)
            self.owners[job['id']]=app
            return job

    def submit_evaluation(self,value):
        if not isinstance(value,dict):raise ValueError('测试选项格式不正确。')
        upload=self.upload_status(value.get('test_upload'))
        if upload['kind']!='tests' or not upload['complete']:raise ValueError('请先完成测试 ZIP 上传。')
        with self.lock:
            if value.get('room_id')!=self.active:raise ValueError('当前房间已变更，请重新选择测试文件对应的房间。')
            app=self.current();job=app.submit_evaluation(self.root/'uploads'/f'{upload["id"]}.part',value)
            ids=self.entries[self.active].setdefault('upload_ids',[])
            if upload['id'] not in ids:
                ids.append(upload['id']);self._save()
            self.owners[job['id']]=app
            return dict(job,room_id=self.active)

    def cancel_job(self,id):
        with self.lock:
            app=self.owners.get(id)
            if app is None:raise KeyError('找不到这个任务。')
            return app.cancel_job(id)

    def recalculate_evaluation(self,id,value):
        with self.lock:
            app=self.owners.get(id)
            if app is None:raise ValueError('找不到这次批量测试。')
            return app.recalculate_evaluation(id,value)

    def job(self,id):
        with self.lock:app=self.owners.get(id)
        if app is None:raise KeyError('找不到这个任务。')
        return app.job(id)

    def samples(self):
        return self.current().samples()

    def sample_image(self,key,index,kind):
        with self.lock:
            for app in self.apps.values():
                if key==app.sample_asset_id:return app.sample_image(key,index,kind)
        raise KeyError('Unknown sample')

    def result_path(self,id,name):
        from .result_assets import valid_result_name
        if not valid_result_name(name):raise KeyError('未知结果文件。')
        with self.lock:owner=self.owners.get(id)
        if owner is not None:return owner.result_path(id,name)
        with self.lock:
            for room_id in self.entries:
                path=self._paths(room_id)[1]/'queries'/id/name
                if path.is_file():return path
        raise KeyError('结果文件不存在。')

    def model_path(self,key):
        with self.lock:
            for app in self.apps.values():
                if key==getattr(app,'display_asset_id',None):return app.model_path(key)
        raise KeyError('Unknown model')

    def save_calibration(self,value):
        with self.lock:return self.current().save_calibration(value)

    def close(self):
        self.worker.shutdown(wait=True,cancel_futures=True)
        for app in self.apps.values():app.close()

