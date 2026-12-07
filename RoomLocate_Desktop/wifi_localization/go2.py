"""Build a Y-up metric room from the Go2 recorder's odom-frame lidar cells."""
import colorsys
import json
import math
from pathlib import Path, PurePosixPath
import struct
import zipfile

import numpy as np
from PIL import Image


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def room_position(position):
    x, y, z = position
    return [x, z, -y]


def write_cloud(path, cells, samples):
    # glTF POINTS preserves the measured geometry without inventing wall surfaces.
    points = np.array([room_position(p) for p in sorted(cells)], dtype='<f4')
    payload = points.tobytes()
    bounds = [points.min(axis=0).tolist(), points.max(axis=0).tolist()]
    doc = dict(asset={'version':'2.0'}, scene=0, scenes=[{'nodes':[0]}],
               nodes=[{'mesh':0}], meshes=[{'primitives':[{'attributes':{'POSITION':0},'mode':0}]}],
               accessors=[{'bufferView':0,'componentType':5126,'type':'VEC3','count':len(points),
                           'min':bounds[0],'max':bounds[1]}],
               buffers=[{'byteLength':len(payload)}], bufferViews=[{'buffer':0,'byteLength':len(payload)}])
    if samples:
        levels=[sample['rssi_dbm'] for sample in samples]
        low,high=min(levels),max(levels)
        xyz=np.array([sample['position_m'] for sample in samples],dtype='<f4')
        colors=np.array([colorsys.hls_to_rgb(((level-low)/(high-low) if high>low else .5)/3,.45,1.)
                         for level in levels],dtype='<f4')
        for values in (xyz,colors):
            view=len(doc['bufferViews'])
            blob=values.tobytes()
            doc['bufferViews'].append(dict(buffer=0,byteOffset=len(payload),byteLength=len(blob)))
            desc=dict(bufferView=view,componentType=5126,type='VEC3',count=len(values))
            if values is xyz:desc.update(min=values.min(axis=0).tolist(),max=values.max(axis=0).tolist())
            doc['accessors'].append(desc)
            payload+=blob
        doc['buffers'][0]['byteLength']=len(payload)
        doc['nodes'].append(dict(mesh=1,name='Go2_WiFi',extras=dict(samples=samples)))
        doc['scenes'][0]['nodes'].append(1)
        doc['meshes'].append({'primitives':[{'attributes':{'POSITION':1,'COLOR_0':2},'mode':0}]})
    header = json.dumps(doc,separators=(',',':')).encode()
    header += b' ' * (-len(header)%4)
    with path.open('wb') as out:
        out.write(struct.pack('<4sIIII',b'glTF',2,28+len(header)+len(payload),len(header),0x4e4f534a))
        out.write(header)
        out.write(struct.pack('<II',len(payload),0x004e4942))
        out.write(payload)
    return bounds


def prepare_go2(source, root, names=None, model=None):
    root.mkdir(exist_ok=True, parents=True)
    if names is None:
        with source.open('rb') as stream:
            return build(stream, root, None, {}, '', model)
    manifests = [name for name in names if PurePosixPath(name).name=='samples.jsonl']
    if len(manifests)!=1:
        raise ValueError('Go2 ZIP 须包含一份 samples.jsonl。')
    prefix = manifests[0][:-len('samples.jsonl')]
    photos = {}
    for name in names:
        if name.startswith(prefix) and name.lower().endswith(('.jpeg','.jpg')):
            base=PurePosixPath(name).name
            photos[base] = name if base not in photos else None
    with zipfile.ZipFile(source) as archive, archive.open(manifests[0]) as stream:
        return build(stream,root,archive,photos,prefix,model)


def build(stream, root, archive, photos, prefix, model):
    cells=set()
    samples=[]
    frames=[]
    for number,line in enumerate(stream,1):
        if not line.strip():continue
        try:
            record=json.loads(line)
            data=record['telemetry']
        except (KeyError,ValueError,TypeError) as exc:
            raise ValueError(f'samples.jsonl 第 {number} 行无效') from exc
        cloud=data.get('cloud') or {}
        issues=record.get('issues') or {}
        if cloud.get('frame')=='odom':
            for p in cloud.get('obs') or []:
                if len(p)==3 and all(map(finite,p)):cells.add(tuple(p))
            floor=cloud.get('floor_z')
            if finite(floor):
                for p in cloud.get('flat') or []:
                    if len(p)==2 and all(map(finite,p)):cells.add((*p,floor))
        odom=data.get('odom') or {}
        position=odom.get('pos') or []
        if odom.get('frame')!='odom' or len(position)!=3 or not all(map(finite,position)) or issues.get('odom'):continue
        xyz=room_position(position)
        wifi=data.get('wifi') or {}
        if finite(wifi.get('rssi_dbm')) and not issues.get('wifi'):
            samples.append(dict(position_m=xyz,photo=record.get('photo'),ssid=wifi.get('ssid'),
                                bssid=wifi.get('bssid'),rssi_dbm=wifi['rssi_dbm'],time=wifi.get('sensor_unix_s'),
                                sample_time=record.get('scheduled_unix_s'),wifi_age_s=(record.get('age_s') or {}).get('wifi')))
        photo=record.get('photo')
        if not archive or not isinstance(photo,str) or not finite(odom.get('yaw')):continue
        candidate=prefix+photo
        if candidate not in archive.NameToInfo:
            candidate=photos.get(photo)
        if not candidate or not candidate.lower().endswith(('.jpg','.jpeg')):continue
        path=root/f'photo-{number:06d}.jpg'
        try:
            with archive.open(candidate) as file, Image.open(file) as image:
                w,h=image.size
                image.convert('RGB').save(path,quality=95)
        except (ValueError,OSError):continue
        # Nominal level, forward-facing camera at the body origin. No camera
        # calibration or measured mount transform is supplied by this recorder.
        c,s=math.cos(odom['yaw']),math.sin(odom['yaw'])
        T=[[s,0,c,xyz[0]],[0,-1,0,xyz[1]],[c,0,-s,xyz[2]],[0,0,0,1]]
        f=w/2
        frames.append(dict(image=path.name,camera_to_world=T,intrinsics=dict(width=w,height=h,fx=f,fy=f,cx=(w-1)/2,cy=(h-1)/2)))
    if not cells and not model:raise ValueError('录制中没有 odom 坐标系下的有效激光点云。')
    if model:
        import shutil
        shutil.copyfile(model,root/'room.glb')
        bounds=None
    else:
        bounds=write_cloud(root/'room.glb',cells,[])
    manifest=dict(bounds=bounds,samples=samples,points=len(cells),reference_photos=len(frames))
    (root/'go2_room.json').write_text(json.dumps(manifest,allow_nan=False),encoding='utf-8')
    if len(frames)>=4:
        (root/'references.json').write_text(json.dumps(dict(format='posed-images-v1',frames=frames)),encoding='utf-8')


def heat_model(source, target, samples):
    """Add an interpolated horizontal RSSI surface to an aligned binary glTF."""
    if not samples:return source
    if target.is_file():return target
    from scipy.spatial import cKDTree
    raw=source.read_bytes()
    length=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+length])
    binary=bytearray(raw[28+length:])
    nodes=doc['nodes']
    scene=doc['scenes'][doc.get('scene',0)]
    scene['nodes']=[i for i in scene['nodes'] if nodes[i].get('name')!='Go2_WiFi']
    pos=np.array([s['position_m'] for s in samples])
    levels=np.array([s['rssi_dbm'] for s in samples])
    # 10 cm grid, compact 1.5 m support. Distant unmeasured areas stay empty.
    step=.1
    radius=1.5
    grid=set()
    offset=np.arange(-15,16)
    for x,z in np.unique(np.rint(pos[:,[0,2]]/step).astype(int),axis=0):
        grid.update((x+i,z+j) for i in offset for j in offset if i*i+j*j<=225)
    coords=np.array(sorted(grid))
    dist,indices=cKDTree(pos[:,[0,2]]).query(coords*step,k=list(range(1,min(12,len(pos))+1)))
    weights=np.maximum(0,1-dist/radius)**2/np.maximum(.025,dist)**2
    valid=weights.sum(axis=1)>0
    coords=coords[valid];weights=weights[valid];indices=indices[valid]
    weights/=weights.sum(axis=1)[:,None]
    values=(levels[indices]*weights).sum(axis=1)
    heights=(pos[indices,1]*weights).sum(axis=1)
    xyz=np.column_stack((coords[:,0]*step,heights,coords[:,1]*step)).astype('<f4')
    span=np.ptp(levels)
    colors=np.array([colorsys.hls_to_rgb((np.clip((v-levels.min())/span,0,1) if span else .5)/3,.45,1) for v in values],dtype='<f4')
    ids={tuple(point):i for i,point in enumerate(coords)}
    faces=[]
    for (x,z),a in ids.items():
        b=ids.get((x+1,z));c=ids.get((x,z+1));d=ids.get((x+1,z+1))
        if None not in (b,c,d):faces.extend((a,c,b,b,c,d))
    def attribute(array,component,kind):
        binary.extend(bytes(-len(binary)%4))
        view=len(doc['bufferViews'])
        doc['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=array.nbytes))
        binary.extend(array.tobytes())
        item=dict(bufferView=view,componentType=component,count=len(array),type=kind)
        if array is xyz:item.update(min=xyz.min(0).tolist(),max=xyz.max(0).tolist())
        doc['accessors'].append(item)
        return len(doc['accessors'])-1
    attrs=dict(POSITION=attribute(xyz,5126,'VEC3'),COLOR_0=attribute(colors,5126,'VEC3'))
    tri=attribute(np.array(faces,dtype='<u4'),5125,'SCALAR')
    materials=doc.setdefault('materials',[])
    material=len(materials)
    materials.append(dict(doubleSided=True,alphaMode='BLEND',pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,.72],metallicFactor=0)))
    scene['nodes'].append(len(nodes))
    nodes.append(dict(name='Go2_Heatmap',mesh=len(doc['meshes']),extras=dict(samples=samples)))
    doc['meshes'].append(dict(primitives=[dict(attributes=attrs,indices=tri,material=material,mode=4)]))
    doc['buffers'][0]['byteLength']=len(binary)
    header=json.dumps(doc,separators=(',',':')).encode()
    header+=b' '*(-len(header)%4)
    temp=target.with_suffix('.tmp')
    with temp.open('wb') as out:
        out.write(struct.pack('<4sIIII',b'glTF',2,28+len(header)+len(binary),len(header),0x4e4f534a))
        out.write(header);out.write(struct.pack('<II',len(binary),0x004e4942));out.write(binary)
    temp.replace(target)
    return target
