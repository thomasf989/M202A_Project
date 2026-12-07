"""Training-photo texture atlas. Source mesh coordinates and localization stay unchanged."""
import hashlib
import math
from pathlib import Path
import numpy as np
from PIL import Image
import trimesh
from .polycam import read_json,write_json,sha256,rgb_image
from .visualization import load_mesh

TEXTURE_VERSION='training-texture-v3'


def select_views(capture,ids,maximum=64):
    """Spread the finite view budget over camera positions AND viewing directions."""
    ids=list(ids)
    if len(ids)<=maximum:return ids
    frames=[capture.frames[id] for id in ids]
    centers=np.array([f.T_world_cv[:3,3] for f in frames])
    forwards=np.array([f.T_world_cv[:3,2] for f in frames])
    chosen=[len(ids)//2];distance=np.full(len(ids),np.inf)
    for _ in range(maximum-1):
        k=chosen[-1]
        metric=np.linalg.norm(centers-centers[k],axis=1)+.5*(1-np.clip(forwards@forwards[k],-1,1))
        distance=np.minimum(distance,metric);distance[chosen]=-1
        chosen.append(int(np.argmax(distance)))
    return [ids[i] for i in sorted(chosen)]


def texture_mesh(mesh,capture,ids,progress=None):
    from .raster import mesh_depth
    views=select_views(capture,ids)
    if not views:return None,dict(reference_views=0,textured_faces=0,coverage_fraction=0.)
    first=capture.frames[views[0]]
    width,height=int(first.width),int(first.height)
    # Full-resolution RGB tiles, with a small gutter to prevent atlas bleeding.
    gutter=4;tile_w=width+2*gutter;tile_h=height+2*gutter
    columns=math.ceil(math.sqrt(len(views)+1));rows=math.ceil((len(views)+1)/columns)
    atlas=Image.new('RGB',(columns*tile_w,rows*tile_h),(180,188,194))
    faces=np.asarray(mesh.faces);vertices=np.asarray(mesh.vertices)
    centers=vertices[faces].mean(axis=1);normals=np.asarray(mesh.face_normals)
    best=np.zeros(len(faces));chosen_uv=np.zeros((len(faces),3,2),np.float32)
    selected=np.full(len(faces),-1,int)
    for slot,id in enumerate(views):
        frame=capture.frames[id]
        image=rgb_image(frame.image)
        if image.shape[:2]!=(height,width):raise ValueError('参考照片尺寸与纹理相机参数不一致。')
        # Replicated edge pixels protect texture filtering at image-tile seams.
        padded=np.pad(image,((gutter,gutter),(gutter,gutter),(0,0)),mode='edge')
        tx=(slot%columns)*tile_w;ty=(slot//columns)*tile_h
        atlas.paste(Image.fromarray(padded),(tx,ty))
        depth=mesh_depth(mesh,frame.T_world_cv,frame.K,width,height)
        pc=(vertices-frame.T_world_cv[:3,3])@frame.T_world_cv[:3,:3]
        z=pc[:,2]
        uv=pc[:,:2]/np.maximum(z[:,None],1e-9)*[frame.K[0,0],frame.K[1,1]]+[frame.K[0,2],frame.K[1,2]]
        inside=(z>.15)&(z<10)&(uv[:,0]>=1)&(uv[:,0]<width-2)&(uv[:,1]>=1)&(uv[:,1]<height-2)
        candidate=np.flatnonzero(np.all(inside[faces],axis=1))
        if len(candidate):
            cpc=(centers[candidate]-frame.T_world_cv[:3,3])@frame.T_world_cv[:3,:3]
            cuv=cpc[:,:2]/cpc[:,2,None]*[frame.K[0,0],frame.K[1,1]]+[frame.K[0,2],frame.K[1,2]]
            ij=np.rint(cuv).astype(int)
            visible=np.abs(depth[ij[:,1],ij[:,0]]-cpc[:,2])<np.maximum(.02,.008*cpc[:,2])
            # Check triangle vertices too, so foreground colors do not leak onto
            # a surface behind it. The original Kinect depth PNG is never used.
            vu=np.rint(uv[faces[candidate]]).astype(int)
            dz=depth[vu[:,:,1],vu[:,:,0]]
            visible &= np.all(np.abs(dz-z[faces[candidate]])<np.maximum(.025,.012*z[faces[candidate]]),axis=1)
            rays=frame.T_world_cv[:3,3]-centers[candidate]
            cosine=np.abs(np.sum(normals[candidate]*rays,axis=1))/np.maximum(np.linalg.norm(rays,axis=1),1e-9)
            edge=np.minimum.reduce([cuv[:,0]/width,1-cuv[:,0]/width,cuv[:,1]/height,1-cuv[:,1]/height])
            score=cosine*frame.K[0,0]/cpc[:,2]*np.clip(edge*6,.25,1)
            use=visible&(cosine>.18)&(score>best[candidate])
            update=candidate[use];best[update]=score[use];selected[update]=slot
            tex=uv[faces[update]].copy()
            tex[:,:,0]=(tex[:,:,0]+tx+gutter+.5)/atlas.width
            # Trimesh UV convention is bottom-left. Its GLB exporter flips V.
            tex[:,:,1]=1-(tex[:,:,1]+ty+gutter+.5)/atlas.height
            chosen_uv[update]=tex
        if progress:progress(slot+1,len(views))
    covered=selected>=0
    info=dict(reference_views=len(views),textured_faces=int(covered.sum()),face_count=len(faces),
        coverage_fraction=float(covered.mean()),texture_size=[atlas.width,atlas.height],source_resolution=[width,height])
    if not covered.any():return None,info
    # An unused gray atlas tile represents surfaces unseen by training cameras.
    gray_slot=len(views);u=((gray_slot%columns)*tile_w+tile_w/2)/atlas.width
    v=1-((gray_slot//columns)*tile_h+tile_h/2)/atlas.height
    chosen_uv[~covered]=[u,v]
    material=trimesh.visual.material.PBRMaterial(name='TrainingPhotoAtlas',baseColorTexture=atlas,
        baseColorFactor=[255,255,255,255],metallicFactor=0.,roughnessFactor=1.,doubleSided=True)
    # Share vertices within each source view while preserving UV seams between
    # views. This keeps full geometry detail without tripling every triangle.
    keys=np.column_stack([faces.ravel(),np.repeat(selected,3)])
    unique,first,inverse=np.unique(keys,axis=0,return_index=True,return_inverse=True)
    visual=trimesh.visual.TextureVisuals(uv=chosen_uv.reshape(-1,2)[first],material=material)
    result=trimesh.Trimesh(vertices=vertices[unique[:,0]],faces=inverse.reshape(-1,3),
        vertex_normals=np.asarray(mesh.vertex_normals)[unique[:,0]],visual=visual,process=False)
    info['display_vertices']=len(unique)
    return result,info


def textured_display_model(capture,reference_ids,output,progress=None):
    ids=list(reference_ids)
    key=hashlib.sha256((TEXTURE_VERSION+sha256(capture.glb)).encode())
    for id in ids:
        f=capture.frames[id]
        key.update(sha256(f.image).encode());key.update(f.T_world_cv.tobytes());key.update(f.K.tobytes())
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    path=output/('display-texture-'+key.hexdigest()[:16]+'.glb');meta=path.with_suffix('.json')
    if path.is_file() and meta.is_file():return path,read_json(meta)
    # Preserve existing true texture maps; re-project low-resolution vertex colors.
    original=trimesh.load_scene(capture.glb)
    if any(getattr(getattr(g.visual,'material',None),'baseColorTexture',None) is not None for g in original.geometry.values()):
        return capture.glb,dict(source='original-texture',coverage_fraction=None)
    mesh=load_mesh(capture.glb)
    textured,info=texture_mesh(mesh,capture,ids,progress)
    info.update(source='training-photo-texture',version=TEXTURE_VERSION)
    if textured is None:
        info['warning']='训练照片没有覆盖到可着色表面，请检查 GLB 与参考位姿的坐标和尺度。'
        return capture.glb,info
    temporary=path.with_suffix('.tmp.glb');textured.export(temporary);temporary.replace(path)
    write_json(meta,info)
    return path,info
