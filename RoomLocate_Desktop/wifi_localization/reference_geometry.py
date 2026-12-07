"""Reference-only multi-view geometry, independent of the display GLB.

No query image, test pose, sensor-depth registration guess, or retrieved
camera center is used to manufacture a localization result.
"""
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
from .features import match
from .polycam import rgb_image

GEOMETRY_VERSION = 'reference-verified-multiview-depth-v5'


def triangulate(a, b, xya, xyb, min_angle_deg=1.5, reprojection_px=2.):
    """Intersect calibrated rays and reject weak/behind-camera geometry."""
    xya = np.asarray(xya, np.float64).reshape(-1, 2)
    xyb = np.asarray(xyb, np.float64).reshape(-1, 2)
    if len(xya) != len(xyb):
        raise ValueError('Mismatched reference observations')
    if not len(xya):
        return np.empty((0, 3), np.float32), np.zeros(0, bool), np.empty(0)
    ca, cb = a.T_world_cv[:3, 3], b.T_world_cv[:3, 3]
    ra = np.column_stack([xya, np.ones(len(xya))]) @ np.linalg.inv(a.K).T @ a.T_world_cv[:3, :3].T
    rb = np.column_stack([xyb, np.ones(len(xyb))]) @ np.linalg.inv(b.K).T @ b.T_world_cv[:3, :3].T
    ra /= np.linalg.norm(ra, axis=1, keepdims=True)
    rb /= np.linalg.norm(rb, axis=1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip(np.sum(ra * rb, axis=1), -1, 1)))
    Pa = a.K @ np.linalg.inv(a.T_world_cv)[:3]
    Pb = b.K @ np.linalg.inv(b.T_world_cv)[:3]
    homogeneous = cv2.triangulatePoints(Pa, Pb, xya.T.copy(), xyb.T.copy()).T
    w = homogeneous[:, 3]
    valid = np.isfinite(homogeneous).all(1) & (np.abs(w) > 1e-10)
    xyz = homogeneous[:, :3] / np.where(valid, w, 1)[:, None]
    valid &= np.linalg.norm(cb - ca) >= .015
    valid &= (angles >= min_angle_deg) & (angles < 75)
    for frame, xy in [(a, xya), (b, xyb)]:
        pc = (xyz - frame.T_world_cv[:3, 3]) @ frame.T_world_cv[:3, :3]
        projected = pc @ frame.K.T
        uv = projected[:, :2] / np.maximum(projected[:, 2:3], 1e-10)
        valid &= (pc[:, 2] > .15) & (pc[:, 2] < 10.)
        valid &= np.linalg.norm(uv - xy, axis=1) <= reprojection_px
    return xyz.astype(np.float32), valid, angles


def build_reference_geometry(capture, references, folder, vectors, progress=None, pair_matcher=None, audit_model=True, depth_provider=None):
    """Use only selected training frames; keep feature memory bounded by LRU."""
    folder = Path(folder)
    cache = OrderedDict()
    def features(index):
        if index in cache:
            cache.move_to_end(index)
        else:
            with np.load(folder / 'features' / f'{references[index]}.npz', allow_pickle=False) as data:
                cache[index] = {k: data[k] for k in data.files}
            if len(cache) > 12:
                cache.popitem(last=False)
        return cache[index]

    frames = [capture.frames[id] for id in references]
    centers = np.array([f.T_world_cv[:3, 3] for f in frames])
    forwards = np.array([f.T_world_cv[:3, 2] for f in frames])
    # Process each anchor in bounded memory, including cameras that selected
    # it as a neighbor. This preserves reciprocal training observations.
    neighbor_sets=[set() for _ in frames]
    tested=set()
    for i in range(len(frames)):
        distances=np.linalg.norm(centers-centers[i],axis=1)
        eligible=np.flatnonzero((distances>=.025)&(distances<=2.)&(forwards@forwards[i]>.55))
        nearby=sorted(eligible,key=lambda j:abs(distances[j]-.16))[:4]
        visual=sorted(eligible,key=lambda j:-float(vectors[i]@vectors[j]))[:4]
        for j in dict.fromkeys(nearby+visual):
            j=int(j);neighbor_sets[i].add(j);neighbor_sets[j].add(i);tested.add((min(i,j),max(i,j)))
    counts=[];triangulated_counts=[];mesh_errors=[];point_chunks=[];color_chunks=[];mesh_failure=None;depth_rows=[]
    pair_cache={}
    from .multiview_refinement import refine_points
    for i,frame in enumerate(frames):
        neighbors=sorted(neighbor_sets[i])
        data=features(i);n=len(data['xy']);m=len(neighbors)
        candidates=np.zeros((n,m,3),np.float32);angles=np.zeros((n,m),np.float32)
        observed=np.zeros((n,m+1,2),np.float64);observed[:,0]=data['xy']
        valid_obs=np.zeros((n,m+1),bool);valid_obs[:,0]=True
        all_observed=observed.copy();all_visible=valid_obs.copy()
        for slot,j in enumerate(neighbors):
            j=int(j)
            other=features(j)
            cv2.setRNGSeed(42+min(i,j)*1009+max(i,j))
            if pair_matcher is None:
                pairs,_=match(data['desc'],other['desc'],.8,checks=128)
            else:
                key=(min(i,j),max(i,j))
                if key not in pair_cache:
                    pair_cache[key]=pair_matcher(features(key[0]),features(key[1]))
                pairs=pair_cache[key] if i<j else pair_cache[key][:,::-1]
            if len(pairs)<8:continue
            all_observed[pairs[:,0],slot+1]=other['xy'][pairs[:,1]]
            all_visible[pairs[:,0],slot+1]=True
            xyz_pair,good,parallax=triangulate(frame,frames[j],data['xy'][pairs[:,0]],other['xy'][pairs[:,1]])
            q=pairs[good,0];r=pairs[good,1]
            candidates[q,slot]=xyz_pair[good];angles[q,slot]=parallax[good]
            observed[q,slot+1]=other['xy'][r];valid_obs[q,slot+1]=True
        selected=np.flatnonzero(valid_obs[:,1:].any(axis=1))
        xyz=np.zeros((n,3),np.float32);valid=np.zeros(n,bool)
        support_count=np.zeros(n,np.uint8);reprojection=np.full(n,np.inf,np.float32)
        if len(selected):
            strongest=np.argmax(angles[selected],axis=1);best=candidates[selected,strongest]
            strong=(angles[selected]>=angles[selected].max(axis=1,keepdims=True)*.6)&valid_obs[selected,1:]
            disagreement=np.linalg.norm(candidates[selected]-best[:,None],axis=2)
            consistent=np.all(~strong|(disagreement<=.12),axis=1)
            # Contradictory strong triangulations are rejected, rather than
            # discarding inconvenient observations and retaining their point.
            initial=np.nanmedian(np.where(strong[:,:,None],candidates[selected],np.nan),axis=1)
            mask=np.column_stack([np.ones(len(selected),bool),strong])
            refined,support,errors=refine_points(initial,[frame]+[frames[int(j)] for j in neighbors],observed[selected],mask)
            # Two-view points retain their robust triangulation. Multi-view
            # refinement may adjust a point only modestly and with low error.
            use_refinement=(support>=3)&(errors<.75)&(np.linalg.norm(refined-initial,axis=1)<.03)
            refined=np.where(use_refinement[:,None],refined,initial)
            depth=((refined-frame.T_world_cv[:3,3])@frame.T_world_cv[:3,:3])[:,2]
            okay=consistent&(support>=2)&(errors<=1.5)&np.isfinite(refined).all(axis=1)&(depth>.15)&(depth<10)
            xyz[selected]=refined;valid[selected]=okay
            support_count[selected]=support;reprojection[selected]=errors
        triangulated_counts.append(int(valid.sum()))
        depth_used=np.zeros(n,bool)
        if depth_provider is not None:
            depth,reason=depth_provider(capture,frame)
            if depth is not None:
                from .sensor_depth import fuse_reference_depth,check_views
                xyz,valid,depth_used,info=fuse_reference_depth(frame,[frame]+[frames[j] for j in neighbors],
                    data['xy'],xyz,valid,all_observed,all_visible,depth)
                ds,de=check_views(xyz,[frame]+[frames[j] for j in neighbors],all_observed,all_visible)
                support_count[depth_used]=ds[depth_used];reprojection[depth_used]=de[depth_used]
                depth_rows.append(dict(id=references[i],available=True,**info))
            else:depth_rows.append(dict(id=references[i],available=False,reason=reason))
        data=dict(data,support=support_count,reprojection_error=reprojection,depth_used=depth_used)
        if progress:progress(i+1,len(frames))
        counts.append(int(valid.sum()))
        # Audit the supplied model against independent TRAINING geometry.
        # This does not use a query pose or fit a transform to test data.
        if audit_model and valid.sum() and len(mesh_errors) < 12:
            chosen = np.flatnonzero(valid)[::max(1, int(valid.sum()) // 80)]
            try:
                model_xyz, model_valid = capture.world_points(frame, data['xy'][chosen])
                error = np.full(len(chosen), np.inf)
                error[model_valid] = np.linalg.norm(model_xyz[model_valid] - xyz[chosen][model_valid], axis=1)
                mesh_errors.append(error)
            except (ValueError, OSError) as exc:
                mesh_failure = str(exc)
        data = dict(data, xyz=xyz, valid=valid)
        np.savez_compressed(folder / 'features' / f'{references[i]}.npz', **data)
        if valid.sum():
            chosen = np.flatnonzero(valid)[::max(1, int(valid.sum()) // 600)]
            rgb = rgb_image(frame.image)
            xy = np.rint(data['xy'][chosen]).astype(int)
            xy = np.clip(xy, [0, 0], [rgb.shape[1] - 1, rgb.shape[0] - 1])
            point_chunks.append(xyz[chosen])
            color_chunks.append(rgb[xy[:, 1], xy[:, 0]])
    cache.clear()
    errors = np.concatenate(mesh_errors) if mesh_errors else np.empty(0)
    mesh_agreement = float(np.mean(errors < .08)) if len(errors) else None
    finite = errors[np.isfinite(errors)]
    points = np.concatenate(point_chunks) if point_chunks else np.empty((0, 3), np.float32)
    colors = np.concatenate(color_chunks) if color_chunks else np.empty((0, 3), np.uint8)
    if len(points):
        # A centimeter voxel removes repeated observations for display/export.
        _, keep = np.unique(np.floor(points / .01).astype(np.int64), axis=0, return_index=True)
        keep = keep[np.linspace(0, len(keep) - 1, min(len(keep), 100000)).astype(int)]
        np.savez_compressed(folder / 'landmarks.npz', xyz=points[keep], colors=colors[keep])
    usable = sum(n >= 12 for n in counts) >= 4 and sum(counts) >= 80
    depth_info=dict(available_references=sum(r['available'] for r in depth_rows),
        used_references=sum(r.get('fused',0)+r.get('added',0)>0 for r in depth_rows),
        fused_features=sum(r.get('fused',0) for r in depth_rows),added_features=sum(r.get('added',0) for r in depth_rows),
        per_reference=depth_rows)
    return dict(version=GEOMETRY_VERSION, mode=('reference_multiview_depth' if depth_info['used_references'] else 'reference_multiview') if usable else 'mesh_fallback',
                triangulated_features=sum(triangulated_counts), mapped_features=sum(counts), depth=depth_info,
                references_with_geometry=sum(n >= 12 for n in counts),
                per_reference=counts, tested_reference_pairs=len(tested),
                mesh_agreement_fraction=mesh_agreement,
                mesh_median_residual_m=float(np.median(finite)) if len(finite) else None,
                mesh_audit_error=mesh_failure,
                mesh_usable=bool(mesh_agreement is not None and mesh_agreement >= .65))
