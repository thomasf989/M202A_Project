"""Optional query-depth constraints after a verified visual PnP result.

No ground-truth pose, query-to-map insertion or unconstrained depth ICP is used.
Contradictory/unsupported depth retains the RGB estimate with a diagnostic.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .localization import pose_dict


def training_view_error(T,constraints):
    """Independent image-ray agreement; no triangulated point/depth residual."""
    xy,reference_xy,groups,frames,K=constraints
    rotations=np.array([f.T_world_cv[:3,:3] for f in frames])
    centers=np.array([f.T_world_cv[:3,3] for f in frames])
    refK=np.array([f.K for f in frames]);R=T[:3,:3];center=T[:3,3]
    query_ray=np.column_stack([xy,np.ones(len(xy))])@np.linalg.inv(K).T
    reference_ray=np.einsum('nij,nj->ni',np.linalg.inv(refK[groups]),np.column_stack([reference_xy,np.ones(len(xy))]))
    relative=np.einsum('ij,njk->nik',R.T,rotations[groups]);translation=(centers[groups]-center)@R
    distance=np.linalg.norm(translation,axis=1);translation/=np.maximum(distance[:,None],1e-8)
    lineq=np.cross(translation,np.einsum('nij,nj->ni',relative,reference_ray))
    liner=np.einsum('nji,nj->ni',relative,np.cross(query_ray,translation))
    scale=np.sqrt((lineq[:,:2]**2).sum(1)+(liner[:,:2]**2).sum(1))
    error=np.abs((lineq*query_ray).sum(1))/np.maximum(scale,1e-8)*np.sqrt(K[0,0]*K[1,1])
    return error,distance>.06


def apply_query_depth(result,depth,training_constraints=None):
    info=dict(provided=depth is not None,used=False)
    result['query_depth']=info
    if depth is None:info['reason']='not_provided';return result
    info.update(depth.info())
    if not result.get('success'):info['reason']='no_verified_visual_pose';return result
    xy=np.asarray(result.get('inlier_query_pixels',[]),float).reshape(-1,2)
    xyz=np.asarray(result.get('inlier_world_points',[]),float).reshape(-1,3)
    if len(xy)<24 or len(xy)!=len(xyz):info['reason']='too_few_visual_inliers';return result
    z,valid=depth.sample(xy)
    T=np.asarray(result['pose']['T_world_camera_cv'],float);K=np.asarray(result['query_intrinsics'],float)
    before_pc=(xyz-T[:3,3])@T[:3,:3]
    tolerance=np.maximum(.12,.06*z)
    consistent=valid&(np.abs(before_pc[:,2]-z)<=tolerance)
    info.update(valid_samples=int(valid.sum()),consistent_samples=int(consistent.sum()))
    if valid.sum()<24 or consistent.sum()<24:info['reason']='too_few_consistent_depth_samples';return result
    if consistent.sum()/valid.sum()<.65:info['reason']='depth_disagrees_with_visual_geometry';return result
    indices=np.flatnonzero(consistent)
    fit=indices[np.arange(len(indices))%4!=0];validation=indices[np.arange(len(indices))%4==0]
    if min(len(fit),len(validation))<6:info['reason']='too_few_validation_samples';return result
    def projected(value,selected):
        R=Rotation.from_rotvec(value[:3]).as_matrix()@T[:3,:3]
        pc=(xyz[selected]-(T[:3,3]+value[3:]))@R
        uv=pc[:,:2]/np.maximum(pc[:,2:3],1e-8)*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
        return pc,uv
    def residual(value):
        pc,uv=projected(value,fit)
        return np.r_[((uv-xy[fit])/2.).ravel(),.5*(pc[:,2]-z[fit])/np.maximum(.03,.015*z[fit])]
    optimized=least_squares(residual,np.zeros(6),loss='soft_l1',f_scale=1.,max_nfev=45,
        bounds=([-np.deg2rad(3)]*3+[-.15]*3,[np.deg2rad(3)]*3+[.15]*3))
    initial=np.zeros(6)
    old_pc,old_uv=projected(initial,validation);new_pc,new_uv=projected(optimized.x,validation)
    old_depth=float(np.median(np.abs(old_pc[:,2]-z[validation])))
    new_depth=float(np.median(np.abs(new_pc[:,2]-z[validation])))
    all_pc,all_uv=projected(optimized.x,np.arange(len(xy)))
    old_error=np.linalg.norm(projected(initial,np.arange(len(xy)))[1]-xy,axis=1)
    error=np.linalg.norm(all_uv-xy,axis=1)
    keep=(all_pc[:,2]>.15)&np.isfinite(error)&(error<4.)
    cells=len(np.unique(np.floor(xy[keep]/[depth.rgb_size[0]/4,depth.rgb_size[1]/4]).astype(int),axis=0))
    accepted=bool(optimized.success and np.isfinite(optimized.x).all() and
        new_depth<old_depth*.95 and old_depth-new_depth>.001 and
        keep.sum()>=max(24,.9*len(xy)) and cells>=4 and
        np.median(error)<=max(np.median(old_error)+.35,1.25*np.median(old_error)) and
        np.linalg.norm(optimized.x[:3])<np.deg2rad(3) and np.linalg.norm(optimized.x[3:])<.15)
    updated=T.copy();updated[:3,:3]=Rotation.from_rotvec(optimized.x[:3]).as_matrix()@T[:3,:3]
    updated[:3,3]+=optimized.x[3:]
    if training_constraints is not None:
        original,eligible=training_view_error(T,training_constraints)
        revised,_=training_view_error(updated,training_constraints)
        eligible&=np.isfinite(original)&np.isfinite(revised)&(original<2.)
        enough=np.count_nonzero(eligible)>=24
        old_image=float(np.median(original[eligible])) if enough else None
        new_image=float(np.median(revised[eligible])) if enough else None
        safe=bool(enough and new_image<=max(old_image*1.05,old_image+.03))
        info.update(training_views_validated=safe,training_error_before_px=old_image,training_error_after_px=new_image)
        accepted&=safe
    info.update(used=True,refinement_accepted=accepted,validation_depth_before_m=old_depth,
        validation_depth_after_m=new_depth,reason='refined' if accepted else 'verified_no_safe_improvement')
    if accepted:
        result.update(pose=pose_dict(updated),inliers=int(keep.sum()),occupied_grid_cells=cells,
            inlier_query_pixels=xy[keep].tolist(),inlier_world_points=xyz[keep].tolist(),
            median_reprojection_px=float(np.median(error[keep])),p90_reprojection_px=float(np.percentile(error[keep],90)))
        if 'inlier_ratio' in result:result['inlier_ratio']*=float(keep.sum()/len(keep))
    return result
