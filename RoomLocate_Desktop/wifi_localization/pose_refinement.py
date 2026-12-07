"""Refine a verified query pose against known TRAINING camera observations.

The 2D epipolar objective avoids treating noisy triangulated depths as exact.
It consumes matched pixels and fixed training poses, never query ground truth.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def refine_pose(T, xy, reference_xy, qids, groups, frames, K):
    if len(xy)<30:return T,dict(accepted=False,reason='too_few_observations')
    centers=np.array([frame.T_world_cv[:3,3] for frame in frames])
    rotations=np.array([frame.T_world_cv[:3,:3] for frame in frames])
    refK=np.array([frame.K for frame in frames])
    qray=np.column_stack([xy,np.ones(len(xy))])@np.linalg.inv(K).T
    rray=np.einsum('nij,nj->ni',np.linalg.inv(refK[groups]),np.column_stack([reference_xy,np.ones(len(xy))]))
    base_rotation=T[:3,:3];base_center=T[:3,3]
    def residual(value,indices):
        R=Rotation.from_rotvec(value[:3]).as_matrix()@base_rotation
        center=base_center+value[3:]
        relative_R=np.einsum('ij,njk->nik',R.T,rotations[groups[indices]])
        translation=(centers[groups[indices]]-center)@R
        translation/=np.maximum(np.linalg.norm(translation,axis=1,keepdims=True),1e-6)
        transformed=np.einsum('nij,nj->ni',relative_R,rray[indices])
        lineq=np.cross(translation,transformed)
        liner=np.einsum('nji,nj->ni',relative_R,np.cross(qray[indices],translation))
        # Sampson distance in pixels, independently normalized per camera pair.
        scale=np.sqrt((lineq[:,:2]**2).sum(1)+(liner[:,:2]**2).sum(1))
        return (lineq*qray[indices]).sum(1)/np.maximum(scale,1e-8)*np.sqrt(K[0,0]*K[1,1])
    all_indices=np.arange(len(xy));initial=np.abs(residual(np.zeros(6),all_indices))
    distance=np.linalg.norm(centers[groups]-base_center,axis=1)
    eligible=(initial<2.)&(distance>.06)
    indices=np.flatnonzero(eligible)
    if len(indices)<30 or len(np.unique(qids[indices]))<20 or len(np.unique(groups[indices]))<3:
        return T,dict(accepted=False,reason='insufficient_independent_views')
    selected_centers=centers[np.unique(groups[indices])]
    if np.max(np.linalg.norm(selected_centers-selected_centers.mean(0),axis=1))<.08:
        return T,dict(accepted=False,reason='weak_training_baseline')
    # Split by query feature so duplicate observations cannot cross validation.
    validation=indices[qids[indices]%4==0];fit=indices[qids[indices]%4!=0]
    if min(len(validation),len(fit))<12:return T,dict(accepted=False,reason='too_few_validation_observations')
    _,inverse,counts=np.unique(qids[fit],return_inverse=True,return_counts=True)
    weights=1/np.sqrt(counts[inverse])
    optimized=least_squares(lambda value:residual(value,fit)*weights,np.zeros(6),loss='soft_l1',f_scale=.7,
        bounds=([- .12]*3+[-.25]*3,[.12]*3+[.25]*3),max_nfev=40,diff_step=1e-5)
    before=float(np.median(np.abs(residual(np.zeros(6),validation))))
    after=float(np.median(np.abs(residual(optimized.x,validation))))
    singular=np.linalg.svd(optimized.jac,compute_uv=False)
    constrained=bool(len(singular)==6 and singular[-1]>5 and singular[0]/singular[-1]<1e5)
    accepted=bool(constrained and np.isfinite(optimized.x).all() and after<before*.9 and after<1.2
        and np.linalg.norm(optimized.x[:3])<np.radians(5) and np.linalg.norm(optimized.x[3:])<.25)
    info=dict(accepted=accepted,validation_before_px=before,validation_after_px=after,
        observations=len(indices),reference_views=len(np.unique(groups[indices])),well_constrained=constrained)
    if not accepted:return T,info
    result=T.copy();result[:3,:3]=Rotation.from_rotvec(optimized.x[:3]).as_matrix()@base_rotation
    result[:3,3]=base_center+optimized.x[3:]
    return result,info
