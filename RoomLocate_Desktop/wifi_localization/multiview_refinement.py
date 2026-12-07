"""Robust multi-view reprojection refinement with known TRAINING cameras only."""
import numpy as np


def refine_points(xyz,frames,observations,visible,iterations=7):
    """Vectorized small 3x3 Gauss-Newton systems, one independent system per point."""
    points=np.asarray(xyz,np.float64).copy();visible=np.asarray(visible,bool).copy()
    errors=np.full(visible.shape,np.inf)
    for iteration in range(iterations):
        H=np.zeros((len(points),3,3));g=np.zeros((len(points),3))
        for j,frame in enumerate(frames):
            R=frame.T_world_cv[:3,:3].T
            pc=(points-frame.T_world_cv[:3,3])@R.T
            z=np.maximum(pc[:,2],1e-6);fx,fy=frame.K[0,0],frame.K[1,1]
            uv=pc[:,:2]/z[:,None]*[fx,fy]+[frame.K[0,2],frame.K[1,2]]
            residual=uv-observations[:,j];error=np.linalg.norm(residual,axis=1);errors[:,j]=error
            use=visible[:,j]&(pc[:,2]>.1)&np.isfinite(error)
            weight=np.where(use,np.minimum(1.,1.2/np.maximum(error,1e-6)),0.)
            if iteration>=2:weight[error>4.]=0.
            J=np.zeros((len(points),2,3));J[:,0,0]=fx/z;J[:,1,1]=fy/z
            J[:,0,2]=-fx*pc[:,0]/z**2;J[:,1,2]=-fy*pc[:,1]/z**2
            J=J@R
            H+=np.einsum('nki,nkj,n->nij',J,J,weight)
            g+=np.einsum('nki,nk,n->ni',J,residual,weight)
        H+=np.eye(3)[None]*1e-5
        try:step=np.linalg.solve(H,-g[:,:,None])[:,:,0]
        except np.linalg.LinAlgError:break
        # One outlying triangulation must not produce an unbounded update.
        norm=np.linalg.norm(step,axis=1);step*=np.minimum(1.,.2/np.maximum(norm,1e-12))[:,None]
        points+=step
        if np.max(norm,initial=0)<1e-5:break
    # Recompute residuals at the final positions for acceptance and diagnostics.
    for j,frame in enumerate(frames):
        pc=(points-frame.T_world_cv[:3,3])@frame.T_world_cv[:3,:3]
        z=np.maximum(pc[:,2],1e-6)
        uv=pc[:,:2]/z[:,None]*[frame.K[0,0],frame.K[1,1]]+[frame.K[0,2],frame.K[1,2]]
        errors[:,j]=np.linalg.norm(uv-observations[:,j],axis=1)
        errors[pc[:,2]<=.15,j]=np.inf
    support=visible&(errors<=2.)
    safe=np.where(support,errors,np.nan)
    empty=~support.any(axis=1)
    safe[empty,0]=0.
    med=np.nanmedian(safe,axis=1)
    med[empty]=np.inf
    return points.astype(np.float32),support.sum(axis=1).astype(np.uint8),np.nan_to_num(med,nan=np.inf,posinf=np.inf,neginf=np.inf).astype(np.float32)
