"""Geometric localization. Query ground truth is never used by this module."""
from dataclasses import dataclass, asdict, replace
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from .features import extract, match, descriptor_index


@dataclass
class Settings:
    top_k: int = 12
    ratio: float = .75
    reprojection_px: float = 4.
    min_inliers: int = 12
    min_inlier_ratio: float = .12
    iterations: int = 5000
    seed: int = 42


def pose_dict(T):
    return dict(T_world_camera_cv=T.tolist(), position_m=T[:3, 3].tolist(),
                quaternion_xyzw=Rotation.from_matrix(T[:3, :3]).as_quat().tolist(),
                forward_world=T[:3, 2].tolist())


def pose_errors(estimated, truth):
    position = float(np.linalg.norm(estimated[:3, 3]-truth[:3, 3]))
    rotation = float(np.degrees(Rotation.from_matrix(estimated[:3, :3].T @ truth[:3, :3]).magnitude()))
    return position, rotation


def project_errors(xyz, xy, K, rvec, tvec):
    projected = cv2.projectPoints(xyz, rvec, tvec, K, None)[0].reshape(-1, 2)
    R = cv2.Rodrigues(rvec)[0]
    positive = ((xyz @ R.T + tvec.reshape(3))[:, 2] > .05)
    return np.linalg.norm(projected-xy, axis=1), positive


def unique_inliers(qids, errors, valid):
    """One vote per query feature, even if it matched multiple reference frames."""
    chosen = []
    seen = set()
    for i in np.argsort(errors):
        q = int(qids[i])
        if valid[i] and q not in seen:
            seen.add(q)
            chosen.append(i)
    return np.asarray(chosen, dtype=int)


def solve_pose(xyz, xy, qids, group_ids, K, image_size, settings):
    if len(xyz) < settings.min_inliers:
        return None, {'reason': 'too_few_2d_3d_correspondences', 'correspondences': len(xyz)}
    hypotheses = []
    # Pooled and per-reference hypotheses avoid one bad reference dominating.
    groups = [np.arange(len(xyz))] + [np.flatnonzero(group_ids == g) for g in np.unique(group_ids)]
    for indices in groups:
        if len(indices) < settings.min_inliers:
            continue
        cv2.setRNGSeed(settings.seed)
        ok, r, t, inl = cv2.solvePnPRansac(np.ascontiguousarray(xyz[indices], dtype=np.float64),
            np.ascontiguousarray(xy[indices], dtype=np.float64), K, None,
            iterationsCount=settings.iterations, reprojectionError=settings.reprojection_px,
            confidence=.999, flags=cv2.SOLVEPNP_AP3P)
        if not ok or inl is None or not np.isfinite(r).all() or not np.isfinite(t).all():
            continue
        e, pos = project_errors(xyz, xy, K, r, t)
        good = unique_inliers(qids, e, pos & (e < settings.reprojection_px))
        if len(good):
            hypotheses.append((len(good), -float(np.median(e[good])), r, t, good))
    if not hypotheses:
        return None, {'reason': 'pnp_ransac_failed', 'correspondences': len(xyz)}
    _, _, r, t, inliers = max(hypotheses, key=lambda h: h[:2])
    for _ in range(3):
        if len(inliers) < settings.min_inliers:
            break
        r, t = cv2.solvePnPRefineLM(xyz[inliers], xy[inliers], K, None, r, t)
        # Robust final reprojection fit reduces the influence of marginal
        # correspondences still inside the RANSAC acceptance radius.
        points=np.ascontiguousarray(xyz[inliers],np.float64);pixels=xy[inliers]
        def residual(value):
            return (cv2.projectPoints(points,value[:3],value[3:],K,None)[0].reshape(-1,2)-pixels).ravel()
        def jacobian(value):return cv2.projectPoints(points,value[:3],value[3:],K,None)[1][:,:6]
        optimized=least_squares(residual,np.r_[r.ravel(),t.ravel()],jac=jacobian,
            loss='soft_l1',f_scale=1.2,max_nfev=30)
        if optimized.success or np.isfinite(optimized.x).all():
            r,t=optimized.x[:3].reshape(3,1),optimized.x[3:].reshape(3,1)
        e, positive = project_errors(xyz, xy, K, r, t)
        inliers = unique_inliers(qids, e, positive & (e < settings.reprojection_px))
    total_unique = len(np.unique(qids))
    fraction = len(inliers)/max(total_unique, 1)
    width, height = image_size
    occupied = len(np.unique(np.floor(xy[inliers] / [width/4, height/4]).astype(int), axis=0)) if len(inliers) else 0
    stats = dict(correspondences=len(xyz), unique_query_matches=total_unique, inliers=len(inliers),
                 inlier_ratio=fraction, occupied_grid_cells=occupied)
    if len(inliers) < settings.min_inliers or fraction < settings.min_inlier_ratio or occupied < 4:
        return None, dict(stats, reason='insufficient_geometric_support')
    spread = np.linalg.svd(xyz[inliers]-xyz[inliers].mean(axis=0), compute_uv=False)
    if spread[1] < .03:
        return None, dict(stats, reason='nearly_collinear_3d_points')
    R = cv2.Rodrigues(r)[0]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.T, -R.T @ t.reshape(3)
    stats.update(median_reprojection_px=float(np.median(e[inliers])),
        p90_reprojection_px=float(np.percentile(e[inliers], 90)),
        supporting_references=len(np.unique(group_ids[inliers])))
    return T, dict(stats, inlier_indices=inliers.tolist())


def consensus_position(capture, ranking, radius=.75):
    chosen = ranking[:8]
    centers = np.array([capture.frames[id].T_world_cv[:3, 3] for id, _ in chosen])
    weights = np.array([max(score, 1e-6)**4 for _, score in chosen])
    dist = np.linalg.norm(centers[:, None]-centers[None, :], axis=2)
    support = dist <= radius
    winner = np.argmax(support @ weights)
    good = support[winner]
    return np.average(centers[good], axis=0, weights=weights[good]).tolist()


def localize(capture, db, rgb, K, settings=None, exclude=(), query_hash=None, candidate_intrinsics=None):
    start = time.perf_counter()
    s = settings or Settings()
    cv2.setRNGSeed(s.seed)
    xyq, dq = extract(rgb, db.meta['nfeatures'])
    excluded = set(exclude)
    if query_hash:
        excluded.update(id for id, h in db.meta['reference_image_hashes'].items() if h == query_hash)
    rank = db.rank(dq, excluded)
    result = dict(success=False, settings=asdict(s), query_features=len(xyq),
                  excluded_reference_count=len(set(db.ids) & excluded))
    if not rank:
        return dict(result, reason='no_eligible_references', elapsed_seconds=time.perf_counter()-start)
    result['retrieval'] = [dict(id=id, score=score) for id, score in rank[:s.top_k]]
    result['baseline_nearest'] = pose_dict(capture.frames[rank[0][0]].T_world_cv)
    result['baseline_consensus_position_m'] = consensus_position(capture, rank)
    all_xyz, all_xy, all_q, all_g, all_ref_xy = [], [], [], [], []
    matches = []
    query_index=descriptor_index(dq,checks=256) if len(dq)>=2 else None
    for group, (id, score) in enumerate(rank[:s.top_k]):
        ref = db.features(id)
        pairs,distances=db.match_reference(dq,id,s.ratio,query_index)
        pairs = pairs[ref['valid'][pairs[:, 1]]] if len(pairs) else pairs
        matches.append(dict(reference=id, depth_matches=len(pairs), score=score))
        if not len(pairs):
            continue
        all_xyz.append(ref['xyz'][pairs[:, 1]])
        all_xy.append(xyq[pairs[:, 0]])
        all_q.append(pairs[:, 0])
        all_g.append(np.full(len(pairs), group, int))
        all_ref_xy.append(ref['xy'][pairs[:,1]])
    result['matches'] = matches
    if all_xyz:
        xyz, xy, qids, groups = map(np.concatenate, [all_xyz, all_xy, all_q, all_g])
        reference_xy=np.concatenate(all_ref_xy)
        solutions = []
        candidates = candidate_intrinsics if candidate_intrinsics is not None else [K]
        for candidate in candidates:
            T, stats = solve_pose(xyz, xy, qids, groups, candidate, (rgb.shape[1], rgb.shape[0]), s)
            if T is not None:
                solutions.append((T, stats, candidate))
        if solutions:
            T, stats, K = max(solutions, key=lambda x: (x[1]['inliers'], -x[1]['median_reprojection_px']))
        else:
            T = None
        result.update(stats)
        if T is not None:
            from .pose_refinement import refine_pose
            refined,refinement=refine_pose(T,xy,reference_xy,qids,groups,[capture.frames[id] for id,_ in rank[:s.top_k]],K)
            if refinement['accepted']:
                r=cv2.Rodrigues(refined[:3,:3].T)[0];t=-refined[:3,:3].T@refined[:3,3]
                e,positive=project_errors(xyz,xy,K,r,t)
                support=unique_inliers(qids,e,positive&(e<s.reprojection_px))
                fraction=len(support)/max(stats['unique_query_matches'],1)
                cells=len(np.unique(np.floor(xy[support]/[rgb.shape[1]/4,rgb.shape[0]/4]).astype(int),axis=0))
                spread=np.linalg.svd(xyz[support]-xyz[support].mean(0),compute_uv=False) if len(support)>=3 else np.zeros(3)
                if len(support)>=max(s.min_inliers,.85*stats['inliers']) and fraction>=s.min_inlier_ratio and cells>=4 and spread[1]>=.03 and np.median(e[support])<=max(1.5*stats['median_reprojection_px'],1.5):
                    T=refined;result.update(inlier_indices=support.tolist(),inliers=len(support),inlier_ratio=fraction,occupied_grid_cells=cells,supporting_references=len(np.unique(groups[support])),median_reprojection_px=float(np.median(e[support])),p90_reprojection_px=float(np.percentile(e[support],90)))
                else:refinement.update(accepted=False,reason='pnp_support_decreased')
            result['training_view_refinement']=refinement
            result.update(success=True, pose=pose_dict(T))
            result['query_intrinsics'] = np.asarray(K).tolist()
            # Diagnostic coordinates are useful for plotting actual RANSAC support.
            idx = np.asarray(result.pop('inlier_indices'), int)
            result['inlier_query_pixels'] = xy[idx].tolist()
            result['inlier_world_points'] = xyz[idx].tolist()
    else:
        result['reason'] = 'no_valid_depth_matches'
    result['elapsed_seconds'] = time.perf_counter()-start
    if not result['success'] and s.top_k < min(24,len(rank)):
        # Broaden retrieval without weakening RANSAC, unique-vote, or spatial
        # support checks. Never substitute a nearest reference camera pose.
        expanded=localize(capture,db,rgb,K,replace(s,top_k=min(24,len(rank))),exclude,query_hash,candidate_intrinsics)
        expanded['retrieval_expansion']=dict(initial_top_k=s.top_k,expanded_top_k=min(24,len(rank)),initial_reason=result.get('reason'))
        expanded['elapsed_seconds']=time.perf_counter()-start
        return expanded
    if not result['success'] and s.ratio<.8 and len(dq)>=s.min_inliers:
        # Low-texture views can lose valid matches to the initial ratio test.
        # Widen candidates only after failure, keeping every final RANSAC,
        # unique-feature, inlier-ratio and spatial-support requirement intact.
        retry=localize(capture,db,rgb,K,replace(s,ratio=.8,top_k=min(24,len(rank))),exclude,query_hash,candidate_intrinsics)
        retry['matching_retry']=dict(initial_ratio=s.ratio,retry_ratio=.8,initial_reason=result.get('reason'))
        retry['elapsed_seconds']=time.perf_counter()-start
        return retry
    return result

