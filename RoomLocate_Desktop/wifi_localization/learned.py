"""One ALIKED + LightGlue matcher for every supported capture adapter.

Every detected reference point is mapped back to the ORIGINAL reference RGB
pixel grid before multiview triangulation. Camera/world transforms are never rotated.
Queries remain in their EXIF-oriented pixel grid. No query joins the map.
"""
from collections import Counter, OrderedDict
import hashlib
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from ._vendor.lightglue import ALIKED, LightGlue
from ._vendor.lightglue.utils import numpy_image_to_torch
from .features import descriptor_index
from .polycam import rgb_image
from .localization import Settings, pose_dict, solve_pose, project_errors, unique_inliers
from .pipeline import METHOD
from .reference_search import ReferenceSearch

FAST_IMAGE_EDGE = 768
FAST_FEATURE_LIMIT = 768
FAST_REFERENCE_COUNT = 6


def upright_quarters(T_world_cv):
    gravity_image = np.asarray(T_world_cv)[1, :2]
    if np.linalg.norm(gravity_image) < .25:
        return 0
    rotations = [np.eye(2), np.array([[0,1],[-1,0]]), -np.eye(2), np.array([[0,-1],[1,0]])]
    return int(np.argmin([(R @ gravity_image)[1] for R in rotations]))


def original_pixels(pixels, width, height, quarters):
    x, y = np.asarray(pixels).T
    if quarters == 0:return np.column_stack([x,y])
    if quarters == 1:return np.column_stack([width-1-y,x])
    if quarters == 2:return np.column_stack([width-1-x,height-1-y])
    if quarters == 3:return np.column_stack([y,height-1-x])
    raise ValueError('Rotation must be 0,1,2 or 3 quarter turns')


def bounded_features(data, reference=False, limit=1024):
    indices = np.flatnonzero(data['valid']) if reference else np.arange(len(data['xy']))
    if len(indices) > limit:
        indices = indices[np.linspace(0, len(indices)-1, limit, dtype=int)]
    return {key:(value[indices] if key in ('xy','desc','original_xy','xyz','valid') else value)
            for key,value in data.items()}


def count_mutual_matches(forward, query_index, reference_descriptors, ratio):
    """Same ratio and mutual-nearest score, searching only necessary reverse points."""
    pairs = [(row[0].queryIdx, row[0].trainIdx) for row in forward
             if len(row) == 2 and row[0].distance < ratio * row[1].distance]
    if not pairs:
        return 0
    query_indices, reference_indices = np.asarray(pairs, dtype=int).T
    unique_references, inverse = np.unique(reference_indices, return_inverse=True)
    reverse = query_index.knnMatch(reference_descriptors[unique_references], k=1)
    reverse_query_indices = np.asarray([row[0].trainIdx if row else -1 for row in reverse])
    return int(np.count_nonzero(reverse_query_indices[inverse] == query_indices))


class LearnedLocalizer:
    def __init__(self, capture, reference_ids, cache_root, progress=None, reference_database=None):
        torch.set_num_threads(2)
        self.capture = capture
        self.reference_database = reference_database
        self.ids = list(reference_ids)
        self.progress = progress or (lambda message, fraction: None)
        self.progress('正在加载统一匹配模型，首次使用需要联网下载…', .05)
        self.extractor = ALIKED(max_num_keypoints=2048).eval().cpu()
        self.matcher = LightGlue(features='aliked').eval().cpu()
        key = hashlib.sha256((capture.fingerprint()+','.join(self.ids)+'aliked-2048-upright-raw-v1').encode()).hexdigest()[:20]
        self.directory = Path(cache_root)/key
        self.directory.mkdir(parents=True, exist_ok=True)
        self.query_features = OrderedDict()
        self.reference_tensors = {}
        self.references = {}
        self.indices = {}
        self.search_index = None
        quarters = Counter(upright_quarters(capture.frames[id].T_world_cv) for id in self.ids)
        self.orientation_priority = sorted(range(4), key=lambda quarter: (-quarters[quarter], quarter))

    @torch.inference_mode()
    def extract(self, rgb, resize=1024):
        data = self.extractor.extract(numpy_image_to_torch(np.ascontiguousarray(rgb)), resize=resize)
        return dict(xy=data['keypoints'][0].cpu().numpy(),
            desc=data['descriptors'][0].cpu().numpy(), size=data['image_size'][0].cpu().numpy())

    def _query_cache(self, rgb, resize):
        # Cache features, never a pose. A repeat still uses its current camera
        # calibration and optional depth measurements in geometric verification.
        digest = hashlib.sha256(str(rgb.shape).encode())
        digest.update(np.ascontiguousarray(rgb).data)
        key = (digest.hexdigest(), resize)
        hit = key in self.query_features
        if hit:
            self.query_features.move_to_end(key)
        else:
            self.query_features[key] = [None] * 4
            if len(self.query_features) > 2:
                self.query_features.popitem(last=False)
        return self.query_features[key], hit

    def _query_at(self, rgb, queries, quarter, resize):
        if queries[quarter] is None:
            rotated = np.rot90(rgb, quarter).copy()
            data = self.extract(rotated) if resize == 1024 else self.extract(rotated, resize=resize)
            data['original_xy'] = original_pixels(data['xy'], rgb.shape[1], rgb.shape[0], quarter)
            limit = 1024 if resize == 1024 else FAST_FEATURE_LIMIT
            queries[quarter] = bounded_features(data, limit=limit)
        return queries[quarter]

    def oriented_queries(self, rgb):
        queries, hit = self._query_cache(rgb, 1024)
        for quarter in range(4):
            self._query_at(rgb, queries, quarter, 1024)
        return queries, hit

    def prepare_search(self):
        if self.search_index is None:
            self.progress('正在准备参考图检索索引…', .20)
            self.search_index = ReferenceSearch(self.ids, self.reference)

    def tensor_features(self, data):
        return dict(keypoints=torch.from_numpy(data['xy'].astype(np.float32, copy=False))[None],
            descriptors=torch.from_numpy(data['desc'].astype(np.float32, copy=False))[None],
            image_size=torch.from_numpy(data['size'].astype(np.float32, copy=False))[None])

    def reference(self, id):
        if id in self.references:return self.references[id]
        if self.reference_database is None or self.reference_database.meta.get('descriptor') != 'aliked':
            raise ValueError('请先重建统一算法的房间参考库。')
        native=self.reference_database.features(id)
        data=dict(xy=native['detector_xy'],original_xy=native['xy'],desc=native['desc'],
            size=native['size'],xyz=native['xyz'],valid=native['valid'])
        data = bounded_features(data, reference=True)
        self.references[id] = data
        return data

    def reference_index(self, id):
        if id not in self.indices:
            desc = self.reference(id)['desc']
            self.indices[id] = descriptor_index(desc, checks=128) if len(desc) >= 2 else None
        return self.indices[id]

    def reference_tensor(self, id):
        if id not in self.reference_tensors:
            self.reference_tensors[id] = self.tensor_features(self.reference(id))
        return self.reference_tensors[id]

    def raw_reference(self, id):
        """Extract only selected TRAINING frames, before triangulation."""
        if id not in self.ids:
            raise KeyError('Feature is not an eligible training reference')
        file = self.directory/f'{id}.npz'
        if file.exists():
            with np.load(file, allow_pickle=False) as z:
                data = {k:z[k] for k in z.files}
            data['desc'] = data['desc'].astype(np.float32)
        else:
            f = self.capture.frames[id]
            rgb = rgb_image(f.image)
            quarter = upright_quarters(f.T_world_cv)
            data = self.extract(np.rot90(rgb, quarter).copy())
            pixels = original_pixels(data['xy'], f.width, f.height, quarter)
            data.update(original_xy=pixels)
            np.savez_compressed(file, **data)
        return bounded_features(data)

    @torch.inference_mode()
    def localize(self, rgb, candidate_intrinsics, exclude=(), query_hash=None, reference_hashes=None, settings=None, query_depth=None):
        started = time.perf_counter()
        use_fast_search = settings is None
        settings = settings or Settings(top_k=12, ratio=.85, min_inliers=24, min_inlier_ratio=.20)
        excluded = set(exclude)
        if query_hash:
            excluded.update(id for id, h in (reference_hashes or {}).items() if h == query_hash)
        eligible = [id for id in self.ids if id not in excluded]
        result = dict(success=False, method=METHOD, excluded_reference_count=len(set(self.ids) & excluded))
        if eligible:
            estimate = self._indexed_search(rgb, candidate_intrinsics, eligible, settings) if use_fast_search else None
            if estimate is None:
                estimate = self._full_search(rgb, candidate_intrinsics, eligible, settings)
            result.update(estimate)
        else:
            result['reason'] = 'no_eligible_references'
        from .depth_refinement import apply_query_depth
        constraints = result.pop('_training_constraints', None)
        apply_query_depth(result, query_depth, constraints)
        result['elapsed_seconds'] = time.perf_counter() - started
        return result

    @staticmethod
    def _strong_pose(estimate, settings):
        return (estimate.get('success', False)
                and estimate['inliers'] >= max(40, 2 * settings.min_inliers)
                and estimate['inlier_ratio'] >= .35
                and estimate['supporting_references'] >= 3
                and estimate['occupied_grid_cells'] >= 6
                and estimate['median_reprojection_px'] <= 1.75)

    def _indexed_search(self, rgb, candidate_intrinsics, eligible, settings):
        self.prepare_search()
        queries, cache_hit = self._query_cache(rgb, FAST_IMAGE_EDGE)
        votes = []
        attempts = 0
        attempted_score = 0.0
        for quarter in self.orientation_priority:
            query = self._query_at(rgb, queries, quarter, FAST_IMAGE_EDGE)
            rankings, score = self.search_index.rank(query['desc'], eligible, settings.top_k)
            votes.append((score, quarter))
            if len(rankings) < 3 or score < max(12, attempted_score * 1.35) or attempts == 2:
                continue
            estimate = self._localize_orientation(rgb, query, rankings[:FAST_REFERENCE_COUNT], candidate_intrinsics, settings)
            attempts += 1
            attempted_score = score
            if self._strong_pose(estimate, settings):
                return dict(estimate, image_rotation_quarters=quarter,
                            orientation_candidates=[dict(quarters=q, appearance_score=s) for s, q in votes],
                            feature_cache_hit=cache_hit, search_stage='indexed_fast')

        # Probe all orientations cheaply, then use full-resolution features and
        # the full reference set only for the plausible directions. This avoids
        # repeating both expensive stages on every direction after a weak pose.
        votes.sort(reverse=True)
        if votes[0][0] < 12:
            return None
        full_queries, cache_hit = self._query_cache(rgb, 1024)
        preferred = self.orientation_priority[0]
        strongest = votes[0][1]
        quarters = [strongest]
        if preferred != strongest:
            # A low-texture image can get weak or misleading descriptor votes
            # at reduced resolution. Keep the room's usual orientation in the
            # exact search, even if its coarse score fell behind.
            quarters.append(preferred)
        elif votes[1][0] >= max(12, votes[0][0] * .6):
            quarters.append(votes[1][1])
        orientations = []
        for quarter in quarters:
            query = self._query_at(rgb, full_queries, quarter, 1024)
            orientations.append(self._rank_orientation(query, quarter, eligible, settings))
        result = self._solve_ranked_orientations(rgb, candidate_intrinsics, settings, orientations,
                                                 'expanded_search', cache_hit)
        if result.get('reason') == 'too_few_2d_3d_correspondences' and not result.get('success'):
            return None
        return result

    def _rank_orientation(self, query, quarter, eligible, settings):
        if len(query['desc']) < 2:
            return 0, quarter, query, [(id, 0) for id in eligible]
        query_index = descriptor_index(query['desc'], checks=128)
        rankings = []
        for id in eligible:
            index = self.reference_index(id)
            score = 0
            if index is not None:
                ref = self.reference(id)
                forward = index.knnMatch(query['desc'], k=2)
                score = count_mutual_matches(forward, query_index, ref['desc'], settings.ratio)
            rankings.append((id, score))
        rankings.sort(key=lambda row: -row[1])
        score = sum(value for _, value in rankings[:8])
        return score, quarter, query, rankings

    def _full_search(self, rgb, candidate_intrinsics, eligible, settings):
        self.progress('正在扩大参考图和方向的搜索范围…', .40)
        queries, cache_hit = self.oriented_queries(rgb)
        orientations = [self._rank_orientation(query, quarter, eligible, settings)
                        for quarter, query in enumerate(queries)]
        return self._solve_ranked_orientations(rgb, candidate_intrinsics, settings, orientations,
                                                'full_search', cache_hit)

    def _solve_ranked_orientations(self, rgb, candidate_intrinsics, settings, orientations, stage, cache_hit):
        orientations.sort(key=lambda row: -row[0])
        diagnostics = dict(search_stage=stage, feature_cache_hit=cache_hit,
                           orientation_candidates=[dict(quarters=q, appearance_score=s) for s, q, _, _ in orientations])
        if orientations[0][0] < 24:
            return dict(diagnostics, success=False, reason='too_few_2d_3d_correspondences',
                        query_features=len(orientations[0][2]['xy']))
        candidates = [orientations[0]]
        if len(orientations) > 1 and orientations[1][0] >= max(16, orientations[0][0] * .6):
            candidates.append(orientations[1])
        attempts = []
        for _, quarter, query, rankings in candidates:
            estimate = self._localize_orientation(rgb, query, rankings, candidate_intrinsics, settings)
            estimate['image_rotation_quarters'] = quarter
            attempts.append(estimate)
            if estimate.get('success') and estimate.get('inliers', 0) >= 40:
                break
        verified = [row for row in attempts if row.get('success')]
        if verified:
            best = max(verified, key=lambda row: (row['inliers'], -row['median_reprojection_px']))
        else:
            best = max(attempts, key=lambda row: row.get('inliers', 0))
        return dict(best, **diagnostics)

    def _localize_orientation(self, rgb, query, rankings, candidate_intrinsics, settings):
        candidates=rankings[:settings.top_k]
        result=dict(success=False,query_features=len(query['xy']),
            retrieval=[dict(id=id,learned_tentative_matches=count) for id,count in candidates])
        if len(query['xy'])<12:
            return dict(result,reason='too_few_2d_3d_correspondences')
        fq=self.tensor_features(query)
        all_xyz,all_xy,all_qids,all_groups,all_reference_xy=[],[],[],[],[]
        matches=[]
        for group,(id,_) in enumerate(candidates):
            self.progress(f'特征匹配：{group+1}/{len(candidates)}', .57+.20*(group+1)/len(candidates))
            ref=self.reference(id)
            if len(ref['xy'])<12:continue
            data=self.matcher({'image0':fq,'image1':self.reference_tensor(id)})
            pairs=data['matches'][0].cpu().numpy()
            pairs=pairs[ref['valid'][pairs[:,1]]] if len(pairs) else pairs
            matches.append(dict(reference=id,depth_matches=len(pairs)))
            if len(pairs):
                all_xyz.append(ref['xyz'][pairs[:,1]])
                all_xy.append(query['original_xy'][pairs[:,0]])
                all_reference_xy.append(ref['original_xy'][pairs[:,1]])
                all_qids.append(pairs[:,0]);all_groups.append(np.full(len(pairs),group,int))
        result['matches']=matches
        if not all_xyz:return dict(result,reason='no_valid_depth_matches')
        xyz,xy,qids,groups,reference_xy=map(np.concatenate,[all_xyz,all_xy,all_qids,all_groups,all_reference_xy])
        solutions,failures=[],[]
        self.progress('正在验证匹配的三维位置…', .79)
        for K in candidate_intrinsics:
            T,stats=solve_pose(xyz,xy,qids,groups,K,(rgb.shape[1],rgb.shape[0]),settings)
            if T is not None:solutions.append((T,stats,K))
            else:failures.append(stats)
        if not solutions:
            result.update(max(failures,key=lambda r:r.get('inliers',0)))
            return result
        T,stats,K=max(solutions,key=lambda r:(r[1]['inliers'],-r[1]['median_reprojection_px']))
        from .pose_refinement import refine_pose
        frames=[self.capture.frames[id] for id,_ in candidates]
        refined,refinement=refine_pose(T,xy,reference_xy,qids,groups,frames,K)
        if refinement['accepted']:
            r=cv2.Rodrigues(refined[:3,:3].T)[0];t=-refined[:3,:3].T@refined[:3,3]
            errors,positive=project_errors(xyz,xy,K,r,t)
            support=unique_inliers(qids,errors,positive&(errors<settings.reprojection_px))
            fraction=len(support)/max(stats['unique_query_matches'],1)
            cells=len(np.unique(np.floor(xy[support]/[rgb.shape[1]/4,rgb.shape[0]/4]).astype(int),axis=0))
            spread=np.linalg.svd(xyz[support]-xyz[support].mean(0),compute_uv=False) if len(support)>=3 else np.zeros(3)
            if (len(support)>=max(settings.min_inliers,.85*stats['inliers']) and
                fraction>=settings.min_inlier_ratio and cells>=4 and spread[1]>=.03 and
                np.median(errors[support])<=max(1.5*stats['median_reprojection_px'],1.5)):
                T=refined;stats.update(inlier_indices=support.tolist(),inliers=len(support),inlier_ratio=fraction,
                    occupied_grid_cells=cells,supporting_references=len(np.unique(groups[support])),
                    median_reprojection_px=float(np.median(errors[support])),p90_reprojection_px=float(np.percentile(errors[support],90)))
            else:refinement.update(accepted=False,reason='pnp_support_decreased')
        result['training_view_refinement']=refinement
        idx=np.asarray(stats.pop('inlier_indices'),int)
        result.update(stats,success=True,pose=pose_dict(T),query_intrinsics=np.asarray(K).tolist(),
            inlier_query_pixels=xy[idx].tolist(),inlier_world_points=xyz[idx].tolist())
        result['_training_constraints']=(xy,reference_xy,groups,frames,K)
        return result
