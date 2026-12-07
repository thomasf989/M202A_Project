"""One localization pipeline; capture formats are handled only by input adapters."""
from pathlib import Path
import cv2
import numpy as np
import torch

from .features import Database, normalize
from .learned import LearnedLocalizer
from .polycam import sha256, write_json
from .reference_geometry import build_reference_geometry, GEOMETRY_VERSION
from .version import APP_VERSION
from .pipeline import PIPELINE_ID, METHOD


def reference_split(capture, query_every=None):
    if query_every is not None and query_every < 3:
        raise ValueError('query_every must be at least 3')
    if hasattr(capture,'reference_ids'):
        references=list(capture.reference_ids);queries=list(capture.query_ids)
    else:
        queries=list(capture.ids[query_every//2::query_every]) if query_every is not None else []
        heldout=set(queries);references=[id for id in capture.ids if id not in heldout]
    if len(references)<4 or set(references)&set(queries):
        raise ValueError('Need four independent training photos and disjoint train/test IDs.')
    return references,queries


def build_database(capture,out,query_every=None,nfeatures=2048,words=None,seed=42,progress=None,geometry='auto',models=None):
    """ALIKED training features + LightGlue pairs + verified multiview points."""
    if geometry not in ('auto','multiview'):raise ValueError('The unified engine uses training multiview geometry only.')
    if nfeatures!=2048:raise ValueError('The unified engine uses 2048 ALIKED features before the shared matching limit.')
    cv2.setRNGSeed(seed)
    out=Path(out)
    if (out/'database.json').exists():raise ValueError('Reference map already exists; use a new cache directory.')
    references,queries=reference_split(capture,query_every)
    model=models or LearnedLocalizer(capture,references,out.parent/'learned_features')
    if model.ids!=references:raise ValueError('Matcher reference IDs differ from the training split.')
    (out/'features').mkdir(parents=True,exist_ok=True)
    hashes={};vectors=[]
    for i,id in enumerate(references):
        data=model.raw_reference(id)
        n=len(data['xy'])
        np.savez_compressed(out/'features'/f'{id}.npz',xy=data['original_xy'],detector_xy=data['xy'],
            desc=data['desc'],size=data['size'],xyz=np.zeros((n,3),np.float32),valid=np.zeros(n,bool))
        hashes[id]=sha256(capture.frames[id].image)
        vectors.append(data['desc'].mean(0) if n else np.zeros(128,np.float32))
        if progress:progress(i+1,len(references)*2)
    vectors=normalize(np.asarray(vectors,np.float32))

    @torch.inference_mode()
    def pair_matcher(a,b):
        if min(len(a['xy']),len(b['xy']))<12:return np.empty((0,2),int)
        def inputs(d):return model.tensor_features(dict(xy=d['detector_xy'],desc=d['desc'],size=d['size']))
        pairs=model.matcher({'image0':inputs(a),'image1':inputs(b)})['matches'][0].cpu().numpy()
        return np.asarray(pairs,dtype=int).reshape(-1,2)
    def geometry_progress(done,total):
        if progress:progress(len(references)+done,len(references)*2)
    from .sensor_depth import reference_depth
    report=build_reference_geometry(capture,references,out,vectors,geometry_progress,
        pair_matcher=pair_matcher,audit_model=False,depth_provider=reference_depth)
    if report['mode'] not in ['reference_multiview','reference_multiview_depth']:
        raise ValueError('训练照片的有效多视图对应不足，请增加从不同位置拍摄、互相重叠的参考照片。')
    metadata=dict(version=2,app_version=APP_VERSION,pipeline_id=PIPELINE_ID,method=METHOD,descriptor='aliked',
        geometry_version=GEOMETRY_VERSION,geometry=report,capture_fingerprint=capture.fingerprint(),
        reference_ids=references,query_ids=queries,reference_image_hashes=hashes,nfeatures=2048,
        matching_feature_limit=1024,seed=seed,query_every=query_every,alignment=capture.alignment,depth_scale=capture.depth_scale,
        dataset_format=getattr(capture,'dataset_format','posed-images'),
        split='Only selected training frames build features and geometry; test frames remain held out.')
    write_json(out/'database.json',metadata)
    return metadata


def make_localizer(capture,db,cache_root,progress=None):
    if (db.meta.get('pipeline_id')!=PIPELINE_ID or db.meta.get('descriptor')!='aliked' or
            db.meta.get('geometry_version')!=GEOMETRY_VERSION):
        raise ValueError('请先重建统一算法的房间参考库。')
    localizer = LearnedLocalizer(capture, db.ids, cache_root, progress, reference_database=db)
    localizer.prepare_search()
    return localizer


def localize(capture,db,rgb,K,settings=None,exclude=(),query_hash=None,candidate_intrinsics=None,query_depth=None):
    """CLI and programmatic entry point for the same engine used by the UI."""
    matcher=getattr(db,'unified_localizer',None)
    if matcher is None:
        matcher=make_localizer(capture,db,Path(db.path).parent/'learned_features')
        db.unified_localizer=matcher
    result=matcher.localize(rgb,candidate_intrinsics if candidate_intrinsics is not None else [K],exclude,query_hash,db.meta['reference_image_hashes'],settings=settings,query_depth=query_depth)
    result.update(pipeline_id=PIPELINE_ID,method=METHOD)
    return result
