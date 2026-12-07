"""RootSIFT, reference-only visual vocabulary retrieval, and local matching."""
from pathlib import Path
import cv2
import numpy as np
from .polycam import rgb_image, sha256, read_json, write_json


def extract(rgb, nfeatures=3000):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Suppress the artificial border in Polycam undistorted images.
    mask = np.uint8(gray > 8) * 255
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
    kps, desc = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=.025).detectAndCompute(gray, mask)
    if desc is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-8)
    return np.array([k.pt for k in kps], np.float32), np.sqrt(desc).astype(np.float32)


def assign_words(desc, centers):
    if not len(desc):
        return np.empty(0, int)
    return np.array([m.trainIdx for m in cv2.BFMatcher(cv2.NORM_L2).match(desc, centers)], dtype=int)


def histogram(desc, centers):
    h = np.bincount(assign_words(desc, centers), minlength=len(centers)).astype(np.float32)
    return h / max(h.sum(), 1)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def build_database(capture, out, query_every=5, nfeatures=3000, words=128, seed=42, progress=None,
                   geometry='auto'):
    out = Path(out)
    if (out / 'database.json').exists():
        raise ValueError(f"Database exists: {out}. Use a new output directory to avoid stale results.")
    if query_every is not None and query_every < 3:
        raise ValueError("query_every must be at least 3")
    official_split = hasattr(capture, 'reference_ids')
    queries = list(capture.query_ids) if official_split else (capture.ids[query_every//2::query_every] if query_every is not None else [])
    references = list(capture.reference_ids) if official_split else [id for id in capture.ids if id not in queries]
    if (query_every is not None and len(queries) < 1) or len(references) < 4:
        raise ValueError("Need at least one query and four reference images")
    cv2.setRNGSeed(seed)
    rng = np.random.default_rng(seed)
    (out / 'features').mkdir(parents=True, exist_ok=True)
    samples = []
    hashes = {}
    reference_geometry = geometry == 'multiview' or (geometry == 'auto' and
        getattr(capture, 'dataset_format', '') in ('7-scenes', 'polycam'))
    geometry_report = dict(mode='model_depth', mesh_usable=True)
    sample_budget = max(16, min(200, 32000 // max(1, len(references))))
    for j, id in enumerate(references):
        f = capture.frames[id]
        xy, desc = extract(rgb_image(f.image), nfeatures)
        if reference_geometry:
            xyz, valid = np.zeros((len(xy), 3), np.float32), np.zeros(len(xy), bool)
        else:
            xyz, valid = capture.world_points(f, xy)
        np.savez_compressed(out / 'features' / f'{id}.npz', xy=xy, desc=desc, xyz=xyz, valid=valid)
        if len(desc):
            samples.append(desc[rng.choice(len(desc), min(sample_budget, len(desc)), replace=False)])
        hashes[id] = sha256(f.image)
        if progress:
            progress(j+1, len(references))
        if j % 10 == 0 or j == len(references)-1:
            geometry_note='3D reconstruction pending' if reference_geometry else f'{valid.sum()} valid depth'
            print(f"Reference features {j+1}/{len(references)}: {len(xy)} keypoints, {geometry_note}", flush=True)
    if not samples or sum(map(len, samples)) < 16:
        raise ValueError("Too few reference features to create a vocabulary")
    training = np.concatenate(samples)
    words = min(int(words), len(training))
    _, _, centers = cv2.kmeans(training, words, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4), 1, cv2.KMEANS_PP_CENTERS)
    hist = []
    for id in references:
        with np.load(out / 'features' / f'{id}.npz', allow_pickle=False) as data:
            hist.append(histogram(data['desc'], centers))
    hist = np.stack(hist)
    idf = (np.log((len(references)+1)/(np.count_nonzero(hist, axis=0)+1)) + 1).astype(np.float32)
    vectors = normalize(np.sqrt(hist) * idf)
    np.savez_compressed(out / 'retrieval.npz', centers=centers, idf=idf, vectors=vectors)
    if reference_geometry:
        from .reference_geometry import build_reference_geometry
        geometry_report = build_reference_geometry(capture, references, out, vectors, progress)
        if geometry_report['mode'] == 'mesh_fallback':
            counts = []
            for id in references:
                path = out / 'features' / f'{id}.npz'
                with np.load(path, allow_pickle=False) as stored:
                    data = {key: stored[key] for key in stored.files}
                xyz, valid = capture.world_points(capture.frames[id], data['xy'])
                counts.append(int(valid.sum()))
                np.savez_compressed(path, **dict(data, xyz=xyz, valid=valid))
            if sum(n >= 12 for n in counts) < 4:
                raise ValueError('参考照片缺少足够的三维对应：多视图视差不足，GLB 深度也不可用。请增加不同位置拍摄的参考照片，或提供与位姿坐标一致的模型。')
            geometry_report.update(mesh_usable=True, fallback_valid_features=sum(counts),
                                   warning='参考照片视差不足，使用模型深度；尚未通过多视图独立验证模型。')
    metadata = dict(version=1, method='RootSIFT + visual-word TF-IDF + depth PnP',
        capture_fingerprint=capture.fingerprint(), reference_ids=references, query_ids=queries,
        reference_image_hashes=hashes, nfeatures=nfeatures, words=words, seed=seed,
        alignment=capture.alignment, depth_scale=capture.depth_scale,
        dataset_format=getattr(capture, 'dataset_format', 'polycam'), geometry=geometry_report,
        geometry_version=geometry_report.get('version'),
        split=(getattr(capture, 'split_description', 'Official 7-Scenes train/test SEQUENCES; only sampled train frames enter the database') if official_split else
               'Every nth corrected frame held out before vocabulary construction' if query_every is not None
               else 'All corrected frames as references for interactive localization'), query_every=query_every)
    write_json(out / 'database.json', metadata)
    return metadata


class Database:
    def __init__(self, path, capture):
        self.path = Path(path)
        self.meta = read_json(self.path / 'database.json')
        if self.meta.get('version') not in (1,2):
            raise ValueError("Unsupported database version")
        if self.meta['capture_fingerprint'] != capture.fingerprint():
            raise ValueError("Database input/configuration changed. Rebuild the database in a new directory.")
        self.ids = self.meta['reference_ids']
        self.match_indices={}
        if hasattr(capture, 'reference_ids'):
            if not set(self.ids) <= set(capture.reference_ids) or not set(self.meta['query_ids']) <= set(capture.query_ids):
                raise ValueError('7-Scenes database violates the official sequence split. Rebuild it.')
        self.centers=self.idf=self.vectors=None
        if self.meta.get('version') == 1:
            with np.load(self.path / 'retrieval.npz', allow_pickle=False) as d:
                self.centers, self.idf, self.vectors = d['centers'], d['idf'], d['vectors']
        self.cache = {}

    def features(self, id):
        if id not in self.ids:
            raise KeyError('Feature is not an eligible reference')
        if id not in self.cache:
            if len(self.cache) >= 24:
                self.cache.pop(next(iter(self.cache)))
            with np.load(self.path / 'features' / f'{id}.npz', allow_pickle=False) as d:
                self.cache[id] = {k: d[k] for k in d.files}
        return self.cache[id]

    def rank(self, desc, exclude=()):
        if self.meta.get('version') != 1:
            raise ValueError('Use the unified ALIKED/LightGlue engine with this reference map.')
        vector = normalize(np.sqrt(histogram(desc, self.centers)) * self.idf)
        scores = self.vectors @ vector
        excluded = set(exclude)
        return [(self.ids[i], float(scores[i])) for i in np.argsort(-scores) if self.ids[i] not in excluded]

    def match_reference(self,desc,id,ratio,query_index):
        reference=self.features(id)['desc']
        if min(len(desc),len(reference))<2:return np.empty((0,2),int),np.empty(0)
        if id not in self.match_indices:
            if len(self.match_indices)>=24:self.match_indices.pop(next(iter(self.match_indices)))
            self.match_indices[id]=descriptor_index(reference,checks=256)
        return matched_pairs(self.match_indices[id].knnMatch(desc,k=2),query_index.knnMatch(reference,k=1),ratio)


def descriptor_index(desc,checks=128):
    index=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=int(checks)))
    index.add([np.ascontiguousarray(desc,np.float32)]);index.train();return index


def matched_pairs(forward,backward,ratio):
    reverse={m[0].queryIdx:m[0].trainIdx for m in backward if m}
    kept=[(a.queryIdx,a.trainIdx,a.distance) for pair in forward if len(pair)==2
          for a,b in [pair] if a.distance<ratio*b.distance and reverse.get(a.trainIdx)==a.queryIdx]
    if not kept:return np.empty((0,2),int),np.empty(0)
    rows=np.asarray(kept);return rows[:,:2].astype(int),rows[:,2]


def match(desc_query, desc_reference, ratio=.75, checks=128):
    if min(len(desc_query), len(desc_reference)) < 2:
        return np.empty((0, 2), int), np.empty(0)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=int(checks)))
    forward = matcher.knnMatch(desc_query, desc_reference, k=2)
    backward = matcher.knnMatch(desc_reference, desc_query, k=1)
    return matched_pairs(forward,backward,ratio)

