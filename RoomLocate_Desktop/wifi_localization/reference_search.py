"""Shortlist training views with a single index of sampled ALIKED descriptors."""

import cv2
import numpy as np


class ReferenceSearch:
    """Retrieve candidates. Only geometric verification can accept a pose."""

    def __init__(self, ids, reference):
        self.ids = list(ids)
        parts = []
        owners = []
        for index, frame_id in enumerate(self.ids):
            desc = reference(frame_id)['desc']
            if len(desc) < 12:
                continue
            sample = np.linspace(0, len(desc) - 1, min(256, len(desc)), dtype=int)
            parts.append(desc[sample])
            owners.append(np.full(len(sample), index, dtype=np.int32))
        self.index = None
        if parts:
            self.descriptors = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
            self.owners = np.concatenate(owners)
            self.index = cv2.flann_Index(self.descriptors, dict(algorithm=1, trees=4))

    def rank(self, query_descriptors, eligible, count):
        if self.index is None or len(query_descriptors) < 12:
            return [], 0.0
        sample = np.linspace(0, len(query_descriptors) - 1, min(256, len(query_descriptors)), dtype=int)
        queries = np.ascontiguousarray(query_descriptors[sample], dtype=np.float32)
        neighbors, distances = self.index.knnSearch(queries, 8, params=dict(checks=48))
        owners = self.owners[neighbors]
        # Each query descriptor can vote once for a reference, even if several
        # of that reference's descriptors appear in its nearest neighbors.
        # OpenCV returns squared L2 distances here.
        weights = np.maximum(0.0, 1.0 - distances / .8)
        votes = np.zeros((len(queries), len(self.ids)), dtype=np.float32)
        np.maximum.at(votes, (np.arange(len(queries))[:, None], owners), weights)
        scores = votes.sum(axis=0)
        allowed = set(eligible)
        ranked = [(self.ids[i], float(scores[i])) for i in np.argsort(-scores, kind='stable')
                  if self.ids[i] in allowed and scores[i] > 0][:count]
        return ranked, sum(score for _, score in ranked[:6])
