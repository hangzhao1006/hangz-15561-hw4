"""Non-AI baseline: DTW template matching.

This is how gesture recognisers were built before machine learning
(and how many still are): store reference recordings of each action and label
a new recording with the action of the closest reference under Dynamic Time
Warping, an elastic distance that tolerates the same movement being performed
faster or slower. Nothing is trained or optimised.

Two variants:
  * one_per_class : one reference recording per action (the class medoid) -
                    what a user would do when "registering" each gesture once.
  * all           : every training recording is a reference (1-nearest
                    neighbour). Strongest version, but note that 1-NN is
                    sometimes classed as instance-based learning.
"""

from __future__ import annotations

import numpy as np
from dtaidistance import dtw_ndim

DOWNSAMPLE = 2  # 50 Hz -> 25 Hz; keeps DTW fast, motions are < 10 Hz


def _prep(signals, standardizer):
    return [np.ascontiguousarray(standardizer(x)[::DOWNSAMPLE], dtype=np.double)
            for x in signals]


def distance_block(queries, refs, standardizer, window_frac):
    """DTW distances, shape (len(queries), len(refs))."""
    same = queries is refs
    r = _prep(refs, standardizer)
    series = r if same else r + _prep(queries, standardizer)
    max_len = max(len(s) for s in series)
    window = None if window_frac is None else max(2, int(window_frac * max_len))
    # (dtaidistance's `block` option is buggy for ndim series; compute the
    #  upper triangle of the full matrix and slice.)
    D = np.asarray(dtw_ndim.distance_matrix_fast(series, ndim=6, window=window))
    D = np.where(np.isinf(D), D.T, D)  # mirror upper triangle
    np.fill_diagonal(D, 0)
    nr = len(r)
    return D if same else D[nr:, :nr]


def medoids(D_refs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Index (into refs) of each class medoid, given a ref x ref DTW matrix."""
    out = []
    for c in range(labels.max() + 1):
        idx = np.where(labels == c)[0]
        sub = D_refs[np.ix_(idx, idx)]
        out.append(idx[np.argmin(sub.sum(1))])
    return np.array(out)


def scores_from_distances(D: np.ndarray, ref_labels: np.ndarray, num_classes=27):
    """Per-class score = -(distance to the nearest reference of that class).
    Returned as a softmax-like normalised array so it can be ranked (top-k)."""
    S = np.full((D.shape[0], num_classes), -np.inf)
    for c in range(num_classes):
        m = ref_labels == c
        if m.any():
            S[:, c] = -D[:, m].min(1)
    return S
