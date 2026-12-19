"""Resolve overlapping high-scoring candidates in a stable order."""

import numpy as np
from blockwise.utils.spatial import voxel


def coordinates(arr):
    return np.column_stack([arr[k] for k in "xyz"])


def rank_unique(candidates, scores, size):
    rank = np.argsort(-scores, kind="stable")
    return rank[
        np.sort(
            np.unique(voxel(coordinates(candidates)[rank], size), return_index=True)[1]
        )
    ]
