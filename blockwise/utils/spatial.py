"""Stable voxel keys for deduplication across all stages."""

import numpy as np


def voxel(xyz, size, shift=0.0):
    rows = np.ascontiguousarray(np.floor(xyz / size + shift), dtype=np.int64)
    return rows.view("V24").ravel()
