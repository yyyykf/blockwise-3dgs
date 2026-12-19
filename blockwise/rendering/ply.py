"""Serialize the degree-three Gaussian parameters in viewer order."""

import torch
import numpy as np
from plyfile import PlyData, PlyElement

PARAMETER_KEYS = [
    "_xyz",
    "_features_dc",
    "_features_rest",
    "_opacity",
    "_scaling",
    "_rotation",
]


def save_model(m, path):
    with torch.no_grad():
        n = len(m._xyz)
        dt = np.dtype([(a, "<f4") for a in m.construct_list_of_attributes()])
        buf = np.empty(n, dtype=dt)
        for j in range(0, n, 100000):
            ids = slice(j, j + 100000)
            xyz, dc, rest, op, sc, rot = [getattr(m, k)[ids] for k in PARAMETER_KEYS]
            arr = torch.cat(
                [
                    xyz,
                    torch.zeros_like(xyz),
                    dc.flatten(1),
                    rest.transpose(1, 2).flatten(1),
                    op,
                    sc,
                    rot,
                ],
                1,
            )
            if not torch.isfinite(arr).all():
                raise FloatingPointError("Non-finite Gaussian")
            buf[ids] = arr.cpu().numpy().view(dt).ravel()
        tmp = path.with_suffix(".tmp")
        PlyData([PlyElement.describe(buf, "vertex")]).write(str(tmp))
        tmp.replace(path)
