import unittest
from blockwise.config import load_settings

cfg = load_settings().fusion

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch required for geometry checks")
class GuardTest(unittest.TestCase):
    def test_multiple_cameras(self):
        from blockwise.fusion.filtering import filter_near_camera_gaussians

        points = torch.tensor([[0.0, 0.0, 1.0]] * 64)
        centers = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
        extra = torch.tensor(
            [[0.64, 0.0, 0.0], [0.66, 0.0, 0.0], [1.0, 0.0, 10.0], [0.90, 0.0, 10.0]]
        )
        self.assertEqual(
            filter_near_camera_gaussians(points, centers, extra, cfg).tolist(),
            [False, True, True, False],
        )

    def test_small_cloud_and_order(self):
        from blockwise.fusion.filtering import filter_near_camera_gaussians

        points = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.2]])
        centers = torch.tensor([[0.0, 0.0, 0.0]])
        extra = torch.tensor([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertEqual(
            filter_near_camera_gaussians(points, centers, extra, cfg).tolist(),
            [False, True],
        )
        self.assertEqual(
            filter_near_camera_gaussians(points, centers, extra[:0], cfg).tolist(), []
        )
        self.assertEqual(
            filter_near_camera_gaussians(points * 5, centers, extra * 5, cfg).tolist(),
            [False, True],
        )

    def test_recovery_rejects_weak_votes_and_occupied_voxels(self):
        import numpy as np
        from blockwise.fusion.filtering import select_candidates
        from blockwise.fusion.deduplication import rank_unique, coordinates
        from blockwise.utils.spatial import voxel

        points = np.zeros(7, dtype=[(k, "f4") for k in ("x", "y", "z", "opacity")])
        points["x"] = [0, 1, 2, 3, 4, 5, 5.001]
        xyz = coordinates(points)
        stats = np.ones((5, 7))
        stats[0] = [4, 3, 4, 4, 4, 4, 4]
        stats[1] = [4, 3, 2, 4, 4, 4, 4]
        stats[2] = [1, 1, 1, 0.1, np.nan, 1, 1]
        size = cfg.dedup_voxel
        valid, scores = select_candidates(
            stats, points, xyz, size, voxel(xyz[:1], size), cfg
        )
        self.assertEqual(valid.tolist(), [5, 6])
        self.assertEqual(rank_unique(points[valid], scores, size).tolist(), [0])
