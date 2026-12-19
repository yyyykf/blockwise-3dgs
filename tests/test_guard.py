import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch required for geometry checks")
class GuardTest(unittest.TestCase):
    def test_multiple_cameras(self):
        from blockwise.training.guard import keep_extra

        points = torch.tensor([[0.0, 0.0, 1.0]] * 64)
        centers = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]])
        extra = torch.tensor(
            [[0.64, 0.0, 0.0], [0.66, 0.0, 0.0], [1.0, 0.0, 10.0], [0.90, 0.0, 10.0]]
        )
        self.assertEqual(
            keep_extra(points, centers, extra).tolist(), [False, True, True, False]
        )

    def test_small_cloud_and_order(self):
        from blockwise.training.guard import keep_extra

        points = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.2]])
        centers = torch.tensor([[0.0, 0.0, 0.0]])
        extra = torch.tensor([[0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertEqual(keep_extra(points, centers, extra).tolist(), [False, True])
        self.assertEqual(keep_extra(points, centers, extra[:0]).tolist(), [])
        self.assertEqual(
            keep_extra(points * 5, centers, extra * 5).tolist(), [False, True]
        )
