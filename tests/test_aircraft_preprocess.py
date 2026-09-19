import unittest

import numpy as np

from data_preprocess.AirCraft_process import transform


class AirCraftTransformTest(unittest.TestCase):
    def test_transform_applies_offsets_in_scaled_coordinates(self):
        pos = np.array([
            [100.0, 200.0, -40.0],
            [105.0, 202.0, -30.0],
            [110.0, 205.0, -20.0],
        ])
        normals = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])

        transformed = transform(pos, normals, target_length=5.0)
        xyz = transformed[:, :3]
        scale = 5.0 / np.ptp(pos[:, 0])
        legacy_xyz = pos * scale
        legacy_xyz[:, 0] -= legacy_xyz[:, 0].mean()
        legacy_xyz[:, 1] -= pos[:, 1].min()
        legacy_xyz[:, 2] -= (pos[:, 2].min() + pos[:, 2].max()) / 2.0

        np.testing.assert_allclose(xyz[:, 0], legacy_xyz[:, 0])
        self.assertFalse(np.allclose(xyz[:, 1:], legacy_xyz[:, 1:]))
        self.assertAlmostEqual(float(np.ptp(xyz[:, 0])), 5.0)
        self.assertAlmostEqual(float(np.mean(xyz[:, 0])), 0.0)
        self.assertAlmostEqual(float(np.min(xyz[:, 1])), 0.0)
        self.assertAlmostEqual(float(np.min(xyz[:, 2]) + np.max(xyz[:, 2])), 0.0)
        np.testing.assert_array_equal(transformed[:, 3:], normals)
        self.assertTrue(np.isfinite(transformed).all())

    def test_transform_rejects_degenerate_length_axis(self):
        pos = np.array([
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ])
        normals = np.zeros_like(pos)

        with self.assertRaisesRegex(RuntimeError, "Degenerate x-extent"):
            transform(pos, normals)


if __name__ == "__main__":
    unittest.main()
