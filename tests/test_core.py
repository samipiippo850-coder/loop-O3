import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from loop_o3 import center_samples, fit_tail_factors, apply_tail_factors, probabilistic_metrics


class CalibrationTests(unittest.TestCase):
    def test_center_preserved_at_zero_and_positive_with_asymmetric_clipping(self):
        samples = np.array([[[0., 2.], [1., 3.], [8., 6.], [9., 9.]]])
        point = np.array([[0., 4.]])
        residuals = center_samples(samples, point)
        result = apply_tail_factors(residuals, point, (.7, 2.))
        self.assertEqual(result.shape, (1, 5, 2))
        np.testing.assert_allclose(np.median(result, axis=1), point)
        self.assertGreaterEqual(result.min(), 0)

    def test_translation_preserves_quantile_width_before_truncation(self):
        samples = np.arange(30.).reshape(2, 5, 3)
        point = np.ones((2, 3))*10
        residual = center_samples(samples, point)
        np.testing.assert_allclose(np.diff(np.quantile(samples, [.05, .95], axis=1), axis=0),
                                   np.diff(np.quantile(residual, [.05, .95], axis=1), axis=0))

    def test_crps_matches_direct_pair_definition(self):
        s = np.array([[[0.], [1.], [4.]]]); y = np.array([[2.]])
        direct = np.abs(s-y[:, None]).mean()-.5*np.abs(s[:, :, None]-s[:, None, :]).sum()/6
        self.assertAlmostEqual(probabilistic_metrics(s, y)['CRPS'], direct)

    def test_fit_requires_centered_residuals(self):
        with self.assertRaises(ValueError):
            fit_tail_factors(np.ones((2, 3, 1)), np.ones((2, 1)), np.ones((2, 1)))

    def test_single_member_is_absolute_error(self):
        self.assertEqual(probabilistic_metrics(np.array([[[3.]]]), np.array([[1.]]))['CRPS'], 2.)


if __name__ == '__main__':
    unittest.main()
