import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
try:
    import torch
    from loop_o3.diffusion import Denoiser, sample_residuals
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Install optional models dependency')
class ModelTests(unittest.TestCase):
    def test_parameter_counts_and_paired_initial_function(self):
        expected = {'baseline': 63238, 'single_residual': 63238, 'shared_loop2': 63238, 'independent2': 79750}
        models = {}
        for kind, count in expected.items():
            torch.manual_seed(42)
            models[kind] = Denoiser(kind).eval()
            self.assertEqual(sum(p.numel() for p in models[kind].parameters()), count)
        x = torch.zeros(2, 6); t = torch.ones(2)*.3; c = torch.zeros(2, 6, 56)
        torch.testing.assert_close(models['shared_loop2'](x, t, c), models['independent2'](x, t, c))
        self.assertIsNot(models['independent2'].block.weight, models['independent2'].block2.weight)

    def test_sampler_shape_finite_and_eval_requirement(self):
        m = Denoiser('shared_loop2').eval()
        s = sample_residuals(m, torch.zeros(2, 6, 56), members=3, steps=5)
        self.assertEqual(tuple(s.shape), (2, 3, 6))
        self.assertTrue(torch.isfinite(s).all())
        with self.assertRaises(ValueError):
            sample_residuals(m.train(), torch.zeros(2, 6, 56))
