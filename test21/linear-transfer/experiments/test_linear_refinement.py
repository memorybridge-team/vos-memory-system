"""Numerical checks against explicit observations and augmented-design solutions."""
import unittest
import torch

from linear_refinement import (Moments, affine, ridge_path, pcr_path, reduced_rank_path,
                               outputwise_choice, per_feature_sse)


class LinearRefinementTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.x = torch.randn(120, 8, dtype=torch.float64) * torch.arange(1, 9) + 2
        self.y = self.x @ torch.randn(8, 6, dtype=torch.float64) + torch.randn(120, 6) * .2 + 3
        self.stats = Moments(8, 6)
        self.stats.update(self.x, self.y)

    def test_standardized_matches_explicit_and_folds_into_affine(self):
        s = self.stats
        model = list(ridge_path(s, standardized=True, alphas=[.01]))[0]
        z = (self.x - self.x.mean(0)) / self.x.std(0, correction=0)
        yc = self.y - self.y.mean(0)
        w = torch.linalg.solve(z.T @ z / len(z) + .01 * torch.eye(8, dtype=z.dtype), z.T @ yc / len(z))
        torch.testing.assert_close(model(self.x), z @ w + self.y.mean(0), atol=1e-10, rtol=1e-10)

    def test_reduced_rank_matches_augmented_svd(self):
        s = self.stats
        base = list(ridge_path(s, alphas=[.1]))[0]
        model = next(m for m in reduced_rank_path(s, base) if m.diagnostics["rank"] == 2)
        penalty = base.diagnostics["lambda_value"]
        a = torch.cat(((self.x - s.mx) / s.n ** .5, penalty ** .5 * torch.eye(8, dtype=s.mx.dtype)))
        b = torch.cat(((self.y - s.my) / s.n ** .5, torch.zeros(8, 6, dtype=s.mx.dtype)))
        fitted = a @ torch.linalg.lstsq(a, b).solution
        u, sv, vh = torch.linalg.svd(fitted, full_matrices=False)
        expected = torch.linalg.lstsq(a, (u[:, :2] * sv[:2]) @ vh[:2]).solution
        torch.testing.assert_close(model.weight, expected, atol=1e-10, rtol=1e-10)
        self.assertLessEqual(int(torch.linalg.matrix_rank(model.weight)), 2)

    def test_pcr_matches_projected_lstsq(self):
        s = self.stats
        model = next(m for m in pcr_path(s) if m.diagnostics["rank"] == 4)
        _, _, vh = torch.linalg.svd(self.x - s.mx, full_matrices=False)
        v = vh[:4].T
        expected = v @ torch.linalg.lstsq((self.x - s.mx) @ v, self.y - s.my).solution
        torch.testing.assert_close(model.weight, expected, atol=1e-10, rtol=1e-10)

    def test_statistics_mse_and_outputwise_match_direct_predictions(self):
        dev = Moments(8, 6)
        x, y = self.x[::3] + .3, self.y[::3] - .4
        dev.update(x, y)
        models = list(ridge_path(self.stats, alphas=[0., .01, 1.]))
        selected = outputwise_choice(self.stats, dev, models)
        direct = torch.stack([(m(x) - y).square().sum(0) for m in models]).min(0).values
        torch.testing.assert_close(per_feature_sse(dev, selected), direct, atol=1e-8, rtol=1e-10)

    def test_rank_deficient_input_stays_finite(self):
        x = self.x.clone()
        x[:, -1] = 3
        x[:, -2] = x[:, 0] * 2
        s = Moments(8, 6)
        s.update(x, self.y)
        for standardized in (False, True):
            for model in ridge_path(s, standardized, alphas=[0., 1e-10, .1]):
                self.assertTrue(bool(torch.isfinite(model(x)).all()))

    def test_context_moments_match_all_explicit_spatial_observations(self):
        from linear_context import expanded_spatial, subset
        m = torch.randn(12, 9, 3, dtype=torch.float64) + 2
        p = torch.randn(12, 4, dtype=torch.float64) - 3
        yt = torch.randn(12, 9, 3, dtype=torch.float64)
        pt = torch.randn(12, 4, dtype=torch.float64)
        joint, local = Moments(7, 7), Moments(3, 3)
        joint.update(torch.cat((p, m.mean(1)), 1), torch.cat((pt, yt.mean(1)), 1))
        local.update(m.reshape(-1, 3), yt.reshape(-1, 3))
        for mode, extras in (("pointer", p), ("mean", m.mean(1)),
                             ("both", torch.cat((p, m.mean(1)), 1))):
            actual = expanded_spatial(local, joint, 4, mode)
            x = torch.cat((m, extras[:, None].expand(-1, 9, -1)), -1).reshape(108, -1)
            expected = Moments(x.shape[1], 3)
            expected.update(x, yt.reshape(-1, 3))
            for key in ("mx", "my", "xx", "xy", "yy"):
                torch.testing.assert_close(getattr(actual, key), getattr(expected, key), atol=1e-10, rtol=1e-10)
        actual = subset(joint, torch.arange(7), torch.arange(4))
        expected = Moments(7, 4)
        expected.update(torch.cat((p, m.mean(1)), 1), pt)
        torch.testing.assert_close(actual.xy, expected.xy)


if __name__ == "__main__":
    unittest.main()
