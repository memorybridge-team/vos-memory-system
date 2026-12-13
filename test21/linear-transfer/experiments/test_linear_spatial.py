import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
import torch.nn.functional as F

from linear_spatial import explicit_rows, spatial_moments, predict, Moments, Affine, solve, metrics


class SpatialTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_exact_lag_statistics_include_all_borders(self):
        for shape in ((3, 2, 5, 6), (1, 3, 3, 3), (2, 1, 4, 7)):
            x, y = torch.randn(shape, dtype=torch.float64) + 2, torch.randn(shape, dtype=torch.float64) - 3
            actual = spatial_moments(x, y)
            direct = Moments(10 * shape[1], shape[1])
            direct.update(explicit_rows(x), y.permute(0, 2, 3, 1).reshape(-1, shape[1]))
            self.assertEqual(actual.n, direct.n)
            for key in ("mx", "my", "xx", "xy", "yy"):
                torch.testing.assert_close(getattr(actual, key), getattr(direct, key), rtol=1e-10, atol=1e-10)

    def test_exported_convolution_matches_patch_matrix(self):
        x = torch.randn(2, 3, 5, 7, dtype=torch.float64)
        for mean in (False, True):
            rows = explicit_rows(x, mean)
            model = Affine(torch.randn(rows.shape[1], 3, dtype=x.dtype), torch.randn(3, dtype=x.dtype), {})
            actual = predict(x, model).permute(0, 2, 3, 1).reshape(-1, 3)
            torch.testing.assert_close(actual, model(rows), atol=1e-10, rtol=1e-10)

    def test_zero_padding_corner_weights(self):
        x = torch.ones(1, 1, 5, 5, dtype=torch.float64)
        model = Affine(torch.ones(9, 1, dtype=x.dtype), torch.zeros(1, dtype=x.dtype), {})
        out = predict(x, model)[0, 0]
        self.assertEqual(out[0, 0], 4)
        self.assertEqual(out[0, 2], 6)
        self.assertEqual(out[2, 2], 9)

    def test_streaming_solve_and_real_output_mse(self):
        x = torch.randn(5, 2, 8, 7, dtype=torch.float64)
        y = torch.randn_like(x)
        stats = Moments(20, 2)
        stats.merge(spatial_moments(x[:2], y[:2]))
        stats.merge(spatial_moments(x[2:], y[2:]))
        direct = Moments(20, 2)
        rows = explicit_rows(x)
        direct.update(rows, y.permute(0, 2, 3, 1).reshape(-1, 2))
        model, ref = solve(stats, 1e-4), solve(direct, 1e-4)
        torch.testing.assert_close(model.weight, ref.weight, rtol=1e-9, atol=1e-9)
        actual = (predict(x, model) - y).square().mean().item()
        self.assertAlmostEqual(actual, metrics(stats, model, stats.rms2())["mse"], places=12)

    def test_resume_keeps_order_and_does_not_duplicate_observations(self):
        from linear_spatial import accumulate
        rows = [dict(index=i, expected_records=1) for i in range(26)]
        loaded = []

        def reader(row, cfg):
            loaded.append(row["index"])
            tensor = torch.zeros(1, 64, 64, 64)
            tensor[0, 0, 0, 0] = row["index"]
            obj = SimpleNamespace(validity=torch.ones(1, dtype=torch.bool), spatial_memory=tensor)
            return obj, obj, {}

        def calculate(x, y, fail=False):
            if fail and x[0, 0, 0, 0] == 25:
                raise RuntimeError("simulated interruption")
            s = Moments(640, 64)
            s.n = 4096
            return s, .01

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stats.pt"
            with patch("linear_spatial.load_pair", reader), patch("linear_spatial._calculate", lambda x, y: calculate(x, y, True)):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    accumulate(rows, {}, path, "identity", workers=2)
            saved = torch.load(path, weights_only=True)
            self.assertEqual(saved["completed_pairs"], 25)
            loaded.clear()
            with patch("linear_spatial.load_pair", reader), patch("linear_spatial._calculate", calculate):
                stats, _ = accumulate(rows, {}, path, "identity", workers=2)
                self.assertEqual(stats.n, 26 * 4096)
                self.assertEqual(loaded, [25])
                loaded.clear()
                accumulate(rows, {}, path, "identity", workers=2)
                self.assertEqual(loaded, [])
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    accumulate(rows, {}, path, "changed", workers=2)


if __name__ == "__main__":
    unittest.main()
