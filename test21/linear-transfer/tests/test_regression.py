import tempfile
from pathlib import Path
import unittest

import torch

from linear_transfer.regression import Moments, Affine, solve, metrics, select_alpha
from linear_transfer.diagnostics import solver_check
from linear_transfer.mapper import StateMapper, export, load


class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.randn(177, 5, dtype=torch.float64)
        self.w = torch.randn(5, 3, dtype=torch.float64)
        self.b = torch.tensor([3., -4., 2.], dtype=torch.float64)
        self.y = self.x @ self.w + self.b

    def moments(self, x=None, y=None, chunk=31):
        x, y = (self.x if x is None else x), (self.y if y is None else y)
        s = Moments(x.shape[1], y.shape[1])
        for i in range(0, len(x), chunk):
            s.update(x[i:i+chunk], y[i:i+chunk])
        return s

    def test_streaming_matches_dense_centered_moments(self):
        s = self.moments()
        xc, yc = self.x - self.x.mean(0), self.y - self.y.mean(0)
        torch.testing.assert_close(s.xx, xc.T @ xc, atol=1e-11, rtol=1e-12)
        torch.testing.assert_close(s.xy, xc.T @ yc, atol=1e-11, rtol=1e-12)
        torch.testing.assert_close(s.yy, yc.square().sum(0), atol=1e-11, rtol=1e-12)
        self.assertEqual(s.n, 177)

    def test_merge_large_offsets_is_stable(self):
        x, y = self.x + 1e7, self.y - 1e7
        s = self.moments(x, y)
        torch.testing.assert_close(s.xx, (x-x.mean(0)).T @ (x-x.mean(0)), rtol=1e-7, atol=1e-6)

    def test_ols_recovers_weight_and_unpenalized_bias(self):
        m = solve(self.moments(), 0.)
        torch.testing.assert_close(m.weight, self.w, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(m.bias, self.b, atol=1e-10, rtol=1e-10)

    def test_rank_deficient_minimum_norm_matches_svd(self):
        x = torch.cat([self.x, self.x[:, :2]], dim=1)
        m = solve(self.moments(x, self.y), 0.)
        ref = torch.linalg.lstsq(x-x.mean(0), self.y-self.y.mean(0), driver="gelsd", rcond=1e-6).solution
        torch.testing.assert_close(m.weight, ref, atol=1e-9, rtol=1e-9)
        self.assertEqual(m.diagnostics["rank"], 5)

    def test_ridge_matches_dense_and_lambda_N_convention(self):
        s = self.moments(); m = solve(s, .1)
        xc, yc = self.x-self.x.mean(0), self.y-self.y.mean(0)
        ref = torch.linalg.solve(xc.T@xc + s.n*m.diagnostics["lambda_value"]*torch.eye(5), xc.T@yc)
        torch.testing.assert_close(m.weight, ref, atol=1e-8, rtol=1e-8)
        torch.testing.assert_close(m.bias, self.y.mean(0)-self.x.mean(0)@ref)

    def test_statistics_metrics_equal_actual_errors(self):
        s = self.moments(); m = solve(s, .2)
        result = metrics(s, m, s.rms2())
        mse = float((m(self.x)-self.y).square().mean())
        self.assertAlmostEqual(result["mse"], mse, places=11)
        self.assertAlmostEqual(s.rms2(), float(self.y.square().mean()), places=11)

    def test_eval_mean_shift_is_included(self):
        fit = self.moments(); model = solve(fit, .3)
        x, y = self.x + 2., self.y - 4.
        dev = self.moments(x, y)
        self.assertAlmostEqual(metrics(dev, model, fit.rms2())["mse"], float((model(x)-y).square().mean()), places=10)

    def test_target_constant_coordinates_excluded_from_r2(self):
        y = torch.cat([self.y, torch.ones(len(self.y), 1, dtype=torch.float64)], dim=1)
        s = self.moments(self.x, y)
        result = metrics(s, solve(s, .1), s.rms2())
        self.assertEqual(result["r2_excluded_coordinates"], 1)

    def test_scale_and_sample_duplication_do_not_change_alpha_solution(self):
        a = solve(self.moments(), .1)
        b = solve(self.moments(self.x.repeat(2,1), self.y.repeat(2,1)), .1)
        torch.testing.assert_close(a.weight, b.weight)
        torch.testing.assert_close(a.bias, b.bias)

    def test_zero_variance_fails_instead_of_adding_jitter(self):
        with self.assertRaisesRegex(ValueError, "degenerate"):
            solve(self.moments(torch.ones_like(self.x), self.y), .1)

    def test_nonfinite_data_rejected(self):
        self.x[0,0] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.moments()

    def test_alpha_selection_uses_development_and_smallest_tie(self):
        rows = [dict(alpha=.1, development_mse=1.), dict(alpha=0., development_mse=1.+1e-9),
                dict(alpha=1., development_mse=2.)]
        self.assertEqual(select_alpha(rows)["alpha"], 0.)

    def test_explicit_gradient_ridge_objective(self):
        result = solver_check(self.x, self.y)
        self.assertEqual(result["status"], "passed")
        self.assertAlmostEqual(result["closed_form_objective"], result["gradient_objective"], places=8)

    def test_serialized_statistics_round_trip(self):
        a = self.moments(); b = Moments.from_payload(a.payload())
        torch.testing.assert_close(solve(a,.1).weight, solve(b,.1).weight)

    def test_export_orientation_and_zero_optimizer_steps(self):
        maps = {h: Affine(torch.randn(d,d,dtype=torch.float64), torch.randn(d,dtype=torch.float64), {})
                for h,d in (("spatial",64),("pointer",256))}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"mapper.pt"
            export(p,maps,method="closed_form_ridge",fingerprint="test",metadata={})
            model,payload=load(p,"test")
            self.assertEqual(payload["optimizer_steps"],0)
            x=torch.randn(9,64)
            torch.testing.assert_close(model.feature(x), maps["spatial"](x), atol=1e-5, rtol=1e-5)
            self.assertTrue(p.with_suffix('.npz').exists())
            payload["optimizer_steps"]=1;torch.save(payload,p)
            with self.assertRaisesRegex(ValueError,"optimizer"):
                load(p)

    def test_export_rejects_adamw_without_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"optimizer"):
                export(Path(tmp)/'x.pt',StateMapper().maps(),method="adamw",fingerprint="x",metadata={})

    def test_fp32_model_preserves_input_dtype(self):
        model=StateMapper()
        x=torch.randn(1,1,2,64,64,64).bfloat16();p=torch.randn(1,1,2,256)
        y,q=model.translate_tensors(x,p)
        self.assertEqual(y.dtype,torch.bfloat16)
        torch.testing.assert_close(x,y)
        torch.testing.assert_close(p,q)


if __name__ == "__main__":
    unittest.main()
