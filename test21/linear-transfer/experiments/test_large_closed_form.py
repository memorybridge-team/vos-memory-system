import unittest

import torch
import torch.nn.functional as F

from large_closed_form import (GROUPS, Moments, Sums, merged, padded, per_feature_sse, solve, split_metrics,
                               stats_for, SPATIAL, POINTER, PAIRS)
from linear_spatial import explicit_rows, spatial_moments


def apply(export, x, p):
    """Same arithmetic as the live evaluator (large_vos_eval.py)."""
    sp, pt = export
    kernel = sp["weight"][:576].reshape(3, 3, 64, 64).permute(3, 2, 0, 1).contiguous()
    mean = x.mean((2, 3))
    out = F.conv2d(x, kernel, sp["bias"], padding=1) + (mean @ sp["weight"][576:640])[:, :, None, None]
    return out, torch.cat((p, mean), 1) @ pt["weight"] + pt["bias"]


class LargeClosedFormTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.k, self.h, self.w = 6, 5, 6
        shape = (self.k, 64, self.h, self.w)
        self.x = {m: torch.randn(shape, dtype=torch.float64) * s + o for m, s, o in (("S", 1., .5), ("B", .8, -1), ("L", 1.4, 2))}
        self.p = {m: torch.randn(self.k, 256, dtype=torch.float64) + i for i, m in enumerate("SBL")}
        self.cond = torch.tensor([True, False, False, True, False, False])
        self.sums = Sums(torch.device("cpu"))
        for group, mask in (("cond", self.cond), ("rest", ~self.cond)):
            self.sums.update(group, *(self.x[m][mask] for m in "SBL"), *(self.p[m][mask] for m in "SBL"))
        self.payload = self.sums.payload()["sums"]

    def rows(self, m):
        return self.x[m].permute(0, 2, 3, 1).reshape(-1, 64)

    def test_raw_sums_match_explicit_design(self):
        for group, mask in (("cond", self.cond), ("rest", ~self.cond)):
            x = {m: v[mask] for m, v in self.x.items()}
            p = {m: v[mask] for m, v in self.p.items()}
            n = x["S"].shape[0] * self.h * self.w
            ones = torch.ones(n, 1, dtype=torch.float64)
            d = torch.cat((explicit_rows(x["S"]), ones), 1)
            y = torch.cat([x[m].permute(0, 2, 3, 1).reshape(-1, 64) for m in "BL"], 1)
            t = self.payload[group]
            torch.testing.assert_close(t["S_sp_xx"], d.T @ d, rtol=1e-12, atol=1e-9)
            torch.testing.assert_close(t["S_sp_xy"], d.T @ y, rtol=1e-12, atol=1e-9)
            mean_b = x["B"].mean((2, 3)).repeat_interleave(self.h * self.w, 0)
            db = torch.cat((y[:, :64], mean_b, ones), 1)
            torch.testing.assert_close(t["B_sp_xx"], db.T @ db, rtol=1e-12, atol=1e-9)
            torch.testing.assert_close(t["B_sp_xy"], db.T @ y[:, 64:], rtol=1e-12, atol=1e-9)
            k1 = torch.ones(len(p["S"]), 1, dtype=torch.float64)
            dp = torch.cat((p["S"], x["S"].mean((2, 3)), k1), 1)
            torch.testing.assert_close(t["S_pt_xx"], dp.T @ dp, rtol=1e-12, atol=1e-9)
            torch.testing.assert_close(t["S_pt_xy"], dp.T @ torch.cat((p["B"], p["L"]), 1), rtol=1e-12, atol=1e-9)
            torch.testing.assert_close(t["yy_L_pt"], p["L"].T @ p["L"], rtol=1e-12, atol=1e-9)

    def test_centered_moments_match_linear_spatial(self):
        for group, mask in (("cond", self.cond), ("rest", ~self.cond)):
            for pair, dst in (("S2B", "B"), ("S2L", "L")):
                ours = stats_for(self.payload, pair, "spatial", "conv3_mean", group)
                ref = spatial_moments(self.x["S"][mask], self.x[dst][mask])
                self.assertEqual(ours.n, ref.n)
                for key in ("mx", "my", "xx", "xy", "yy"):
                    torch.testing.assert_close(getattr(ours, key), getattr(ref, key), rtol=1e-10, atol=1e-9)

    def test_solve_export_and_pooled_metrics(self):
        for pair in PAIRS:
            src, dst, _ = PAIRS[pair]
            for candidate in SPATIAL[src]["candidates"]:
                for pcand in POINTER["candidates"]:
                    parts = {g: stats_for(self.payload, pair, "spatial", candidate, g) for g in GROUPS}
                    pparts = {g: stats_for(self.payload, pair, "pointer", pcand, g) for g in GROUPS}
                    models = {g: solve(parts[g], 1e-3) for g in GROUPS}
                    pmodels = {g: solve(pparts[g], 1e-3) for g in GROUPS}
                    pred_x = torch.empty_like(self.x[dst])
                    pred_p = torch.empty_like(self.p[dst])
                    for g, mask in (("cond", self.cond), ("rest", ~self.cond)):
                        export = (padded(models[g], "spatial", candidate, src), padded(pmodels[g], "pointer", pcand, src))
                        a, b = apply(export, self.x[src][mask], self.p[src][mask])
                        pred_x[mask], pred_p[mask] = a, b
                    sse = (pred_x - self.x[dst]).square().sum()
                    centered = (self.x[dst] - self.x[dst].mean((0, 2, 3), keepdim=True)).square().sum()
                    m = split_metrics(parts, models)
                    self.assertAlmostEqual(m["r2"], 1 - float(sse / centered), places=10)
                    psse = (pred_p - self.p[dst]).square().sum()
                    pm = split_metrics(pparts, pmodels)
                    self.assertAlmostEqual(pm["mse"], float(psse) / pred_p.numel(), places=10)

    def test_merged_shared_equals_single_regression(self):
        shared = merged([stats_for(self.payload, "S2L", "spatial", "conv3", g) for g in GROUPS])
        ref = Moments(576, 64)
        ref.update(explicit_rows(self.x["S"], include_mean=False), self.rows("L"))
        a, b = solve(shared, 1e-3), solve(ref, 1e-3)
        torch.testing.assert_close(a.weight, b.weight, rtol=1e-8, atol=1e-8)
        self.assertAlmostEqual(float(per_feature_sse(shared, a).sum()), float(per_feature_sse(ref, b).sum()), places=8)


if __name__ == "__main__":
    unittest.main()
