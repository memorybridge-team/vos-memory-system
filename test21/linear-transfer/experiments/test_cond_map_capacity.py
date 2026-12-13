import unittest

import torch

from cond_map_capacity import CANDIDATES, INNER, cols, design, moments
from large_closed_form import shifted_design
from linear_transfer.regression import Moments


class CondMapCapacityTest(unittest.TestCase):
    def test_design_and_moments(self):
        torch.manual_seed(0)
        sums = dict(xx=torch.zeros(1921, 1921, dtype=torch.float64), xy=torch.zeros(1921, 64, dtype=torch.float64),
                    y2=torch.zeros(64, dtype=torch.float64))
        rows, targets = [], []
        for _ in range(3):
            x = torch.randn(64, 6, 7, dtype=torch.float64) + .5
            p = torch.randn(256, dtype=torch.float64)
            y = (torch.randn(64, 6, 7, dtype=torch.float64) * 2 + 1).reshape(64, -1).T
            a = design(x, p)
            # The 3x3 block is exactly the design of large_closed_form (same (dy, dx, channel) order).
            self.assertTrue(torch.equal(a[:, cols(INNER)], shifted_design(x[None])))
            self.assertTrue(torch.allclose(a[:, 1600:1664], x.mean((1, 2)).expand(42, 64)))
            self.assertTrue(torch.equal(a[:, 1664:1920], p.expand(42, 256)))
            sums["xx"] += a.T @ a
            sums["xy"] += a.T @ y
            sums["y2"] += y.square().sum(0)
            rows.append(a)
            targets.append(y)
        rows, targets = torch.cat(rows), torch.cat(targets)
        for name, idx in CANDIDATES.items():
            got, ref = moments(sums, idx), Moments(len(idx), 64)
            ref.update(rows[:, idx], targets)
            self.assertEqual(got.n, ref.n)
            for field in ("mx", "my", "xx", "xy", "yy"):
                torch.testing.assert_close(getattr(got, field), getattr(ref, field), rtol=0, atol=1e-8, msg=f"{name} {field}")


if __name__ == "__main__":
    unittest.main()
