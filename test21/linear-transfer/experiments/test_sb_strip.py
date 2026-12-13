import unittest

import torch

from large_closed_form import GROUPS, Sums, merged, padded, per_feature_sse, solve, stats_for
from linear_spatial import explicit_rows
import sb_strip_closed_form as sb
import strip_translate as st


class StripTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.k, self.h, self.w = 8, 5, 6
        shape = (self.k, 64, self.h, self.w)
        self.xS = torch.randn(shape, dtype=torch.float64) + .5
        self.xB = torch.randn(shape, dtype=torch.float64) * .8 - 1
        self.pS, self.pB = torch.randn(self.k, 256, dtype=torch.float64), torch.randn(self.k, 256, dtype=torch.float64) + 1
        self.cond = torch.tensor([True, False, False, False, True, False, False, False])
        self.consts = {m: dict(embed=torch.randn(64, dtype=torch.float64), ptr=torch.randn(256, dtype=torch.float64) * 3) for m in "SB"}
        self.decisions = dict(S_cond=True, S_rest=True, B_cond=True, B_rest=True)
        self.cpu = torch.device("cpu")

    def item(self, flag_s=(), flag_b=()):
        """Case item; the listed records carry the model's constants (embedding on every position, pointer)."""
        xS, xB, pS, pB = self.xS.clone(), self.xB.clone(), self.pS.clone(), self.pB.clone()
        for i in flag_s:
            xS[i] += self.consts["S"]["embed"][:, None, None]
            pS[i] = self.consts["S"]["ptr"]
        for i in flag_b:
            xB[i] += self.consts["B"]["embed"][:, None, None]
            pB[i] = self.consts["B"]["ptr"]
        return dict(cond=self.cond, xS=xS, xB=xB, pS=pS, pB=pB)

    def run_sums(self, item, variants=("plain", "strip")):
        sums = {v: sb.PairSums(self.cpu) for v in variants}
        table = {g: torch.zeros(4, dtype=torch.int64) for g in GROUPS}
        sb.add_case(item, sums, self.consts, self.decisions, self.cpu, table)
        return {v: s.payload() for v, s in sums.items()}, table

    def cfg(self, **gates):
        c = dict(e_S=self.consts["S"]["embed"], e_B=self.consts["B"]["embed"], nop_S=self.consts["S"]["ptr"],
                 nop_B=self.consts["B"]["ptr"], S_cond=True, S_rest=True, B_cond=True, B_rest=True)
        c.update(gates)
        return c

    def test_plain_sums_equal_large_closed_form(self):
        item = self.item()
        ref = Sums(self.cpu)
        for group, mask in (("cond", self.cond), ("rest", ~self.cond)):
            ref.update(group, self.xS[mask], self.xB[mask], self.xB[mask], self.pS[mask], self.pB[mask], self.pB[mask])
        old = ref.payload()["sums"]
        new, _ = self.run_sums(item, ("plain",))
        for g in GROUPS:
            for key, cols in (("S_sp_xx", None), ("S_sp_xy", slice(0, 64)), ("yy_B_sp", None), ("S_pt_xx", None),
                              ("S_pt_xy", slice(0, 256)), ("yy_B_pt", None)):
                want = old[g][key] if cols is None else old[g][key][:, cols]
                torch.testing.assert_close(new["plain"]["sums"][g][key], want, rtol=1e-12, atol=1e-9)

    def test_strip_without_flagged_records_equals_plain(self):
        new, table = self.run_sums(self.item())
        self.assertEqual(sum(int(table[g][1:].sum()) for g in GROUPS), 0)
        for g in GROUPS:
            for key, v in new["plain"]["sums"][g].items():
                torch.testing.assert_close(new["strip"]["sums"][g][key], v, rtol=1e-12, atol=1e-9)
        self.assertEqual(new["strip"]["pointer_records"], new["plain"]["pointer_records"])

    def test_strip_sums_match_explicit_design(self):
        flag_s, flag_b = (1, 4, 6), (2, 4, 5)
        new, table = self.run_sums(self.item(flag_s, flag_b), ("strip",))
        cond = self.cond
        for group, mask in (("cond", cond), ("rest", ~cond)):
            ids = mask.nonzero()[:, 0].tolist()
            xs = torch.stack([self.xS[i] + (0 if i not in flag_s else 0) for i in ids])  # content as generated, no embedding
            xb = torch.stack([self.xB[i] for i in ids])
            n = len(ids) * self.h * self.w
            d = torch.cat((explicit_rows(xs), torch.ones(n, 1, dtype=torch.float64)), 1)
            y = xb.permute(0, 2, 3, 1).reshape(-1, 64)
            t = new["strip"]["sums"][group]
            torch.testing.assert_close(t["S_sp_xx"], d.T @ d, rtol=1e-12, atol=1e-9)
            torch.testing.assert_close(t["S_sp_xy"], d.T @ y, rtol=1e-12, atol=1e-9)
            both = [i for i in ids if i not in flag_s and i not in flag_b]
            dp = torch.cat((self.pS[both], self.xS[both].mean((2, 3)), torch.ones(len(both), 1, dtype=torch.float64)), 1)
            torch.testing.assert_close(t["S_pt_xx"], dp.T @ dp, rtol=1e-12, atol=1e-9)
            torch.testing.assert_close(t["S_pt_xy"], dp.T @ self.pB[both], rtol=1e-12, atol=1e-9)
            self.assertEqual(new["strip"]["pointer_records"][group], len(both))

    def test_embedding_is_removed_only_where_confirmed(self):
        flag_s = (1, 4)
        item = self.item(flag_s)
        self.decisions = dict(S_cond=False, S_rest=True, B_cond=True, B_rest=True)
        sums, _ = self.run_sums(item, ("strip",))
        cond_ids = self.cond.nonzero()[:, 0].tolist()
        xs = torch.stack([item["xS"][i] for i in cond_ids])  # cond group not confirmed: record 4 keeps its embedding
        d = torch.cat((explicit_rows(xs), torch.ones(len(cond_ids) * self.h * self.w, 1, dtype=torch.float64)), 1)
        torch.testing.assert_close(sums["strip"]["sums"]["cond"]["S_sp_xx"], d.T @ d, rtol=1e-12, atol=1e-9)

    def test_translate_matches_matrix_form_and_adds_target_constants(self):
        torch.manual_seed(2)
        sp = dict(weight=torch.randn(640, 64, dtype=torch.float64) * .05, bias=torch.randn(64, dtype=torch.float64))
        pt = dict(weight=torch.randn(320, 256, dtype=torch.float64) * .05, bias=torch.randn(256, dtype=torch.float64))
        flag_s = (1, 4, 6)
        item = self.item(flag_s)
        cfg = self.cfg()
        res = st.translate(item["xS"], item["pS"], self.cond, sp, pt, cfg)
        for i in range(self.k):
            flagged = i in flag_s
            x = self.xS[i:i + 1]  # embedding-free content
            want = (explicit_rows(x) @ sp["weight"] + sp["bias"]).reshape(1, self.h, self.w, 64).permute(0, 3, 1, 2)
            torch.testing.assert_close(res["content"][i:i + 1], want, rtol=1e-9, atol=1e-9)
            self.assertEqual(bool(res["flag"][i]), flagged)
            if flagged:
                torch.testing.assert_close(res["raw"][i:i + 1], want + cfg["e_B"][None, :, None, None], rtol=1e-9, atol=1e-9)
                torch.testing.assert_close(res["ptr"][i], cfg["nop_B"], rtol=0, atol=0)
            else:
                torch.testing.assert_close(res["raw"][i:i + 1], want, rtol=1e-9, atol=1e-9)
                want_ptr = torch.cat((self.pS[i:i + 1], x.mean((2, 3))), 1) @ pt["weight"] + pt["bias"]
                torch.testing.assert_close(res["ptr"][i:i + 1], want_ptr, rtol=1e-9, atol=1e-9)

    def test_translate_without_flagged_records_equals_plain_map(self):
        sp = dict(weight=torch.randn(640, 64, dtype=torch.float64) * .05, bias=torch.randn(64, dtype=torch.float64))
        pt = dict(weight=torch.randn(320, 256, dtype=torch.float64) * .05, bias=torch.randn(256, dtype=torch.float64))
        res = st.translate(self.xS, self.pS, self.cond, sp, pt, self.cfg())
        torch.testing.assert_close(res["raw"], st.conv_map(sp, self.xS), rtol=0, atol=0)
        torch.testing.assert_close(res["ptr"], st.pointer_map(pt, self.pS, self.xS), rtol=0, atol=0)

    def test_gate_off_keeps_embedding_and_gain_keeps_the_constant(self):
        sp = dict(weight=torch.randn(640, 64, dtype=torch.float64) * .05, bias=torch.randn(64, dtype=torch.float64))
        pt = dict(weight=torch.randn(320, 256, dtype=torch.float64) * .05, bias=torch.randn(256, dtype=torch.float64))
        item = self.item((1, 4))
        off = st.translate(item["xS"], item["pS"], self.cond, sp, pt, self.cfg(S_cond=False, B_cond=False))
        on = st.translate(item["xS"], item["pS"], self.cond, sp, pt, self.cfg())
        # record 4 is conditioning: with its gates off the embedding stays in the input and is not added to the output
        self.assertFalse(torch.allclose(off["content"][4], on["content"][4]))
        torch.testing.assert_close(off["raw"][4], off["content"][4])
        torch.testing.assert_close(off["raw"][1], on["raw"][1])
        gain = torch.full((1, 64, 1, 1), 1.3, dtype=torch.float64)
        g = st.translate(item["xS"], item["pS"], self.cond, sp, pt, self.cfg(), gain=gain)
        # the target's embedding is added after the gain, so it is not scaled
        torch.testing.assert_close(g["raw"][1] - self.consts["B"]["embed"][:, None, None], g["content"][1], rtol=1e-12, atol=1e-12)
        # the gain changes the spread around the record mean, not the record mean
        torch.testing.assert_close(g["content"].mean((2, 3)), on["content"].mean((2, 3)), rtol=1e-10, atol=1e-10)

    def test_stripped_fit_error_equals_direct_prediction_error(self):
        """Sums -> solve -> export -> translate: the SSE the statistics promise is the SSE the evaluator produces."""
        flag_s, flag_b = (1, 4, 6), (2, 4, 5)
        item = self.item(flag_s, flag_b)
        stats, _ = self.run_sums(item, ("strip",))
        sums = stats["strip"]["sums"]
        spatial = merged([stats_for(sums, "S2B", "spatial", "conv3_mean", g) for g in GROUPS])
        pointer = merged([stats_for(sums, "S2B", "pointer", "pointer_mean", g) for g in GROUPS])
        sm, pm = solve(spatial, 1e-3), solve(pointer, 1e-3)
        sp, pt = padded(sm, "spatial", "conv3_mean", "S"), padded(pm, "pointer", "pointer_mean", "S")
        res = st.translate(item["xS"], item["pS"], self.cond, sp, pt, self.cfg())
        content_target = self.xB.clone()  # the embedding-free target is the generated content
        sse = float((res["content"] - content_target).square().sum())
        self.assertAlmostEqual(sse, float(per_feature_sse(spatial, sm).sum()), places=6)
        real = [i for i in range(self.k) if i not in flag_s and i not in flag_b]
        sse_p = float((res["ptr"][real] - self.pB[real]).square().sum())
        self.assertAlmostEqual(sse_p, float(per_feature_sse(pointer, pm).sum()), places=6)

    def test_no_object_rule(self):
        p = self.pS.clone()
        p[3] = self.consts["S"]["ptr"] + 1e-6
        flags = st.no_object(p, self.consts["S"]["ptr"])
        self.assertEqual(flags.tolist(), [False, False, False, True, False, False, False, False])


if __name__ == "__main__":
    unittest.main()
