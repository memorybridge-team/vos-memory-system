"""strip: token of the v5 evaluator. Needs the design review environment (jf_eval, unseen_eval) and, as
the evaluator itself, LIN_RUN / LIN_MAPPERS; runs on CPU.

  LIN_RUN=/tmp/x LIN_MAPPERS=$W/vos/mappers_fp32.pt LIN_TARGET=base python -m unittest test_strip_token
"""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

os.environ.setdefault("LIN_TARGET", "base")
TMP = tempfile.mkdtemp()
os.environ.setdefault("LIN_RUN", TMP)
plain = torch.load(os.environ["LIN_MAPPERS"], map_location="cpu", weights_only=True)
torch.manual_seed(3)
CFG = dict(e_S=torch.randn(64), e_B=torch.randn(64), nop_S=torch.randn(256) * 3, nop_B=torch.randn(256) * 3,
           S_cond=False, S_rest=True, B_cond=False, B_rest=True)
os.environ["LIN_STRIP_MAPPERS"] = str(Path(TMP) / "strip.pt")
os.environ["LIN_STRIP_GAINS"] = str(Path(TMP) / "gain.pt")
torch.save(dict(maps=plain["maps"], contract=plain["contract"], strip=CFG), os.environ["LIN_STRIP_MAPPERS"])
GAIN = torch.rand(64) + .5
torch.save({"S2B:conv3_mean": GAIN}, os.environ["LIN_STRIP_GAINS"])
Path(os.environ["LIN_STRIP_GAINS"]).with_suffix(".json").write_text(json.dumps(dict(maps={"S2B:conv3_mean": dict(gain_scalar=1.2)})))

import large_vos_eval as ev  # noqa: E402


def state(flagged=()):
    p = torch.randn(1, 1, 6, 256)
    x = torch.randn(1, 1, 6, 64, 64, 64).bfloat16()
    for i in flagged:
        p[0, 0, i] = CFG["nop_S"]
    return SimpleNamespace(spatial_memory=x, object_pointer=p, is_conditioning=torch.tensor([[[True, False, False, False, False, False]]]))


class StripTokenTest(unittest.TestCase):
    cpu = torch.device("cpu")
    plain_token = "lin:S2B:conv3_mean:pointer_mean:shared"

    def test_no_flagged_record_equals_the_unwrapped_token(self):
        s = state()
        a, b = ev.linear(self.cpu, self.plain_token, s)
        c, d = ev.resolve(SimpleNamespace(device=self.cpu), "strip:" + self.plain_token, s, None)
        torch.testing.assert_close(c, a, rtol=0, atol=0)
        torch.testing.assert_close(d, b, rtol=0, atol=0)

    def test_flagged_records_get_the_target_constants(self):
        s = state(flagged=(1, 3))
        a, b = ev.linear(self.cpu, self.plain_token, s)
        c, d = ev.strip_linear(self.cpu, self.plain_token, s)
        for i in (1, 3):
            torch.testing.assert_close(d[i], CFG["nop_B"])
        for i in (0, 2, 4, 5):
            torch.testing.assert_close(c[i], a[i], rtol=0, atol=0)
            torch.testing.assert_close(d[i], b[i], rtol=0, atol=0)
        self.assertFalse(torch.allclose(c[1], a[1]))

    def test_gain_tokens(self):
        s = state(flagged=(2,))
        base, _ = ev.strip_linear(self.cpu, self.plain_token, s)
        vm, _ = ev.strip_linear(self.cpu, self.plain_token + ":vm", s)
        one, _ = ev.strip_linear(self.cpu, self.plain_token + ":1.0", s)
        torch.testing.assert_close(one, base, rtol=1e-5, atol=1e-5)
        centre = base.mean((2, 3), keepdim=True)
        torch.testing.assert_close(vm, centre + GAIN[None, :, None, None] * (base - centre), rtol=1e-5, atol=1e-5)
        vs, _ = ev.strip_linear(self.cpu, self.plain_token + ":vs", s)
        torch.testing.assert_close(vs, centre + 1.2 * (base - centre), rtol=1e-5, atol=1e-5)

    def test_wrong_token_is_refused(self):
        with self.assertRaises(ValueError):
            ev.strip_linear(self.cpu, "lin:S2B:conv3_mean:pointer_mean:cond", state())
        with self.assertRaises(ValueError):
            ev.strip_linear(self.cpu, "lin:S2L:conv3_mean:pointer_mean:shared", state())


if __name__ == "__main__":
    unittest.main()
