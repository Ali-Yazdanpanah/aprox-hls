"""The golden integer cores (lutc.intref.ops) equal the study models whose RTL was verified."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from lutc.intref import ops  # noqa: E402


def test_softmax_log_matches_study_model():
    import softmax_scale128 as SM
    rng = random.Random(1)
    for _ in range(200):
        n = rng.choice((1, 2, 5, 25, 64, 128))
        t = [rng.choice((0, 255, rng.randint(0, 255))) for _ in range(n)]
        t[rng.randrange(n)] = 0                       # the row max has t = 0
        s = sum(SM.exp_code("rom", x) for x in t)
        want = [SM.norm_code("log", s, x) for x in t]
        got = ops.softmax_log(torch.tensor([t]), torch.ones(1, n, dtype=torch.bool))[0].tolist()
        assert got == want


def test_softmax_t_masks_dead_keys():
    s = torch.tensor([[5, 3, -100, 7]])
    live = torch.tensor([[True, True, False, False]])
    t = ops.softmax_t(s, live, mt=1 << ops.SM_TMUL_BITS)
    assert t[0, :2].tolist() == [0, 2]


def test_layernorm_lut8_matches_study_model():
    import layernorm_hw as LH
    const = LH.constants()[LH.RTL_INSTANCE]
    rng = random.Random(2)
    const0 = dict(const, alpha=[0] * ops.LN_D)
    for r in range(20):
        scale = rng.choice([4, 64, 1024, 16384, 200000])
        row = [max(-(1 << 19), min((1 << 19) - 1, int(rng.gauss(0, scale)))) for _ in range(ops.LN_D)]
        want = LH.ln_row(row, "u20", "lut8", False, const0)
        got = ops.layernorm_lut8(torch.tensor([row]), torch.tensor(const["Aq"]), torch.tensor(const["B"]),
                                 const["ga"])[0].tolist()
        assert got == want


def test_gelu_rh8_matches_study_model_exhaustively():
    import gelu_hw as G
    fi, fo = G.formats()
    X = torch.arange(-(1 << 15), 1 << 15, dtype=torch.int64)
    for i in range(4):
        assert torch.equal(ops.gelu_rh8(X, fi[i], fo[i]), G.model("rh8", X, fi[i], fo[i]))


def test_requant_error_bound():
    """Rounding (1/2 LSB) plus the multiplier's relative error (M has REQ_MB bits, M >= 2**(REQ_MB-1))."""
    g = torch.Generator().manual_seed(3)
    scale = torch.rand(64, generator=g, dtype=torch.float64) * 1e-3 + 1e-6
    bias = torch.randn(64, generator=g, dtype=torch.float64)
    M, B, sh = ops.make_requant(scale, bias, -7)
    acc = torch.randint(-(1 << 20), 1 << 20, (100, 64), generator=g)
    exact = (acc.double() * scale + bias) / 2.0 ** -7
    err = (ops.requant(acc, M, B, sh).double() - exact).abs()
    bound = 0.5 + 1.0 + exact.abs() * 2.0 ** -(ops.REQ_MB - 1)
    assert bool((err <= bound).all())


def test_round_shift():
    v = torch.tensor([5, -5, 6, 7])
    assert ops.round_shift(v, 1).tolist() == [3, -2, 3, 4]
    assert ops.round_shift(v, torch.tensor([0, -2, 1, 2])).tolist() == [5, -20, 3, 2]
