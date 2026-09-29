"""Bit-exact integer cores of the chosen TinyBERT designs (the golden reference for compiled code).

Every function takes and returns int64 torch tensors of integer codes; the format of each code is
fixed by the quantization plan (lutc/intref/plan.py). The cores are the designs selected in
docs/*-report.md, with arithmetic identical to their verified study models (tests/test_intref.py
cross-checks them):

  softmax_log     softmax candidate A: exact 256-entry exp ROM on t (TF = 4 fraction bits, 16 log2
                  units), log-domain normalization with 16-entry tables, P as a U1.12 code
  layernorm_lut8  one-pass exact integer statistics, 256-entry 1/sqrt table, per-channel folded
                  gamma/beta, 12-bit output
  gelu_rh8        GELU(x) = ReLU(x) - h(|x|) with a 256-entry h table on [0, 4), 12-bit output
  requant         per-channel fixed-point rescale: (acc * M + B + 2**(sh-1)) >> sh, M in [2**14, 2**15]
  round_shift     power-of-two rescale with round-half-up: right shift by k (k > 0) or left shift by -k
"""

from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------- common rescales


def round_shift(v: torch.Tensor, k) -> torch.Tensor:
    """v * 2**-k rounded half up; k is an int or a tensor broadcastable to v (may be <= 0)."""
    k = torch.as_tensor(k, dtype=torch.int64)
    right = (v + (torch.ones_like(v) << (k.clamp(min=1) - 1))) >> k.clamp(min=1)
    return torch.where(k > 0, right, v << (-k).clamp(min=0))


def clamp_bits(v: torch.Tensor, bits: int) -> torch.Tensor:
    return v.clamp(-(1 << (bits - 1)), (1 << (bits - 1)) - 1)


REQ_MB = 15   # requant multiplier mantissa: M in [2**14, 2**15]


def make_requant(scale: torch.Tensor, bias: torch.Tensor, out_exp: int):
    """Integer constants mapping acc (real value acc * scale[c] + bias[c]) to codes of step 2**out_exp."""
    m = scale.double() / 2.0 ** out_exp
    sh = (REQ_MB - 1) - torch.floor(torch.log2(m)).to(torch.int64)
    if int(sh.min()) < 1:
        raise ValueError("requant scale too large for the multiplier format")
    M = torch.round(m * torch.exp2(sh.double())).to(torch.int64)
    B = torch.round(bias.double() / 2.0 ** out_exp * torch.exp2(sh.double())).to(torch.int64)
    return M, B, sh


def requant(acc: torch.Tensor, M: torch.Tensor, B: torch.Tensor, sh: torch.Tensor) -> torch.Tensor:
    return (acc * M + B + (torch.ones_like(sh) << (sh - 1))) >> sh


def int_matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Exact integer x @ w.T for small integer codes (float64 is exact below 2**53)."""
    return torch.round(torch.matmul(x.double(), w.double().t())).to(torch.int64)


# ---------------------------------------------------------------- softmax candidate A

SM_TF, SM_EF = 4, 12
SM_TB = 4 + SM_TF
SM_TMAX = (1 << SM_TB) - 1
SM_ONE = 1 << SM_EF


def _frac_mid(j):
    return j / 16 + (1 / 16 - 2.0 ** -SM_TF) / 2


SM_ROM = [round(2 ** (-c / (1 << SM_TF)) * SM_ONE) for c in range(1 << SM_TB)]
SM_A4 = [round(2 ** (-_frac_mid(j)) * SM_ONE) for j in range(16)]
SM_L4 = [round(math.log2(1 + (j + 0.5) / 16) * (1 << SM_TF)) for j in range(16)]
SM_TMUL_BITS = 20   # score-to-t constant multiplier fraction bits


def softmax_t(scores: torch.Tensor, live: torch.Tensor, mt: int) -> torch.Tensor:
    """t = round((row max - S) * c) clamped to [0, TMAX]; mt = round(c * 2**SM_TMUL_BITS), c = the
    score scale times log2(e) times 2**TF. scores: integer QK^T; live: bool key mask."""
    neg = torch.iinfo(torch.int64).min // 4
    smax = torch.where(live, scores, torch.full_like(scores, neg)).amax(-1, keepdim=True)
    d = (smax - scores) * mt
    t = (d + (1 << (SM_TMUL_BITS - 1))) >> SM_TMUL_BITS
    return t.clamp(0, SM_TMAX)


def softmax_log(t: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
    """Softmax candidate A on t codes; returns P as U1.12 codes (0 for dead keys)."""
    rom = torch.tensor(SM_ROM, dtype=torch.int64)
    a4 = torch.tensor(SM_A4, dtype=torch.int64)
    l4 = torch.tensor(SM_L4, dtype=torch.int64)
    e = torch.where(live, rom[t], torch.zeros_like(t))
    s = e.sum(-1, keepdim=True).clamp(min=1)
    msb = torch.floor(torch.log2(s.double())).to(torch.int64)
    msb = torch.where((torch.ones_like(msb) << msb) > s, msb - 1,
                      torch.where((torch.ones_like(msb) << (msb + 1)) <= s, msb + 1, msb))
    f16 = ((s - (torch.ones_like(msb) << msb)) << 16) >> msb
    y = (t + ((msb - SM_EF) << SM_TF) + l4[f16 >> 12]).clamp(min=0)
    yn, yf = y >> SM_TF, y & ((1 << SM_TF) - 1)
    p = torch.where(yn > SM_EF, torch.zeros_like(y), a4[yf >> (SM_TF - 4)] >> yn.clamp(max=SM_EF))
    return torch.where(live, p, torch.zeros_like(p))


# ---------------------------------------------------------------- LayerNorm, 256-entry 1/sqrt table

LN_D, LN_MB, LN_RB, LN_NZ, LN_Z, LN_OUT, LN_AW, LN_XB = 312, 16, 16, 12, 12, 12, 16, 20


def ln_table(b: int = 8):
    t = torch.zeros(1 << b, dtype=torch.int64)
    for i in range(1 << (b - 2), 1 << b):
        t[i] = round(2 ** LN_RB / math.sqrt((i + 0.5) * 2 ** (2 - b)))
    return t


_LN_TAB = ln_table(8)


def _shift(v, s):
    return torch.where(s >= 0, v >> s.clamp(min=0), v << (-s).clamp(min=0))


def layernorm_lut8(q: torch.Tensor, Aq: torch.Tensor, B: torch.Tensor, ga: int) -> torch.Tensor:
    """q: 20-bit input codes [..., 312]; returns 12-bit output codes."""
    D = LN_D
    S = q.sum(-1, keepdim=True)
    V = (D * (q * q).sum(-1, keepdim=True) - S * S).clamp(min=1)
    p = torch.floor(torch.log2(V.double())).to(torch.int64)
    p = torch.where((torch.ones_like(p) << p) > V, p - 1, torch.where((torch.ones_like(p) << (p + 1)) <= V, p + 1, p))
    e = p - (p & 1)
    mf = _shift(V, e - LN_MB)
    rq = _LN_TAB[mf >> (LN_MB + 2 - 8)]
    npv = _shift(D * q - S, e // 2 - LN_NZ)
    zq = (npv * rq) >> (LN_RB + LN_NZ - LN_Z)
    s2 = LN_Z - ga
    y = ((zq * Aq + (1 << (s2 - 1))) >> s2) + B
    return clamp_bits(y, LN_OUT)


# ---------------------------------------------------------------- GELU, ReLU - h(|x|), 256-entry h table

G_XB, G_YB, G_IR = 16, 12, 12
G_WIN = 4 << G_IR


def _h(a):
    return a * 0.5 * math.erfc(a / math.sqrt(2))


G_HTAB = torch.tensor([round(_h((j + 0.5) * 4 / 256) * 2 ** G_IR) for j in range(256)], dtype=torch.int64)


def gelu_rh8(X: torch.Tensor, fi: int, fo: int) -> torch.Tensor:
    """X: 16-bit input codes (x = X * 2**-fi); returns 12-bit codes (y = Y * 2**-fo)."""
    XA = X << (G_IR - fi)
    a = XA.abs()
    relu = XA.clamp(min=0)
    j = a.clamp(max=G_WIN - 1) >> (G_IR + 2 - 8)
    v = torch.where(a < G_WIN, relu - G_HTAB[j], relu)
    rsh = G_IR - fo
    return clamp_bits((v + (1 << (rsh - 1))) >> rsh, G_YB)
