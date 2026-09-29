"""Whole-model SST-2 accuracy with the chosen integer designs for every operation active together.

Each operation was studied alone with the rest of TinyBERT in FP32 (docs/*-report.md). This run
switches them on cumulatively, using the same bit-exact integer models:

  attn      QKᵀ and P·V with INT8 Q, K, V (per-layer power-of-two scales, scripts/attn_stats.py);
            P as the softmax emits it (8-bit code when softmax is exact)
  softmax   softmax integer model from scripts/softmax_scale128.py ("log": candidate A, log-domain
            normalize, 12-bit P; "b2": base-2 exp table, 12-bit P); P then goes to a 12-bit-P P·V
            engine, or is re-coded as 4-bit log2 P for the shift-add engine
  layernorm scripts/layernorm_hw.py torch_model (all 9 LayerNorms)
  gelu      scripts/gelu_hw.py model (all 4 GELUs)
  linear    every encoder Linear (24) in INT8: weights per output channel (max-abs), activations
            per tensor with a power-of-two range
  centroid  alternative to `linear`: every encoder Linear's input replaced by its nearest INT8
            centroid pair (64 centroids per position, L-infinity), weights exact -- the LUT-DAG method

Ranges and codebooks are calibrated on SST-2 training sentences (256 for ranges, 64 for codebooks).
Pooler and classifier stay FP32.
"""

from __future__ import annotations

import json
import math
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attn_stats as A  # noqa: E402
import gelu_hw as G  # noqa: E402
import layernorm_hw as LH  # noqa: E402
import layernorm_stats as LS  # noqa: E402
import softmax_scale128 as SM  # noqa: E402

ROOT = LS.ROOT
OUT = ROOT / "docs/measurements/wholemodel-accuracy--tinybert-sst2.json"


# ---------------------------------------------------------------- patches

def attention_patch(model, R, softmax_kind=None, p_code=None, qk_bits=8):
    """Replace every self-attention forward. softmax_kind None = exact; p_code: None (as emitted),
    'u8' or 'log4'. Returns an undo function."""
    import torch
    smx = SM.torch_model(softmax_kind) if softmax_kind else None

    def forward(self, hidden_states, attention_mask=None, *args, **kwargs):
        b, n, _ = hidden_states.shape
        li = self._lutc_layer

        def split(x):
            return x.view(b, n, A.HEADS, A.DH).transpose(1, 2)

        q = A.qsym(split(self.query(hidden_states)), qk_bits, R["q"][li])
        k = A.qsym(split(self.key(hidden_states)), qk_bits, R["k"][li])
        v = A.qsym(split(self.value(hidden_states)), 8, R["v"][li])
        s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(A.DH)
        if attention_mask is not None:
            s = s + attention_mask
        p = smx(s) if smx else torch.softmax(s, dim=-1)
        if p_code:
            p = A.qp(p, p_code)
        o = torch.matmul(p, v).permute(0, 2, 1, 3).contiguous().view(b, n, A.HEADS * A.DH)
        return o, p

    saved = []
    for i, layer in enumerate(model.bert.encoder.layer):
        sa = layer.attention.self
        sa._lutc_layer = i
        saved.append((sa, sa.forward))
        sa.forward = types.MethodType(forward, sa)

    def undo():
        for sa, f in saved:
            sa.forward = f
    return undo


def layernorm_patch(kind):
    import torch
    fn, cnt = LH.torch_model(kind, LH.constants())
    orig = torch.nn.functional.layer_norm
    cnt[0] = 0
    torch.nn.functional.layer_norm = fn

    def undo():
        torch.nn.functional.layer_norm = orig
    return undo


def gelu_patch(model, method):
    import torch
    fi, fo = G.formats()
    lo, hi = -(1 << (G.XB - 1)), (1 << (G.XB - 1)) - 1
    mods = [layer.intermediate for layer in model.bert.encoder.layer]
    orig = [m.intermediate_act_fn.act for m in mods]
    for i, m in enumerate(mods):
        def act(x, i=i):
            X = torch.clamp(torch.round(x.double() * 2 ** fi[i]), lo, hi).long()
            return (G.model(method, X, fi[i], fo[i]).double() * 2.0 ** -fo[i]).to(x.dtype)
        m.intermediate_act_fn.act = act

    def undo():
        for m, o in zip(mods, orig):
            m.intermediate_act_fn.act = o
    return undo


def encoder_linears(model):
    import torch
    return [(n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.startswith("bert.encoder.")]


def linear_int8_patch(model, act_range):
    """INT8 weights (per output channel) and INT8 activations (per tensor, power-of-two range)."""
    import torch
    saved = []
    for name, m in encoder_linears(model):
        w = m.weight.data
        sc = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
        wq = torch.clamp(torch.round(w / sc), -127, 127) * sc
        r = act_range[name]

        def forward(self, x, wq=wq, r=r):
            return torch.nn.functional.linear(A.qsym(x, 8, r), wq, self.bias)
        saved.append((m, m.forward))
        m.forward = types.MethodType(forward, m)

    def undo():
        for m, f in saved:
            m.forward = f
    return undo


def fit_codebooks(points, count=64, fit_cap=8192):
    """One position-specific INT8 codebook per activation pair (as scripts/centroid_wholemodel_accuracy.py
    on the dag-interpreter branch)."""
    import torch
    from coquant_codebook import kmeans_codebook, subsample
    pairs = points.reshape(-1, points.shape[-1] // 2, 2)
    scales, cents = [], []
    for pos in range(pairs.shape[1]):
        col = pairs[:, pos, :].contiguous()
        scale = max(float(col.abs().max()) / 127, 1e-12)
        book = kmeans_codebook(subsample(col, fit_cap), count)
        scales.append(scale)
        cents.append(torch.round(book / scale).clamp(-128, 127).to(torch.int32))
    return dict(scales=torch.tensor(scales, dtype=points.dtype), centroids=torch.stack(cents))


def centroidize(value, book, chunk=256):
    import torch
    pc = value.shape[-1] // 2
    scales, cents = book["scales"].to(value.dtype), book["centroids"]
    flat = value.reshape(-1, pc, 2)
    out = torch.empty_like(flat)
    idx = torch.arange(pc)[None, :]
    for s0 in range(0, flat.shape[0], chunk):
        blk = flat[s0:s0 + chunk]
        codes = torch.round(blk / scales[None, :, None]).clamp(-128, 127).to(torch.int32)
        dist = (codes[:, :, None, :] - cents[None, :, :, :]).abs().amax(dim=-1)
        out[s0:s0 + chunk] = cents[idx, dist.argmin(dim=-1)].to(value.dtype) * scales[None, :, None]
    return out.reshape_as(value)


def centroid_patch(model, books):
    import torch
    saved = []
    for name, m in encoder_linears(model):
        book = books[name]

        def forward(self, x, book=book):
            return torch.nn.functional.linear(centroidize(x, book), self.weight, self.bias)
        saved.append((m, m.forward))
        m.forward = types.MethodType(forward, m)

    def undo():
        for m, f in saved:
            m.forward = f
    return undo


# ---------------------------------------------------------------- run

def main() -> None:
    torch, model, batches = LS.load()
    from lutc.trained_benchmark import _mcnemar_exact
    torch.manual_seed(0)
    R = json.loads(A.OUT.read_text())["calibrated_range"]

    def predict():
        preds, labels = [], []
        with torch.inference_mode():
            for bt in batches:
                preds += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
                labels += bt["labels"].tolist()
        return preds, labels

    ref, labels = predict()
    fp32 = sum(p == l for p, l in zip(ref, labels))
    print(f"fp32 {100 * fp32 / len(labels):.2f}%", flush=True)

    # calibration: linear input ranges (256 train sentences), centroid codebooks (64 train sentences, live tokens)
    lin = encoder_linears(model)
    amax = {n: 0.0 for n, _ in lin}
    grab = {n: [] for n, _ in lin}
    mask = {}

    def hook(name, keep):
        def f(_m, inputs):
            x = inputs[0]
            amax[name] = max(amax[name], float(x.abs().max()))
            if keep:
                grab[name].append(x[mask["m"].bool()].detach().clone())
        return f

    for split, limit, keep in (("train", 256, False), ("train", 64, True)):
        _, _, cb = LS.load(split, limit)
        hs = [m.register_forward_pre_hook(hook(n, keep)) for n, m in lin]
        with torch.inference_mode():
            for bt in cb:
                mask["m"] = bt["attention_mask"]
                model(**{k: v for k, v in bt.items() if k != "labels"})
        for h in hs:
            h.remove()
    act_range = {n: A.pow2(v) for n, v in amax.items()}
    t0 = time.time()
    books = {n: fit_codebooks(torch.cat(grab[n])) for n, _ in lin}
    print(f"codebooks fitted in {time.time() - t0:.0f} s", flush=True)

    rows = []

    def measure(label, ops):
        undo = []
        try:
            for op in ops:
                undo.append(op())
            pr, _ = predict()
        finally:
            for u in reversed(undo):
                u()
        c = sum(p == l for p, l in zip(pr, labels))
        fl = sum(a != b for a, b in zip(pr, ref))
        g = (fl + c - fp32) // 2
        rows.append(dict(config=label, correct=c, accuracy=c / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g),
                         delta_pp=100 * (c - fp32) / len(labels)))
        print(f"{label:62s} {100 * c / len(labels):6.2f}%  flips {fl:3d}  p={rows[-1]['mcnemar_p']:.3f}", flush=True)

    attn_x = lambda: attention_patch(model, R, None, "u8")                       # noqa: E731
    attn_a = lambda: attention_patch(model, R, "log")                            # noqa: E731  softmax A, 12-bit P
    ln_a = lambda: layernorm_patch("lut8")                                       # noqa: E731
    gelu_b = lambda: gelu_patch(model, "rh8")                                    # noqa: E731
    lin8 = lambda: linear_int8_patch(model, act_range)                           # noqa: E731
    cent = lambda: centroid_patch(model, books)                                  # noqa: E731

    # cumulative, recommended designs
    measure("1 attention matmuls INT8 (exact softmax, 8-bit P)", [attn_x])
    measure("2 + softmax candidate A (log m=4, 12-bit P)", [attn_a])
    measure("3 + LayerNorm 256-entry table", [attn_a, ln_a])
    measure("4 + GELU 256-entry h table", [attn_a, ln_a, gelu_b])
    measure("5a + encoder Linears INT8 (all nonlinear + matmuls integer)", [attn_a, ln_a, gelu_b, lin8])
    measure("5b + encoder Linears centroid (LUT-DAG) instead of INT8", [attn_a, ln_a, gelu_b, cent])
    # each weight-matmul option alone, for reference
    measure("encoder Linears INT8 alone", [lin8])
    measure("encoder Linears centroid alone", [cent])
    # the fastest candidate of each study
    measure("fast set: b2 softmax + log2 P + LN table 256 + GELU 10-bit ROM + INT8 Linears",
            [lambda: attention_patch(model, R, "b2", "log4"), ln_a, lambda: gelu_patch(model, "rom10"), lin8])
    # the cheapest designs, including the risky ones
    measure("stress set: + QK INT6, LN table 16, GELU 8-bit ROM",
            [lambda: attention_patch(model, R, "b2", "log4", qk_bits=6), lambda: layernorm_patch("lut4"),
             lambda: gelu_patch(model, "rom8"), lin8])

    OUT.write_text(json.dumps(dict(description=__doc__.strip().splitlines()[0], fp32_correct=fp32, total=len(labels),
                                   results=rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
