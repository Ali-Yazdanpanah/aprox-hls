"""Fixing the encoder Linear quantization: activation formats for the 24 weight matmuls.

The whole-model run (scripts/wholemodel_accuracy.py) found INT8 Linears with one power-of-two
activation range per tensor to be the only significantly harmful step (86.58%, 41 flips, p=0.004).
The Linear inputs carry outlier channels (LayerNorm outputs, and GELU output: range up to 128 in
layer 0), so one range per tensor wastes most of the 8 bits. Options measured here (weights are
always INT8 per output channel):

  pow2        per-tensor power-of-two range (the baseline)
  maxabs      per-tensor exact max-abs scale (requantization by a constant multiplier)
  smooth{a}   SmoothQuant-style per-input-channel factors s_j = 2^round(log2(max|X_j|^a / max|W_j|^(1-a))),
              x/s folded upstream (LayerNorm constants, V weights, GELU output shift) and W*s into the
              weights; power-of-two s so every fold is a shift or constant. Simulated conservatively:
              the division by s is applied to the upstream output after its own rounding.
  token       per-token dynamic power-of-two range (needs a row max per token)
  mixed16     pow2, but FFN-down input (GELU output) at 16 bits
  smooth+mixed  smooth0.5 with the FFN-down input at 16 bits

Each is measured alone (everything else FP32) and the best ones with every other integer design
on (attention INT8 + softmax A + LayerNorm 256-table + GELU 256 h-table).
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attn_stats as A  # noqa: E402
import layernorm_stats as LS  # noqa: E402
import wholemodel_accuracy as W  # noqa: E402

OUT = LS.ROOT / "docs/measurements/linear-quant-accuracy--tinybert-sst2.json"


def pow2(v):
    return 2.0 ** math.ceil(math.log2(max(v, 1e-12)))


def main() -> None:
    torch, model, batches = LS.load()
    from lutc.trained_benchmark import _mcnemar_exact
    R = json.loads(A.OUT.read_text())["calibrated_range"]
    lin = W.encoder_linears(model)

    # calibration: per-input-channel max |x| of every Linear (256 training sentences, live tokens)
    chmax = {n: None for n, _ in lin}
    mask = {}

    def hook(name):
        def f(_m, inputs):
            x = inputs[0][mask["m"].bool()]
            c = x.abs().amax(0)
            chmax[name] = c if chmax[name] is None else torch.maximum(chmax[name], c)
        return f

    _, _, cb = LS.load("train", 256)
    hs = [m.register_forward_pre_hook(hook(n)) for n, m in lin]
    with torch.inference_mode():
        for bt in cb:
            mask["m"] = bt["attention_mask"]
            model(**{k: v for k, v in bt.items() if k != "labels"})
    for h in hs:
        h.remove()

    def patch(fmt, alpha=0.5, ffn_down_bits=8):
        saved = []
        for name, m in lin:
            cm = chmax[name].clamp(min=1e-6)
            w = m.weight.data
            bits = ffn_down_bits if (name.endswith("output.dense") and "attention" not in name) else 8
            if fmt.startswith("smooth"):
                wm = w.abs().amax(0).clamp(min=1e-6)
                s = torch.exp2(torch.round(torch.log2(cm ** alpha / wm ** (1 - alpha))))
            else:
                s = torch.ones_like(cm)
            ws = w * s[None, :]
            sc = ws.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
            wq = torch.clamp(torch.round(ws / sc), -127, 127) * sc
            rng_t = float((cm / s).max())
            r = pow2(rng_t) if fmt != "maxabs" else rng_t * (1 << (bits - 1)) / ((1 << (bits - 1)) - 1)

            def forward(self, x, wq=wq, s=s, r=r, bits=bits):
                xs = x / s
                if fmt == "token":
                    rt = torch.exp2(torch.ceil(torch.log2(xs.abs().amax(-1, keepdim=True).clamp(min=1e-6))))
                    xq = A.qsym(xs, bits, rt)
                else:
                    xq = A.qsym(xs, bits, r)
                return torch.nn.functional.linear(xq, wq, self.bias)
            saved.append((m, m.forward))
            m.forward = types.MethodType(forward, m)

        def undo():
            for m, f in saved:
                m.forward = f
        return undo

    def predict():
        preds, labels = [], []
        with torch.inference_mode():
            for bt in batches:
                preds += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
                labels += bt["labels"].tolist()
        return preds, labels

    ref, labels = predict()
    fp32 = sum(p == l for p, l in zip(ref, labels))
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
        rows.append(dict(config=label, correct=c, accuracy=c / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g)))
        print(f"{label:48s} {100 * c / len(labels):6.2f}%  flips {fl:3d}  p={rows[-1]['mcnemar_p']:.3f}", flush=True)

    fmts = [("pow2", dict(fmt="pow2")), ("maxabs", dict(fmt="maxabs")),
            ("smooth0.5", dict(fmt="smooth", alpha=0.5)), ("smooth0.75", dict(fmt="smooth", alpha=0.75)),
            ("smooth1.0", dict(fmt="smooth", alpha=1.0)), ("token", dict(fmt="token")),
            ("mixed16 (FFN-down input 16-bit)", dict(fmt="pow2", ffn_down_bits=16)),
            ("smooth0.5 + mixed16", dict(fmt="smooth", alpha=0.5, ffn_down_bits=16))]
    for label, kw in fmts:
        measure(f"alone: {label}", [lambda kw=kw: patch(**kw)])

    others = [lambda: W.attention_patch(model, R, "log"), lambda: W.layernorm_patch("lut8"),
              lambda: W.gelu_patch(model, "rh8")]
    alone = {r["config"][len("alone: "):]: r for r in rows}
    best = sorted(alone, key=lambda k: (alone[k]["flips"], -alone[k]["accuracy"]))[:3]
    for label in dict.fromkeys(["pow2"] + best):
        kw = dict(fmts)[label]
        measure(f"full integer model: {label}", others + [lambda kw=kw: patch(**kw)])

    OUT.write_text(json.dumps(dict(fp32_correct=fp32, total=len(labels), results=rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
