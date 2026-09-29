"""TinyBERT's real QKᵀ / P·V operand statistics, and the fixed-point widths they justify.

Every layer's self-attention is replaced by an equivalent forward (absolute positions, no cache)
that can quantize its operands: Q, K, V (the head-split projections), the probabilities P, and the
context O = P·V. Softmax stays exact FP32 here (the softmax designs were studied separately), so
this isolates the two matmuls.

Records per layer on the SST-2 validation set (max length 128, live tokens): max |Q|, |K|, |V|
overall and per head, max |QKᵀ/√d|, max |O|. Ranges are calibrated on 256 SST-2 training
sentences (power of two above the max; per layer, or per layer and head). The sweep then measures
SST-2 validation accuracy one knob at a time:

  qk_bits     Q and K to b signed bits (per-layer scale; and per-head scale)
  v_bits      V to b signed bits
  p           P as b-bit unsigned fraction (P in [0, 1]), or 4-bit log2 codes (2**-min(round(-log2 P), 15))
  o_bits      the context to b signed bits
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as LS  # noqa: E402

ROOT = LS.ROOT
OUT = ROOT / "docs/measurements/attn-stats--tinybert-sst2-len128.json"
N_LAYERS, HEADS, DH = 4, 12, 26


def pow2(v):
    return 2.0 ** math.ceil(math.log2(max(v, 1e-9)))


def qsym(t, bits, rng):
    """Signed symmetric fixed point, `bits` bits covering [-rng, rng); rng may be a tensor (broadcast)."""
    import torch
    step = rng / (1 << (bits - 1))
    return torch.clamp(torch.round(t / step), -(1 << (bits - 1)), (1 << (bits - 1)) - 1) * step


def qp(p, spec):
    import torch
    if spec is None:
        return p
    if spec == "log4":
        code = torch.clamp(torch.round(-torch.log2(p.clamp(min=2.0 ** -40))), 0, 15)
        return torch.exp2(-code)
    b = int(spec[1:])
    return torch.round(p * (1 << b)) / (1 << b)


def make_forward(hook):
    """A BertSelfAttention.forward replacement; hook(layer, name, tensor) may return a replacement."""
    import torch

    def forward(self, hidden_states, attention_mask=None, head_mask=None, *args, **kwargs):
        b, n, _ = hidden_states.shape
        li = self._lutc_layer

        def split(x):
            return x.view(b, n, HEADS, DH).transpose(1, 2)

        q = hook(li, "q", split(self.query(hidden_states)))
        k = hook(li, "k", split(self.key(hidden_states)))
        v = hook(li, "v", split(self.value(hidden_states)))
        s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(DH)
        s = hook(li, "s", s)
        if attention_mask is not None:
            s = s + attention_mask
        p = hook(li, "p", torch.softmax(s, dim=-1))
        o = hook(li, "o", torch.matmul(p, v))
        o = o.permute(0, 2, 1, 3).contiguous().view(b, n, HEADS * DH)
        return o, p

    return forward


class Patched:
    """Context manager installing make_forward(hook) on every layer's self-attention."""

    def __init__(self, model, hook):
        self.model, self.hook = model, hook

    def __enter__(self):
        import types
        self.saved = []
        for i, layer in enumerate(self.model.bert.encoder.layer):
            sa = layer.attention.self
            sa._lutc_layer = i
            self.saved.append((sa, sa.forward))
            sa.forward = types.MethodType(make_forward(self.hook), sa)
        return self

    def __exit__(self, *exc):
        for sa, f in self.saved:
            sa.forward = f


def run(torch, model, batches, hook, mask=None):
    preds, labels = [], []
    with Patched(model, hook), torch.inference_mode():
        for bt in batches:
            if mask is not None:
                mask["m"] = bt["attention_mask"]
            preds += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
            labels += bt["labels"].tolist()
    return preds, labels


def main() -> None:
    torch, model, batches = LS.load()
    from lutc.trained_benchmark import _mcnemar_exact

    mask = {}
    st = [dict(q=0.0, k=0.0, v=0.0, s=0.0, o=0.0, qh=None, kh=None, vh=None, p_small=0, p_n=0)
          for _ in range(N_LAYERS)]

    def spy(li, name, t):
        live = mask["m"].bool()                        # [b, n]
        s = st[li]
        if name in "qkv":
            tl = t.transpose(1, 2)[live]               # [tokens, heads, dh]
            s[name] = max(s[name], float(tl.abs().max()))
            hm = tl.abs().amax(dim=(0, 2))
            s[name + "h"] = hm if s[name + "h"] is None else torch.maximum(s[name + "h"], hm)
        elif name == "s":
            m2 = live[:, None, :, None] & live[:, None, None, :]
            s["s"] = max(s["s"], float(t.abs().masked_fill(~m2, 0).max()))
        elif name == "p":
            m2 = live[:, None, :, None] & live[:, None, None, :]
            pl = t[m2.expand_as(t)]
            s["p_small"] += int((pl < 2 ** -8).sum()); s["p_n"] += pl.numel()
        elif name == "o":
            s["o"] = max(s["o"], float(t.transpose(1, 2)[live].abs().max()))
        return t

    ref, labels = run(torch, model, batches, spy, mask)
    fp32 = sum(p == l for p, l in zip(ref, labels))
    print(f"fp32 {100 * fp32 / len(labels):.2f}%")
    layers = []
    for i, s in enumerate(st):
        layers.append(dict(layer=i, q_max=s["q"], k_max=s["k"], v_max=s["v"], score_max=s["s"], o_max=s["o"],
                           q_head_max=s["qh"].tolist(), k_head_max=s["kh"].tolist(), v_head_max=s["vh"].tolist(),
                           frac_p_below_2m8=s["p_small"] / s["p_n"]))
        print(f"layer {i}: |Q|<{s['q']:.2f} |K|<{s['k']:.2f} |V|<{s['v']:.2f} |S|<{s['s']:.2f} |O|<{s['o']:.2f}  "
              f"per-head Q max {min(s['qh']):.2f}..{max(s['qh']):.2f}  K {min(s['kh']):.2f}..{max(s['kh']):.2f}  "
              f"V {min(s['vh']):.2f}..{max(s['vh']):.2f}  P<2^-8: {100 * s['p_small'] / s['p_n']:.1f}%")

    # calibration on training sentences
    _, _, cal_batches = LS.load("train", 256)
    cal = [dict(q=0.0, k=0.0, v=0.0, o=0.0, qh=None, kh=None, vh=None) for _ in range(N_LAYERS)]

    def cal_hook(li, name, t):
        if name in "qkvo":
            c = cal[li]
            c[name] = max(c[name], float(t.abs().max()))
            if name in "qkv":
                hm = t.abs().amax(dim=(0, 2, 3))
                c[name + "h"] = hm if c[name + "h"] is None else torch.maximum(c[name + "h"], hm)
        return t

    run(torch, model, cal_batches, cal_hook)
    R = {n: [pow2(c[n]) for c in cal] for n in "qkvo"}
    RH = {n: [torch.exp2(torch.ceil(torch.log2(c[n + "h"]))).view(1, HEADS, 1, 1) for c in cal] for n in "qkv"}
    print("calibrated ranges:", {n: R[n] for n in "qkvo"})

    def score(hook):
        pr, _ = run(torch, model, batches, hook)
        c = sum(p == l for p, l in zip(pr, labels))
        fl = sum(a != b for a, b in zip(pr, ref))
        g = (fl + c - fp32) // 2
        return dict(correct=c, accuracy=c / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g))

    def hook_for(qk=None, qk_head=False, v=None, p=None, o=None):
        def h(li, name, t):
            if name in "qk" and qk:
                return qsym(t, qk, RH[name][li] if qk_head else R[name][li])
            if name == "v" and v:
                return qsym(t, v, R["v"][li])
            if name == "p":
                return qp(t, p)
            if name == "o" and o:
                return qsym(t, o, R["o"][li])
            return t
        return h

    sweep = []

    def rec(label, **kw):
        r = score(hook_for(**kw))
        sweep.append(dict(config=label, **kw, **r))
        print(f"{label:22s} acc {100 * r['accuracy']:6.2f}%  flips {r['flips']:3d}  p={r['mcnemar_p']:.3f}", flush=True)

    for b in (4, 5, 6, 8, 10):
        rec(f"qk{b}", qk=b)
    for b in (4, 5, 6):
        rec(f"qk{b} per-head", qk=b, qk_head=True)
    for b in (4, 5, 6, 8, 10):
        rec(f"v{b}", v=b)
    for spec in ("u4", "u6", "u8", "u12", "log4"):
        rec(f"p {spec}", p=spec)
    for b in (6, 8, 10, 12):
        rec(f"o{b}", o=b)
    rec("qk8 v8 p u8 o8", qk=8, v=8, p="u8", o=8)
    rec("qk8 v8 p log4 o8", qk=8, v=8, p="log4", o=8)
    rec("qk8 v8 p u12 o12", qk=8, v=8, p="u12", o=12)

    OUT.write_text(json.dumps(dict(
        description="TinyBERT SST-2 attention operand statistics (validation, max_length 128, live tokens) per "
        "layer; ranges calibrated on 256 training sentences; accuracy vs widths with exact softmax, one knob at a time.",
        fp32_correct=fp32, total=len(labels), layers=layers, calibrated_range={n: R[n] for n in "qkvo"},
        calibrated_head_range={n: [r.flatten().tolist() for r in RH[n]] for n in "qkv"}, width_sweep=sweep),
        indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
