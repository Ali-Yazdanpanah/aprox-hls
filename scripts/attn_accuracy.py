"""SST-2 accuracy of the QKᵀ / P·V engine formats, and of score-prediction top-k skipping.

The engines of scripts/attn_rtl.py are exact integer arithmetic, so each design's accuracy is that of
its operand format (per-layer power-of-two scales from scripts/attn_stats.py, exact softmax):

  qk8 / qk6       Q, K 8 / 6 bits (QKᵀ engines: dsp, lut, pack, bit-serial / lut6)
  v8+u8           V 8 bits, P 8-bit code (pvdsp, pvlut, pvpack)
  v8+log4         V 8 bits, P 4-bit log2 code (pvlog)
  v8+u12          V 8 bits, P 12-bit code (pvdsp12)
  int8 (all)      Q, K, V 8 bits and P u8 together

Computation skipping (Peng et al. DAC'22, no retraining): scores are predicted from 4-bit Q and K,
only the top-k keys of each row are kept (the rest masked out before softmax), and the kept scores
are computed exactly with INT8 Q, K. k = 4, 8, 16, 32.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attn_stats as A  # noqa: E402
import layernorm_stats as LS  # noqa: E402

OUT = A.ROOT / "docs/measurements/attn-accuracy--tinybert-sst2.json"


def main() -> None:
    torch, model, batches = LS.load()
    from lutc.trained_benchmark import _mcnemar_exact

    st = json.loads(A.OUT.read_text())
    R = st["calibrated_range"]
    ref, labels = A.run(torch, model, batches, lambda li, n, t: t)
    fp32 = sum(p == l for p, l in zip(ref, labels))

    def hook_for(qk=None, v=None, p=None):
        def h(li, name, t):
            if name in "qk" and qk:
                return A.qsym(t, qk, R[name][li])
            if name == "v" and v:
                return A.qsym(t, v, R["v"][li])
            if name == "p":
                return A.qp(t, p)
            return t
        return h

    def score(pr):
        c = sum(a == b for a, b in zip(pr, labels))
        fl = sum(a != b for a, b in zip(pr, ref))
        g = (fl + c - fp32) // 2
        return dict(correct=c, accuracy=c / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g))

    rows = []

    def rec(label, pr, **extra):
        r = score(pr)
        rows.append(dict(config=label, **extra, **r))
        print(f"{label:26s} acc {100 * r['accuracy']:6.2f}%  flips {r['flips']:3d}  p={r['mcnemar_p']:.3f}", flush=True)

    for label, kw in (("qk8", dict(qk=8)), ("qk6", dict(qk=6)), ("v8+u8", dict(v=8, p="u8")),
                      ("v8+log4", dict(v=8, p="log4")), ("v8+u12", dict(v=8, p="u12")),
                      ("int8 (all)", dict(qk=8, v=8, p="u8")), ("int8 + log4 P", dict(qk=8, v=8, p="log4"))):
        rec(label, A.run(torch, model, batches, hook_for(**kw))[0])

    # top-k skipping: a forward that predicts with 4-bit Q, K and keeps the top-k keys per row
    import types

    def topk_forward(kkeep):
        def forward(self, hidden_states, attention_mask=None, *args, **kwargs):
            b, n, _ = hidden_states.shape
            li = self._lutc_layer

            def split(x):
                return x.view(b, n, A.HEADS, A.DH).transpose(1, 2)

            q, k, v = split(self.query(hidden_states)), split(self.key(hidden_states)), split(self.value(hidden_states))
            q8, k8, v8 = A.qsym(q, 8, R["q"][li]), A.qsym(k, 8, R["k"][li]), A.qsym(v, 8, R["v"][li])
            q4, k4 = A.qsym(q, 4, R["q"][li]), A.qsym(k, 4, R["k"][li])
            s = torch.matmul(q8, k8.transpose(-1, -2)) / math.sqrt(A.DH)
            sp = torch.matmul(q4, k4.transpose(-1, -2))
            if attention_mask is not None:
                s = s + attention_mask
                sp = sp + attention_mask * 1e3
            kk = min(kkeep, n)
            thr = sp.topk(kk, dim=-1).values[..., -1:]
            s = s.masked_fill(sp < thr, float("-inf"))
            p = A.qp(torch.softmax(s, dim=-1), "u8")
            o = torch.matmul(p, v8).permute(0, 2, 1, 3).contiguous().view(b, n, A.HEADS * A.DH)
            return o, p
        return forward

    for kkeep in (4, 8, 16, 32):
        saved = []
        for i, layer in enumerate(model.bert.encoder.layer):
            sa = layer.attention.self
            sa._lutc_layer = i
            saved.append((sa, sa.forward))
            sa.forward = types.MethodType(topk_forward(kkeep), sa)
        preds = []
        try:
            with torch.inference_mode():
                for bt in batches:
                    preds += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
        finally:
            for sa, f in saved:
                sa.forward = f
        rec(f"top-{kkeep} (4-bit predictor)", preds, keep=kkeep)

    OUT.write_text(json.dumps(dict(fp32_correct=fp32, total=len(labels), results=rows), indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
