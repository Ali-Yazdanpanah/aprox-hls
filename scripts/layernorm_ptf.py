"""Per-channel power-of-two input scaling (FQ-ViT's PTF) for TinyBERT's LayerNorm inputs.

Each channel c of each LayerNorm gets its own power-of-two range R_c = 2**ceil(log2(max_c)),
calibrated on 256 SST-2 training sentences, and is quantized to `bits` signed bits within it.
Statistics are then exact on the aligned integers (hardware: a per-channel constant left shift
before the reductions). Compared with one range per LayerNorm, which needs ~20 bits because of
the channel-3 outlier.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as L  # noqa: E402

OUT = L.ROOT / "docs/measurements/layernorm-ptf--tinybert-sst2.json"


def main() -> None:
    torch, model, batches = L.load()
    _, _, cal_batches = L.load("train", 256)
    import torch.nn.functional as F
    from lutc.trained_benchmark import _mcnemar_exact

    orig = F.layer_norm
    cnt = [0]
    chmax = [None] * 9

    def cal(x, shape, w=None, b=None, eps=1e-5):
        i = cnt[0] % 9
        cnt[0] += 1
        m = x.abs().amax(dim=tuple(range(x.ndim - 1)))
        chmax[i] = m if chmax[i] is None else torch.maximum(chmax[i], m)
        return orig(x, shape, w, b, eps)

    def run(fn, bs):
        torch.nn.functional.layer_norm = fn
        preds, labels = [], []
        cnt[0] = 0
        try:
            with torch.inference_mode():
                for bt in bs:
                    preds += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
                    labels += bt["labels"].tolist()
        finally:
            torch.nn.functional.layer_norm = orig
        return preds, labels

    run(cal, cal_batches)
    ranges = [torch.exp2(torch.ceil(torch.log2(m.clamp(min=1e-6)))) for m in chmax]
    shifts = [int(torch.log2(r.max() / r.min())) for r in ranges]
    print("per-LN shift span K (log2 max range / min range):", shifts)
    ref, labels = run(orig, batches)
    fp32 = sum(p == l for p, l in zip(ref, labels))

    def ptf(bits, kmax=None):
        def fn(x, shape, w=None, b=None, eps=1e-5):
            i = cnt[0] % 9
            cnt[0] += 1
            r = ranges[i]
            if kmax is not None:   # FQ-ViT style: at most kmax shifts above the smallest range
                r = torch.minimum(r, r.min() * (1 << kmax))
            step = r / (1 << (bits - 1))
            xq = torch.clamp(torch.round(x / step), -(1 << (bits - 1)), (1 << (bits - 1)) - 1) * step
            return orig(xq, shape, w, b, eps)
        return fn

    rows = []
    for bits in (6, 8, 10, 12):
        for kmax in (None, 3):
            pr, _ = run(ptf(bits, kmax), batches)
            c = sum(p == l for p, l in zip(pr, labels))
            fl = sum(a != q for a, q in zip(pr, ref))
            g = (fl + c - fp32) // 2
            rows.append(dict(bits=bits, kmax=kmax, correct=c, accuracy=c / len(labels), flips=fl,
                             mcnemar_p=_mcnemar_exact(g, fl - g)))
            print(f"PTF bits={bits:2d} K={'full' if kmax is None else kmax}: acc {100 * c / len(labels):6.2f}%  "
                  f"flips {fl:3d}  p={rows[-1]['mcnemar_p']:.3f}", flush=True)
    OUT.write_text(json.dumps(dict(fp32_correct=fp32, shift_span=shifts,
                                   channel_ranges=[r.tolist() for r in ranges], results=rows), indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
