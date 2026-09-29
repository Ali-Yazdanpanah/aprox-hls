"""TinyBERT's real attention-score statistics, and the fixed-point widths they justify.

Runs TinyBERT on the full SST-2 validation set at max length 128 (no truncation of any
sentence) and records, for every layer and head:

  * token-length distribution (the real softmax row lengths)
  * t = (max - x) * log2(e) for every live score: how far below the row max each score
    sits, in log2 units -- this sets the integer bits of t and where exp underflows
  * the absolute score range, which sets the width of the running-max comparator

Then sweeps the two widths every design shares -- TF (fraction bits of t) and EF
(fraction bits of exp/probability values) -- with exact normalization, so the accuracy
effect of the widths alone is isolated.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/measurements/softmax-score-stats--tinybert-sst2-len128.json"
LOG2E = 1.4426950408889634


def load(max_length: int):
    sys.path.insert(0, str(ROOT))
    import torch

    from lutc.trained_benchmark import BenchmarkSpec, _frameworks, _tokenized_batches

    torch.set_num_threads(4)
    spec = BenchmarkSpec(max_length=max_length)
    _, load_dataset, model_class, tokenizer_class = _frameworks()
    tok = tokenizer_class.from_pretrained(spec.model_id, revision=spec.model_revision, local_files_only=True)
    model = model_class.from_pretrained(spec.model_id, revision=spec.model_revision, local_files_only=True,
                                        use_safetensors=True, attn_implementation="eager").eval()
    ds = load_dataset(spec.dataset_id, spec.dataset_config, split=spec.dataset_split,
                      revision=spec.dataset_revision)
    return torch, model, tok, ds, _tokenized_batches(ds, tok, spec), spec


def fixed_softmax(tf: int, ef: int):
    """Exact normalization on quantized t (tf fraction bits) and e/p (ef fraction bits)."""
    import torch

    one = 1 << ef
    tmax = (16 << tf) - 1

    def fn(x):
        live = x > -1e30
        d = (x - x.amax(-1, keepdim=True)) * LOG2E
        t = torch.clamp(torch.round(-d.double() * (1 << tf)), 0, tmax)
        e = torch.round(torch.exp2(-t / (1 << tf)) * one)
        e = torch.where(live, e, torch.zeros_like(e))
        p = torch.floor(e * one / e.sum(-1, keepdim=True))
        return (p / one).to(x.dtype)

    return fn


def main() -> None:
    torch, model, tok, ds, batches, spec = load(128)
    import torch.nn.functional as F

    lengths = [len(tok(s)["input_ids"]) for s in ds["sentence"]]
    original = F.softmax
    edges = [0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 1e9]
    hist = [[[0] * (len(edges) - 1) for _ in range(12)] for _ in range(4)]
    tmax = [[0.0] * 12 for _ in range(4)]
    absmax = [[0.0] * 12 for _ in range(4)]
    rows_seen = [0]
    layer = [0]

    def spy(inp, dim=None, *a, **kw):
        if dim in (-1, inp.ndim - 1) and inp.ndim == 4:
            live = inp > -1e30
            t = ((inp.amax(-1, keepdim=True) - inp) * LOG2E)[live.expand_as(inp)].reshape(-1)
            L = layer[0] % 4
            for h in range(inp.shape[1]):
                lv = live[:, h].expand_as(inp[:, h])
                th = ((inp[:, h].amax(-1, keepdim=True) - inp[:, h]) * LOG2E)[lv]
                c = torch.bucketize(th, torch.tensor(edges[1:-1], dtype=th.dtype), right=True)
                bins = torch.bincount(c, minlength=len(edges) - 1)
                for i, n in enumerate(bins.tolist()):
                    hist[L][h][i] += n
                tmax[L][h] = max(tmax[L][h], float(th.max()))
                absmax[L][h] = max(absmax[L][h], float(inp[:, h][lv].abs().max()))
            layer[0] += 1
            rows_seen[0] += int(live[..., 0].numel())
            del t
        return original(inp, dim, *a, **kw)

    torch.nn.functional.softmax = spy
    preds, labels = [], []
    try:
        with torch.inference_mode():
            for b in batches:
                preds += model(**{k: v for k, v in b.items() if k != "labels"}).logits.argmax(-1).tolist()
                labels += b["labels"].tolist()
    finally:
        torch.nn.functional.softmax = original
    fp32 = sum(p == l for p, l in zip(preds, labels))
    print(f"fp32 at max_length 128: {100 * fp32 / len(labels):.2f}%  ({fp32}/{len(labels)})")

    total = [sum(hist[l][h][i] for l in range(4) for h in range(12)) for i in range(len(edges) - 1)]
    n_all = sum(total)
    print("sentence tokens: max", max(lengths), " mean", round(sum(lengths) / len(lengths), 1),
          " >64:", sum(l > 64 for l in lengths))
    print("t = (max - x)*log2e distribution over all live scores:")
    for i, n in enumerate(total):
        hi = edges[i + 1] if edges[i + 1] < 1e8 else "inf"
        print(f"  [{edges[i]:>4}, {hi:>4})  {100 * n / n_all:7.3f}%")
    print("max t per layer:", [round(max(r), 1) for r in tmax], " max |score| per layer:",
          [round(max(r), 1) for r in absmax])

    # width sweep with exact normalization
    from lutc.trained_benchmark import _mcnemar_exact

    def run(fn):
        def patched(inp, dim=None, *a, **kw):
            if dim in (-1, inp.ndim - 1):
                return fn(inp)
            return original(inp, dim, *a, **kw)
        torch.nn.functional.softmax = patched
        out = []
        try:
            with torch.inference_mode():
                for b in batches:
                    out += model(**{k: v for k, v in b.items() if k != "labels"}).logits.argmax(-1).tolist()
        finally:
            torch.nn.functional.softmax = original
        return out

    sweep = []
    for tf in (3, 4, 5, 6, 8):
        for ef in (8, 10, 12, 16):
            pr = run(fixed_softmax(tf, ef))
            c = sum(p == l for p, l in zip(pr, labels))
            flips = sum(a != b for a, b in zip(pr, preds))
            g = (flips + c - fp32) // 2
            sweep.append({"tf": tf, "ef": ef, "correct": c, "accuracy": c / len(labels), "flips": flips,
                          "mcnemar_p": _mcnemar_exact(g, flips - g), "exp_rom_entries": 16 << tf})
            print(f"TF={tf} EF={ef:2d}  acc {100 * c / len(labels):6.2f}%  flips {flips:3d}  "
                  f"p={sweep[-1]['mcnemar_p']:.3f}  rom {16 << tf} x {ef + 1}b", flush=True)

    OUT.write_text(json.dumps({
        "description": "TinyBERT SST-2 validation at max_length 128: sentence lengths, attention-score "
        "statistics per layer/head, and accuracy vs fixed-point widths with exact normalization.",
        "fp32_correct": fp32, "total": len(labels),
        "token_lengths": {"max": max(lengths), "mean": sum(lengths) / len(lengths),
                          "over_64": sum(l > 64 for l in lengths), "hist": {str(k): lengths.count(k) for k in sorted(set(lengths))}},
        "t_bin_edges": edges[:-1] + ["inf"], "t_hist_all": total, "t_hist_layer_head": hist,
        "t_max_layer_head": tmax, "abs_score_max_layer_head": absmax, "width_sweep": sweep}, indent=2) + "\n",
        encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
