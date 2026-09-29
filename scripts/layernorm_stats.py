"""TinyBERT's real LayerNorm statistics, and the fixed-point widths they justify.

TinyBERT has 9 LayerNorms per inference (embeddings, then attention-output and FFN-output
LayerNorm in each of the 4 layers), each over a 312-wide row, eps = 1e-12. For every
instance this records, on the SST-2 validation set at max length 128:

  * max |x| of the LayerNorm input (sets the input integer bits)
  * per-row mean and standard deviation ranges (sets the variance and 1/sigma range)
  * max |(x - mean) / sigma| and max |y| of the output (sets the output integer bits)
  * gamma / beta ranges

Input and output ranges are calibrated on 256 SST-2 *training* sentences, then a width
sweep measures SST-2 validation accuracy with exact LayerNorm arithmetic on quantized
input, quantized 1/sigma and quantized output, one knob at a time.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/measurements/layernorm-stats--tinybert-sst2-len128.json"


def load(split="validation", limit=None):
    sys.path.insert(0, str(ROOT))
    import torch

    from lutc.trained_benchmark import BenchmarkSpec, _frameworks, _tokenized_batches

    torch.set_num_threads(4)
    spec = BenchmarkSpec(max_length=128)
    _, load_dataset, model_class, tokenizer_class = _frameworks()
    tok = tokenizer_class.from_pretrained(spec.model_id, revision=spec.model_revision, local_files_only=True)
    model = model_class.from_pretrained(spec.model_id, revision=spec.model_revision, local_files_only=True,
                                        use_safetensors=True, attn_implementation="eager").eval()
    ds = load_dataset(spec.dataset_id, spec.dataset_config, split=split, revision=spec.dataset_revision)
    if limit:
        ds = ds.select(range(limit))
    return torch, model, _tokenized_batches(ds, tok, spec)


def quant(t, bits, rng):
    """Signed fixed point with `bits` total bits covering [-rng, rng); rng is a power of two."""
    import torch
    step = rng / (1 << (bits - 1))
    return torch.clamp(torch.round(t / step), -(1 << (bits - 1)), (1 << (bits - 1)) - 1) * step


def main() -> None:
    torch, model, batches = load()
    import torch.nn.functional as F

    original = F.layer_norm
    n_inst = 9
    st = [dict(x_max=0.0, mean_min=1e9, mean_max=-1e9, std_min=1e9, std_max=0.0, z_max=0.0, y_max=0.0)
          for _ in range(n_inst)]
    counter = [0]

    def spy(x, shape, weight=None, bias=None, eps=1e-5):
        i = counter[0] % n_inst
        counter[0] += 1
        live = x.abs().sum(-1) > 0
        xs = x[live]
        mu = xs.mean(-1)
        sd = xs.var(-1, unbiased=False).add(eps).sqrt()
        y = original(x, shape, weight, bias, eps)
        s = st[i]
        s["x_max"] = max(s["x_max"], float(xs.abs().max()))
        s["mean_min"] = min(s["mean_min"], float(mu.min())); s["mean_max"] = max(s["mean_max"], float(mu.max()))
        s["std_min"] = min(s["std_min"], float(sd.min())); s["std_max"] = max(s["std_max"], float(sd.max()))
        s["z_max"] = max(s["z_max"], float(((xs - mu[:, None]) / sd[:, None]).abs().max()))
        s["y_max"] = max(s["y_max"], float(y[live].abs().max()))
        s["eps"] = eps
        return y

    def run(fn, bs):
        torch.nn.functional.layer_norm = fn
        preds, labels = [], []
        counter[0] = 0
        try:
            with torch.inference_mode():
                for b in bs:
                    preds += model(**{k: v for k, v in b.items() if k != "labels"}).logits.argmax(-1).tolist()
                    labels += b["labels"].tolist()
        finally:
            torch.nn.functional.layer_norm = original
        return preds, labels

    ref, labels = run(spy, batches)
    fp32 = sum(p == l for p, l in zip(ref, labels))
    gb = []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.LayerNorm):
            gb.append(dict(name=name, gamma_min=float(m.weight.min()), gamma_max=float(m.weight.max()),
                           beta_min=float(m.bias.min()), beta_max=float(m.bias.max()), eps=m.eps))
    print(f"fp32 {100 * fp32 / len(labels):.2f}%")
    for i, s in enumerate(st):
        print(f"LN{i} {gb[i]['name']:42s} |x|<{s['x_max']:7.2f} mean[{s['mean_min']:6.2f},{s['mean_max']:6.2f}] "
              f"std[{s['std_min']:6.3f},{s['std_max']:7.2f}] |z|<{s['z_max']:6.2f} |y|<{s['y_max']:6.2f} "
              f"gamma[{gb[i]['gamma_min']:.2f},{gb[i]['gamma_max']:.2f}] beta[{gb[i]['beta_min']:.2f},{gb[i]['beta_max']:.2f}]")

    # calibration ranges from SST-2 training sentences (power of two above the max)
    _, _, cal_batches = load("train", 256)
    cal = [dict(x=0.0, y=0.0) for _ in range(n_inst)]

    def cal_spy(x, shape, weight=None, bias=None, eps=1e-5):
        i = counter[0] % n_inst
        counter[0] += 1
        y = original(x, shape, weight, bias, eps)
        cal[i]["x"] = max(cal[i]["x"], float(x.abs().max()))
        cal[i]["y"] = max(cal[i]["y"], float(y.abs().max()))
        return y

    run(cal_spy, cal_batches)
    xr = [2.0 ** math.ceil(math.log2(c["x"])) for c in cal]
    yr = [2.0 ** math.ceil(math.log2(c["y"])) for c in cal]
    print("calibrated input ranges :", xr)
    print("calibrated output ranges:", yr)

    from lutc.trained_benchmark import _mcnemar_exact

    def ln_q(in_bits=None, inv_bits=None, out_bits=None):
        def fn(x, shape, weight=None, bias=None, eps=1e-5):
            i = counter[0] % n_inst
            counter[0] += 1
            xq = quant(x, in_bits, xr[i]) if in_bits else x
            mu = xq.mean(-1, keepdim=True)
            var = (xq - mu).pow(2).mean(-1, keepdim=True)
            inv = torch.rsqrt(var + eps)
            if inv_bits:   # relative precision: round the mantissa of 1/sigma to inv_bits bits
                e = torch.floor(torch.log2(inv))
                inv = torch.round(inv / torch.exp2(e - (inv_bits - 1))) * torch.exp2(e - (inv_bits - 1))
            y = (xq - mu) * inv * weight + bias
            return quant(y, out_bits, yr[i]) if out_bits else y
        return fn

    sweep = []
    for knob, values in (("in_bits", (12, 14, 16, 18, 20)), ("inv_bits", (4, 6, 8, 10, 12, 16)),
                         ("out_bits", (8, 10, 12, 14, 16))):
        for v in values:
            pr, _ = run(ln_q(**{knob: v}), batches)
            c = sum(p == l for p, l in zip(pr, labels))
            fl = sum(a != b for a, b in zip(pr, ref))
            g = (fl + c - fp32) // 2
            sweep.append(dict(knob=knob, bits=v, correct=c, accuracy=c / len(labels), flips=fl,
                              mcnemar_p=_mcnemar_exact(g, fl - g)))
            print(f"{knob:8s}={v:2d}  acc {100 * c / len(labels):6.2f}%  flips {fl:3d}  p={sweep[-1]['mcnemar_p']:.3f}",
                  flush=True)

    OUT.write_text(json.dumps(dict(
        description="TinyBERT SST-2 LayerNorm statistics (validation, max_length 128) per instance; ranges "
        "calibrated on 256 training sentences; accuracy vs widths with exact arithmetic, one knob at a time.",
        fp32_correct=fp32, total=len(labels), instances=[{**gb[i], **st[i]} for i in range(n_inst)],
        calibrated_input_range=xr, calibrated_output_range=yr, width_sweep=sweep), indent=2) + "\n",
        encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
