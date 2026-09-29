"""SST-2 accuracy of TinyBERT with the attention softmax's exp/divide approximated.

Every attention softmax in every layer is replaced by one normalization variant;
everything else stays FP32, so the accuracy delta isolates the approximation.
Each variant also records numerical error against the exact softmax on the same
rows: row-sum drift and the largest per-probability absolute error.

Variants (S = sum of exponentials, S = 2**k * (1 + f) from a leading-one detector):

  exact            e_i / S
  shift_floor      e_i >> k                       (leading-one detector only)
  shift_round      e_i >> round(log2 S)           (one extra bit of S)
  shift_lut{m}     (e_i >> k) * R[f's top m bits] (2**m-entry reciprocal table)
  log_mitchell     2**(t_i - log2 S), log and antilog both by Mitchell's rule
  log_lut{m}       same, with 2**m-entry log and antilog correction tables
  b2exp_mitchell   exp as 2**int * (1 + frac), exact divide
  b2exp_lut{m}+shift_lut{m}  exp as 2**int * table, divide as shift_lut
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/measurements/softmax-normalization-variants--tinybert-sst2.json"
LOG2E = 1.4426950408889634


def _split(s):
    import torch

    k = torch.floor(torch.log2(s))
    return k, s / torch.exp2(k) - 1.0


def _mid(f, m):
    import torch

    step = 2.0**-m
    return torch.floor(f / step) * step + step / 2


def _antilog_mitchell(y):
    import torch

    y = y.clamp(min=-160.0)
    i = torch.floor(y)
    return torch.exp2(i) * (1.0 + (y - i))


def _antilog_lut(y, m):
    import torch

    y = y.clamp(min=-160.0)
    i = torch.floor(y)
    return torch.exp2(i) * torch.exp2(_mid(y - i, m))


def make_variants():
    import torch

    def base(x):
        d = x - x.amax(dim=-1, keepdim=True)
        return d, torch.exp(d)

    def exact(x):
        _, e = base(x)
        return e / e.sum(-1, keepdim=True)

    def shift_floor(x):
        _, e = base(x)
        k, _ = _split(e.sum(-1, keepdim=True))
        return e * torch.exp2(-k)

    def shift_round(x):
        _, e = base(x)
        return e * torch.exp2(-torch.round(torch.log2(e.sum(-1, keepdim=True))))

    def shift_lut(m):
        def f(x):
            _, e = base(x)
            k, frac = _split(e.sum(-1, keepdim=True))
            return e * torch.exp2(-k) / (1.0 + _mid(frac, m))
        return f

    def log_mitchell(x):
        d, e = base(x)
        k, frac = _split(e.sum(-1, keepdim=True))
        return _antilog_mitchell(d * LOG2E - (k + frac))

    def log_lut(m):
        def f(x):
            d, e = base(x)
            k, frac = _split(e.sum(-1, keepdim=True))
            return _antilog_lut(d * LOG2E - (k + torch.log2(1.0 + _mid(frac, m))), m)
        return f

    def b2exp_mitchell(x):
        d, _ = base(x)
        e = _antilog_mitchell(d * LOG2E)
        return e / e.sum(-1, keepdim=True)

    def b2exp_lut_shift_lut(m):
        def f(x):
            d, _ = base(x)
            e = _antilog_lut(d * LOG2E, m)
            k, frac = _split(e.sum(-1, keepdim=True))
            return e * torch.exp2(-k) / (1.0 + _mid(frac, m))
        return f

    variants = {"exact": exact, "shift_floor": shift_floor, "shift_round": shift_round}
    for m in (1, 2, 4, 6):
        variants[f"shift_lut{m}"] = shift_lut(m)
    variants["log_mitchell"] = log_mitchell
    for m in (2, 4, 6):
        variants[f"log_lut{m}"] = log_lut(m)
    variants["b2exp_mitchell"] = b2exp_mitchell
    for m in (2, 4, 6):
        variants[f"b2exp_lut{m}+shift_lut{m}"] = b2exp_lut_shift_lut(m)
    return variants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, default=0, help="evaluate N examples; zero means all")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F

    from lutc.trained_benchmark import BenchmarkSpec, _frameworks, _tokenized_batches

    torch.set_num_threads(4)
    spec = BenchmarkSpec()
    _, load_dataset, model_class, tokenizer_class = _frameworks()
    tokenizer = tokenizer_class.from_pretrained(
        spec.model_id, revision=spec.model_revision, local_files_only=True
    )
    model = model_class.from_pretrained(
        spec.model_id,
        revision=spec.model_revision,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()
    dataset = load_dataset(
        spec.dataset_id, spec.dataset_config, split=spec.dataset_split,
        revision=spec.dataset_revision,
    )
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    batches = _tokenized_batches(dataset, tokenizer, spec)

    original = F.softmax
    variants = make_variants()
    if args.only:
        variants = {name: variants[name] for name in args.only}
    results = []
    exact_predictions = None
    for name, fn in variants.items():
        stats = {"rows": 0, "sum_drift": 0.0, "max_abs_err": 0.0, "worst_abs_err": 0.0, "calls": 0}

        def patched(inp, dim=None, *a, _fn=fn, _stats=stats, **kw):
            if dim not in (-1, inp.ndim - 1):
                return original(inp, dim, *a, **kw)
            ref = original(inp, dim=-1)
            out = _fn(inp)
            live = ref > 1e-12
            err = (out - ref).abs() * live
            _stats["calls"] += 1
            _stats["rows"] += ref[..., 0].numel()
            _stats["sum_drift"] += float((out.sum(-1) - 1.0).abs().sum())
            _stats["max_abs_err"] += float(err.amax(-1).sum())
            _stats["worst_abs_err"] = max(_stats["worst_abs_err"], float(err.amax()))
            return out

        torch.nn.functional.softmax = patched
        correct, total, predictions = 0, 0, []
        started = perf_counter()
        try:
            with torch.inference_mode():
                for batch in batches:
                    labels = batch["labels"]
                    inputs = {key: item for key, item in batch.items() if key != "labels"}
                    predicted = model(**inputs).logits.argmax(dim=-1)
                    predictions.extend(int(p) for p in predicted)
                    correct += int((predicted == labels).sum())
                    total += int(labels.numel())
        finally:
            torch.nn.functional.softmax = original
        if stats["calls"] == 0:
            raise RuntimeError("the attention softmax was never intercepted")
        if name == "exact":
            exact_predictions = predictions
        flips = (
            sum(a != b for a, b in zip(predictions, exact_predictions))
            if exact_predictions is not None else None
        )
        row = {
            "variant": name,
            "correct": correct,
            "total": total,
            "accuracy": correct / total,
            "prediction_flips_vs_exact": flips,
            "mean_row_sum_drift": stats["sum_drift"] / stats["rows"],
            "mean_row_max_abs_err": stats["max_abs_err"] / stats["rows"],
            "worst_abs_err": stats["worst_abs_err"],
            "seconds": round(perf_counter() - started, 2),
        }
        results.append(row)
        print(
            f"{name:26s} acc={row['accuracy']*100:6.2f}%  flips={flips}  "
            f"sum_drift={row['mean_row_sum_drift']:.4f}  max_err={row['mean_row_max_abs_err']:.4f}"
        )

    payload = {
        "description": "TinyBERT SST-2 with every attention softmax replaced by a normalization "
        "variant; all other arithmetic FP32. Errors are against the exact softmax on the same rows.",
        "model_id": spec.model_id,
        "model_revision": spec.model_revision,
        "dataset": f"{spec.dataset_id}/{spec.dataset_config}:{spec.dataset_split}",
        "max_length": spec.max_length,
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
