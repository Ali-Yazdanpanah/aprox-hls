"""Does a Monarch-factorized TinyBERT still classify?

``scripts/monarch_block.py`` measured the hardware side: at Monarch's block
shapes the shared-table lowering is 1.83-1.93x smaller than a functionally
identical arithmetic control, where at the dense 312-wide projection it loses to
arithmetic by 6.9x. That makes the factorization the only route we have found
back into the regime where the orientation pays -- but it is only a route if the
factorized model still works, and nobody has checked.

This script checks. It projects each square projection weight onto the Monarch
class and evaluates the resulting model on the same SST-2 split, the same
checkpoint, and the same harness the project's quantization numbers come from,
so the accuracy is comparable with those rather than freshly invented.

**The projection is exact, not fitted.** A Monarch matrix factors as
``M = P L P^T R`` with ``L`` block-diagonal in ``m`` blocks of ``b x b`` and
``R`` block-diagonal in ``b`` blocks of ``m x m``, ``n = b*m``. Writing out the
product gives, for ``i,j`` in ``[0,b)`` and ``l,l'`` in ``[0,m)``::

    M[i*m + l, j*m + l'] = L_l[i, j] * R_j[l, l']

For fixed ``(l, j)`` the slice ``A[i, l'] = M[i*m+l, j*m+l']`` is therefore an
outer product of one column of ``L_l`` with one row of ``R_j``, and no two
``(l, j)`` pairs share either. So the nearest Monarch matrix is exactly ``n``
independent best-rank-one problems, each solved by a single SVD -- no alternating
minimization, no local optimum, no training.

**Scope, stated up front.** Only the square ``312 x 312`` matrices are factorized:
the query, key, value and attention-output projections, plus the pooler. Those
are 34% of an encoder layer's weights. The feed-forward matrices are ``1200 x 312``
and would need a rectangular factorization; they stay dense here. So this is a
first signal, not the whole model: if projecting a third of the weights without
retraining already destroys accuracy, the idea is dead and no rectangular
version will save it.

Usage::

    uv run python -m scripts.monarch_accuracy --block 13
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO / "docs" / "measurements" / "monarch-accuracy--tinybert-sst2.json"


@dataclass
class LayerReport:
    name: str
    shape: tuple[int, int]
    block: int
    dense_params: int
    monarch_params: int
    relative_error: float


@dataclass
class Result:
    label: str
    correct: int
    total: int
    accuracy: float


def monarch_project(weight: Any, block: int) -> tuple[Any, float]:
    """Nearest Monarch matrix to ``weight``, and the relative Frobenius error.

    ``block`` is ``b``; the companion factor's block size is ``m = n / b``. The
    two together are exactly the two shapes ``monarch_block.py`` synthesized,
    which is why that script measures both 13 and 24 rather than treating them
    as alternatives.
    """
    import torch

    rows, cols = weight.shape
    if rows != cols:
        raise ValueError(f"square matrices only here, got {rows}x{cols}")
    n = rows
    if n % block:
        raise ValueError(f"block {block} does not divide {n}")
    b, m = block, n // block

    # T[i, l, j, l'] = W[i*m + l, j*m + l']
    tensor = weight.detach().to(torch.float64).reshape(b, m, b, m)
    # slices[l, j, i, l'] -- one (b x m) matrix per (l, j) pair
    slices = tensor.permute(1, 2, 0, 3).contiguous()
    u, s, vh = torch.linalg.svd(slices, full_matrices=False)
    # Best rank-one approximation of every slice, all n of them at once.
    approx = s[..., :1].unsqueeze(-1) * u[..., :, :1] @ vh[..., :1, :]
    rebuilt = approx.permute(2, 0, 1, 3).contiguous().reshape(n, n)

    error = float(
        torch.linalg.norm(rebuilt - tensor.reshape(n, n)) / torch.linalg.norm(tensor.reshape(n, n))
    )
    # L: m blocks of b x b. R: b blocks of m x m.
    params = m * b * b + b * m * m
    return rebuilt.to(weight.dtype), error, params


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, default=13, help="Monarch block size b; b*m=312")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only N examples (0 = all)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    import copy

    import torch

    from lutc.trained_benchmark import (
        BenchmarkSpec,
        _frameworks,
        _linear_modules,
        _tokenized_batches,
    )

    spec = BenchmarkSpec()
    _, load_dataset, model_class, tokenizer_class = _frameworks()
    tokenizer = tokenizer_class.from_pretrained(spec.model_id, revision=spec.model_revision)
    base = model_class.from_pretrained(
        spec.model_id, revision=spec.model_revision, use_safetensors=True
    )
    dataset = load_dataset(
        spec.dataset_id,
        spec.dataset_config,
        split=spec.dataset_split,
        revision=spec.dataset_revision,
    )
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    batches = _tokenized_batches(dataset, tokenizer, spec)
    total = sum(int(batch["labels"].numel()) for batch in batches)
    print(f"{spec.model_id} @ {spec.model_revision[:8]}, SST-2 validation, {total} examples")

    def evaluate(model: Any, label: str) -> Result:
        model.eval()
        correct = 0
        with torch.no_grad():
            for batch in batches:
                labels = batch["labels"]
                inputs = {k: v for k, v in batch.items() if k != "labels"}
                logits = model(**inputs).logits
                correct += int((logits.argmax(dim=-1) == labels).sum())
        result = Result(label, correct, total, correct / total)
        print(f"  {label:<28}{correct:>5}/{total}  {result.accuracy:>7.2%}")
        return result

    print()
    results = [evaluate(base, "FP32 baseline")]

    model = copy.deepcopy(base)
    layers: list[LayerReport] = []
    dense_total = monarch_total = 0
    for name, module in _linear_modules(model).items():
        rows, cols = module.weight.shape
        if rows != cols or rows % args.block:
            continue
        rebuilt, error, params = monarch_project(module.weight.data, args.block)
        module.weight.data.copy_(rebuilt)
        layers.append(
            LayerReport(name, (rows, cols), args.block, rows * cols, params, round(error, 4))
        )
        dense_total += rows * cols
        monarch_total += params

    print()
    print(f"factorized {len(layers)} square matrices, b={args.block}, m={312 // args.block}")
    print(f"{'layer':<52}{'shape':>12}{'rel. err':>10}")
    for layer in layers:
        print(f"  {layer.name:<50}{layer.shape[0]}x{layer.shape[1]:<6}{layer.relative_error:>9.3f}")
    print(
        f"\nparameters {dense_total:,} -> {monarch_total:,}"
        f"  ({dense_total / monarch_total:.1f}x reduction on the factorized matrices)"
    )
    print()
    results.append(evaluate(model, f"Monarch b={args.block}"))

    payload = {
        "model": spec.model_id,
        "revision": spec.model_revision,
        "dataset": f"{spec.dataset_id}/{spec.dataset_config}:{spec.dataset_split}",
        "examples": total,
        "block": args.block,
        "scope": (
            "square 312x312 projections only (query/key/value/attention-output/pooler); "
            "feed-forward 1200x312 matrices left dense; no retraining, exact SVD projection"
        ),
        "dense_params_factorized": dense_total,
        "monarch_params_factorized": monarch_total,
        "layers": [asdict(layer) for layer in layers],
        "results": [asdict(result) for result in results],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n-> {args.output}")


if __name__ == "__main__":
    main()
