"""Does sensitivity-guided codebook allocation beat uniform allocation?

Today's lattice run established that **codebook size dominates everything else**
in this scheme: on TinyBERT/SST-2, moving from ``64x16`` to ``256x64`` is worth
33 accuracy points, where swapping a learned codebook for a lattice costs 25.
Size is the lever.

The activation matcher's hardware cost scales with ``c_a`` -- it is LUT-LLM's
critical-path module and one of their three named contributions -- so spending
``c_a`` uniformly across every layer is spending it where it is not needed. If
layers differ in how much approximation they tolerate, the same total matcher
budget should buy more accuracy when allocated by sensitivity.

They do appear to differ. Three independent measurements in this project already
say so: the Monarch projection error runs 0.607 at layer 0's query against
0.87+ in the deeper layers, layer 3's attention-output projection synthesizes to
8,918 LUT against ~30,000 for the same operator in layers 0-2, and 26 committed
per-layer output-sensitivity plots exist in ``docs/output_sensitivity/``.

**The comparison is matched-cost, which is the only version that means
anything.** Uniform gets a single ``c_a`` chosen so that ``sum(c_a)`` over all
layers equals what the mixed allocation spends. Any scheme can buy accuracy by
spending more; the question is whether allocation buys accuracy for free.

**What this is and is not.** It is a software experiment: no synthesis, no
retraining, no GPTVQ, one global codebook per tensor where LUT-LLM uses
per-group ``G=512``. Absolute accuracies are therefore well below what the real
method achieves and are not a critique of it. Only the *uniform versus mixed*
gap at matched cost is the result. And sensitivity-guided mixed allocation is
itself established practice -- HAWQ and its successors do this for bit-widths --
so a positive result here is a gate for allocating across *realizations*, not a
contribution on its own.

Usage::

    uv run python -m scripts.coquant_sensitivity --limit 256
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scripts.coquant_codebook import (
    collector,
    kmeans_codebook,
    pair_quantizing_hook,
    quantize_pairs,
    search_assigner,
)

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO / "docs" / "measurements" / "coquant-sensitivity--tinybert-sst2.json"


@dataclass
class Row:
    label: str
    scheme: str
    large_layers: int
    mean_c_act: float
    correct: int
    total: int
    accuracy: float


def apply_coquant(model: Any, activations: dict, sizes: dict) -> None:
    """Co-quantize every layer in ``sizes`` in place, at its own codebook size."""
    from lutc.trained_benchmark import _linear_modules

    for name, module in _linear_modules(model).items():
        if name not in sizes or name not in activations:
            continue
        c_act, c_weight = sizes[name]
        act_cb = kmeans_codebook(activations[name], c_act)
        w_cb = kmeans_codebook(module.weight.data.reshape(-1, 2), c_weight)
        w_assign = search_assigner(w_cb)
        module.weight.data.copy_(quantize_pairs(module.weight.data, w_cb, w_assign))
        module.register_forward_pre_hook(pair_quantizing_hook(act_cb, search_assigner(act_cb)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", default="64x16", help="the cheap codebook")
    parser.add_argument("--large", default="256x64", help="the expensive codebook")
    parser.add_argument(
        "--large-counts",
        type=int,
        nargs="+",
        default=[9, 13, 17],
        help="how many layers get the expensive codebook; uniform is matched to each",
    )
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--calib-batches", type=int, default=2)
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

    small = tuple(int(x) for x in args.small.lower().split("x"))
    large = tuple(int(x) for x in args.large.lower().split("x"))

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
    total = sum(int(b["labels"].numel()) for b in batches)
    inputs_only = [{k: v for k, v in b.items() if k != "labels"} for b in batches]
    print(f"{spec.model_id}, SST-2, {total} examples, small={small} large={large}")

    def evaluate(model: Any) -> int:
        model.eval()
        correct = 0
        with torch.no_grad():
            for batch in batches:
                logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
                correct += int((logits.argmax(dim=-1) == batch["labels"]).sum())
        return correct

    # Real per-layer input activations, so codebooks are fitted to what the
    # hardware would see.
    samples: dict[str, list] = {n: [] for n in _linear_modules(base)}
    handles = [
        m.register_forward_hook(collector(samples, n, args.calib_batches))
        for n, m in _linear_modules(base).items()
    ]
    with torch.no_grad():
        for batch in inputs_only[: args.calib_batches]:
            base(**batch)
    for handle in handles:
        handle.remove()
    activations = {k: torch.cat(v) for k, v in samples.items() if v}
    names = list(activations)

    with torch.no_grad():
        reference = torch.cat([base(**b).logits for b in inputs_only[: args.calib_batches]])
    correct = evaluate(base)
    print(f"\n  {'FP32 baseline':<40}{correct:>5}/{total}  {correct / total:>7.2%}\n")
    rows = [Row("FP32 baseline", "none", 0, 0.0, correct, total, correct / total)]

    # Sensitivity: quantize ONE layer at the cheap codebook and measure how far
    # the model's logits move. Direct, needs no Hessian approximation, and costs
    # one short forward pass per layer rather than a full evaluation.
    print("  ranking layers by logit perturbation under the cheap codebook...")
    sensitivity: dict[str, float] = {}
    for name in names:
        probe = copy.deepcopy(base)
        apply_coquant(probe, activations, {name: small})
        with torch.no_grad():
            moved = torch.cat([probe(**b).logits for b in inputs_only[: args.calib_batches]])
        sensitivity[name] = float(((moved - reference) ** 2).mean())
        del probe
    ranked = sorted(names, key=lambda n: sensitivity[n], reverse=True)
    print(f"  most sensitive : {ranked[0]}  ({sensitivity[ranked[0]]:.4f})")
    print(f"  least sensitive: {ranked[-1]}  ({sensitivity[ranked[-1]]:.4f})")
    spread = sensitivity[ranked[0]] / max(sensitivity[ranked[-1]], 1e-12)
    print(f"  spread: {spread:.1f}x\n")

    for count in args.large_counts:
        count = min(count, len(names))
        # Mixed: the `count` most sensitive layers get the expensive codebook.
        mixed = {n: (large if n in set(ranked[:count]) else small) for n in names}
        budget = sum(size[0] for size in mixed.values())
        matched = budget / len(names)
        # Uniform: one codebook size for every layer, same total matcher budget.
        # c_w is scaled in the same proportion so both arms spend alike on both sides.
        ratio = large[1] / large[0]
        uniform_size = (int(round(matched)), max(2, int(round(matched * ratio))))
        uniform = {n: uniform_size for n in names}

        for scheme, sizes in (("mixed", mixed), ("uniform", uniform)):
            model = copy.deepcopy(base)
            apply_coquant(model, activations, sizes)
            got = evaluate(model)
            mean_ca = sum(s[0] for s in sizes.values()) / len(sizes)
            row = Row(
                f"{scheme} ({count} large)"
                if scheme == "mixed"
                else f"uniform c_a={uniform_size[0]} c_w={uniform_size[1]}",
                scheme,
                count,
                round(mean_ca, 1),
                got,
                total,
                got / total,
            )
            rows.append(row)
            print(
                f"  {row.label:<40}{got:>5}/{total}  {row.accuracy:>7.2%}   mean c_a {mean_ca:.1f}"
            )
            del model
        print()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "model": spec.model_id,
                "revision": spec.model_revision,
                "examples": total,
                "small": list(small),
                "large": list(large),
                "scope": (
                    "all Linear modules co-quantized (activation pairs and weight pairs to "
                    "L-infinity nearest codebook entries). No retraining, no GPTVQ, one "
                    "global codebook per tensor. Mixed vs uniform is matched on total "
                    "sum(c_a), so only the allocation differs."
                ),
                "sensitivity_logit_mse": sensitivity,
                "sensitivity_ranking": ranked,
                "results": [asdict(r) for r in rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
