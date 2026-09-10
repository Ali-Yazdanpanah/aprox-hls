"""Can a lattice codebook replace a learned one, so the matcher becomes rounding?

LUT-LLM co-quantizes both sides: activation *pairs* map to one of ``c_a``
centroids, weight pairs to one of ``c_w``, and the table holds the
``c_a x c_w`` centroid-pair products -- fixed size regardless of model size,
which is the whole reason the method scales to 1B+ parameters. Its official
config uses ``n_cent = 64`` and ``w_n_cent = 16``, and Chebyshev (L-infinity)
distance for assignment.

The cost that matters in hardware is the **activation matcher**: their critical
path module is ``memory_matcher_...``, one of their three named contributions is
"bandwidth-aware parallel centroid search", and this project's own measurement
put a comparator-tree encoder at 14,730 LUT and confirmed its cost is
activation-bit-driven rather than weight-bit-driven.

There is a way to delete it. **For a uniform lattice, the L-infinity Voronoi
cell of a lattice point is a box, so nearest-neighbour assignment is exactly
coordinate-wise rounding** -- a shift and a round, no comparator tree at all.
The script asserts that equivalence rather than assuming it, because the entire
hardware argument rests on it.

What that costs is expressiveness: a lattice cannot place centroids where the
data is, the way k-means can. So the question this script answers is narrow and
purely a software one, needing no synthesis: **at matched codebook size, how
much accuracy does a lattice give up against a learned codebook?** If the answer
is "little", the matcher can be replaced and the critical path disappears. If it
is "a lot", the direction is closed for the price of an afternoon.

Simulation, not emulation: replacing each pair with its centroid and then
computing the dot product exactly is arithmetically identical to reading the
precomputed centroid-product table, so no table is materialized here.

Usage::

    uv run python -m scripts.coquant_codebook --limit 128 --grid 64x16 16x64
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO / "docs" / "measurements" / "coquant-codebook--tinybert-sst2.json"


@dataclass
class Result:
    label: str
    codebook: str
    c_act: int
    c_weight: int
    correct: int
    total: int
    accuracy: float
    mean_weight_rel_error: float


def assign_linf(points: Any, codebook: Any, chunk: int = 8192) -> Any:
    """Index of the L-infinity nearest codebook entry, chunked to bound memory."""
    import torch

    out = torch.empty(points.shape[0], dtype=torch.long)
    for start in range(0, points.shape[0], chunk):
        block = points[start : start + chunk]
        distance = (block[:, None, :] - codebook[None, :, :]).abs().amax(dim=-1)
        out[start : start + chunk] = distance.argmin(dim=-1)
    return out


def lattice_codebook(points: Any, count: int) -> tuple[Any, Any, Any]:
    """A ``s x s`` uniform grid fitted to the data, plus its origin and step.

    Returns the codebook and the (origin, step) that make assignment a rounding
    operation. The grid is fitted to a robust range rather than the extremes, so
    one outlier pair cannot stretch the whole codebook flat.
    """
    import torch

    side = int(round(count**0.5))
    if side * side != count:
        raise ValueError(f"lattice needs a square count, got {count}")
    points = subsample(points)
    low = torch.quantile(points, 0.001, dim=0)
    high = torch.quantile(points, 0.999, dim=0)
    step = (high - low) / max(side - 1, 1)
    step = torch.where(step == 0, torch.ones_like(step), step)
    axes = [low[d] + step[d] * torch.arange(side, dtype=points.dtype) for d in range(2)]
    grid = torch.stack(torch.meshgrid(axes[0], axes[1], indexing="ij"), dim=-1)
    return grid.reshape(-1, 2), low, step


def lattice_assign_by_rounding(points: Any, low: Any, step: Any, side: int) -> Any:
    """The hardware form: round each coordinate independently, no comparisons."""
    import torch

    index = torch.round((points - low) / step).clamp(0, side - 1).long()
    return index[:, 0] * side + index[:, 1]


#: Codebook fitting is a statistics problem, not a data problem. Capping the
#: fitting set keeps Lloyd's iterations affordable; a few tens of thousands of
#: pairs determine 64 centroids as well as millions do, and the *evaluation*
#: still runs on every real activation.
FIT_SAMPLE = 32_768


def subsample(points: Any, cap: int = FIT_SAMPLE, seed: int = 0) -> Any:
    import torch

    if points.shape[0] <= cap:
        return points
    generator = torch.Generator().manual_seed(seed)
    return points[torch.randperm(points.shape[0], generator=generator)[:cap]]


def kmeans_codebook(points: Any, count: int, iters: int = 12, seed: int = 0) -> Any:
    """Lloyd's algorithm under L-infinity, matching the metric the hardware uses.

    The update is the midrange rather than the mean, because that is the
    L-infinity centroid, and it is computed with scatter reductions rather than a
    loop over centroids -- the loop was the difference between seconds and hours.
    """
    import torch

    points = subsample(points, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    pick = torch.randperm(points.shape[0], generator=generator)[:count]
    centroids = points[pick].clone()
    for _ in range(iters):
        assignment = assign_linf(points, centroids)
        lower = torch.full_like(centroids, float("inf"))
        upper = torch.full_like(centroids, float("-inf"))
        index = assignment[:, None].expand(-1, 2)
        lower.scatter_reduce_(0, index, points, reduce="amin", include_self=True)
        upper.scatter_reduce_(0, index, points, reduce="amax", include_self=True)
        live = torch.isfinite(lower).all(dim=1)
        centroids[live] = (lower[live] + upper[live]) / 2
    return centroids


def quantize_pairs(flat: Any, codebook: Any, assign) -> Any:
    """Replace every adjacent pair with its centroid."""
    pairs = flat.reshape(-1, 2)
    return codebook[assign(pairs)].reshape(flat.shape)


def collector(store: dict, key: str, cap: int):
    """A forward hook that banks real activation pairs for codebook fitting."""

    def hook(_module: Any, inputs: tuple, _output: Any) -> None:
        if len(store[key]) < cap:
            store[key].append(inputs[0].detach().reshape(-1, 2))

    return hook


def search_assigner(codebook: Any):
    """Assignment by exhaustive L-infinity search: what a comparator tree does."""

    def assign(points: Any) -> Any:
        return assign_linf(points, codebook)

    return assign


def rounding_assigner(low: Any, step: Any, side: int):
    """Assignment by rounding: what a lattice permits, and the point of all this."""

    def assign(points: Any) -> Any:
        return lattice_assign_by_rounding(points, low, step, side)

    return assign


def pair_quantizing_hook(codebook: Any, assign):
    """A forward pre-hook that co-quantizes the incoming activation pairs."""

    def hook(_module: Any, inputs: tuple) -> tuple:
        return (quantize_pairs(inputs[0], codebook, assign),)

    return hook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid",
        nargs="+",
        default=["64x16"],
        help="codebook sizes as c_act x c_weight; LUT-LLM's own config is 64x16",
    )
    parser.add_argument("--codebooks", nargs="+", default=["kmeans", "lattice"])
    parser.add_argument("--limit", type=int, default=0, help="evaluate N examples (0 = all)")
    parser.add_argument("--calib-batches", type=int, default=4)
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
    total = sum(int(b["labels"].numel()) for b in batches)
    print(f"{spec.model_id} @ {spec.model_revision[:8]}, SST-2, {total} examples")

    def evaluate(model: Any, label: str) -> tuple[int, int]:
        model.eval()
        correct = 0
        with torch.no_grad():
            for batch in batches:
                labels = batch["labels"]
                logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
                correct += int((logits.argmax(dim=-1) == labels).sum())
        return correct, total

    # Collect real per-layer input activations, so the codebooks are fitted to
    # the distribution the hardware would actually see.
    samples: dict[str, list] = {name: [] for name in _linear_modules(base)}
    handles = []
    for name, module in _linear_modules(base).items():
        handles.append(module.register_forward_hook(collector(samples, name, args.calib_batches)))
    with torch.no_grad():
        for batch in batches[: args.calib_batches]:
            base(**{k: v for k, v in batch.items() if k != "labels"})
    for handle in handles:
        handle.remove()
    activations = {k: torch.cat(v) for k, v in samples.items() if v}
    print(f"calibrated on {args.calib_batches} batches, {len(activations)} Linear modules")

    correct, _ = evaluate(base, "fp32")
    results = [Result("FP32 baseline", "none", 0, 0, correct, total, correct / total, 0.0)]
    print(f"\n  {'FP32 baseline':<34}{correct:>5}/{total}  {correct / total:>7.2%}")

    checked_rounding = False
    for kind in args.codebooks:
        for grid in args.grid:
            c_act, c_weight = (int(x) for x in grid.lower().split("x"))
            model = copy.deepcopy(base)
            errors = []
            for name, module in _linear_modules(model).items():
                if name not in activations:
                    continue
                act_pts = activations[name]
                w_pts = module.weight.data.reshape(-1, 2)

                if kind == "kmeans":
                    act_cb = kmeans_codebook(act_pts, c_act)
                    w_cb = kmeans_codebook(w_pts, c_weight)
                    act_assign = search_assigner(act_cb)
                    w_assign = search_assigner(w_cb)
                else:
                    act_cb, a_low, a_step = lattice_codebook(act_pts, c_act)
                    w_cb, w_low, w_step = lattice_codebook(w_pts, c_weight)
                    a_side = int(round(c_act**0.5))
                    w_side = int(round(c_weight**0.5))
                    act_assign = rounding_assigner(a_low, a_step, a_side)
                    w_assign = rounding_assigner(w_low, w_step, w_side)
                    if not checked_rounding:
                        # The entire hardware argument: on an isotropic lattice,
                        # rounding each coordinate attains the L-infinity nearest
                        # distance. Compare distances, not indices -- L-infinity
                        # admits exact ties, so two indices can both be nearest.
                        probe = subsample(act_pts, 4096)
                        d_round = (probe - act_cb[act_assign(probe)]).abs().amax(dim=-1)
                        d_search = (probe - act_cb[assign_linf(probe, act_cb)]).abs().amax(dim=-1)
                        worst = float((d_round - d_search).abs().amax())
                        assert worst < 1e-4, (
                            f"rounding is not an L-infinity nearest neighbour: gap {worst:.3e}"
                        )
                        checked_rounding = True
                        print(
                            "  [checked] isotropic-lattice rounding attains the "
                            f"L-inf nearest distance (gap {worst:.2e})"
                        )

                quantized = quantize_pairs(module.weight.data, w_cb, w_assign)
                errors.append(
                    float(
                        torch.linalg.norm(quantized - module.weight.data)
                        / torch.linalg.norm(module.weight.data)
                    )
                )
                module.weight.data.copy_(quantized)
                module.register_forward_pre_hook(pair_quantizing_hook(act_cb, act_assign))

            correct, _ = evaluate(model, kind)
            row = Result(
                f"{kind} c_a={c_act} c_w={c_weight}",
                kind,
                c_act,
                c_weight,
                correct,
                total,
                correct / total,
                round(sum(errors) / max(len(errors), 1), 4),
            )
            results.append(row)
            print(
                f"  {row.label:<34}{correct:>5}/{total}  {row.accuracy:>7.2%}"
                f"   w.rel.err {row.mean_weight_rel_error:.3f}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "model": spec.model_id,
                "revision": spec.model_revision,
                "examples": total,
                "scope": (
                    "all Linear modules; activation pairs and weight pairs each mapped to "
                    "an L-infinity nearest codebook entry, simulating LUT-LLM's "
                    "co-quantization. No retraining, no GPTVQ, one global codebook per "
                    "tensor (LUT-LLM uses per-group G=512)."
                ),
                "results": [asdict(r) for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n-> {args.output}")


if __name__ == "__main__":
    main()
