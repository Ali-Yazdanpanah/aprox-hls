"""Registers ``centroid_linear_lutllm`` -- LUT-LLM's real nearest-centroid
search + table-lookup method -- as a PyTorch custom op, so a model that
calls it traces cleanly through ``torch.export`` / ``torch_mlir.fx.
export_and_import`` into one opaque
``torch.operator "torch.lutnn.centroid_linear_lutllm"`` node, with real
operand shapes/dtypes attached.

This is the missing half of docs/centroid-lutllm-mlir-pass-handoff.md's "That
part is done and real" claim -- referenced by
mlir/lib/CentroidLinalg/ConvertCentroidLinearLutllmToLinalg.cpp and by
scripts/emit_centroid_linear_ir.py's docstring, but never actually committed
by the session that wrote those. See mlir/test/trace_centroid_linear_lutllm.py
for the real (not hand-written) integration test this makes possible.

Requires `torch` -- not one of this project's main dependencies (see
pyproject.toml); install into a separate venv, matching how
scripts/run_centroid_linear_qproj.py's docstring already tells you to run
torch_mlir's execution engine.
"""

from __future__ import annotations

import torch


@torch.library.custom_op("lutnn::centroid_linear_lutllm", mutates_args=())
def centroid_linear_lutllm(
    activation: torch.Tensor,
    activation_codebook: torch.Tensor,
    weight_assignment: torch.Tensor,
    products: torch.Tensor,
) -> torch.Tensor:
    """LUT-LLM's real Q-projection: nearest-centroid search (L-infinity, ties
    keep the lower index) against ``activation_codebook``, then a table
    lookup into ``products``, summed over groups as int16.

    Shapes: ``activation`` is (batch, groups*v); ``activation_codebook`` is
    (ca, v); ``weight_assignment`` is (out_features, groups); ``products``
    is (ca, cw). Returns (batch, out_features) int16.

    This eager body is a plain-Torch implementation of the same five steps
    mlir/test/verify_centroid_linear_pass.py's NumPy golden model checks --
    a second, independent reference the real (traced) integration test
    cross-checks against, in addition to that NumPy model.
    """
    batch, in_features = activation.shape
    ca, v = activation_codebook.shape
    out_features, groups = weight_assignment.shape
    if in_features != groups * v:
        raise ValueError(
            f"activation's feature dim {in_features} must equal groups*v = {groups * v}"
        )

    act_grouped = activation.reshape(batch, groups, v)
    # step 1+2: L-infinity distance to every centroid.
    # In int32: an int8 - int8 difference reaches +-255 and would wrap in int8,
    # picking the wrong centroid.
    diff = (
        act_grouped.to(torch.int32).unsqueeze(2)
        - activation_codebook.to(torch.int32).view(1, 1, ca, v)
    ).abs()
    distance = diff.amax(dim=-1)  # (batch, groups, ca)
    # step 3: argmin, ties keep the lower index (torch's default, like NumPy's).
    activation_index = distance.argmin(dim=-1)  # (batch, groups)
    # step 4: the lookup.
    gathered = products[
        activation_index.unsqueeze(1),  # (batch, 1, groups)
        weight_assignment.unsqueeze(0),  # (1, out_features, groups)
    ]  # (batch, out_features, groups)
    # step 5: accumulate over groups as int16, matching the MLIR body's
    # arith.extsi (i8 -> i16) + arith.addi. torch.sum() on an int16 tensor
    # upcasts to int64 by default (unlike NumPy, which preserves dtype) --
    # `dtype=` forces the narrower accumulator width the hardware actually
    # uses, so this doesn't silently disagree with the traced op's declared
    # (int16) output type.
    return gathered.sum(dim=-1, dtype=torch.int16)


@centroid_linear_lutllm.register_fake
def _centroid_linear_lutllm_fake(
    activation: torch.Tensor,
    activation_codebook: torch.Tensor,
    weight_assignment: torch.Tensor,
    products: torch.Tensor,
) -> torch.Tensor:
    """Shape/dtype-only stand-in torch.export needs to trace this op without
    running it -- same output shape rule as the real impl above, no data."""
    batch = activation.shape[0]
    out_features = weight_assignment.shape[0]
    return activation.new_empty((batch, out_features), dtype=torch.int16)


@torch.library.custom_op("lutnn::centroid_linear_lutllm_i32", mutates_args=())
def centroid_linear_lutllm_i32(
    activation: torch.Tensor,
    activation_codebook: torch.Tensor,
    weight_assignment: torch.Tensor,
    products: torch.Tensor,
) -> torch.Tensor:
    """The same layer as ``centroid_linear_lutllm`` with an int32 accumulator.

    The int16 op wraps modulo 2**16, which is enough for 156 groups of int8
    products (156 * 128 < 2**15) but not for the 600 groups of TinyBERT's FFN
    down-projection (600 * 128 needs 18 bits). A compiler that knows the
    products' range can still build a narrow accumulator for an int32 result:
    the narrowing loses nothing, because the sum provably fits.
    """
    batch, in_features = activation.shape
    ca, v = activation_codebook.shape
    out_features, groups = weight_assignment.shape
    if in_features != groups * v:
        raise ValueError(
            f"activation's feature dim {in_features} must equal groups*v = {groups * v}"
        )
    act_grouped = activation.reshape(batch, groups, v)
    diff = (
        act_grouped.to(torch.int32).unsqueeze(2)
        - activation_codebook.to(torch.int32).view(1, 1, ca, v)
    ).abs()  # int32: an int8 difference would wrap
    activation_index = diff.amax(dim=-1).argmin(dim=-1)
    gathered = products[activation_index.unsqueeze(1), weight_assignment.unsqueeze(0)]
    return gathered.sum(dim=-1, dtype=torch.int32)


@centroid_linear_lutllm_i32.register_fake
def _centroid_linear_lutllm_i32_fake(
    activation: torch.Tensor,
    activation_codebook: torch.Tensor,
    weight_assignment: torch.Tensor,
    products: torch.Tensor,
) -> torch.Tensor:
    return activation.new_empty(
        (activation.shape[0], weight_assignment.shape[0]), dtype=torch.int32
    )


class CentroidLinearLutllm(torch.nn.Module):
    """Wraps the op with its codebook/weight-assignment/products tables as
    buffers, so `torch.export` sees a plain single-tensor-input module --
    matching the shape a real TinyBERT Q-projection call site would present."""

    def __init__(
        self,
        activation_codebook: torch.Tensor,
        weight_assignment: torch.Tensor,
        products: torch.Tensor,
    ) -> None:
        super().__init__()
        self.register_buffer("activation_codebook", activation_codebook)
        self.register_buffer("weight_assignment", weight_assignment)
        self.register_buffer("products", products)

    def forward(self, activation: torch.Tensor) -> torch.Tensor:
        return torch.ops.lutnn.centroid_linear_lutllm(
            activation,
            self.activation_codebook,
            self.weight_assignment,
            self.products,
        )


class CentroidLinearLutllmI32(CentroidLinearLutllm):
    """``CentroidLinearLutllm`` with the int32-accumulator op."""

    def forward(self, activation: torch.Tensor) -> torch.Tensor:
        return torch.ops.lutnn.centroid_linear_lutllm_i32(
            activation,
            self.activation_codebook,
            self.weight_assignment,
            self.products,
        )
