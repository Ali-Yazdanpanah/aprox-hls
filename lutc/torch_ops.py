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


@torch.library.custom_op("lutnn::lutllm_linear", mutates_args=())
def lutllm_linear(
    activation: torch.Tensor,
    codebooks: torch.Tensor,
    weight_assignment: torch.Tensor,
    tables: torch.Tensor,
    bias: torch.Tensor,
    scale: float,
    zero_point: int,
    output_group: int,
) -> torch.Tensor:
    """LUT-LLM's linear layer in its own number formats (arXiv 2511.06174): FP32 activations and FP32
    activation codebooks, INT8 product tables with one per-tensor scale and zero point, integer
    accumulation, FP32 output.

    Shapes: ``activation`` (M, G*V) float32; ``codebooks`` (G, CA, V) float32, one codebook per pair
    position; ``weight_assignment`` (N, G) int64 in [0, CW); ``tables`` (G, NB, CA, CW) uint8, one table
    per (pair position, block of ``output_group`` outputs), NB = ceil(N / output_group); ``bias`` (N,)
    float32. Returns (M, N) float32:

        idx[m, g] = argmin_c max_v |activation[m, g*V + v] - codebooks[g, c, v]|   (lowest index on ties)
        q[m, n]   = sum_g tables[g, n // output_group, idx[m, g], weight_assignment[n, g]]
        y[m, n]   = (q[m, n] - G * zero_point) * scale + bias[n]

    (A table entry t stands for (t - zero_point) * scale, so G entries sum to (q - G*zero_point)*scale.)
    """
    m, k = activation.shape
    g, ca, v = codebooks.shape
    n = weight_assignment.shape[0]
    if k != g * v:
        raise ValueError(f"activation width {k} != groups*v = {g * v}")
    dist = (activation.reshape(m, g, 1, v) - codebooks.reshape(1, g, ca, v)).abs().amax(dim=-1)
    idx = dist.argmin(dim=-1)                                            # (m, g)
    block = torch.arange(n, device=activation.device) // output_group    # (n,)
    q = tables.to(torch.int64)[
        torch.arange(g, device=activation.device).view(1, 1, g),
        block.view(1, n, 1),
        idx.view(m, 1, g),
        weight_assignment.view(1, n, g),
    ].sum(dim=-1)                                                        # (m, n) int64
    return (q - g * zero_point).to(torch.float32) * scale + bias


@lutllm_linear.register_fake
def _lutllm_linear_fake(activation, codebooks, weight_assignment, tables, bias, scale, zero_point, output_group):
    return activation.new_empty((activation.shape[0], weight_assignment.shape[0]), dtype=torch.float32)


class LutllmLinear(torch.nn.Module):
    """A drop-in for nn.Linear(K, N) in LUT-LLM's format: x (..., K) -> (..., N)."""

    def __init__(self, codebooks, weight_assignment, tables, bias, scale: float, zero_point: int, output_group: int):
        super().__init__()
        self.register_buffer("codebooks", codebooks)
        self.register_buffer("weight_assignment", weight_assignment)
        self.register_buffer("tables", tables)
        self.register_buffer("bias", bias)
        self.scale, self.zero_point, self.output_group = float(scale), int(zero_point), int(output_group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        y = torch.ops.lutnn.lutllm_linear(x.reshape(-1, x.shape[-1]), self.codebooks, self.weight_assignment,
                                          self.tables, self.bias, self.scale, self.zero_point, self.output_group)
        return y.reshape(*lead, y.shape[-1])
