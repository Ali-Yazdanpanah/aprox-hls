"""Static Linalg matmul -> the compiler's verified hardware MLIR seam.

The CIRCT bundled with ``pycde==0.11.0`` does not register MLIR's ``linalg`` or
``tensor`` dialects, so Linalg cannot be handed directly to
:func:`lutc.verilog.emit_verilog`.  xDSL does model those dialects.  This module
therefore owns a deliberately narrow front-end path:

``linalg.quantized_matmul`` text -> xDSL parse/verify -> :class:`MatmulSpec` ->
``hw``/``comb``/``seq`` text -> the existing CIRCT back end.

Only one canonical, static tensor program is accepted: two signed integer input
matrices, zero points equal to zero, an i32 zero-filled output tensor, and one
returned quantized matmul result.  Keeping the accepted subset narrow makes this
a real lowering rather than a pattern match that silently ignores unsupported
Linalg semantics.
"""

from __future__ import annotations

from dataclasses import replace

from xdsl.context import Context
from xdsl.dialects.arith import Arith, ConstantOp
from xdsl.dialects.builtin import Builtin, IntegerType, TensorType
from xdsl.dialects.func import Func, FuncOp, ReturnOp
from xdsl.dialects.linalg import Linalg
from xdsl.dialects.linalg.ops import FillOp, QuantizedMatmulOp
from xdsl.dialects.tensor import EmptyOp, Tensor
from xdsl.parser import Parser

from lutc.matmul import MatmulSpec, generate_matmul_mlir

__all__ = [
    "LinalgLoweringError",
    "generate_linalg_matmul_mlir",
    "lower_linalg_to_hw",
    "parse_linalg_matmul",
]


class LinalgLoweringError(ValueError):
    """The source is valid MLIR, but outside the supported Linalg subset."""


def _context() -> Context:
    ctx = Context()
    for dialect in (Builtin, Func, Tensor, Arith, Linalg):
        ctx.load_dialect(dialect)
    return ctx


def _tensor_shape_and_width(value_type: object, label: str) -> tuple[tuple[int, ...], int]:
    if not isinstance(value_type, TensorType):
        raise LinalgLoweringError(f"{label} must be a ranked tensor, got {value_type}")
    element_type = value_type.element_type
    if not isinstance(element_type, IntegerType):
        raise LinalgLoweringError(
            f"{label} must have signless integer elements, got {element_type}"
        )
    return value_type.get_shape(), element_type.width.data


def _constant_value(value: object, label: str) -> int:
    owner = getattr(value, "owner", None)
    if not isinstance(owner, ConstantOp):
        raise LinalgLoweringError(f"{label} must be an arith.constant")
    return owner.value.value.data


def parse_linalg_matmul(module_text: str) -> MatmulSpec:
    """Parse and verify one canonical ``linalg.quantized_matmul`` program.

    The returned :class:`~lutc.matmul.MatmulSpec` is the complete hardware shape
    inferred from the tensor types.  Inputs are interpreted as signed bit
    patterns, matching both ``linalg.quantized_matmul``'s sign extension and the
    existing hardware matmul implementation.
    """
    try:
        module = Parser(_context(), module_text, name="<linalg-input>").parse_module()
        module.verify()
    except Exception as exc:  # noqa: BLE001 - xDSL parse/verify types are not stable API
        raise LinalgLoweringError(f"xDSL rejected the Linalg input:\n{exc}") from exc

    matmuls = [op for op in module.walk() if isinstance(op, QuantizedMatmulOp)]
    if len(matmuls) != 1:
        raise LinalgLoweringError(
            f"expected exactly one linalg.quantized_matmul, found {len(matmuls)}"
        )
    op = matmuls[0]

    funcs = [candidate for candidate in module.body.block.ops if isinstance(candidate, FuncOp)]
    if len(funcs) != 1:
        raise LinalgLoweringError(f"expected exactly one func.func, found {len(funcs)}")
    func = funcs[0]
    args = list(func.body.block.args)
    if len(args) != 2 or list(op.inputs[:2]) != args:
        raise LinalgLoweringError(
            "the function must take exactly the two matrices consumed by the matmul"
        )

    if len(op.inputs) != 4 or len(op.outputs) != 1 or len(op.res) != 1:
        raise LinalgLoweringError(
            "quantized_matmul must have A, B, two zero points, one output, and one result"
        )

    a_shape, a_width = _tensor_shape_and_width(op.inputs[0].type, "A")
    b_shape, b_width = _tensor_shape_and_width(op.inputs[1].type, "B")
    c_shape, acc_width = _tensor_shape_and_width(op.outputs[0].type, "C")
    result_shape, result_width = _tensor_shape_and_width(op.res[0].type, "result")

    if len(a_shape) != 2 or len(b_shape) != 2 or len(c_shape) != 2:
        raise LinalgLoweringError("A, B, and C must all be rank-2 tensors")
    m, k = a_shape
    b_k, n = b_shape
    if k != b_k or c_shape != (m, n) or result_shape != c_shape:
        raise LinalgLoweringError(
            f"incompatible matmul shapes: A={a_shape}, B={b_shape}, "
            f"C={c_shape}, result={result_shape}"
        )
    if result_width != acc_width:
        raise LinalgLoweringError(
            f"result width i{result_width} does not match output width i{acc_width}"
        )
    if acc_width != 32:
        raise LinalgLoweringError(
            "xdsl's linalg.quantized_matmul currently defines an i32 accumulator"
        )

    for i, zero_point in enumerate(op.inputs[2:4]):
        if _constant_value(zero_point, f"zero point {i}") != 0:
            raise LinalgLoweringError(
                "only symmetric quantization (both zero points equal to zero) is supported"
            )

    fill = op.outputs[0].owner
    if not isinstance(fill, FillOp) or len(fill.inputs) != 1 or len(fill.outputs) != 1:
        raise LinalgLoweringError("the output must come from one linalg.fill")
    if _constant_value(fill.inputs[0], "fill value") != 0:
        raise LinalgLoweringError("the output tensor must be initialized to zero")
    if not isinstance(fill.outputs[0].owner, EmptyOp):
        raise LinalgLoweringError("linalg.fill must initialize a tensor.empty result")

    result_uses = list(op.res[0].uses)
    if len(result_uses) != 1 or not isinstance(result_uses[0].operation, ReturnOp):
        raise LinalgLoweringError("the matmul result must be returned directly")

    return MatmulSpec(
        m=m,
        k=k,
        n=n,
        a_width=a_width,
        b_width=b_width,
        acc_width=acc_width,
    )


def generate_linalg_matmul_mlir(spec: MatmulSpec | int) -> str:
    """Generate canonical Linalg MLIR for a static signed integer matmul."""
    if isinstance(spec, int):
        spec = MatmulSpec(spec)
    if spec.acc_width != 32:
        raise ValueError("linalg.quantized_matmul requires an i32 accumulator")

    a_type = f"tensor<{spec.m}x{spec.k}xi{spec.a_width}>"
    b_type = f"tensor<{spec.k}x{spec.n}xi{spec.b_width}>"
    c_type = f"tensor<{spec.m}x{spec.n}xi{spec.acc_width}>"
    return f"""builtin.module {{
  func.func @{spec.top_name}(%a: {a_type}, %b: {b_type}) -> {c_type} {{
    %empty = tensor.empty() : {c_type}
    %zero = arith.constant 0 : i32
    %init = linalg.fill ins(%zero : i32) outs(%empty : {c_type}) -> {c_type}
    %out = linalg.quantized_matmul ins(
        %a, %b, %zero, %zero : {a_type}, {b_type}, i32, i32)
        outs(%init : {c_type}) -> {c_type}
    func.return %out : {c_type}
  }}
}}
"""


def lower_linalg_to_hw(module_text: str, *, sync_reset: bool = False) -> str:
    """Lower supported Linalg MLIR to the existing ``hw``/``comb``/``seq`` seam.

    Static tensor dimensions become flat row-major bit-vector ports.  The
    generated circuit is fully parallel and has one registered output cycle,
    matching :func:`lutc.matmul.generate_matmul_mlir`.
    """
    spec = replace(parse_linalg_matmul(module_text), sync_reset=sync_reset)
    return generate_matmul_mlir(spec)
