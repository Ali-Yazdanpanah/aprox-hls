"""The attention front -- Q/K/V projections and QK^T -- as Linalg, and as hardware.

This is the second real front end, after :mod:`lutc.linalg`. Where that module
accepts one ``linalg.quantized_matmul``, this one accepts the canonical *chain*
that opens a transformer encoder block::

    Q = X @ Wq      K = X @ Wk      V = X @ Wv          (i8 x i8 -> i32)
    Qq = requant(Q) Kq = requant(K) Vq = requant(V)     (i32 -> i8)
    S  = Qq @ Kq^T                                      (i8 x i8 -> i32)
    return S, Vq

``S`` and ``Vq`` are the outputs because they are exactly the two values the
rest of attention consumes: ``S`` feeds Softmax, and ``Vq`` is what the Softmax
result is then applied to. Everything past that point is a different problem --
Softmax is a bounded nonlinearity and belongs to the table path -- so this is a
natural place to cut.

**Per head.** The generated program describes *one* attention head: ``Wq``,
``Wk``, ``Wv`` are ``hidden x head_size``. That is faithful rather than a
simplification -- a head's projection weights really are a column slice of the
full ``hidden x hidden`` matrix -- and it keeps the Linalg free of
``tensor.extract_slice``. ``heads`` copies reproduce the full layer.

**Transposition is wiring, not hardware.** ``S[i][j] = sum_t Q[i][t] * K[j][t]``
reads a *row* of Q against a *row* of K. The ``linalg.transpose`` in the source
program therefore costs nothing in the lowering: it changes which bits are
gathered into a dot product's operand, and no gate implements it.

**Requantization is truncating, not saturating.** The emitted
``linalg.generic`` body is ``arith.shrsi`` then ``arith.trunci``, and the
hardware implements exactly that. This is deliberately *not*
:func:`lutc.transformer.requantize_signed`, which rounds and saturates. The
point is that the RTL implements the source program's semantics exactly, so
both sides state the same weaker operation rather than quietly disagreeing.
"""

from __future__ import annotations

from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects.arith import Arith, ConstantOp
from xdsl.dialects.builtin import Builtin, IntegerType, TensorType
from xdsl.dialects.func import Func, FuncOp, ReturnOp
from xdsl.dialects.linalg import Linalg
from xdsl.dialects.linalg.ops import FillOp, GenericOp, QuantizedMatmulOp, TransposeOp
from xdsl.dialects.tensor import Tensor
from xdsl.parser import Parser

from lutc.matmul import MatmulSpec, _Body, _dot_module

__all__ = [
    "AttentionFrontError",
    "AttentionSpec",
    "generate_attention_mlir",
    "lower_attention_to_hw",
    "parse_attention_mlir",
]


class AttentionFrontError(ValueError):
    """The source is valid MLIR, but outside the supported attention subset."""


@dataclass(frozen=True)
class AttentionSpec:
    """One attention head's projection-and-scores shape.

    Defaults are TinyBERT-4 (``4L-312D``) at sequence length 128.
    """

    seq: int = 128
    hidden: int = 312
    head_size: int = 26
    heads: int = 12
    act_bits: int = 8
    w_bits: int = 8
    acc_bits: int = 32
    requant_shift: int = 7
    sync_reset: bool = False

    def __post_init__(self) -> None:
        for field in ("seq", "hidden", "head_size", "heads"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field} must be a positive integer, got {value!r}")
        if self.heads * self.head_size != self.hidden:
            raise ValueError(
                f"heads * head_size must equal hidden: "
                f"{self.heads} * {self.head_size} != {self.hidden}"
            )
        if self.acc_bits != 32:
            raise ValueError("xdsl's linalg.quantized_matmul defines an i32 accumulator")
        if not 0 <= self.requant_shift <= 31:
            raise ValueError("requant_shift must be in [0, 31]")

    @property
    def top_name(self) -> str:
        suffix = "_rst" if self.sync_reset else ""
        return f"attn_s{self.seq}_h{self.hidden}_d{self.head_size}{suffix}"

    @property
    def proj_spec(self) -> MatmulSpec:
        """The ``X @ W`` projection, as a plain matmul shape."""
        return MatmulSpec(
            m=self.seq,
            k=self.hidden,
            n=self.head_size,
            a_width=self.act_bits,
            b_width=self.w_bits,
            acc_width=self.acc_bits,
        )

    @property
    def scores_spec(self) -> MatmulSpec:
        """The ``Q @ K^T`` scores, as a plain matmul shape."""
        return MatmulSpec(
            m=self.seq,
            k=self.head_size,
            n=self.seq,
            a_width=self.act_bits,
            b_width=self.act_bits,
            acc_width=self.acc_bits,
        )

    def macs(self, *, all_heads: bool = True) -> dict[str, int]:
        """Multiply-accumulate counts, per head or for the whole layer."""
        scale = self.heads if all_heads else 1
        projection = self.seq * self.hidden * self.head_size
        return {
            "q_proj": projection * scale,
            "k_proj": projection * scale,
            "v_proj": projection * scale,
            "scores": self.seq * self.head_size * self.seq * scale,
        }


_IDENTITY_2D = "affine_map<(d0, d1) -> (d0, d1)>"


def _requant_generic(
    source: str, result: str, rows: int, cols: int, acc_bits: int, act_bits: int
) -> str:
    acc = f"tensor<{rows}x{cols}xi{acc_bits}>"
    out = f"tensor<{rows}x{cols}xi{act_bits}>"
    return f"""    %{result}_e = tensor.empty() : {out}
    %{result} = linalg.generic {{
      indexing_maps = [{_IDENTITY_2D}, {_IDENTITY_2D}],
      iterator_types = ["parallel", "parallel"]
    }} ins(%{source} : {acc}) outs(%{result}_e : {out}) {{
    ^bb0(%{result}_in: i{acc_bits}, %{result}_out: i{act_bits}):
      %{result}_s = arith.shrsi %{result}_in, %shift : i{acc_bits}
      %{result}_t = arith.trunci %{result}_s : i{acc_bits} to i{act_bits}
      linalg.yield %{result}_t : i{act_bits}
    }} -> {out}"""


def _projection(name: str, weight: str, spec: AttentionSpec) -> str:
    s, h, d = spec.seq, spec.hidden, spec.head_size
    x_t = f"tensor<{s}x{h}xi{spec.act_bits}>"
    w_t = f"tensor<{h}x{d}xi{spec.w_bits}>"
    c_t = f"tensor<{s}x{d}xi{spec.acc_bits}>"
    return f"""    %{name}_e = tensor.empty() : {c_t}
    %{name}_i = linalg.fill ins(%zero : i32) outs(%{name}_e : {c_t}) -> {c_t}
    %{name} = linalg.quantized_matmul ins(
        %x, %{weight}, %zero, %zero : {x_t}, {w_t}, i32, i32)
        outs(%{name}_i : {c_t}) -> {c_t}"""


def generate_attention_mlir(spec: AttentionSpec | None = None) -> str:
    """Generate the canonical Linalg program for one attention head's front."""
    spec = spec or AttentionSpec()
    s, h, d = spec.seq, spec.hidden, spec.head_size
    aw, accw = spec.act_bits, spec.acc_bits

    x_t = f"tensor<{s}x{h}xi{aw}>"
    w_t = f"tensor<{h}x{d}xi{spec.w_bits}>"
    q_t = f"tensor<{s}x{d}xi{aw}>"
    kt_t = f"tensor<{d}x{s}xi{aw}>"
    sc_t = f"tensor<{s}x{s}xi{accw}>"

    return f"""// Generated by lutc: TinyBERT attention front, one head
//   Q,K,V = X @ (Wq,Wk,Wv) : {s}x{h} @ {h}x{d} -> {s}x{d}
//   S     = Q @ K^T        : {s}x{d} @ {d}x{s} -> {s}x{s}
builtin.module {{
  func.func @{spec.top_name}(
      %x: {x_t}, %wq: {w_t}, %wk: {w_t}, %wv: {w_t}) -> ({sc_t}, {q_t}) {{
    %zero = arith.constant 0 : i32
    %shift = arith.constant {spec.requant_shift} : i{accw}

{_projection("q", "wq", spec)}
{_projection("k", "wk", spec)}
{_projection("v", "wv", spec)}

{_requant_generic("q", "qq", s, d, accw, aw)}
{_requant_generic("k", "kq", s, d, accw, aw)}
{_requant_generic("v", "vq", s, d, accw, aw)}

    %kt_e = tensor.empty() : {kt_t}
    %kt = linalg.transpose ins(%kq : {q_t}) outs(%kt_e : {kt_t}) permutation = [1, 0]

    %s_e = tensor.empty() : {sc_t}
    %s_i = linalg.fill ins(%zero : i32) outs(%s_e : {sc_t}) -> {sc_t}
    %scores = linalg.quantized_matmul ins(
        %qq, %kt, %zero, %zero : {q_t}, {kt_t}, i32, i32)
        outs(%s_i : {sc_t}) -> {sc_t}

    func.return %scores, %vq : {sc_t}, {q_t}
  }}
}}
"""


def _context() -> Context:
    ctx = Context()
    for dialect in (Builtin, Func, Tensor, Arith, Linalg):
        ctx.load_dialect(dialect)
    return ctx


def _shape_and_width(value_type: object, label: str) -> tuple[tuple[int, ...], int]:
    if not isinstance(value_type, TensorType):
        raise AttentionFrontError(f"{label} must be a ranked tensor, got {value_type}")
    element = value_type.element_type
    if not isinstance(element, IntegerType):
        raise AttentionFrontError(f"{label} must have integer elements, got {element}")
    return value_type.get_shape(), element.width.data


def _constant(value: object, label: str) -> int:
    owner = getattr(value, "owner", None)
    if not isinstance(owner, ConstantOp):
        raise AttentionFrontError(f"{label} must be an arith.constant")
    return owner.value.value.data


def parse_attention_mlir(module_text: str) -> AttentionSpec:
    """Parse and verify the canonical attention-front program.

    This checks the *structure*, not merely the types: three projections sharing
    one activation input, three requantizations at a common shift, a transpose of
    the requantized K, and a scores matmul consuming Q against that transpose.
    """
    try:
        module = Parser(_context(), module_text, name="<attention-input>").parse_module()
        module.verify()
    except Exception as exc:  # noqa: BLE001 - xDSL parse/verify types are not stable API
        raise AttentionFrontError(f"xDSL rejected the attention input:\n{exc}") from exc

    funcs = [op for op in module.body.block.ops if isinstance(op, FuncOp)]
    if len(funcs) != 1:
        raise AttentionFrontError(f"expected exactly one func.func, found {len(funcs)}")
    func = funcs[0]

    matmuls = [op for op in module.walk() if isinstance(op, QuantizedMatmulOp)]
    if len(matmuls) != 4:
        raise AttentionFrontError(
            f"expected four linalg.quantized_matmul (Q, K, V, scores), found {len(matmuls)}"
        )
    generics = [op for op in module.walk() if isinstance(op, GenericOp)]
    if len(generics) != 3:
        raise AttentionFrontError(f"expected three requantizations, found {len(generics)}")
    transposes = [op for op in module.walk() if isinstance(op, TransposeOp)]
    if len(transposes) != 1:
        raise AttentionFrontError(f"expected one linalg.transpose, found {len(transposes)}")

    args = list(func.body.block.args)
    if len(args) != 4:
        raise AttentionFrontError("the function must take X, Wq, Wk, Wv")
    x = args[0]

    *projections, scores = matmuls
    for i, projection in enumerate(projections):
        if projection.inputs[0] is not x:
            raise AttentionFrontError(f"projection {i} must consume the X argument")
        if projection.inputs[1] is not args[i + 1]:
            raise AttentionFrontError(f"projection {i} must consume weight argument {i + 1}")
        fill = projection.outputs[0].owner
        if not isinstance(fill, FillOp):
            raise AttentionFrontError(f"projection {i} output must come from linalg.fill")
        if _constant(fill.inputs[0], "fill value") != 0:
            raise AttentionFrontError(f"projection {i} must accumulate from zero")
        for zero_point in projection.inputs[2:4]:
            if _constant(zero_point, "zero point") != 0:
                raise AttentionFrontError("only symmetric quantization is supported")

    x_shape, act_bits = _shape_and_width(x.type, "X")
    w_shape, w_bits = _shape_and_width(args[1].type, "Wq")
    if len(x_shape) != 2 or len(w_shape) != 2:
        raise AttentionFrontError("X and the weights must be rank-2 tensors")
    seq, hidden = x_shape
    w_hidden, head_size = w_shape
    if w_hidden != hidden:
        raise AttentionFrontError(f"weight rows {w_hidden} do not match hidden {hidden}")
    for i, weight in enumerate(args[2:], start=2):
        if _shape_and_width(weight.type, f"weight {i}") != (w_shape, w_bits):
            raise AttentionFrontError("all three projection weights must share a shape")

    shifts = set()
    requantized: dict[object, object] = {}
    for generic in generics:
        source = generic.inputs[0]
        if source.owner not in projections:
            raise AttentionFrontError("each requantization must consume a projection")
        shift_ops = [op for op in generic.regions[0].walk() if op.name == "arith.shrsi"]
        if len(shift_ops) != 1:
            raise AttentionFrontError("a requantization body must contain one arith.shrsi")
        shifts.add(_constant(shift_ops[0].operands[1], "requant shift"))
        requantized[source.owner] = generic
    if len(shifts) != 1:
        raise AttentionFrontError(f"all requantizations must share one shift, got {shifts}")
    if len(requantized) != 3:
        raise AttentionFrontError("each projection must be requantized exactly once")

    transpose = transposes[0]
    if transpose.inputs[0].owner is not requantized[projections[1]]:
        raise AttentionFrontError("linalg.transpose must consume the requantized K")
    if scores.inputs[0].owner is not requantized[projections[0]]:
        raise AttentionFrontError("the scores matmul must consume the requantized Q")
    if scores.inputs[1].owner is not transpose:
        raise AttentionFrontError("the scores matmul must consume the transposed K")

    returns = [op for op in module.walk() if isinstance(op, ReturnOp)]
    if len(returns) != 1 or len(returns[0].operands) != 2:
        raise AttentionFrontError("the function must return exactly (scores, V)")
    if returns[0].operands[0].owner is not scores:
        raise AttentionFrontError("the first returned value must be the scores matmul")
    if returns[0].operands[1].owner is not requantized[projections[2]]:
        raise AttentionFrontError("the second returned value must be the requantized V")

    _, acc_bits = _shape_and_width(scores.res[0].type, "scores")
    return AttentionSpec(
        seq=seq,
        hidden=hidden,
        head_size=head_size,
        heads=hidden // head_size,
        act_bits=act_bits,
        w_bits=w_bits,
        acc_bits=acc_bits,
        requant_shift=next(iter(shifts)),
    )


def _attention_top(spec: AttentionSpec) -> str:
    """The attention front as one ``hw.module``, instantiating shared dot units.

    Two structural facts drive the whole lowering, and both are decisions the
    *compiler* gets to make because it can see the dataflow:

    * ``K^T`` is never built. The scores dot reads row ``j`` of the requantized
      K where a literal transpose would have read column ``j`` of ``K^T``.
    * requantization is ``comb.extract`` of bits ``[shift, shift + act_bits)``,
      because an arithmetic right shift followed by a truncation to the low
      ``act_bits`` bits *is* that bit field. Neither costs a gate.
    """
    s, h, d = spec.seq, spec.hidden, spec.head_size
    aw, ww, accw = spec.act_bits, spec.w_bits, spec.acc_bits
    proj, scores = spec.proj_spec, spec.scores_spec

    x_bits = s * h * aw
    w_bits = h * d * ww
    proj_bits = s * d * accw
    q_bits = s * d * aw
    scores_bits = s * s * accw

    b = _Body()

    x_rows = [b.extract("%x", x_bits, i * h * aw, h * aw) for i in range(s)]

    def project(port: str) -> list[str]:
        """One ``X @ W`` -> the requantized ``s x d`` result, as row slices."""
        columns: list[str] = []
        for j in range(d):
            elements = [b.extract(port, w_bits, (t * d + j) * ww, ww) for t in range(h)]
            columns.append(b.concat(list(reversed(elements)), [ww] * h, h * ww))

        # Requantize each accumulator on the spot: the bit field is the result.
        rows: list[str] = []
        for i in range(s):
            fields: list[str] = []
            for j in range(d):
                acc = b.fresh()
                b.emit(
                    f'{acc} = hw.instance "{port[1:]}_dot_{i}_{j}" @{proj.dot_name}'
                    f"(row: {x_rows[i]}: i{h * aw}, col: {columns[j]}: i{h * ww})"
                    f" -> (y: i{accw})"
                )
                fields.append(b.extract(acc, accw, spec.requant_shift, aw))
            rows.append(b.concat(list(reversed(fields)), [aw] * d, d * aw))
        return rows

    q_rows = project("%wq")
    k_rows = project("%wk")
    v_rows = project("%wv")

    # S[i][j] = sum_t Q[i][t] * K[j][t] -- two *rows*. The transpose is free.
    score_values: list[str] = []
    for i in range(s):
        for j in range(s):
            out = b.fresh()
            b.emit(
                f'{out} = hw.instance "score_{i}_{j}" @{scores.dot_name}'
                f"(row: {q_rows[i]}: i{d * aw}, col: {k_rows[j]}: i{d * aw})"
                f" -> (y: i{accw})"
            )
            score_values.append(out)

    packed_scores = b.concat(
        list(reversed(score_values)), [accw] * (s * s), scores_bits
    )
    packed_v = b.concat(list(reversed(v_rows)), [d * aw] * s, q_bits)

    if spec.sync_reset:
        zero_s = b.fresh()
        b.emit(f"{zero_s} = hw.constant 0 : i{scores_bits}")
        reg_s = b.fresh()
        b.emit(
            f"{reg_s} = seq.compreg {packed_scores}, %clk reset %rst, {zero_s}"
            f" : i{scores_bits}"
        )
        zero_v = b.fresh()
        b.emit(f"{zero_v} = hw.constant 0 : i{q_bits}")
        reg_v = b.fresh()
        b.emit(f"{reg_v} = seq.compreg {packed_v}, %clk reset %rst, {zero_v} : i{q_bits}")
    else:
        reg_s = b.fresh()
        b.emit(f"{reg_s} = seq.compreg {packed_scores}, %clk : i{scores_bits}")
        reg_v = b.fresh()
        b.emit(f"{reg_v} = seq.compreg {packed_v}, %clk : i{q_bits}")

    b.emit(f"hw.output {reg_s}, {reg_v} : i{scores_bits}, i{q_bits}")

    ports = ["in %clk : !seq.clock"]
    if spec.sync_reset:
        ports.append("in %rst : i1")
    ports.extend(
        [
            f"in %x : i{x_bits}",
            f"in %wq : i{w_bits}",
            f"in %wk : i{w_bits}",
            f"in %wv : i{w_bits}",
            f"out scores : i{scores_bits}",
            f"out v : i{q_bits}",
        ]
    )
    _ = proj_bits  # documented port arithmetic; accumulators are never exposed
    return f"hw.module @{spec.top_name}({', '.join(ports)}) {{\n{b.render()}\n}}"


def lower_attention_to_hw(module_text: str, *, sync_reset: bool = False) -> str:
    """Lower the supported attention Linalg to the ``hw``/``comb``/``seq`` seam.

    Static tensor dimensions become flat row-major bit-vector ports, matching
    :func:`lutc.matmul.generate_matmul_mlir`. The result is fully parallel with
    one registered output cycle.
    """
    from dataclasses import replace

    spec = replace(parse_attention_mlir(module_text), sync_reset=sync_reset)
    proj, scores = spec.proj_spec, spec.scores_spec

    header = (
        f"// Generated by lutc: attention front, one head\n"
        f"//   projections {spec.seq}x{spec.hidden} @ {spec.hidden}x{spec.head_size}\n"
        f"//   scores      {spec.seq}x{spec.head_size} @ {spec.head_size}x{spec.seq}\n"
    )
    modules = [_dot_module(proj)]
    if scores.dot_name != proj.dot_name:
        modules.append(_dot_module(scores))
    modules.append(_attention_top(spec))
    return header + "\n".join(modules) + "\n"
