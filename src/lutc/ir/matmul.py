"""Parameterized integer matmul, emitted as MLIR text in ``hw``/``comb``/``seq``.

Phase 1 deliberately builds MLIR as a string rather than through dialect
definitions. The point of the phase is to test the *back end*; introducing a
dialect here would add a second unvalidated component to every failure.

The design computes ``C = A x B`` for ``A: MxK`` and ``B: KxN`` of signed
integers, fully parallel, with a registered output. Latency is one cycle:
combinational multiply-and-reduce, then one register stage.

Arithmetic, chosen to be exactly representable and to avoid oversized operators:

* operands are sign-extended from 8 to 16 bits and multiplied at 16 bits. An
  ``int8 x int8`` product spans ``-16256 .. 16384``, which fits a signed 16-bit
  value, so this is exact rather than truncating.
* each product is sign-extended to 32 bits and summed by a balanced binary
  adder tree. The tree is emitted explicitly, rather than leaning on variadic
  ``comb.add``, so that a later retiming pass has named intermediate values to
  cut at.

Ports are flat bit vectors, not per-element ports, which is what an accelerator
interface actually looks like and keeps the port count independent of size:

===========  ===================  =====================================
Port         Width                Element ``(i, j)`` occupies
===========  ===================  =====================================
``a``        ``M*K*8``            bits ``[(i*K + j)*8 +: 8]``
``b``        ``K*N*8``            bits ``[(i*N + j)*8 +: 8]``
``c``        ``M*N*32``           bits ``[(i*N + j)*32 +: 32]``
===========  ===================  =====================================

Every op used here passed the round-trip gate; see ``docs/roundtrip-matrix.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["MatmulSpec", "generate_matmul_mlir"]


@dataclass(frozen=True)
class MatmulSpec:
    """Shape and interface of a generated matmul block.

    ``MatmulSpec(n)`` gives the square ``n x n`` case the brief asks for.
    """

    m: int
    k: int | None = None
    n: int | None = None
    a_width: int = 8
    b_width: int = 8
    acc_width: int = 32
    sync_reset: bool = False

    def __post_init__(self) -> None:
        if self.k is None:
            object.__setattr__(self, "k", self.m)
        if self.n is None:
            object.__setattr__(self, "n", self.m)
        for field in ("m", "k", "n"):
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be >= 1, got {getattr(self, field)}")
        if self.acc_width < self.prod_width:
            raise ValueError(
                f"acc_width {self.acc_width} cannot hold a "
                f"{self.prod_width}-bit product"
            )

    @property
    def prod_width(self) -> int:
        """Width at which a single product is computed, exactly."""
        return self.a_width + self.b_width

    @property
    def a_bits(self) -> int:
        return self.m * self.k * self.a_width

    @property
    def b_bits(self) -> int:
        return self.k * self.n * self.b_width

    @property
    def c_bits(self) -> int:
        return self.m * self.n * self.acc_width

    @property
    def dot_name(self) -> str:
        return f"dot_k{self.k}_{self.a_width}x{self.b_width}_{self.acc_width}"

    @property
    def top_name(self) -> str:
        suffix = "_rst" if self.sync_reset else ""
        return f"matmul_{self.m}x{self.k}x{self.n}{suffix}"


class _Body:
    """Accumulates the lines of one ``hw.module`` body and hands out SSA names."""

    def __init__(self, prefix: str = "v") -> None:
        self._lines: list[str] = []
        self._prefix = prefix
        self._count = 0

    def fresh(self) -> str:
        self._count += 1
        return f"%{self._prefix}{self._count}"

    def emit(self, line: str) -> None:
        self._lines.append(f"  {line}")

    def render(self) -> str:
        return "\n".join(self._lines)

    # -- reusable IR idioms -------------------------------------------------

    def extract(self, src: str, src_width: int, offset: int, width: int) -> str:
        """``comb.extract``: take ``width`` bits starting at bit ``offset``."""
        out = self.fresh()
        self.emit(f"{out} = comb.extract {src} from {offset} : (i{src_width}) -> i{width}")
        return out

    def sign_extend(self, src: str, src_width: int, dst_width: int) -> str:
        """Sign-extend by replicating the top bit and concatenating.

        There is no ``comb.sext``; this is the canonical spelling.
        """
        if dst_width == src_width:
            return src
        sign = self.extract(src, src_width, src_width - 1, 1)
        pad = dst_width - src_width
        filler = self.fresh()
        self.emit(f"{filler} = comb.replicate {sign} : (i1) -> i{pad}")
        out = self.fresh()
        self.emit(f"{out} = comb.concat {filler}, {src} : i{pad}, i{src_width}")
        return out

    def tree_add(self, values: list[str], width: int) -> str:
        """Balanced binary reduction, so depth is ``ceil(log2(len(values)))``."""
        level = list(values)
        while len(level) > 1:
            nxt: list[str] = []
            for i in range(0, len(level) - 1, 2):
                out = self.fresh()
                self.emit(f"{out} = comb.add {level[i]}, {level[i + 1]} : i{width}")
                nxt.append(out)
            if len(level) % 2:
                nxt.append(level[-1])  # odd one out rides to the next level
            level = nxt
        return level[0]

    def concat(self, parts: list[str], widths: list[int], total: int) -> str:
        """``comb.concat``, which is most-significant-first."""
        out = self.fresh()
        operands = ", ".join(parts)
        types = ", ".join(f"i{w}" for w in widths)
        self.emit(f"{out} = comb.concat {operands} : {types}")
        assert sum(widths) == total
        return out


def _dot_module(spec: MatmulSpec) -> str:
    """One K-element dot product: sign-extend, multiply, reduce.

    Emitted once and instantiated ``M*N`` times, which keeps the generated
    Verilog proportional to K rather than to ``M*K*N``.
    """
    k, aw, bw = spec.k, spec.a_width, spec.b_width
    pw, accw = spec.prod_width, spec.acc_width
    row_bits, col_bits = k * aw, k * bw

    b = _Body()
    products: list[str] = []
    for i in range(k):
        a_i = b.extract("%row", row_bits, i * aw, aw)
        b_i = b.extract("%col", col_bits, i * bw, bw)
        a_ext = b.sign_extend(a_i, aw, pw)
        b_ext = b.sign_extend(b_i, bw, pw)
        prod = b.fresh()
        b.emit(f"{prod} = comb.mul {a_ext}, {b_ext} : i{pw}")
        products.append(b.sign_extend(prod, pw, accw))

    total = b.tree_add(products, accw)
    b.emit(f"hw.output {total} : i{accw}")

    return (
        f"hw.module @{spec.dot_name}"
        f"(in %row : i{row_bits}, in %col : i{col_bits}, out y : i{accw}) {{\n"
        f"{b.render()}\n}}"
    )


def _top_module(spec: MatmulSpec) -> str:
    m, k, n = spec.m, spec.k, spec.n
    aw, bw, accw = spec.a_width, spec.b_width, spec.acc_width

    b = _Body()

    # A is row-major, so a row is one contiguous slice.
    rows = [b.extract("%a", spec.a_bits, i * k * aw, k * aw) for i in range(m)]

    # B is row-major too, so a *column* is strided and has to be gathered.
    # comb.concat is most-significant-first, hence the reversed element order.
    cols: list[str] = []
    for j in range(n):
        elems = [b.extract("%b", spec.b_bits, (t * n + j) * bw, bw) for t in range(k)]
        cols.append(b.concat(list(reversed(elems)), [bw] * k, k * bw))

    # One dot instance per output element.
    results: list[str] = []
    for i in range(m):
        for j in range(n):
            out = b.fresh()
            b.emit(
                f"{out} = hw.instance \"dot_{i}_{j}\" @{spec.dot_name}"
                f"(row: {rows[i]}: i{k * aw}, col: {cols[j]}: i{k * bw})"
                f" -> (y: i{accw})"
            )
            results.append(out)

    packed = b.concat(list(reversed(results)), [accw] * (m * n), spec.c_bits)

    if spec.sync_reset:
        zero = b.fresh()
        b.emit(f"{zero} = hw.constant 0 : i{spec.c_bits}")
        reg = b.fresh()
        b.emit(f"{reg} = seq.compreg {packed}, %clk reset %rst, {zero} : i{spec.c_bits}")
    else:
        reg = b.fresh()
        b.emit(f"{reg} = seq.compreg {packed}, %clk : i{spec.c_bits}")

    b.emit(f"hw.output {reg} : i{spec.c_bits}")

    ports = ["in %clk : !seq.clock"]
    if spec.sync_reset:
        ports.append("in %rst : i1")
    ports.append(f"in %a : i{spec.a_bits}")
    ports.append(f"in %b : i{spec.b_bits}")
    ports.append(f"out c : i{spec.c_bits}")

    return f"hw.module @{spec.top_name}({', '.join(ports)}) {{\n{b.render()}\n}}"


def generate_matmul_mlir(spec: MatmulSpec | int) -> str:
    """Return a complete MLIR module implementing ``spec``.

    Accepts an ``int`` as shorthand for the square ``n x n`` case.
    """
    if isinstance(spec, int):
        spec = MatmulSpec(spec)

    header = (
        f"// Generated by lutc: {spec.m}x{spec.k} * {spec.k}x{spec.n}"
        f" int{spec.a_width} -> int{spec.acc_width}"
        f"{', sync reset' if spec.sync_reset else ''}\n"
    )
    return header + _dot_module(spec) + "\n" + _top_module(spec) + "\n"
