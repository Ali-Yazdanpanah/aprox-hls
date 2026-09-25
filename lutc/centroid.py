"""Exact specialization of a finite-domain, two-coordinate centroid encoder.

This experimental seam uses signed integer inputs and centroids, Chebyshev
distance, and lowest-index ties. It does not claim FP32 LUT-LLM equivalence.
All emitted candidates have baked codebooks and registered input/output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EncoderSpec:
    centroids: tuple[tuple[int, int], ...]
    bits: int = 8

    def __post_init__(self) -> None:
        if not 2 <= self.bits <= 8:
            raise ValueError("exhaustive specialization supports 2..8 input bits")
        if not 1 <= len(self.centroids) <= 256:
            raise ValueError("expected 1..256 centroids")
        low = -(1 << (self.bits - 1))
        for pair in self.centroids:
            if len(pair) != 2 or any(type(v) is not int or not low <= v < -low for v in pair):
                raise ValueError("centroids must contain pairs of in-range signed integers")

    @property
    def index_bits(self) -> int:
        return max(1, (len(self.centroids) - 1).bit_length())


def reference(spec: EncoderSpec, x: int, y: int) -> int:
    """Scalar specification, independent of the vectorized compiler."""
    return min(
        range(len(spec.centroids)),
        key=lambda i: (max(abs(x - spec.centroids[i][0]), abs(y - spec.centroids[i][1])), i),
    )


def assignment_table(spec: EncoderSpec) -> np.ndarray:
    """Unsigned address packs x in the low bits and y in the high bits."""
    addresses = np.arange(1 << (2 * spec.bits), dtype=np.int32)
    mask = (1 << spec.bits) - 1
    xy = np.stack((addresses & mask, addresses >> spec.bits), axis=1)
    xy = np.where(xy >= (1 << (spec.bits - 1)), xy - (1 << spec.bits), xy)
    cb = np.asarray(spec.centroids, dtype=np.int32)
    result = np.empty(len(addresses), dtype=np.int32)
    for start in range(0, len(addresses), 2048):
        distance = np.abs(xy[start : start + 2048, None, :] - cb[None, :, :]).max(axis=2)
        result[start : start + 2048] = distance.argmin(axis=1)
    return result


@dataclass(frozen=True)
class DecisionDag:
    # Negative references encode terminal value as -value-1. Other references
    # index a bottom-up node array, making combinational emission straightforward.
    nodes: tuple[tuple[int, int, int], ...]
    root: int
    order: tuple[int, ...]

    def evaluate(self, address: int) -> int:
        node = self.root
        while node >= 0:
            bit, lo, hi = self.nodes[node]
            node = hi if (address >> bit) & 1 else lo
        return -node - 1


def compile_dag(values: list[int], order: tuple[int, ...]) -> DecisionDag:
    """Reduced ordered multi-terminal decision DAG, with exact subtree sharing."""
    if sorted(order) != list(range(len(order))) or len(values) != 1 << len(order):
        raise ValueError("order must permute every address bit")
    if any(type(v) is not int or v < 0 for v in values):
        raise ValueError("terminal values must be nonnegative integers")
    # Permute to recursion order once. The first variable is the outermost axis.
    indices = np.arange(len(values), dtype=np.int32)
    permuted = np.zeros_like(indices)
    for level, bit in enumerate(order):
        permuted |= ((indices >> (len(order) - 1 - level)) & 1) << bit
    data = np.asarray(values, dtype=object)[permuted]
    nodes: list[tuple[int, int, int]] = []
    unique: dict[tuple[int, int, int], int] = {}

    def visit(items: np.ndarray, level: int) -> int:
        if np.all(items == items[0]):
            return -int(items[0]) - 1
        mid = len(items) // 2
        lo, hi = visit(items[:mid], level + 1), visit(items[mid:], level + 1)
        if lo == hi:
            return lo
        key = (order[level], lo, hi)
        if key not in unique:
            unique[key] = len(nodes)
            nodes.append(key)
        return unique[key]

    root = visit(data, 0)
    return DecisionDag(tuple(nodes), root, order)


@dataclass(frozen=True)
class MultiDecisionDag:
    """Several assignment functions sharing one reduced decision-node pool."""

    nodes: tuple[tuple[int, int, int], ...]
    roots: tuple[int, ...]
    order: tuple[int, ...]

    def evaluate(self, book: int, address: int) -> int:
        node = self.roots[book]
        while node >= 0:
            bit, lo, hi = self.nodes[node]
            node = hi if (address >> bit) & 1 else lo
        return -node - 1


def compile_multi_dag(
    tables: list[list[int]], order: tuple[int, ...], *, share: bool = True
) -> MultiDecisionDag:
    """Compile several equal-sized truth tables, optionally sharing subgraphs."""
    if not tables:
        raise ValueError("at least one assignment table is required")
    size = len(tables[0])
    if size < 2 or size & (size - 1):
        raise ValueError("assignment-table size must be a power of two")
    variables = size.bit_length() - 1
    if sorted(order) != list(range(variables)):
        raise ValueError("order must permute every address bit")
    if any(len(values) != size for values in tables):
        raise ValueError("all assignment tables must have the same size")
    if any(type(value) is not int or value < 0 for values in tables for value in values):
        raise ValueError("terminal values must be nonnegative integers")

    indices = np.arange(size, dtype=np.int32)
    permuted = np.zeros_like(indices)
    for level, bit in enumerate(order):
        permuted |= ((indices >> (variables - 1 - level)) & 1) << bit

    nodes: list[tuple[int, int, int]] = []
    shared_unique: dict[tuple[int, int, int], int] = {}
    roots: list[int] = []
    for values in tables:
        data = np.asarray(values, dtype=object)[permuted]
        unique = shared_unique if share else {}

        def visit(
            items: np.ndarray, level: int, unique: dict[tuple[int, int, int], int] = unique
        ) -> int:
            if np.all(items == items[0]):
                return -int(items[0]) - 1
            mid = len(items) // 2
            lo = visit(items[:mid], level + 1)
            hi = visit(items[mid:], level + 1)
            if lo == hi:
                return lo
            key = (order[level], lo, hi)
            if key not in unique:
                unique[key] = len(nodes)
                nodes.append(key)
            return unique[key]

        roots.append(visit(data, 0))
    return MultiDecisionDag(tuple(nodes), tuple(roots), order)


def select_multi_dag(
    tables: list[list[int]], bits: int
) -> tuple[MultiDecisionDag, list[dict[str, int | str]]]:
    """Choose one deterministic variable order for a shared multi-root DAG."""
    descending = tuple(range(bits - 1, -1, -1))
    orders = {
        "interleaved": tuple(value for bit in descending for value in (bit, bits + bit)),
        "x_first": descending + tuple(bits + bit for bit in descending),
        "y_first": tuple(bits + bit for bit in descending) + descending,
    }
    candidates = [
        (name, compile_multi_dag(tables, order, share=True)) for name, order in orders.items()
    ]
    selected = min(candidates, key=lambda item: len(item[1].nodes))[1]
    return selected, [
        {"order": name, "nodes": len(dag.nodes)} for name, dag in candidates
    ]


def dag_pipeline_levels(dag: DecisionDag) -> int:
    """Number of register stages ``emit_sv(..., "dag_pipelined")`` needs:
    one per distinct level of ``dag.order`` that any node actually tests.
    """
    if dag.root < 0:
        return 0
    order_index = {bit: level for level, bit in enumerate(dag.order)}
    levels = {order_index[bit] for bit, _lo, _hi in dag.nodes}
    return max(levels) + 1 if levels else 0


def select_dag(values: list[int], bits: int) -> tuple[DecisionDag, list[dict]]:
    """Small deterministic order search; node count is not a routed area model."""
    descending = tuple(range(bits - 1, -1, -1))
    orders = {
        "interleaved": tuple(v for b in descending for v in (b, bits + b)),
        "x_first": descending + tuple(bits + b for b in descending),
        "y_first": tuple(bits + b for b in descending) + descending,
    }
    candidates = [(name, compile_dag(values, order)) for name, order in orders.items()]
    selected = min(candidates, key=lambda item: len(item[1].nodes))[1]
    return selected, [{"order": name, "nodes": len(dag.nodes)} for name, dag in candidates]


def emit_sv(
    spec: EncoderSpec,
    variant: str,
    *,
    labels: tuple[int, ...] | None = None,
    width: int | None = None,
    dag: DecisionDag | None = None,
) -> str:
    """Emit a search tree, synchronous block ROM, or reduced decision DAG.

    labels optionally map each centroid directly to a packed quantized product
    row, enabling assignment/row fusion with exactly the same output interface.
    ROM data is supplied separately as encoder.hex in the build directory.
    Latency is one internal clock interval after the input register, II=1.
    """
    labels = tuple(range(len(spec.centroids))) if labels is None else labels
    width = spec.index_bits if width is None else width
    if len(labels) != len(spec.centroids) or width < 1:
        raise ValueError("one output label per centroid and positive output width required")
    if any(type(v) is not int or not 0 <= v < (1 << width) for v in labels):
        raise ValueError("label does not fit output width")
    b, iw = spec.bits, spec.index_bits
    lines = [
        "module dut(input logic clk,",
        f"input logic [{2 * b - 1}:0] addr, output logic [{width - 1}:0] y);",
        f"logic [{2 * b - 1}:0] a;",
        "always_ff @(posedge clk) a <= addr;",
    ]
    if variant == "rom":
        lines += [
            f'(* rom_style = "block" *) logic [{width - 1}:0] mem [0:{(1 << (2 * b)) - 1}];',
            'initial $readmemh("encoder.hex", mem);',
            "always_ff @(posedge clk) y <= mem[a];",
        ]
    else:
        lines.append(f"wire [{width - 1}:0] value;")
        if variant == "dag":
            if dag is None:
                raise ValueError("dag variant needs a compiled DAG")

            def ref(node: int) -> str:
                return f"{width}'d{-node - 1}" if node < 0 else f"n{node}"

            for i, (bit, lo, hi) in enumerate(dag.nodes):
                lines.append(f"wire [{width - 1}:0] n{i} = a[{bit}] ? {ref(hi)} : {ref(lo)};")
            lines.append(f"assign value = {ref(dag.root)};")
        elif variant == "dag_pipelined":
            # The DAG has no uniform per-address depth (different addresses
            # resolve at different levels), so it cannot be pipelined by
            # simply registering the flat wire chain the way the tournament's
            # data-independent levels were. "level" -- the position of
            # node.bit within dag.order -- is well defined for every node,
            # but compile_dag's reduction can SKIP levels along some branches
            # (when an intermediate split's two halves collapse to the same
            # child before diverging further), so a node's child is not
            # always exactly level+1 -- it can be several levels deeper.
            # Each stage therefore only tests nodes that belong to exactly
            # this level; anything else (already resolved, or unresolved but
            # not yet due -- a node several levels further on) is carried
            # through unchanged, to be tested when its own level's stage
            # comes around. The original address must be pipelined alongside
            # the state (one register per level) since each level tests a
            # different one of its bits, unlike the tournament, which only
            # reads the address once before the first register.
            if dag is None:
                raise ValueError("dag_pipelined variant needs a compiled DAG")
            nodes = dag.nodes
            order_index = {bit: level for level, bit in enumerate(dag.order)}
            by_level: dict[int, list[int]] = {}
            for gi, (bit, _lo, _hi) in enumerate(nodes):
                by_level.setdefault(order_index[bit], []).append(gi)
            num_levels = (max(by_level) + 1) if by_level else 0
            if dag.root < 0 or num_levels == 0:
                lines.append(f"assign value = {width}'d{-dag.root - 1};")
            else:
                idx_bits = max(1, (len(nodes) - 1).bit_length())
                payload_w = max(width, idx_bits)

                def ref_expr(node_ref: int) -> tuple[str, str]:
                    if node_ref < 0:
                        return "1'b1", f"{payload_w}'d{-node_ref - 1}"
                    return "1'b0", f"{payload_w}'d{node_ref}"

                addr_w = 2 * b
                lines.append(f"wire [{addr_w - 1}:0] pa0 = a;")
                for lvl in range(1, num_levels):
                    lines.append(f"logic [{addr_w - 1}:0] pa{lvl};")
                for lvl in range(num_levels):
                    lines.append(f"logic st{lvl}_resolved;")
                    lines.append(f"logic [{payload_w - 1}:0] st{lvl}_payload;")

                root_bit, root_lo, root_hi = nodes[dag.root]
                lo_r, lo_p = ref_expr(root_lo)
                hi_r, hi_p = ref_expr(root_hi)
                lines += [
                    f"wire n0_resolved = pa0[{root_bit}] ? {hi_r} : {lo_r};",
                    f"wire [{payload_w - 1}:0] n0_payload = pa0[{root_bit}] ? {hi_p} : {lo_p};",
                ]
                for lvl in range(1, num_levels):
                    lines.append(f"logic lvl{lvl}_resolved;")
                    lines.append(f"logic [{payload_w - 1}:0] lvl{lvl}_payload;")
                    lines.append("always_comb begin")
                    lines.append(f"  if (st{lvl - 1}_resolved) begin")
                    lines.append(f"    lvl{lvl}_resolved = st{lvl - 1}_resolved;")
                    lines.append(f"    lvl{lvl}_payload = st{lvl - 1}_payload;")
                    lines.append("  end else begin")
                    lines.append(f"    case (st{lvl - 1}_payload)")
                    for gi in by_level.get(lvl, []):
                        bit, lo, hi = nodes[gi]
                        lo_r, lo_p = ref_expr(lo)
                        hi_r, hi_p = ref_expr(hi)
                        lines.append(f"      {payload_w}'d{gi}: begin")
                        lines.append(f"        lvl{lvl}_resolved = pa{lvl}[{bit}] ? {hi_r} : {lo_r};")
                        lines.append(f"        lvl{lvl}_payload = pa{lvl}[{bit}] ? {hi_p} : {lo_p};")
                        lines.append("      end")
                    lines.append(
                        f"      default: begin lvl{lvl}_resolved = 1'b0; "
                        f"lvl{lvl}_payload = st{lvl - 1}_payload; end"
                    )
                    lines.append("    endcase")
                    lines.append("  end")
                    lines.append("end")
                lines.append("always_ff @(posedge clk) begin")
                lines.append("  st0_resolved <= n0_resolved;")
                lines.append("  st0_payload <= n0_payload;")
                for lvl in range(1, num_levels):
                    lines.append(f"  pa{lvl} <= pa{lvl - 1};")
                    lines.append(f"  st{lvl}_resolved <= lvl{lvl}_resolved;")
                    lines.append(f"  st{lvl}_payload <= lvl{lvl}_payload;")
                lines.append("end")
                lines.append(f"assign value = st{num_levels - 1}_payload[{width - 1}:0];")
        elif variant in ("search", "search_pipelined"):
            # A balanced tournament is a stronger static baseline than the
            # legacy probe's serial argmin. Equal distances select the left
            # subtree, preserving first-index ties even for duplicate centroids.
            #
            # "search" computes the whole tree -- distance for all C centroids,
            # then every level of the reduction -- as one combinational block
            # between the input and output register. That block does not close
            # timing at any lane count we measured (>=21 ns). LUT-LLM's own
            # BPCSU does not do this either: it "arranges dPEs into multiple
            # pipeline chains" with staged collection, i.e. the real published
            # architecture is already pipelined. "search_pipelined" registers
            # the distance stage and every tournament level, matching that
            # architecture, so the comparison against the compiled DAG is
            # against a fairly-pipelined baseline rather than an unpipelined
            # strawman.
            pipelined = variant == "search_pipelined"
            active = []
            for i, (cx, cy) in enumerate(spec.centroids):
                for axis, c, lo in (("x", cx, 0), ("z", cy, b)):
                    literal = f"{b + 1}'sd{abs(c)}"
                    op = "+" if c < 0 else "-"
                    lines += [
                        f"wire signed [{b}:0] {axis}{i} = "
                        f"$signed({{a[{lo + b - 1}],a[{lo + b - 1}:{lo}]}}) {op} {literal};",
                        f"wire [{b}:0] u{axis}{i} = {axis}{i}[{b}] ? -{axis}{i} : {axis}{i};",
                    ]
                lines += [
                    f"wire [{b}:0] d{i} = ux{i} > uz{i} ? ux{i} : uz{i};",
                    f"wire [{iw - 1}:0] i{i} = {iw}'d{i};",
                ]
                active.append((f"d{i}", f"i{i}"))

            def register_stage(pairs: list[tuple[str, str]], stage: str) -> list[tuple[str, str]]:
                """Insert one pipeline register between two combinational
                stages: a plain wire on the "search" path, a registered copy
                on "search_pipelined". Called once after distance compute and
                once per tournament level, so each stage does only the work of
                one comparator generation instead of the whole reduction.
                """
                if not pipelined:
                    return pairs
                registered = []
                decls, assigns = [], []
                for k, (dn, iname) in enumerate(pairs):
                    rd, ri = f"{stage}d{k}_r", f"{stage}i{k}_r"
                    decls += [f"logic [{b}:0] {rd};", f"logic [{iw - 1}:0] {ri};"]
                    assigns += [f"{rd} <= {dn};", f"{ri} <= {iname};"]
                    registered.append((rd, ri))
                lines.extend(decls)
                lines.append("always_ff @(posedge clk) begin")
                lines.extend("  " + a for a in assigns)
                lines.append("end")
                return registered

            active = register_stage(active, "s0_")
            counter = 0
            level = 1
            while len(active) > 1:
                following = []
                for j in range(0, len(active), 2):
                    if j + 1 == len(active):
                        following.append(active[j])
                        continue
                    ld, li = active[j]
                    rd, ri = active[j + 1]
                    nd, ni = f"td{counter}", f"ti{counter}"
                    lines += [
                        f"wire [{b}:0] {nd} = {ld} <= {rd} ? {ld} : {rd};",
                        f"wire [{iw - 1}:0] {ni} = {ld} <= {rd} ? {li} : {ri};",
                    ]
                    following.append((nd, ni))
                    counter += 1
                active = register_stage(following, f"s{level}_")
                level += 1
            lines.append(f"logic [{width - 1}:0] decoded;")
            lines.append(f"always_comb case ({active[0][1]})")
            for i, label in enumerate(labels):
                lines.append(f"{iw}'d{i}: decoded = {width}'d{label};")
            lines += ["default: decoded = '0;", "endcase", "assign value = decoded;"]
        else:
            raise ValueError(f"unknown variant {variant!r}")
        lines.append("always_ff @(posedge clk) y <= value;")
    return "\n".join([*lines, "endmodule", ""])
