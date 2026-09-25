"""Pack a multi-root centroid DAG for a pipelined, BRAM-backed interpreter."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, log2
from pathlib import Path

from lutc.centroid import MultiDecisionDag

__all__ = [
    "PackedLevelDag",
    "emit_pipelined_interpreter_sv",
    "pack_level_dag",
    "write_label_memory",
    "write_level_memories",
]


@dataclass(frozen=True)
class PackedLevelDag:
    """Width-epoch-relative references with nodes stored per decision level."""

    levels: tuple[tuple[tuple[int, int], ...], ...]
    roots: tuple[int, ...]
    order: tuple[int, ...]
    reference_bits: tuple[int, ...]
    level_offsets: tuple[int, ...]
    rebase_offsets: tuple[int, ...]
    output_bits: int

    @property
    def nodes(self) -> int:
        return sum(len(level) for level in self.levels)

    @property
    def pipeline_stages(self) -> int:
        return 2 * len(self.levels)

    @property
    def stored_bits(self) -> int:
        node_bits = sum(
            len(entries) * 2 * self.reference_bits[level + 1]
            for level, entries in enumerate(self.levels)
        )
        return node_bits + len(self.roots) * self.reference_bits[0]

    def evaluate(self, book: int, address: int) -> int:
        reference = self.roots[book]
        for level, entries in enumerate(self.levels):
            start = self.level_offsets[level]
            if start <= reference < start + len(entries):
                low, high = entries[reference - start]
                reference = high if (address >> self.order[level]) & 1 else low
            elif self.rebase_offsets[level]:
                reference -= self.rebase_offsets[level]
        return reference


def pack_level_dag(dag: MultiDecisionDag) -> PackedLevelDag:
    """Encode references in a shrinking namespace at each level boundary."""
    level_for_bit = {bit: level for level, bit in enumerate(dag.order)}
    grouped_old: list[list[int]] = [[] for _ in dag.order]
    terminal_max = 0
    for old, (bit, low, high) in enumerate(dag.nodes):
        grouped_old[level_for_bit[bit]].append(old)
        for reference in (low, high):
            if reference < 0:
                terminal_max = max(terminal_max, -reference - 1)
    for root in dag.roots:
        if root < 0:
            terminal_max = max(terminal_max, -root - 1)

    bases = []
    old_to_new = {}
    following = 0
    for old_nodes in grouped_old:
        bases.append(following)
        for old in old_nodes:
            old_to_new[old] = following
            following += 1
    remaining = tuple(following - base for base in (*bases, following))

    raw_reference_bits = tuple(
        max(1, (nodes + terminal_max).bit_length()) for nodes in remaining
    )
    anchor_bases = []
    anchor = bases[0] if bases else 0
    for boundary, bits in enumerate(raw_reference_bits):
        if boundary and bits != raw_reference_bits[boundary - 1]:
            anchor = bases[boundary] if boundary < len(bases) else following
        anchor_bases.append(anchor)

    def encode(reference: int, boundary: int) -> int:
        if reference < 0:
            return following - anchor_bases[boundary] + (-reference - 1)
        encoded = old_to_new[reference] - anchor_bases[boundary]
        if encoded < 0:
            raise ValueError("DAG edge points to an earlier decision level")
        return encoded

    levels = tuple(
        tuple(
            (
                encode(dag.nodes[old][1], level + 1),
                encode(dag.nodes[old][2], level + 1),
            )
            for old in old_nodes
        )
        for level, old_nodes in enumerate(grouped_old)
    )
    roots = tuple(encode(root, 0) for root in dag.roots)
    level_offsets = tuple(
        bases[level] - anchor_bases[level] for level in range(len(grouped_old))
    )
    rebase_offsets = tuple(
        anchor_bases[level + 1] - anchor_bases[level]
        for level in range(len(grouped_old))
    )
    output_bits = max(1, terminal_max.bit_length())
    return PackedLevelDag(
        levels,
        roots,
        dag.order,
        raw_reference_bits,
        level_offsets,
        rebase_offsets,
        output_bits,
    )


def write_level_memories(packed: PackedLevelDag, directory: Path) -> None:
    """Write one readmemh image per nonempty decision level."""
    directory.mkdir(parents=True, exist_ok=True)
    for level, entries in enumerate(packed.levels):
        if not entries:
            continue
        child_bits = packed.reference_bits[level + 1]
        digits = ceil(2 * child_bits / 4)
        text = "\n".join(
            f"{low | (high << child_bits):0{digits}x}" for low, high in entries
        )
        (directory / f"dag-level-{level}.hex").write_text(text + "\n", encoding="ascii")


def write_label_memory(label_maps: tuple[tuple[int, ...], ...], directory: Path) -> None:
    """Write a power-of-two-strided per-book terminal-label remap."""
    if not label_maps or not label_maps[0]:
        raise ValueError("label maps cannot be empty")
    labels = len(label_maps[0])
    if labels & (labels - 1) or any(len(mapping) != labels for mapping in label_maps):
        raise ValueError("label maps must have one equal power-of-two row per book")
    bits = max(1, (labels - 1).bit_length())
    if any(value < 0 or value >= labels for mapping in label_maps for value in mapping):
        raise ValueError("remapped label is outside the table")
    book_bits = max(1, ceil(log2(len(label_maps))))
    depth = (1 << book_bits) * labels
    values = [0] * depth
    for book, mapping in enumerate(label_maps):
        values[book * labels : (book + 1) * labels] = mapping
    digits = ceil(bits / 4)
    text = "\n".join(f"{value:0{digits}x}" for value in values)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "dag-remap.hex").write_text(text + "\n", encoding="ascii")


def emit_pipelined_interpreter_sv(
    packed: PackedLevelDag,
    *,
    module_name: str = "dut",
    distributed_depth_threshold: int = 0,
    label_maps: tuple[tuple[int, ...], ...] | None = None,
    writable: bool = False,
    parallel_write: bool = False,
) -> str:
    """Emit a two-cycles-per-level pipeline with initiation interval one.

    ``writable=False`` (the default) is the baseline this project has already
    measured: every level memory and the root table are baked as
    ``$readmemh``-initialised ROM, fixed at synthesis time. That is fine for
    one module's worth of resident codebooks, but the real TinyBERT encoder
    needs 5,520 position-specific codebooks across 24 modules, and even a
    single module's 156 already consumes 95% of a small part's block RAM --
    nowhere near enough headroom to hold every module resident at once.

    ``writable=True`` adds one shared write bus (``we``, ``wsel``, ``waddr``,
    ``wdata``) across every level memory and the root table, so a resident
    *window* of books can be reloaded at runtime instead of requiring the
    whole codebook set to be baked in. This mirrors the baked-vs-loaded
    residency measurement already made for the DA tables earlier in this
    project (~40% LUT overhead for mutability); the point here is to measure
    the same trade for the interpreter's own BRAM, not to assume it.

    A single shared write port makes reload dominate: measured at 4 books,
    it costs one write PER NODE (~1,850 writes/book), 92-99.9% of total
    cycles at any realistic per-book compute count. ``parallel_write=True``
    gives every level and the root table its OWN write port -- the same fix
    already proven for the DA tables (1,296 -> 32 cycles there). Reload time
    drops from "sum of every node in the window" to "the deepest single
    level," at the cost of one write port's worth of extra routing per level.
    """
    if distributed_depth_threshold < 0:
        raise ValueError("distributed-depth threshold cannot be negative")
    levels = len(packed.levels)
    book_bits = max(1, ceil(log2(len(packed.roots))))
    address_bits = levels
    root_bits = packed.reference_bits[0]
    lines = [
        f"module {module_name}(input logic clk, input logic in_valid,",
        f"input logic [{book_bits - 1}:0] book, input logic [{address_bits - 1}:0] addr,",
    ]
    wsel_bits = max(1, ceil(log2(levels + 1)))
    max_row_bits = max([2 * b for b in packed.reference_bits[1:]] + [root_bits], default=1)
    max_addr_bits = max([1] + [max(1, len(e)).bit_length() for e in packed.levels] + [book_bits])
    if writable and not parallel_write:
        lines += [
            "input logic we,",
            f"input logic [{wsel_bits - 1}:0] wsel,",
            f"input logic [{max_addr_bits - 1}:0] waddr,",
            f"input logic [{max_row_bits - 1}:0] wdata,",
        ]
    elif writable and parallel_write:
        # One independent write port per level, plus one for the root table,
        # instead of a single port shared and selected by `wsel`. Every level
        # can be loaded on the SAME cycle as every other, so reload time
        # becomes the deepest single level rather than the sum of all nodes.
        lines.append(
            f"input logic root_we, input logic [{book_bits - 1}:0] root_waddr,"
            f" input logic [{root_bits - 1}:0] root_wdata,"
        )
        for level, entries in enumerate(packed.levels):
            depth_bits = max(1, max(1, len(entries) - 1).bit_length())
            row_bits = 2 * packed.reference_bits[level + 1]
            lines.append(
                f"input logic we_{level}, input logic [{depth_bits - 1}:0] waddr_{level},"
                f" input logic [{row_bits - 1}:0] wdata_{level},"
            )
    lines += [
        f"output logic out_valid, output logic [{packed.output_bits - 1}:0] y);",
    ]
    if writable and not parallel_write:
        # The root table was a giant `case` over `book` -- combinational logic
        # baked at synthesis time. It becomes a small writable memory instead,
        # read combinationally so the pipeline alignment below is unchanged.
        lines += [
            f"logic [{root_bits - 1}:0] root_mem [0:{(1 << book_bits) - 1}];",
            f"always_ff @(posedge clk) if (we && wsel == {wsel_bits}'d{levels})"
            f" root_mem[waddr[{book_bits - 1}:0]] <= wdata[{root_bits - 1}:0];",
            f"wire [{root_bits - 1}:0] selected_root = root_mem[book];",
        ]
    elif writable and parallel_write:
        lines += [
            f"logic [{root_bits - 1}:0] root_mem [0:{(1 << book_bits) - 1}];",
            "always_ff @(posedge clk) if (root_we)"
            f" root_mem[root_waddr] <= root_wdata;",
            f"wire [{root_bits - 1}:0] selected_root = root_mem[book];",
        ]
    else:
        lines += [
            f"logic [{root_bits - 1}:0] selected_root;",
            "always_comb begin",
            "  case (book)",
        ]
        for book, root in enumerate(packed.roots):
            lines.append(f"    {book_bits}'d{book}: selected_root = {root_bits}'d{root};")
        lines += [
            "    default: selected_root = '0;",
            "  endcase",
            "end",
        ]
    lines += [
        f"logic [{address_bits - 1}:0] addr_pipe [0:{2 * levels}];",
        f"logic valid_pipe [0:{2 * levels}];",
    ]
    if label_maps is not None:
        if len(label_maps) != len(packed.roots):
            raise ValueError("label maps must match the number of books")
        labels = 1 << packed.output_bits
        if any(len(mapping) != labels for mapping in label_maps):
            raise ValueError("label-map rows must cover every output label")
        lines.append(f"logic [{book_bits - 1}:0] book_pipe [0:{2 * levels}];")
    lines += [
        f"logic [{root_bits - 1}:0] ref_0;",
        "always_ff @(posedge clk) begin",
        "  ref_0 <= selected_root;",
        "  addr_pipe[0] <= addr;",
        "  valid_pipe[0] <= in_valid;",
    ]
    if label_maps is not None:
        lines.append("  book_pipe[0] <= book;")
    lines.append("end")
    for level, entries in enumerate(packed.levels):
        incoming = 2 * level
        read = incoming + 1
        outgoing = incoming + 2
        depth = max(1, len(entries))
        input_bits = packed.reference_bits[level]
        child_bits = packed.reference_bits[level + 1]
        start = packed.level_offsets[level]
        stop = start + len(entries)
        rebase = packed.rebase_offsets[level]
        memory_type = f"logic [{2 * child_bits - 1}:0] mem_{level} [0:{depth - 1}];"
        style = "distributed" if len(entries) < distributed_depth_threshold else "block"
        lines.append(f'(* rom_style = "{style}" *) {memory_type}')
        if writable and not parallel_write:
            row_bits = 2 * child_bits
            lines.append(
                f"always_ff @(posedge clk) if (we && wsel == {wsel_bits}'d{level})"
                f" mem_{level}[waddr[{max(1, depth - 1).bit_length() - 1}:0]]"
                f" <= wdata[{row_bits - 1}:0];"
            )
            if not entries:
                lines.append(f"initial mem_{level}[0] = '0;")
        elif writable and parallel_write:
            lines.append(
                f"always_ff @(posedge clk) if (we_{level})"
                f" mem_{level}[waddr_{level}[{max(1, depth - 1).bit_length() - 1}:0]]"
                f" <= wdata_{level};"
            )
            if not entries:
                lines.append(f"initial mem_{level}[0] = '0;")
        elif entries:
            lines.append(f'initial $readmemh("dag-level-{level}.hex", mem_{level});')
        else:
            lines.append(f"initial mem_{level}[0] = '0;")
        lines += [
            f"logic [{2 * child_bits - 1}:0] node_data_{level};",
            f"logic [{child_bits - 1}:0] miss_ref_{level};",
            f"logic [{child_bits - 1}:0] ref_{level + 1};",
            f"logic hit_{level};",
            f"wire level_hit_{level} = valid_pipe[{incoming}] && "
            f"ref_{level} >= {input_bits}'d{start} && "
            f"ref_{level} < {input_bits}'d{stop};",
            "always_ff @(posedge clk) begin",
            f"  addr_pipe[{read}] <= addr_pipe[{incoming}];",
            f"  valid_pipe[{read}] <= valid_pipe[{incoming}];",
        ]
        if label_maps is not None:
            lines.append(f"  book_pipe[{read}] <= book_pipe[{incoming}];")
        lines += [
            f"  hit_{level} <= level_hit_{level};",
            f"  miss_ref_{level} <= ref_{level} - {input_bits}'d{rebase};",
        ]
        if entries:
            lines.append(
                f"  if (level_hit_{level}) node_data_{level} <= "
                f"mem_{level}[ref_{level} - {input_bits}'d{start}];"
            )
        lines += [
            "end",
            "always_ff @(posedge clk) begin",
            f"  addr_pipe[{outgoing}] <= addr_pipe[{read}];",
            f"  valid_pipe[{outgoing}] <= valid_pipe[{read}];",
        ]
        if label_maps is not None:
            lines.append(f"  book_pipe[{outgoing}] <= book_pipe[{read}];")
        lines += [
            f"  if (hit_{level}) ref_{level + 1} <= "
            f"addr_pipe[{read}][{packed.order[level]}] ? "
            f"node_data_{level}[{2 * child_bits - 1}:{child_bits}] : "
            f"node_data_{level}[{child_bits - 1}:0];",
            f"  else ref_{level + 1} <= miss_ref_{level};",
            "end",
        ]
    if label_maps is None:
        lines += [
            f"always_comb out_valid = valid_pipe[{2 * levels}];",
            f"always_comb y = ref_{levels};",
        ]
    else:
        remap_depth = (1 << book_bits) * (1 << packed.output_bits)
        lines += [
            f'(* rom_style = "block" *) logic [{packed.output_bits - 1}:0] '
            f"remap_mem [0:{remap_depth - 1}];",
            'initial $readmemh("dag-remap.hex", remap_mem);',
            "always_ff @(posedge clk) begin",
            f"  y <= remap_mem[{{book_pipe[{2 * levels}], ref_{levels}}}];",
            f"  out_valid <= valid_pipe[{2 * levels}];",
            "end",
        ]
    lines += ["endmodule", ""]
    return "\n".join(lines)
