from pathlib import Path

from lutc.centroid import compile_multi_dag
from lutc.centroid_interpreter import (
    emit_pipelined_interpreter_sv,
    pack_level_dag,
    write_label_memory,
    write_level_memories,
)


def test_level_packing_preserves_multiple_functions(tmp_path: Path) -> None:
    tables = [
        [0, 0, 1, 1, 2, 2, 3, 3],
        [3, 2, 1, 0, 3, 2, 1, 0],
    ]
    dag = compile_multi_dag(tables, (2, 1, 0))
    packed = pack_level_dag(dag)
    for book, table in enumerate(tables):
        assert [packed.evaluate(book, address) for address in range(8)] == table
    assert packed.pipeline_stages == 6
    assert packed.stored_bits > 0
    assert len(packed.reference_bits) == 4
    assert all(
        left >= right
        for left, right in zip(
            packed.reference_bits, packed.reference_bits[1:], strict=False
        )
    )
    assert packed.reference_bits[-1] == packed.output_bits

    write_level_memories(packed, tmp_path)
    assert list(tmp_path.glob("dag-level-*.hex"))
    rtl = emit_pipelined_interpreter_sv(packed)
    assert 'rom_style = "block"' in rtl
    assert "input logic in_valid" in rtl
    assert "output logic out_valid" in rtl


def test_packing_supports_terminal_roots() -> None:
    dag = compile_multi_dag([[5] * 16, [2] * 16], (3, 2, 1, 0))
    packed = pack_level_dag(dag)
    assert packed.nodes == 0
    assert packed.reference_bits == (3, 3, 3, 3, 3)
    assert packed.evaluate(0, 9) == 5
    assert packed.evaluate(1, 9) == 2


def test_shallow_levels_can_be_forced_to_distributed_rom() -> None:
    dag = compile_multi_dag([[0, 1, 0, 1]], (1, 0))
    packed = pack_level_dag(dag)
    rtl = emit_pipelined_interpreter_sv(packed, distributed_depth_threshold=2048)
    assert 'rom_style = "distributed"' in rtl


def test_label_remap_adds_one_synchronous_stage(tmp_path: Path) -> None:
    dag = compile_multi_dag([[0, 0, 1, 1], [1, 1, 0, 0]], (1, 0))
    packed = pack_level_dag(dag)
    maps = ((1, 0), (0, 1))
    write_label_memory(maps, tmp_path)
    assert (tmp_path / "dag-remap.hex").read_text(encoding="ascii").splitlines() == [
        "1",
        "0",
        "0",
        "1",
    ]
    rtl = emit_pipelined_interpreter_sv(packed, label_maps=maps)
    assert "remap_mem" in rtl
    assert "book_pipe" in rtl
