from lutc.centroid import EncoderSpec, assignment_table
from scripts.centroid_qprojection import design_sv, projection_reference


def test_projection_reference_and_matched_structures():
    spec = EncoderSpec(((-2, -2), (0, 0), (1, 1), (3, 3)), 3)
    assignment = assignment_table(spec)
    rows = [[i + j for j in range(16)] for i in range(4)]
    weights = [[0, 1], [2, 3]]
    addresses = [0, 9]
    got = projection_reference(assignment, rows, weights, addresses)
    assert got == [
        rows[assignment[0]][0] + rows[assignment[9]][1],
        rows[assignment[0]][2] + rows[assignment[9]][3],
    ]

    packed = tuple(sum((value & 0xFF) << (8 * j) for j, value in enumerate(row)) for row in rows)
    search = design_sv(spec, packed, 2, "search")
    dag = design_sv(spec, packed, 2, "dag")
    for shared in ("products.hex", "weight_index", "acc0", "acc1"):
        assert shared in search and shared in dag
    assert "td0" in search
    assert "wire [1:0] n0" in dag
