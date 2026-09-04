from lutc.vivado import _parse_utilization


def test_parse_utilization_preserves_half_bram_tiles() -> None:
    report = """
| Site Type       | Used   | Fixed | Prohibited | Available |
| Slice LUTs      | 33,247 |     0 |          0 |    134600 |
| Block RAM Tile  | 19.5   |     0 |          0 |       365 |
| DSPs            | 0      |     0 |          0 |       740 |
"""

    parsed = _parse_utilization(report)

    assert parsed["luts"] == 33_247
    assert parsed["bram"] == 19.5
    assert parsed["dsps"] == 0
