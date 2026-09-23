"""Verifies tinybert_toy.mlir against golden_spec.py's fixed-point spec, over
the four attention-mask cases the design was built and debugged against.

Usage:  python3 check.py
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import golden_spec as T
import interp_hw as I


def s4(v):
    v &= 0xF
    return v - 16 if v & 8 else v


def main():
    text = (HERE / "tinybert_toy.mlir").read_text()
    modules = I.parse(text)
    print(f"parsed {len(modules)} hw.module blocks")

    cases = [
        ("both valid",           [1, 2], [0, 1], [1, 1]),
        ("token1 padded",        [3, 0], [1, 0], [1, 0]),
        ("token0 padded",        [1, 2], [0, 1], [0, 1]),
        ("all padded",           [1, 2], [0, 1], [0, 0]),
    ]
    all_ok = True
    for name, word_ids, type_ids, keep in cases:
        golden = T.tinybert_toy(word_ids, type_ids, keep)
        expect = (golden[0][0], golden[0][1], golden[1][0], golden[1][1])

        y = I.eval_module(modules, "tinybert_toy",
                           [word_ids[0], word_ids[1], type_ids[0], type_ids[1], keep[0], keep[1]])
        got = tuple(s4(v) for v in y)

        ok = got == expect
        all_ok &= ok
        print(f"{name:16s} hw={got}  golden={expect}  {'OK' if ok else 'MISMATCH'}")

    print("ALL MATCH" if all_ok else "SOME MISMATCHES")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
