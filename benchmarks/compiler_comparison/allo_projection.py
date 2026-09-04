"""Matched Allo source for the TinyBERT projection comparison.

Run this inside the pinned official Allo environment.  The script emits native
Allo-generated Vitis HLS C++ without invoking synthesis.
"""

import allo
from allo.ir.types import int4, int8, int32

K = 26
N = 8


def projection(x: int8[K], w: int4[K, N]) -> int32[N]:
    y: int32[N] = 0
    for n in range(N):
        acc: int32 = 0
        for k in range(K):
            acc += x[k] * w[k, n]
        y[n] = acc
    return y


def build():
    schedule = allo.customize(projection)
    schedule.pipeline("k")
    schedule.unroll("n")
    return schedule.build(target="vhls")


if __name__ == "__main__":
    print(build())

