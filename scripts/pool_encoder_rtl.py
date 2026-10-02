"""Shared-pool centroid encoder in hardware: R pool codebooks for all 4,272 TinyBERT pair positions.

Each pool codebook's L-infinity assignment function (65,536 INT8 pairs -> 64 centroid indices) is compiled into one
shared multi-root decision DAG and packed per decision level (the memory-backed interpreter of the dag-interpreter
branch: 16 levels, two pipeline stages per level, one assignment per cycle). A per-position root table maps each of
the 4,272 positions to its pool codebook's root, so the input is (position, INT8 pair) and the output the centroid
index. Pools come from scripts/tinybert_shared_dag.py --dump-pools (density grouping, L-infinity k-means).

  compile   every R in --pools: DAG nodes, stored bits, level depths; exhaustive numpy check of the packed DAG
            against the assignment tables (R x 65,536)
  verify    Verilator: the R-root design exhaustively (R x 65,536 assignments), and the full 4,272-position design
            on random (position, pair) inputs
  route     the 4,272-position design, Vivado 2019.1 OOC, xc7a200t, 4 ns (as the earlier interpreter builds)

  uv run python scripts/pool_encoder_rtl.py compile|verify|route --pools 64,128
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WT = ROOT / "build-synth/dagwt"                    # git worktree of the dag-interpreter branch
sys.path.insert(0, str(WT))
from lutc.centroid import compile_multi_dag, select_multi_dag  # noqa: E402
from lutc.centroid_interpreter import emit_pipelined_interpreter_sv, pack_level_dag, write_level_memories  # noqa: E402

POOLS = ROOT / "build-synth/pool-encoder/pools"
BUILD = ROOT / "build-synth/pool-encoder"
OUT = ROOT / "docs/measurements/pool-encoder--xc7a200t.json"
ORDERS = {"interleaved": tuple(v for b in range(7, -1, -1) for v in (b, 8 + b)),
          "x_first": tuple(range(7, -1, -1)) + tuple(8 + b for b in range(7, -1, -1)),
          "y_first": tuple(8 + b for b in range(7, -1, -1)) + tuple(range(7, -1, -1))}


def assignment_tables(books: torch.Tensor) -> np.ndarray:
    """[R, 64, 2] centroids -> [R, 65536] nearest (L-infinity, lowest index on ties); x low byte, y high byte."""
    a = torch.arange(1 << 16)
    xy = torch.stack((a & 255, a >> 8), 1)
    xy = torch.where(xy >= 128, xy - 256, xy).float()
    out = np.empty((books.shape[0], 1 << 16), dtype=np.int64)
    for r in range(books.shape[0]):
        for s in range(0, 1 << 16, 8192):
            d = (xy[s:s + 8192, None, :] - books[r][None].float()).abs().amax(-1)
            out[r, s:s + 8192] = d.argmin(-1).numpy()
    return out


def evaluate_packed(packed, books: np.ndarray, addrs: np.ndarray) -> np.ndarray:
    """Vectorised PackedLevelDag.evaluate (books are root indices)."""
    ref = np.asarray(packed.roots, dtype=np.int64)[books]
    for level, entries in enumerate(packed.levels):
        start = packed.level_offsets[level]
        tab = np.asarray(entries, dtype=np.int64).reshape(-1, 2) if entries else np.zeros((0, 2), np.int64)
        hit = (ref >= start) & (ref < start + len(entries))
        bit = (addrs >> packed.order[level]) & 1
        nxt = ref.copy()
        if hit.any():
            nxt[hit] = tab[ref[hit] - start, bit[hit]]
        if packed.rebase_offsets[level]:
            nxt[~hit] -= packed.rebase_offsets[level]
        ref = nxt
    return ref


def compile_pool(R: int):
    d = torch.load(POOLS / f"pool{R}.pt", weights_only=False)
    tables = assignment_tables(d["pool"])
    probe = [t.tolist() for t in tables[:8]]
    _, orders = select_multi_dag(probe, 8)
    name = min(orders, key=lambda o: o["nodes"])["order"]
    packed = pack_level_dag(compile_multi_dag([t.tolist() for t in tables], ORDERS[name], share=True))
    group = d["group"].numpy().astype(np.int64)
    # exhaustive check of the packed graph against the assignment functions
    addrs = np.arange(1 << 16, dtype=np.int64)
    bad = 0
    for r in range(R):
        bad += int((evaluate_packed(packed, np.full(1 << 16, r), addrs) != tables[r]).sum())
    info = dict(R=R, positions=int(group.size), order=name, nodes=packed.nodes, graph_bits=packed.stored_bits,
                level_depths=[len(l) for l in packed.levels], reference_bits=list(packed.reference_bits),
                root_table_bits=int(group.size) * packed.reference_bits[0], packed_check_mismatches=bad,
                packed_checked=R << 16, codebooks_used=int(np.unique(group).size))
    return packed, tables, group, info


def full_design(packed, group):
    return replace(packed, roots=tuple(packed.roots[g] for g in group))


def sample_testbench(n: int, stages: int) -> str:
    return f"""#include <cstdio>
#include <deque>
#include "Vdut.h"
#include "verilated.h"
int main() {{
  Vdut dut; FILE *f=std::fopen("samples.txt","r"); if (!f) return 2;
  std::deque<unsigned> expected; unsigned checked=0;
  auto tick=[&]() {{
    dut.clk=0; dut.eval(); dut.clk=1; dut.eval();
    if (dut.out_valid) {{
      if (expected.empty()) {{ std::printf("FAIL unexpected output\\n"); return false; }}
      unsigned want=expected.front(); expected.pop_front(); ++checked;
      if (dut.y!=want) {{ std::printf("FAIL got=%u want=%u\\n",dut.y,want); return false; }}
    }}
    return true;
  }};
  dut.in_valid=0; dut.book=0; dut.addr=0;
  for (unsigned c=0; c<{stages + 2}; ++c) if (!tick()) return 1;
  for (unsigned i=0; i<{n}; ++i) {{
    unsigned b,a,w; if (std::fscanf(f,"%u %u %u",&b,&a,&w)!=3) return 3;
    expected.push_back(w); dut.in_valid=1; dut.book=b; dut.addr=a; if (!tick()) return 1;
  }}
  dut.in_valid=0;
  for (unsigned c=0; c<{stages + 2}; ++c) if (!tick()) return 1;
  if (!expected.empty()) {{ std::printf("FAIL missing=%zu\\n",expected.size()); return 1; }}
  std::printf("PASS samples=%u II=1 stages={stages}\\n", checked); dut.final(); return 0;
}}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compile", "verify", "route"])
    ap.add_argument("--pools", default="64,128,256,1024")
    ap.add_argument("--samples", type=int, default=200_000)
    ap.add_argument("--threshold", type=int, default=2048, help="levels shallower than this use distributed ROM")
    args = ap.parse_args()
    res = json.loads(OUT.read_text()) if OUT.exists() else dict(part="xc7a200tfbg676-2", target_ns=4.0, pools={})
    for R in [int(v) for v in args.pools.split(",")]:
        packed, tables, group, info = compile_pool(R)
        row = res["pools"].setdefault(str(R), {})
        row.update(info)
        print(f"R={R:5d} nodes {packed.nodes:9,d}  graph {packed.stored_bits / 1e6:7.2f} Mbit  "
              f"root table {info['root_table_bits'] / 1e3:6.1f} kbit  packed check {info['packed_check_mismatches']} "
              f"mismatches / {info['packed_checked']:,}", flush=True)
        full = full_design(packed, group)
        if args.cmd == "verify":
            from scripts.centroid_dag_interpreter import _testbench
            from scripts.centroid_multicodebook import _golden, _verify
            b = BUILD / f"verify-roots-R{R}"
            write_level_memories(packed, b)
            _golden(b, tables.tolist())
            sv = emit_pipelined_interpreter_sv(packed, distributed_depth_threshold=args.threshold)
            row["rtl_roots"] = _verify(b, sv, _testbench(R, packed.pipeline_stages))
            print(f"  roots design: {row['rtl_roots']}", flush=True)
            b = BUILD / f"verify-full-R{R}"
            write_level_memories(full, b)
            rng = random.Random(R)
            lines = []
            for _ in range(args.samples):
                p, a = rng.randrange(group.size), rng.randrange(1 << 16)
                lines.append(f"{p} {a} {tables[group[p], a]}")
            (b / "samples.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
            sv = emit_pipelined_interpreter_sv(full, distributed_depth_threshold=args.threshold)
            row["rtl_full"] = _verify(b, sv, sample_testbench(args.samples, full.pipeline_stages))
            print(f"  4,272-position design: {row['rtl_full']}", flush=True)
        if args.cmd == "route":
            from scripts.centroid_multicodebook import _route
            b = BUILD / f"route-R{R}"
            write_level_memories(full, b)
            sv = emit_pipelined_interpreter_sv(full, distributed_depth_threshold=args.threshold)
            (b / "design.sv").write_text(sv, encoding="utf-8")
            try:
                row["routed"] = _route(sv, b, res["part"])
                r = row["routed"]
                print(f"  routed: LUT {r['luts']} FF {r['flip_flops']} BRAM {r['bram']} DSP {r['dsps']} "
                      f"F_max {r['fmax_mhz']:.1f} MHz", flush=True)
            except Exception as e:                     # e.g. over-utilisation: record it, keep going
                row["routed"] = dict(error=str(e)[-2000:])
                print(f"  route failed: {str(e)[-400:]}", flush=True)
        OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
