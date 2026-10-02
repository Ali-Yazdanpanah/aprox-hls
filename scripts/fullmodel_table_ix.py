"""Whole-model TinyBERT (4 layers, SST-2) resource and time estimate on a VC1902 (VCK5000), Table IX style.

Every block's resource count is a routed xc7a200t measurement (Vivado 2019.1 OOC); the totals are arithmetic
compositions, not a combined netlist, and nothing is routed on Versal. Time uses the Artix-7 clocks.

  rest of the model  attention QK^T + P.V (candidate B), softmax A x 12, LayerNorm A, GELU B: the measured
                     subtotal 43,490 LUT / 71,090 FF / 484 DSP / 11 BRAM36, 72 us per mean sentence, sequential
                     (docs/attention-matmul-report.md, softmax-, layernorm-, gelu-report.md)
  weight matmuls     five 16-lane units of docs/measurements/wmatmul-lanes--xc7a200t.json = 2,560 multiply-adds
                     per cycle in every row (the INT8 rows are DSP-bound at five units)
  encoders           E assignments per cycle; per-linear time = max(matmul, encoder), summed
  memory             logical bits, against BRAM + URAM (172.2 Mbit); embeddings (77.5 Mbit) are kept in DDR
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEAS = ROOT / "docs/measurements"
OUT = MEAS / "fullmodel-table-ix--vc1902.json"
DEV = dict(luts=899_840, ffs=1_799_680, dsps=1_968, mem_bits=967 * 36_864 + 463 * 294_912)
REST = dict(luts=43_490, ffs=71_090, dsps=484, mem_bits=11 * 36_864, us=72.0)
LAYERS, D, F = 4, 312, 1200
# per layer: (name, encoded pairs per token, MACs per token, number of weight-VQ product tables)
LINEARS = [("qkv", D // 2, 3 * D * D, 3 * (D // 2) * math.ceil(D / 512)),
           ("attn_out", D // 2, D * D, (D // 2) * math.ceil(D / 512)),
           ("ffn_up", D // 2, D * F, (D // 2) * math.ceil(F / 512)),
           ("ffn_down", F // 2, F * D, (F // 2) * math.ceil(D / 512))]
MACS_TOKEN = LAYERS * sum(m for _, _, m, _ in LINEARS)
TOKENS = 114.5e6 / MACS_TOKEN                     # mean SST-2 validation sentence (114.5 M MACs, as before)
PAIRS = LAYERS * sum(p for _, p, _, _ in LINEARS)  # 4,272 encoded positions
TABLE_BITS = LAYERS * sum(t for *_, t in LINEARS) * 64 * 16 * 8
WIDX_BITS = MACS_TOKEN // 2 * 4                   # one 4-bit weight index per weight pair
INT8_W_BITS = MACS_TOKEN * 8
UNITS = 5


def lanes():
    rows = {r["design"]: r for r in json.loads((MEAS / "wmatmul-lanes--xc7a200t.json").read_text())["results"]}
    return rows["int8pack16"], rows["vq16"]


def encoders():
    pool = json.loads((MEAS / "pool-encoder--xc7a200t.json").read_text())["pools"]
    md = {r["scope"]: r for r in json.loads((MEAS / "maddness-encoder-hw--xc7a200t.json").read_text())["results"]}
    return pool, md["all"]


def matmul_time_us(f_mhz, enc_rate=None, f_enc=None):
    t = 0.0
    for _, pairs, macs, _ in LINEARS:
        mm = TOKENS * macs / (UNITS * 16 * 32) / f_mhz
        en = TOKENS * pairs / enc_rate / f_enc if enc_rate else 0.0
        t += max(mm, en)
    return LAYERS * t


def row(name, luts, ffs, dsps, mem_bits, us, acc, notes):
    luts, ffs, dsps, mem_bits = luts + REST["luts"], ffs + REST["ffs"], dsps + REST["dsps"], mem_bits + REST["mem_bits"]
    pct = dict(luts=100 * luts / DEV["luts"], ffs=100 * ffs / DEV["ffs"], dsps=100 * dsps / DEV["dsps"],
               mem=100 * mem_bits / DEV["mem_bits"])
    return dict(method=name, luts=luts, ffs=ffs, dsps=dsps, mem_mbit=mem_bits / 1e6, pct=pct, us=us + REST["us"],
                accuracy=acc, fits=all(v <= 100 for v in pct.values()), notes=notes)


def main():
    i8, vq = lanes()
    pool, md = encoders()
    rows = []
    rows.append(row("INT8 weights, 2 per DSP (no encoder)", UNITS * i8["luts"], UNITS * i8["flip_flops"],
                    UNITS * i8["dsps"], INT8_W_BITS, matmul_time_us(i8["fmax_mhz"]), "88.19% (integer reference)",
                    "weights INT8 resident"))
    vq_l, vq_f, vq_mem = UNITS * vq["luts"], UNITS * vq["flip_flops"], TABLE_BITS + WIDX_BITS
    # LUT-LLM: runtime-loaded L-infinity search (dag-interpreter branch, INT8 codebooks: 3,958 LUT, 1,046 FF,
    # unpipelined 45 MHz); pipelined clock taken from the baked pipelined search (198 MHz) -- an estimate
    E = 4
    rows.append(row("LUT-LLM: runtime search x4 + weight-VQ lanes", vq_l + E * 3958, vq_f + E * 1046, 0,
                    vq_mem + PAIRS * 64 * 2 * 8, matmul_time_us(vq["fmax_mhz"], E, 198.4), "88.19%",
                    "INT8 codebooks per position (their design: FP32, 2,048 DSPs on V80)"))
    # MADDNESS: one routed engine (all 4,272 codebooks' trees) per assignment per cycle; two engines share one
    # dual-port copy of the tables (estimate), so E=4 needs 2 copies
    rows.append(row("MADDNESS x4 + weight-VQ lanes", vq_l + E * md["luts"], vq_f + E * md["flip_flops"], 0,
                    vq_mem + 2 * md["table_bits"], matmul_time_us(vq["fmax_mhz"], E, md["fmax_mhz"]), "87.61%",
                    "2 dual-port table copies"))
    acc = {"256": "87.27% (no QAT/GPTVQ)", "1024": "87.73%"}
    for R, copies in (("256", 2), ("1024", 2), ("1024", 1)):
        p = pool.get(R)
        if not p:
            continue
        rt = p.get("routed") if "error" not in p.get("routed", {"error": 1}) else None
        ref = rt or pool["128"]["routed"]          # logic of the largest routed pool engine (R=128) if R did not fit
        bits = p["graph_bits"] + p["root_table_bits"]
        e = 2 * copies                             # dual-port read: 2 assignments per copy per cycle (estimate)
        rows.append(row(f"Shared pool R={R}, {copies} copy(ies) (E={e}) + weight-VQ lanes",
                        vq_l + e * ref["luts"], vq_f + e * ref["flip_flops"], 0, vq_mem + copies * bits,
                        matmul_time_us(vq["fmax_mhz"], e, ref["fmax_mhz"]), acc[R],
                        "engine logic routed at R=" + ("%s" % R if rt else "128")))
    OUT.write_text(json.dumps(dict(device=DEV, tokens=TOKENS, pairs=PAIRS, table_bits=TABLE_BITS,
                                   widx_bits=WIDX_BITS, int8_w_bits=INT8_W_BITS, rows=rows), indent=2) + "\n")
    print(f"tokens/sentence {TOKENS:.2f}, positions {PAIRS}, product tables {TABLE_BITS / 1e6:.2f} Mbit, "
          f"weight indices {WIDX_BITS / 1e6:.2f} Mbit, INT8 weights {INT8_W_BITS / 1e6:.2f} Mbit")
    print("| Method | LUT | LUT% | FF% | DSP% | Memory (Mbit, %) | Time/sentence (us) | SST-2 | Fits |")
    for r in rows:
        p = r["pct"]
        print(f"| {r['method']} | {r['luts']:,} | {p['luts']:.1f}% | {p['ffs']:.1f}% | {p['dsps']:.1f}% | "
              f"{r['mem_mbit']:.1f} ({p['mem']:.0f}%) | {r['us']:.0f} | {r['accuracy']} | {'yes' if r['fits'] else 'no'} |")


if __name__ == "__main__":
    main()
