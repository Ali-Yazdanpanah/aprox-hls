"""Markdown tables for docs/layernorm-report.md from the LayerNorm measurements.

Reads layernorm-hw--xc7a200t.json (place-and-route) and layernorm-hw-accuracy--tinybert-sst2.json
(SST-2 with all 9 LayerNorms replaced by the bit-exact model) and prints the method table
(1 lane) and the full TinyBERT-scale table (all methods, 1 / 8 / 16 lanes, sequential and
row-overlapped units).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "docs/measurements"
MEAN_LEN = 21943 / 872                # SST-2 validation: 21,943 tokens over 872 sentences

LABEL = {
    "tp_exact": ("Two-pass exact: mean, then sum (Dx - S)^2; exact 1/sqrt", "classic; avoided by Lu'20, QUARK'25"),
    "exact": ("One-pass exact moments, exact 1/sqrt (divider + digit-recurrence isqrt)", "I-BERT'21, SwiftTron'23"),
    "lut4": ("One-pass, LOD + 16-entry 1/sqrt table", "Lu'20, SOLE'23, PEANO-ViT'24"),
    "lut6": ("One-pass, LOD + 64-entry 1/sqrt table", "NN-LUT'22, PEANO-ViT'24, Kang'26"),
    "lut8": ("One-pass, LOD + 256-entry 1/sqrt table", "Kang'26, MIVE'26"),
    "nr4x1": ("One-pass, LOD + 16-entry seed + 1 Newton step", "Choi'26, HAAN'25"),
    "nr6x1": ("One-pass, LOD + 64-entry seed + 1 Newton step", "Choi'26, HAAN'25"),
    "nr4x2": ("One-pass, LOD + 16-entry seed + 2 Newton steps", "Choi'26, Kim'25"),
    "ptf_nr4x1": ("PTF int8 input + 16-entry seed + 1 Newton", "FQ-ViT'22 + Choi'26"),
    "sole_nr4x1": ("PTF int8 + SOLE 4-bit compressed x^2 + seed/Newton", "SOLE'23"),
}
ORDER = list(LABEL)
SHORT = {"tp_exact": "Two-pass exact", "exact": "One-pass exact", "lut4": "Table 16", "lut6": "Table 64",
         "lut8": "Table 256", "nr4x1": "Seed 16 + 1 Newton", "nr6x1": "Seed 64 + 1 Newton",
         "nr4x2": "Seed 16 + 2 Newton", "ptf_nr4x1": "PTF int8 + seed/Newton", "sole_nr4x1": "SOLE squares + seed/Newton"}


def main() -> None:
    hw = {r["design"]: r for r in json.loads((M / "layernorm-hw--xc7a200t.json").read_text())["results"]}
    acc = {r["design"]: r for r in json.loads((M / "layernorm-hw-accuracy--tinybert-sst2.json").read_text())["results"]}

    def sst(k):
        a = acc[k]
        s = f"{100 * a['accuracy']:.2f} ({a['flips']})"
        return f"**{s}**, p={a['mcnemar_p']:.3f}" if a["mcnemar_p"] < 0.05 else s

    def pct(r, k, nd=3):
        return f"{r['pct'][k]:.{nd}f}"

    def mhz(r):
        return f"{r['fmax_mhz']:.0f}" + ("\\*" if r["wns_ns"] >= 0 else "")

    print("| Method | Used by | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | Row cycles | Row (ns) | SST-2 (flips) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for k in ORDER:
        r = hw[f"{k}1"]
        print(f"| {LABEL[k][0]} | {LABEL[k][1]} | {pct(r, 'luts')} | {pct(r, 'flip_flops')} | {pct(r, 'dsps', 2)} | "
              f"{pct(r, 'bram', 2)} | {mhz(r)} | {r['row_cycles']} | {r['row_ns']:,.0f} | {sst(k)} |")
    print()
    print("| Method | Lanes | Rows | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | Row latency (cyc.) | "
          "Row interval (cyc.) | Row interval (ns) | Padded (µs/inference) | Real SST-2 (µs/sent.) | SST-2 (flips) |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for lanes in (1, 8, 16):
        for k in ORDER:
            for ov in (False, True):
                r = hw.get(("ov_" if ov else "") + f"{k}{lanes}")
                if r is None:
                    continue
                per = r["achieved_ns"]
                iv = r.get("interval_cycles", r["row_cycles"])
                # rows of one LayerNorm instance stream back to back; the 9 instances are separated by
                # the layer's matmuls, so each pays its own pipeline fill (one row latency)
                padded = 9 * ((128 - 1) * iv + r["row_cycles"]) * per / 1e3
                real = 9 * ((MEAN_LEN - 1) * iv + r["row_cycles"]) * per / 1e3
                print(f"| {SHORT[k]} | {lanes} | {'overlapped' if ov else 'sequential'} | {pct(r, 'luts')} | "
                      f"{pct(r, 'flip_flops')} | {pct(r, 'dsps', 2)} | {pct(r, 'bram', 2)} | {mhz(r)} | {r['row_cycles']} | "
                      f"{iv} | {iv * per:,.0f} | {padded:,.1f} | {real:,.1f} | {sst(k)} |")

if __name__ == "__main__":
    main()
