"""Markdown tables for docs/attention-matmul-report.md from the QKᵀ / P·V measurements.

Time model: per head, QKᵀ is L² scores and P·V is L² (p, v-row) steps; one lane does one per II
cycles. 48 heads per inference (4 layers x 12); one pipeline fill per layer. Padded = L = 128 for
every sentence; real SST-2 uses the measured mean of L² (740.7).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attn_rtl as R  # noqa: E402

M = R.ROOT / "docs/measurements"
EL2 = 740.735                      # SST-2 validation mean of L²
HEADS_TOTAL = 48

LABEL = {
    "qkdsp": ("QKᵀ", "INT8, one DSP per multiply", "Peng DAC'22, Chen TRETS'24, DFX'22", "qk8"),
    "qklut": ("QKᵀ", "INT8, LUT multipliers", "Lu SOCC'20", "qk8"),
    "qkpack": ("QKᵀ", "INT8, two multiplies per DSP48E1 (shared q)", "Vestias FPL'17, Chen TRETS'24 (E2)", "qk8"),
    "qkbs": ("QKᵀ", "INT8, bit-serial over q (8 cycles/score)", "LeOPArd ISCA'22 (bit-serial family)", "qk8"),
    "qklut6": ("QKᵀ", "INT6, LUT multipliers", "SpAtten HPCA'21 (low-bit MSB family)", "qk6"),
    "pvdsp": ("P·V", "8-bit P × INT8 V, one DSP per multiply", "Peng DAC'22, Chen TRETS'24", "v8+u8"),
    "pvlut": ("P·V", "8-bit P × INT8 V, LUT multipliers", "Lu SOCC'20", "v8+u8"),
    "pvpack": ("P·V", "8-bit P × INT8 V, two per DSP48E1 (shared p)", "Vestias FPL'17", "v8+u8"),
    "pvlog": ("P·V", "4-bit log2 P: shift-add, no multiplier", "SOLE'23, FQ-ViT'22, Shift-Acc. Attn'26", "v8+log4"),
    "pvdsp12": ("P·V", "12-bit P × INT8 V, one DSP per multiply", "ITA'23, SWAT'24 (wide P / deferred)", "v8+u12"),
}
ORDER = list(LABEL)
SHORT = {"qkdsp": "QKᵀ DSP", "qklut": "QKᵀ LUT", "qkpack": "QKᵀ 2/DSP", "qkbs": "QKᵀ bit-serial",
         "qklut6": "QKᵀ INT6 LUT", "pvdsp": "P·V DSP", "pvlut": "P·V LUT", "pvpack": "P·V 2/DSP",
         "pvlog": "P·V log2 shift", "pvdsp12": "P·V 12-bit P DSP"}


def main() -> None:
    hw = {r["design"]: r for r in json.loads((M / "attn-hw--xc7a200t.json").read_text())["results"]}
    acc = {r["config"]: r for r in json.loads((M / "attn-accuracy--tinybert-sst2.json").read_text())["results"]}

    def sst(k):
        a = acc[LABEL[k][3]]
        s = f"{100 * a['accuracy']:.2f} ({a['flips']})"
        return f"**{s}**, p={a['mcnemar_p']:.3f}" if a["mcnemar_p"] < 0.05 else s

    def pct(r, k, nd=3):
        return f"{r['pct'][k]:.{nd}f}"

    def mhz(r):
        return f"{r['fmax_mhz']:.0f}" + ("\\*" if r["wns_ns"] >= 0 else "")

    def times(r):
        per, lanes, ii, lat = r["achieved_ns"], r["lanes"], r["ii"], r["latency"]
        padded = (HEADS_TOTAL * 128 * 128 * ii / lanes + 4 * lat) * per / 1e3
        real = (HEADS_TOTAL * EL2 * ii / lanes + 4 * lat) * per / 1e3
        return padded, real

    def gmacs(r):
        return r["lanes"] * R.DH / r["ii"] * r["fmax_mhz"] / 1e3

    first = {m: min(R.LANES[m]) for m in ORDER}
    print("| Engine | Method | Used by | Lanes | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | GMAC/s | "
          "LUT per GMAC/s | Real SST-2 (µs/sent.) | SST-2 (flips) |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for k in ORDER:
        r = hw[f"{k}{first[k]}"]
        print(f"| {LABEL[k][0]} | {LABEL[k][1]} | {LABEL[k][2]} | {r['lanes']} | {pct(r, 'luts')} | "
              f"{pct(r, 'flip_flops')} | {pct(r, 'dsps', 2)} | {pct(r, 'bram', 2)} | {mhz(r)} | {gmacs(r):.2f} | "
              f"{r['luts'] / gmacs(r):,.0f} | {times(r)[1]:,.1f} | {sst(k)} |")
    print()
    print("| Design | Lanes | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | MACs / cycle | GMAC/s | Latency (cyc.) | "
          "Padded (µs/inference) | Real SST-2 (µs/sent.) | SST-2 (flips) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for lanes_i in range(3):
        for k in ORDER:
            r = hw.get(f"{k}{R.LANES[k][lanes_i]}")
            if r is None:
                continue
            p, s = times(r)
            print(f"| {SHORT[k]} | {r['lanes']} | {pct(r, 'luts')} | {pct(r, 'flip_flops')} | {pct(r, 'dsps', 2)} | "
                  f"{pct(r, 'bram', 2)} | {mhz(r)} | {r['lanes'] * R.DH / r['ii']:g} | {gmacs(r):.2f} | {r['latency']} | "
                  f"{p:,.1f} | {s:,.1f} | {sst(k)} |")


if __name__ == "__main__":
    main()
