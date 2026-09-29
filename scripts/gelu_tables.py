"""Markdown tables for docs/gelu-report.md from the GELU measurements.

Reads gelu-hw--xc7a200t.json (place-and-route) and gelu-accuracy--tinybert-sst2.json (SST-2 with
all 4 GELUs replaced by the bit-exact model), computes the exhaustive error of each method against
exact rounded GELU, and prints the method table (1 lane) and the full TinyBERT-scale table.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gelu_hw as G  # noqa: E402

M = G.ROOT / "docs/measurements"
MEAN_LEN = 21943 / 872            # SST-2 validation tokens per sentence
FFN = 1200

LABEL = {
    "full": ("ReLU − h(|x|), full-resolution h table (16,384 entries)", "exact reference; ISPA'25 (symmetry)"),
    "rh8": ("ReLU − h(|x|), 256-entry h table", "MXInt-ViT'25 (saturate + LUT)"),
    "rh6": ("ReLU − h(|x|), 64-entry h table", "same family"),
    "rh4": ("ReLU − h(|x|), 16-entry h table", "same family"),
    "rhi6": ("ReLU − h(|x|), 64-point h + linear interpolation", "DFX'22 (LUT + interpolation)"),
    "rhi4": ("ReLU − h(|x|), 16-point h + linear interpolation", "same family"),
    "pwl16": ("Uniform PWL, 16 segments on [−4, 4)", "NN-LUT'22, GQA-LUT'24, Flex-SFU'23"),
    "pwl8": ("Uniform PWL, 8 segments on [−4, 4)", "GQA-LUT'24"),
    "peano": ("Non-uniform PWL, 7 segments (comparator select)", "PEANO-ViT'24, NPE'21, DAPA'26"),
    "rom10": ("Input to 10 bits + direct 1,024-entry table per layer", "HG-PIPE'24 (GELU∘requant table)"),
    "rom8": ("Input to 8 bits + direct 256-entry table per layer", "HG-PIPE'24 (GELU∘requant table)"),
    "ibert": ("I-BERT i-GELU: clipped 2nd-order erf polynomial", "I-BERT'21, SwiftTron'23, HeatViT'23"),
    "shiftgelu": ("Sigmoid form x·σ(1.702x), shift-exp + divider (sign-dependent)", "I-ViT'23, SD-ShiftGELU'26, QUARK'25"),
    "relu": ("ReLU (no retraining)", "MA-BERT'23 (with retraining)"),
}
ORDER = list(LABEL)
SHORT = {"full": "Full h table", "rh8": "h table 256", "rh6": "h table 64", "rh4": "h table 16",
         "rhi6": "h 64 + interp.", "rhi4": "h 16 + interp.", "pwl16": "PWL 16", "pwl8": "PWL 8",
         "peano": "PEANO 7-seg.", "rom10": "10-bit ROM", "rom8": "8-bit ROM", "ibert": "I-BERT",
         "shiftgelu": "ShiftGELU", "relu": "ReLU"}


def max_error():
    import torch
    fi, fo = G.formats()
    X = torch.arange(-(1 << (G.XB - 1)), 1 << (G.XB - 1), dtype=torch.int64)
    ex = []
    for i in range(4):
        ex.append(torch.tensor([round(G.gelu_f(v * 2.0 ** -fi[i]) * 2 ** fo[i]) for v in X.tolist()]).clamp(-2048, 2047))
    return {m: max(int((G.model(m, X, fi[i], fo[i]) - ex[i]).abs().max()) for i in range(4)) for m in ORDER}


def main() -> None:
    hw = {r["design"]: r for r in json.loads((M / "gelu-hw--xc7a200t.json").read_text())["results"]}
    acc = {r["design"]: r for r in json.loads((M / "gelu-accuracy--tinybert-sst2.json").read_text())["results"]}
    err = max_error()

    def sst(k):
        a = acc[k]
        s = f"{100 * a['accuracy']:.2f} ({a['flips']})"
        return f"**{s}**, p={a['mcnemar_p']:.3f}" if a["mcnemar_p"] < 0.05 else s

    def pct(r, k, nd=3):
        return f"{r['pct'][k]:.{nd}f}"

    def mhz(r):
        return f"{r['fmax_mhz']:.0f}" + ("\\*" if r["wns_ns"] >= 0 else "")

    def times(r):
        per, lanes, lat = r["achieved_ns"], r["lanes"], r["latency"]
        padded = 4 * (math.ceil(FFN * 128 / lanes) + lat) * per / 1e3
        real = 4 * (FFN * MEAN_LEN / lanes + lat) * per / 1e3
        return padded, real

    print("| Method | Used by | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | Latency (cyc.) | Max error (LSB) | "
          "Real SST-2 (µs/sent.) | SST-2 (flips) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for k in ORDER:
        r = hw[f"{k}1"]
        print(f"| {LABEL[k][0]} | {LABEL[k][1]} | {pct(r, 'luts')} | {pct(r, 'flip_flops')} | {pct(r, 'dsps', 2)} | "
              f"{pct(r, 'bram', 2)} | {mhz(r)} | {r['latency']} | {err[k]} | {times(r)[1]:,.1f} | {sst(k)} |")
    print()
    print("| Method | Lanes | LUT % | FF % | DSP % | BRAM % | F_max (MHz) | Latency (cyc.) | ns / element | "
          "Padded (µs/inference) | Real SST-2 (µs/sent.) | Max error (LSB) | SST-2 (flips) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for lanes in (1, 8, 16):
        for k in ORDER:
            r = hw.get(f"{k}{lanes}")
            if r is None:
                continue
            p, s = times(r)
            print(f"| {SHORT[k]} | {lanes} | {pct(r, 'luts')} | {pct(r, 'flip_flops')} | {pct(r, 'dsps', 2)} | "
                  f"{pct(r, 'bram', 2)} | {mhz(r)} | {r['latency']} | {r['ns_per_element']:.3f} | {p:,.1f} | {s:,.1f} | "
                  f"{err[k]} | {sst(k)} |")


if __name__ == "__main__":
    main()
