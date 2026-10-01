"""A pipelined MADDNESS encoder in RTL, next to our DAG interpreter: same codebooks, same part, same constraint.

The encoder takes (codebook id, x, y) per cycle -- x, y the INT8 codes of one activation pair -- and returns
the 6-bit MADDNESS bucket (depth-6 tree, 64 leaves). Each tree level t reads the node's threshold from a
per-level ROM addressed by {codebook, node index} and compares the level's split coordinate (x or y, one bit
per codebook per level) against it:
    idx_{t+1} = 2 * idx_t + (sel_t > thr_t[book][idx_t])
Thresholds are integers: for integer inputs x > (a + b) / 2 is x > floor((a + b) / 2); an unsplittable node
stores 127 (never exceeded). Pipeline: input registers, then per level one ROM-read stage and one compare
stage -> latency 13, one lookup per cycle.

The trees are the MADDNESS trees fitted on TinyBERT calibration codes (scripts/maddness_vs_exact.py):
  q156    the 156 codebooks of layer 0's Q/K/V input (the DAG interpreter's measurement scope)
  all     all 4,272 codebooks of the 24 encoder Linears

  python scripts/maddness_rtl.py verify     # iverilog: q156 exhaustive (10.2 M checks), all: 1 M random checks
  python scripts/maddness_rtl.py implement  # Vivado 2019.1 OOC, xc7a200t, 4 ns (the DAG study's constraint)
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as LS  # noqa: E402
import maddness_vs_exact as MV  # noqa: E402
import softmax_hw_variants as base  # noqa: E402
import tinybert_shared_dag as T  # noqa: E402

ROOT = LS.ROOT
BUILD = base.BUILD / "maddness"
OUT = ROOT / "docs/measurements/maddness-encoder-hw--xc7a200t.json"
DEPTH = 6
TARGET_NS = 4.0


def fit_trees():
    """MADDNESS depth-6 trees for every TinyBERT pair position (calibration as in maddness_vs_exact)."""
    torch_, model, _ = LS.load()
    _, _, cal = LS.load("train", 256)
    enc = model.bert.encoder.layer
    rows, amax, mask = {}, {}, {}

    def hook(key):
        def f(_m, inputs):
            x = inputs[0][mask["m"].bool()].float()
            amax[key] = torch.maximum(amax.get(key, torch.zeros(x.shape[1])), x.abs().amax(0))
            rows.setdefault(key, []).append(x)
        return f

    hs = [layer.get_submodule(n[0]).register_forward_pre_hook(hook((l, g)))
          for l, layer in enumerate(enc) for g, n in T.GROUPS.items()]
    with torch.inference_mode():
        for bt in cal:
            mask["m"] = bt["attention_mask"]
            model(**{k: v for k, v in bt.items() if k != "labels"})
    for h in hs:
        h.remove()
    gen = torch.Generator().manual_seed(0)
    trees = {}
    for k in sorted(rows):
        x = torch.cat(rows[k])
        x = x[torch.randperm(x.shape[0], generator=gen)[:2048]]
        sc = amax[k].reshape(-1, 2).amax(1).clamp(min=1e-8) / 127
        codes = torch.round(x.reshape(x.shape[0], -1, 2) / sc[None, :, None]).clamp(-127, 127).transpose(0, 1)
        dims, thr = [], []
        for p in range(codes.shape[0]):
            d, t, _ = MV.learn_tree(codes[p].contiguous(), DEPTH)
            dims.append(d)
            thr.append(torch.where(torch.isfinite(t), torch.floor(t), torch.full_like(t, 127.0)).clamp(-128, 127))
        trees[k] = (torch.stack(dims), torch.stack(thr).to(torch.int64))
    return trees


def scope(trees, name):
    keys = sorted(trees)
    if name == "q156":
        keys = [(0, "qkv")]
    dims = torch.cat([trees[k][0] for k in keys])
    thr = torch.cat([trees[k][1] for k in keys])
    return dims, thr


def model_eval(dims, thr, book, x, y):
    """Reference: leaf index for integer tensors book, x, y (same semantics as the RTL)."""
    idx = torch.zeros_like(book)
    for t in range(DEPTH):
        sel = torch.where(dims[book, t] == 1, y, x)
        th = thr[book, (1 << t) - 1 + idx]
        idx = idx * 2 + (sel > th).long()
    return idx


def _mem(path, words, width):
    d = -(-width // 4)
    path.write_text("\n".join(f"{int(w) & ((1 << width) - 1):0{d}x}" for w in words) + "\n", encoding="ascii")


def rtl(dims, thr, d: Path, ref):
    nb = dims.shape[0]
    bw = max(1, (nb - 1).bit_length())
    d.mkdir(parents=True, exist_ok=True)
    _mem(d / "dims.mem", [sum(int(dims[b, t]) << t for t in range(DEPTH)) for b in range(nb)], DEPTH)
    decl, body = [], []
    for t in range(DEPTH):
        n = 1 << t
        # level-t ROM, address {book, node}
        words = [int(thr[b, n - 1 + i]) for b in range(nb) for i in range(n)]
        _mem(d / f"thr{t}.mem", words, 8)
        aw = bw + t
        decl.append(f"  {'(* rom_style = \"block\" *) ' if nb * n > 2048 else ''}logic signed [7:0] T{t} [0:{nb * n - 1}]; initial $readmemh(\"{ref(f'thr{t}.mem')}\", T{t});\n"
                    f"  logic [{max(aw, 1) - 1}:0] a{t}; logic signed [7:0] th{t};\n"
                    f"  logic [{bw - 1}:0] br{t}, bc{t}; logic signed [7:0] xr{t}, yr{t}, xc{t}, yc{t}; logic [{DEPTH - 1}:0] dr{t}, dc{t};\n"
                    f"  logic [{max(t, 1) - 1}:0] ir{t}; logic [{t}:0] ic{t};\n")
        src_b, src_x, src_y, src_d = ("b0", "x0", "y0", "d0") if t == 0 else (f"bc{t - 1}", f"xc{t - 1}", f"yc{t - 1}", f"dc{t - 1}")
        src_i = None if t == 0 else f"ic{t - 1}"
        addr = src_b if t == 0 else f"{{{src_b}, {src_i}}}"
        body.append(
            f"    // level {t}: read the node threshold, then compare\n"
            f"    th{t} <= T{t}[{addr}]; br{t} <= {src_b}; xr{t} <= {src_x}; yr{t} <= {src_y}; dr{t} <= {src_d};"
            + (f" ir{t} <= {src_i};\n" if t else "\n")
            + f"    bc{t} <= br{t}; xc{t} <= xr{t}; yc{t} <= yr{t}; dc{t} <= dr{t};\n"
            f"    ic{t} <= {'{' + f'ir{t}, ' if t else '{'}(dr{t}[{t}] ? yr{t} : xr{t}) > th{t}}};\n")
    lat = 2 + 2 * DEPTH      # input regs + dims read, then 2 per level
    sv = f"""// Generated by scripts/maddness_rtl.py -- MADDNESS depth-{DEPTH} encoder, {nb} codebooks
module maddness_enc (
  input  logic clk,
  input  logic [{bw - 1}:0] book,
  input  logic signed [7:0] x, y,
  input  logic valid,
  output logic [{DEPTH - 1}:0] idx,
  output logic idx_valid
);
  logic [{DEPTH - 1}:0] D [0:{nb - 1}]; initial $readmemh("{ref('dims.mem')}", D);
  logic [{bw - 1}:0] bi, b0; logic signed [7:0] xi, yi, x0, y0; logic [{DEPTH - 1}:0] d0;
{"".join(decl)}  always_ff @(posedge clk) begin
    bi <= book; xi <= x; yi <= y;
    d0 <= D[bi]; b0 <= bi; x0 <= xi; y0 <= yi;
{"".join(body)}  end
  assign idx = ic{DEPTH - 1};
  logic [{lat - 1}:0] vq; always_ff @(posedge clk) vq <= {{vq[{lat - 2}:0], valid}};
  assign idx_valid = vq[{lat - 1}];
endmodule
"""
    return sv, lat, bw


def testbench(dims, thr, d: Path, exhaustive: bool, n_random: int = 1 << 20):
    nb = dims.shape[0]
    bw = max(1, (nb - 1).bit_length())
    if exhaustive:
        a = torch.arange(1 << 16)
        book = torch.arange(nb).repeat_interleave(1 << 16)
        addr = a.repeat(nb)
    else:
        g = torch.Generator().manual_seed(7)
        book = torch.randint(0, nb, (n_random,), generator=g)
        addr = torch.randint(0, 1 << 16, (n_random,), generator=g)
    x = addr & 255
    y = addr >> 8
    xs, ys = torch.where(x >= 128, x - 256, x), torch.where(y >= 128, y - 256, y)
    want = model_eval(dims, thr, book, xs, ys)
    # stimulus word: {book, y, x}; expected: idx
    _mem(d / "stim.mem", (book << 16 | addr).tolist(), bw + 16)
    _mem(d / "want.mem", want.tolist(), DEPTH)
    n = book.numel()
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [{bw - 1}:0] book = 0; logic signed [7:0] x = 0, y = 0; logic valid = 0;
  logic [{DEPTH - 1}:0] idx; logic idx_valid;
  maddness_enc dut(.*);
  logic [{bw + 15}:0] S [0:{n - 1}]; logic [{DEPTH - 1}:0] W [0:{n - 1}];
  initial begin $readmemh("stim.mem", S); $readmemh("want.mem", W); end
  integer i = 0, k = 0, errs = 0;
  always @(negedge clk) begin
    if (i < {n}) begin {{book, y, x}} = S[i]; valid = 1; i = i + 1; end else valid = 0;
    if (idx_valid) begin
      if (idx !== W[k]) begin errs = errs + 1; if (errs < 5) $display("MISMATCH %0d got %0d want %0d", k, idx, W[k]); end
      k = k + 1;
      if (k == {n}) begin $display("CHECKED %0d ERRORS %0d", k, errs); $finish; end
    end
  end
endmodule
"""


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    cache = BUILD / "trees.pt"
    if cache.exists():
        trees = torch.load(cache)
    else:
        trees = fit_trees()
        BUILD.mkdir(parents=True, exist_ok=True)
        torch.save(trees, cache)
    rows = []
    for name in ("q156", "all"):
        dims, thr = scope(trees, name)
        if cmd == "verify":
            d = BUILD / "sim" / name
            sv, lat, _ = rtl(dims, thr, d, lambda f: f)
            (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
            (d / "tb.sv").write_text(testbench(dims, thr, d, exhaustive=(name == "q156")), encoding="utf-8", newline="")
            c = f"cd {base.to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
            p = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", c], capture_output=True, text=True)
            text = (p.stdout + p.stderr).strip()
            print(f"{name}: {[l for l in text.splitlines() if l.startswith(('CHECKED', 'MISMATCH'))] or text[-800:]}  "
                  f"latency {lat}", flush=True)
        else:
            sys.path.insert(0, str(ROOT))
            from lutc.vivado import VivadoError, _parse_utilization, implement
            d = BUILD / "vivado" / name
            sv, lat, _ = rtl(dims, thr, d, lambda f: str((d / f).resolve()).replace("\\", "/"))
            for attempt in range(2):
                try:
                    implement(sv, "maddness_enc", d, part=base.PART, target_ns=TARGET_NS, clocked=True, out_of_context=True,
                              timeout=4 * 3600)
                    break
                except VivadoError:
                    if (d / "slack.rpt").exists():
                        break
                    if attempt:
                        raise
            u = _parse_utilization((d / "utilization.rpt").read_text(errors="replace"))
            wns = float((d / "slack.rpt").read_text().split()[0])
            per = TARGET_NS - wns
            nb = dims.shape[0]
            r = dict(scope=name, codebooks=nb, luts=u.get("luts", 0), lut_memory=u.get("lut_memory", 0),
                     flip_flops=u.get("flip_flops", 0), dsps=u.get("dsps", u.get("dsp48", 0)), bram=u.get("bram", 0),
                     period_ns=per, fmax_mhz=1000 / per, latency=lat,
                     table_bits=nb * ((2 ** DEPTH - 1) * 8 + DEPTH),
                     full_q156_workload_us=None)
            if name == "q156":   # the DAG study's workload: 156 books x 64 tokens... (see docs/centroid-dag-interpreter.md)
                r["assignments_per_cycle"] = 1
            rows.append(r)
            print(f"{name:5s} LUT {r['luts']:6d} (mem {r['lut_memory']}) FF {r['flip_flops']:6d} DSP {r['dsps']} "
                  f"BRAM36 {r['bram']}  period {per:.3f} ns  table {r['table_bits'] / 1e3:.1f} kbit", flush=True)
    if rows:
        OUT.write_text(json.dumps(dict(part=base.PART, target_ns=TARGET_NS, depth=DEPTH, results=rows), indent=2) + "\n",
                       encoding="utf-8")
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
