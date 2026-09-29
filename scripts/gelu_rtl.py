"""RTL for the GELU methods of scripts/gelu_hw.py: generate, verify exhaustively, place and route.

One elementwise unit with `lanes` lanes serves all 4 TinyBERT layers: a 2-bit layer select (per
cycle, shared by the lanes) picks the per-layer input alignment and output rounding shifts (and
the per-layer table for rom{b}, the per-layer constants for ibert). Every lane accepts one element
per cycle (II = 1); x and y are registered inside the lane. Tables are ROMs initialised with
$readmemh.

  python scripts/gelu_rtl.py verify  [names...]   # iverilog, all 65,536 inputs x 4 layers
  python scripts/gelu_rtl.py implement [names...] # Vivado 2019.1 OOC, 2.5 ns target

names: <method><lanes>, e.g. rhi68, full1, rom1016.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gelu_hw as G  # noqa: E402
import softmax_hw_variants as base  # noqa: E402

ROOT = G.ROOT
HW_OUT = ROOT / "docs/measurements/gelu-hw--xc7a200t.json"
BUILD = base.BUILD / "gelu"
IR, WIN, XB, YB = G.IR, G.WIN, G.XB, G.YB
HW_METHODS = [m for m in G.METHODS]


def parse(name):
    m = next(k for k in sorted(HW_METHODS, key=len, reverse=True) if name.startswith(k) and name[len(k):].isdigit())
    return m, int(name[len(m):])


def _mux(sel, vals, w, signed=False):
    """4-way constant select on the 2-bit layer."""
    fmt = (lambda v: f"{w}'sd{v}" if v >= 0 else f"-{w}'sd{-v}") if signed else (lambda v: f"{w}'d{v}")
    return f"(({sel} == 2'd0) ? {fmt(vals[0])} : ({sel} == 2'd1) ? {fmt(vals[1])} : ({sel} == 2'd2) ? {fmt(vals[2])} : {fmt(vals[3])})"


def _memfile(path: Path, words, width):
    digits = -(-width // 4)
    path.write_text("\n".join(f"{w & ((1 << width) - 1):0{digits}x}" for w in words) + "\n", encoding="ascii")


def _bits(vals, signed=False):
    if signed:
        m = max(max(vals), -min(vals) - 1, 1)
        return m.bit_length() + 1
    return max(max(vals), 1).bit_length()


def rtl(name, mem_dir: Path, mem_ref) -> tuple[str, int]:
    """Returns (SystemVerilog, latency). Writes table files to mem_dir; mem_ref(file) is the path in the RTL."""
    method, lanes = parse(name)
    fi, fo = G.formats()
    SH = [IR - f for f in fi]
    RSH = [IR - f for f in fo]
    lo, hi = -(1 << (YB - 1)), (1 << (YB - 1)) - 1
    mem_dir.mkdir(parents=True, exist_ok=True)
    rom = ""

    front = (f"  logic signed [15:0] xr; logic [1:0] l1, l2, l3; logic signed [20:0] xa, xa3; logic [19:0] a;\n"
             f"  logic signed [20:0] rl; logic iw;\n"
             "  always_ff @(posedge clk) begin\n"
             "    xr <= x; l1 <= ly;\n"
             f"    xa <= 21'(xr) <<< {_mux('l1', SH, 3)}; l2 <= l1;\n"
             f"    a <= 20'(xa[20] ? -xa : xa); rl <= xa[20] ? 21'sd0 : xa; iw <= (xa[20] ? -xa : xa) < {WIN}; "
             "xa3 <= xa; l3 <= l2;\n  end\n")

    used_out = []

    def outstage(v, lsel, stage):
        """Rounding shift by the layer's RSH and clamp to 12 bits, over three stages (add, shift, clamp)."""
        used_out.append(1)
        return (f"  logic signed [23:0] oa{stage}, ob{stage}; logic [1:0] ol{stage};\n"
                "  always_ff @(posedge clk) begin\n"
                f"    oa{stage} <= 24'({v}) + {_mux(lsel, [1 << (r - 1) for r in RSH], 24)}; ol{stage} <= {lsel};\n"
                f"    ob{stage} <= oa{stage} >>> {_mux(f'ol{stage}', RSH, 4)};\n"
                f"    y <= (ob{stage} > {hi}) ? 12'sd{hi} : (ob{stage} < {lo}) ? 12'h800 : 12'(ob{stage});\n  end\n")

    if method in ("full", "relu") or (method.startswith("rh") and not method.startswith("rhi")):
        if method == "relu":
            body = front + outstage("rl", "l3", 4)
            lat = 4
        else:
            if method == "full":
                tab, ab = G.h_full(), 14
            else:
                b = int(method[2:])
                tab, ab = G.h_table(b), b
            hw = _bits(tab)
            _memfile(mem_dir / "h.mem", tab, hw)
            body = front + (
                f"  logic [{hw - 1}:0] H [0:{len(tab) - 1}]; initial $readmemh(\"{mem_ref('h.mem')}\", H);\n"
                f"  logic [{hw - 1}:0] hv; logic signed [20:0] rl4, v; logic iw4; logic [1:0] l4, l5;\n"
                "  always_ff @(posedge clk) begin\n"
                f"    hv <= H[a[13:{14 - ab}]]; rl4 <= rl; iw4 <= iw; l4 <= l3;\n"
                f"    v <= iw4 ? rl4 - 21'($signed({{1'b0, hv}})) : rl4; l5 <= l4;\n  end\n"
                + outstage("v", "l5", 6))
            lat = 6
    elif method.startswith("rhi"):
        b = int(method[3:])
        p = G.h_points(b)
        d = [p[j + 1] - p[j] for j in range(len(p) - 1)]
        pw, dw = _bits(p[:-1]), _bits(d, signed=True)
        _memfile(mem_dir / "hp.mem", [(p[j] << dw) | (d[j] & ((1 << dw) - 1)) for j in range(len(d))], pw + dw)
        fb = 14 - b
        body = front + (
            f"  logic [{pw + dw - 1}:0] R [0:{len(d) - 1}]; initial $readmemh(\"{mem_ref('hp.mem')}\", R);\n"
            f"  logic [{pw + dw - 1}:0] rw; logic [{fb - 1}:0] f4; logic signed [{dw + fb}:0] m; logic [{pw - 1}:0] p5, p6;\n"
            f"  logic signed [20:0] rl4, rl5, rl6, rl7, hv, v; logic iw4, iw5, iw6, iw7; logic [1:0] l4, l5, l6, l7, l8;\n"
            f"  logic signed [{dw + fb}:0] m6;\n"
            "  always_ff @(posedge clk) begin\n"
            f"    rw <= R[a[13:{fb}]]; f4 <= a[{fb - 1}:0]; rl4 <= rl; iw4 <= iw; l4 <= l3;\n"
            f"    m <= $signed(rw[{dw - 1}:0]) * $signed({{1'b0, f4}}); p5 <= rw[{pw + dw - 1}:{dw}]; rl5 <= rl4; iw5 <= iw4; l5 <= l4;\n"
            f"    m6 <= m; p6 <= p5; rl6 <= rl5; iw6 <= iw5; l6 <= l5;\n"
            f"    hv <= 21'($signed({{1'b0, p6}})) + 21'(m6 >>> {fb}); rl7 <= rl6; iw7 <= iw6; l7 <= l6;\n"
            f"    v <= iw7 ? rl7 - hv : rl7; l8 <= l7;\n  end\n"
            + outstage("v", "l8", 9))
        lat = 9
    elif method.startswith("pwl"):
        k = int(method[3:])
        lk = int(math.log2(k))
        tab = G.pwl_table(k)
        sw = _bits([t[0] for t in tab], signed=True)
        cw = _bits([t[1] for t in tab], signed=True)
        _memfile(mem_dir / "pwl.mem", [((s & ((1 << sw) - 1)) << cw) | (c & ((1 << cw) - 1)) for s, c in tab], sw + cw)
        body = front + (
            f"  logic [{sw + cw - 1}:0] P [0:{k - 1}]; initial $readmemh(\"{mem_ref('pwl.mem')}\", P);\n"
            f"  logic signed [20:0] xw; always_comb xw = xa3 + 21'sd{WIN};\n"
            f"  logic [{sw + cw - 1}:0] pw; logic signed [20:0] xa4, rl4, rl5, rl6, v; logic iw4, iw5, iw6; logic [1:0] l4, l5, l6, l7;\n"
            f"  logic signed [{sw + 21 - 1}:0] m, m6; logic signed [{cw - 1}:0] c5, c6;\n"
            "  always_ff @(posedge clk) begin\n"
            f"    pw <= P[xw[14:{15 - lk}]]; xa4 <= xa3; rl4 <= rl; iw4 <= iw; l4 <= l3;\n"
            f"    m <= $signed(pw[{sw + cw - 1}:{cw}]) * xa4; c5 <= pw[{cw - 1}:0]; rl5 <= rl4; iw5 <= iw4; l5 <= l4;\n"
            f"    m6 <= m; c6 <= c5; rl6 <= rl5; iw6 <= iw5; l6 <= l5;\n"
            f"    v <= iw6 ? 21'(m6 >>> {G.KB}) + 21'(c6) : rl6; l7 <= l6;\n  end\n"
            + outstage("v", "l7", 8))
        lat = 8
    elif method == "peano":
        tab = G.peano_table()
        sw = _bits([t[0] for t in tab], signed=True)
        cw = _bits([t[1] for t in tab], signed=True)
        _memfile(mem_dir / "pwl.mem", [((s & ((1 << sw) - 1)) << cw) | (c & ((1 << cw) - 1)) for s, c in tab], sw + cw)
        bp = G.PEANO_BP_Q
        cmp = " + ".join(f"3'(xa3 >= {q if q >= 0 else f'-21sd{-q}'})" for q in bp).replace("-21sd", "-21'sd")
        t3 = 3 << IR
        body = front + (
            f"  logic [{sw + cw - 1}:0] P [0:{len(tab) - 1}]; initial $readmemh(\"{mem_ref('pwl.mem')}\", P);\n"
            f"  logic [2:0] sg; always_comb sg = {cmp};\n"
            f"  logic [{sw + cw - 1}:0] pw; logic signed [20:0] xa4, rl4, rl5, rl6, v; logic iw4, iw5, iw6; logic [1:0] l4, l5, l6, l7;\n"
            f"  logic signed [{sw + 21 - 1}:0] m, m6; logic signed [{cw - 1}:0] c5, c6;\n"
            "  always_ff @(posedge clk) begin\n"
            f"    pw <= P[sg]; xa4 <= xa3; rl4 <= rl; iw4 <= (xa3 >= -21'sd{t3}) && (xa3 < 21'sd{t3}); l4 <= l3;\n"
            f"    m <= $signed(pw[{sw + cw - 1}:{cw}]) * xa4; c5 <= pw[{cw - 1}:0]; rl5 <= rl4; iw5 <= iw4; l5 <= l4;\n"
            f"    m6 <= m; c6 <= c5; rl6 <= rl5; iw6 <= iw5; l6 <= l5;\n"
            f"    v <= iw6 ? 21'(m6 >>> {G.KB}) + 21'(c6) : rl6; l7 <= l6;\n  end\n"
            + outstage("v", "l7", 8))
        lat = 8
    elif method.startswith("rom"):
        b = int(method[3:])
        words = []
        for i in range(4):
            words += G.rom_table(b, fi[i], fo[i])
        _memfile(mem_dir / "rom.mem", words, YB)
        body = (
            f"  logic [{YB - 1}:0] T [0:{4 * (1 << b) - 1}]; initial $readmemh(\"{mem_ref('rom.mem')}\", T);\n"
            f"  logic signed [16:0] xs; always_comb xs = (17'(x) + 17'sd{1 << (XB - b - 1)}) >>> {XB - b};\n"
            f"  logic [{b - 1}:0] xb; logic [1:0] l1; logic [{YB - 1}:0] yt;\n"
            "  always_ff @(posedge clk) begin\n"
            f"    xb <= (xs > {(1 << (b - 1)) - 1}) ? {b}'d{(1 << (b - 1)) - 1} : (xs < -{1 << (b - 1)}) ? {b}'d{1 << (b - 1)} : {b}'(xs); l1 <= ly;\n"
            f"    yt <= T[{{l1, ~xb[{b - 1}], xb[{b - 2}:0]}}]; y <= yt;\n  end\n")
        lat = 3
    elif method == "ibert":
        c = [G.ibert_consts(f) for f in fi]
        qb = [t[0] for t in c]; qc = [t[1] for t in c]; q1 = [t[2] for t in c]
        n = [G.IB_MS + 3 * fi[i] + 2 - fo[i] for i in range(4)]
        body = (
            "  logic signed [15:0] q, q2, q3, q4, q5, q6, q7, q8; logic [1:0] l1, l2, l3, l4, l5, l6, l7, l8, l9, l10, l11;\n"
            "  logic [15:0] qa; logic signed [16:0] t; logic [31:0] tt, tt2; logic signed [1:0] s2, s3, s4, s5;\n"
            "  logic signed [31:0] ql, e; logic signed [47:0] qo, qo2, qo3, qo4; logic signed [63:0] pp, pp2, pp3, pp4, ya, yb;\n"
            "  logic [1:0] l9b, l9c, l11b, l11c, l12;\n"
            f"  wire [15:0] nqb = {_mux('l1', [-v for v in qb], 16)};\n"
            f"  wire [15:0] aq = q[15] ? 16'(-q) : 16'(q);\n"
            "  always_ff @(posedge clk) begin\n"
            "    q <= x; l1 <= ly;\n"
            "    qa <= (aq < nqb) ? aq : nqb; s2 <= (q == 0) ? 2'sd0 : (q[15] ? -2'sd1 : 2'sd1); q2 <= q; l2 <= l1;\n"
            f"    t <= $signed({{1'b0, qa}}) + {_mux('l2', qb, 17, True)}; s3 <= s2; q3 <= q2; l3 <= l2;\n"
            "    tt <= $signed(t) * $signed(t); s4 <= s3; q4 <= q3; l4 <= l3;\n"
            "    tt2 <= tt; s5 <= s4; q5 <= q4; l5 <= l4;\n"
            f"    ql <= (s5 == 0) ? 32'sd0 : (s5 < 0) ? -($signed(tt2) + {_mux('l5', qc, 32, True)}) : ($signed(tt2) + {_mux('l5', qc, 32, True)}); q6 <= q5; l6 <= l5;\n"
            f"    e <= ql + {_mux('l6', q1, 32, True)}; q7 <= q6; l7 <= l6;\n"
            "    qo <= q7 * e; l8 <= l7;\n"
            "    qo2 <= qo; qo3 <= qo2; qo4 <= qo3; l9 <= l8; l9b <= l9; l9c <= l9b;\n"
            f"    pp <= 64'(qo4) * 64'sd{G.IB_M}; l10 <= l9c;\n"
            "    pp2 <= pp; pp3 <= pp2; pp4 <= pp3; l11 <= l10; l11b <= l11; l11c <= l11b;\n"
            f"    ya <= -pp4 + {_mux('l11c', [1 << (v - 1) for v in n], 64)}; l12 <= l11c;\n"
            f"    yb <= ya >>> {_mux('l12', n, 6)};\n"
            f"    y <= (yb > {hi}) ? 12'sd{hi} : (yb < {lo}) ? 12'h800 : 12'(yb);\n  end\n")
        lat = 18
    elif method == "shiftgelu":
        kd = G.K_DIV
        one = 1 << IR
        nst = kd + 1                                      # quotient bits kd .. 0 (sigma may equal 1)
        # restoring division: r0 = num >> 1 (< den); step k shifts in bit k of (num << K_DIV)
        dsteps = []
        for s in range(nst):
            src = "r0" if s == 0 else f"r{s}"
            bitin = "nm8[0]" if s == 0 else "1'b0"
            dsteps.append(
                f"    begin: d{s}\n"
                f"      logic [15:0] rs; rs = {{{src}[14:0], {bitin}}};\n"
                f"      if (rs >= {{2'b0, dn{s}}}) begin r{s + 1} <= rs - {{2'b0, dn{s}}}; qd{s + 1} <= {{qd{s}[{nst - 2}:0], 1'b1}}; end\n"
                f"      else begin r{s + 1} <= rs; qd{s + 1} <= {{qd{s}[{nst - 2}:0], 1'b0}}; end\n"
                f"      dn{s + 1} <= dn{s}; xd{s + 1} <= xd{s}; ld{s + 1} <= ld{s};\n    end\n")
        decl_div = "".join(f"  logic [15:0] r{s}; logic [13:0] dn{s}; logic [{nst - 1}:0] qd{s}; logic signed [20:0] xd{s}; logic [1:0] ld{s};\n"
                           for s in range(nst + 1))
        body = front + (
            "  logic signed [22:0] z; logic [22:0] u; logic [23:0] ul; logic [4:0] q; logic [11:0] f;\n"
            "  logic [12:0] e; logic zs4, zs5, zs6, zs7; logic [13:0] nm8; logic signed [20:0] xa4, xa5, xa6, xa7;\n"
            "  logic [1:0] l4, l5, l6, l7;\n"
            + decl_div +
            "  always_ff @(posedge clk) begin\n"
            "    z <= 23'(xa) + 23'(xa >>> 1) + 23'(xa >>> 3) + 23'(xa >>> 4);\n"
            "  end\n"
            # the front's stage 3 registers are unused here except xa3/l3 (z is computed from xa in parallel)
            "  always_ff @(posedge clk) begin\n"
            "    u <= z[22] ? 23'(-z) : 23'(z); zs4 <= ~z[22]; xa4 <= xa3; l4 <= l3;\n"
            "    ul <= 24'(u) + 24'(u >> 1) - 24'(u >> 4); zs5 <= zs4; xa5 <= xa4; l5 <= l4;\n"
            f"    q <= ((ul >> {IR}) > 31) ? 5'd31 : 5'(ul >> {IR}); f <= ul[{IR - 1}:0]; zs6 <= zs5; xa6 <= xa5; l6 <= l5;\n"
            f"    e <= 13'((14'd{one} - 14'(f >> 1)) >> q); zs7 <= zs6; xa7 <= xa6; l7 <= l6;\n"
            f"    nm8 <= zs7 ? 14'd{one} : 14'(e); dn0 <= 14'd{one} + 14'(e); xd0 <= xa7; ld0 <= l7;\n"
            "  end\n"
            "  always_comb r0 = 16'(nm8 >> 1);\n"
            f"  always_comb qd0 = '0;\n"
            "  always_ff @(posedge clk) begin\n" + "".join(dsteps) + "  end\n"
            f"  logic signed [{20 + nst + 1}:0] mv, mv2; logic [1:0] lm, lm2;\n"
            "  always_ff @(posedge clk) begin\n"
            f"    mv <= xd{nst} * $signed({{1'b0, qd{nst}}}); lm <= ld{nst};\n"
            "    mv2 <= mv; lm2 <= lm;\n  end\n"
            + outstage(f"(mv2 >>> {kd})", "lm2", 99))
        # stages: xr, xa, (xa3 | z), u, ul, q/f, e, nm8/dn0, div x nst, mv, mv2, y
        lat = 3 + 5 + nst + 3
    else:
        raise ValueError(method)
    lat += 2 * len(used_out)

    sv = f"""// Generated by scripts/gelu_rtl.py -- {name}: GELU method {method}, {lanes} lane(s), all 4 layers
module gelu_lane (
  input  logic clk,
  input  logic signed [15:0] x,
  input  logic [1:0] ly,
  output logic signed [11:0] y
);
{body}endmodule

module gelu_unit (
  input  logic clk,
  input  logic [{16 * lanes - 1}:0] x,
  input  logic [1:0] layer,
  input  logic valid,
  output logic [{12 * lanes - 1}:0] y,
  output logic y_valid
);
  genvar i;
  generate for (i = 0; i < {lanes}; i++) begin : g
    gelu_lane u (.clk(clk), .x(x[i*16 +: 16]), .ly(layer), .y(y[i*12 +: 12]));
  end endgenerate
  logic [{lat - 1}:0] vp;
  always_ff @(posedge clk) vp <= {{vp[{lat - 2}:0], valid}};
  assign y_valid = vp[{lat - 1}];
endmodule
"""
    return sv, lat


def testbench(name, d: Path) -> str:
    """Exhaustive: every 16-bit input for each of the 4 layers, lanes elements per cycle."""
    import torch
    method, lanes = parse(name)
    fi, fo = G.formats()
    X = torch.arange(-(1 << (XB - 1)), 1 << (XB - 1), dtype=torch.int64)
    xw, lw, yw = [], [], []
    for i in range(4):
        Y = G.model(method, X, fi[i], fo[i])
        xs, ys = X.tolist(), Y.tolist()
        for c in range(0, len(xs), lanes):
            xw.append(sum((xs[c + k] & 0xFFFF) << (16 * k) for k in range(lanes)))
            yw.append(sum((ys[c + k] & 0xFFF) << (12 * k) for k in range(lanes)))
            lw.append(i)
    _memfile(d / "tx.mem", xw, 16 * lanes)
    _memfile(d / "ty.mem", yw, 12 * lanes)
    _memfile(d / "tl.mem", lw, 2)
    n = len(xw)
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [{16 * lanes - 1}:0] x = 0; logic [1:0] layer = 0; logic valid = 0;
  logic [{12 * lanes - 1}:0] y; logic y_valid;
  gelu_unit dut(.*);
  logic [{16 * lanes - 1}:0] TX [0:{n - 1}]; logic [{12 * lanes - 1}:0] TY [0:{n - 1}]; logic [1:0] TL [0:{n - 1}];
  initial begin $readmemh("tx.mem", TX); $readmemh("ty.mem", TY); $readmemh("tl.mem", TL); end
  integer i = 0, k = 0, errs = 0;
  always @(negedge clk) begin
    if (i < {n}) begin x = TX[i]; layer = TL[i]; valid = 1; i = i + 1; end else valid = 0;
    if (y_valid) begin
      if (y !== TY[k]) begin errs = errs + 1; if (errs < 5) $display("MISMATCH %0d got %h want %h", k, y, TY[k]); end
      k = k + 1;
      if (k == {n}) begin $display("CHECKED %0d ERRORS %0d", k * {lanes}, errs); $finish; end
    end
  end
endmodule
"""


def verify(names) -> int:
    fails = 0
    for name in names:
        d = BUILD / "sim" / name
        sv, lat = rtl(name, d, lambda f: f)
        (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
        (d / "tb.sv").write_text(testbench(name, d), encoding="utf-8", newline="")
        cmd = f"cd {base.to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
        p = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        text = (p.stdout + p.stderr).strip()
        last = [l for l in text.splitlines() if l.startswith("CHECKED")]
        ok = bool(last) and last[-1].endswith("ERRORS 0") and not last[-1].startswith("CHECKED 0 ")
        fails += not ok
        print(f"{name:12s} {'PASS' if ok else 'FAIL'}  {last[-1] if last else text[-1200:]}  latency {lat}", flush=True)
    return fails


def implement_all(names) -> None:
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import VivadoError, _parse_utilization, implement

    def run(name):
        d = BUILD / "vivado" / name
        cached = d / "result.json"
        if cached.exists():
            return json.loads(cached.read_text())
        sv, lat = rtl(name, d, lambda f: str((d / f).resolve()).replace("\\", "/"))
        done = (d / "slack.rpt").exists() and (d / "utilization.rpt").exists()   # finished in an earlier run
        for attempt in range(0 if done else 2):     # Vivado 2019.1 occasionally crashes mid-flow
            (d / "slack.rpt").unlink(missing_ok=True)
            try:
                implement(sv, "gelu_unit", d, part=base.PART, target_ns=2.5, clocked=True, out_of_context=True)
                break
            except VivadoError:
                if (d / "slack.rpt").exists():
                    break
                if attempt:
                    raise
        u = _parse_utilization((d / "utilization.rpt").read_text(errors="replace"))
        wns = float((d / "slack.rpt").read_text().split()[0])
        per = 2.5 - wns
        _, lanes = parse(name)
        row = dict(design=name, lanes=lanes, luts=u.get("luts", 0), lut_memory=u.get("lut_memory", 0),
                   flip_flops=u.get("flip_flops", 0), dsps=u.get("dsps", u.get("dsp48", 0)), bram=u.get("bram", 0),
                   wns_ns=wns, achieved_ns=per, fmax_mhz=1000 / per, latency=lat,
                   ns_per_element=per / lanes)
        row["pct"] = {k: 100.0 * row[k] / cap for k, cap in base.DEVICE.items()}
        print(f"{name:12s} LUT {row['luts']:6d} FF {row['flip_flops']:6d} DSP {row['dsps']:3d} BRAM {row['bram']:5} "
              f"F_max {row['fmax_mhz']:6.1f}  latency {lat}", flush=True)
        cached.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, names))
    if HW_OUT.exists():
        rows = [r for r in json.loads(HW_OUT.read_text())["results"] if r["design"] not in names] + rows
    HW_OUT.write_text(json.dumps(dict(description="GELU units (scripts/gelu_rtl.py), all 4 TinyBERT layers per unit, "
                                      "16-bit in / 12-bit out, Vivado 2019.1 OOC, 2.5 ns target, II = 1 per lane.",
                                      part=base.PART, results=rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {HW_OUT}")


if __name__ == "__main__":
    cmd, names = sys.argv[1], sys.argv[2:]
    if not names:
        names = [f"{m}{l}" for l in (1, 8, 16) for m in HW_METHODS]
    if cmd == "verify":
        sys.exit(1 if verify(names) else 0)
    implement_all(names)
