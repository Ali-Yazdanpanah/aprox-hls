"""The three chosen softmax designs at TinyBERT's real scale, widths from real statistics.

Widths come from scripts/softmax_scale_stats.py (docs/measurements/softmax-score-stats--
tinybert-sst2-len128.json): TF=4 fraction bits on t, EF=12 fraction bits on exp and
probability values (0 flips with exact normalization), t clamped at 16 log2 units,
12-bit running-max comparator. Rows up to N=128, TinyBERT's fine-tuning max length.

  log  exact exp ROM (256 x 13 b), log-domain normalize with 16-entry tables
  dfr  exact exp ROM, deferred divide: one 1/S per row scales the d=26 P.V outputs
  b2   base-2 exp as a 16-entry table + shift, shift + 16-entry reciprocal table

Every design is row-parallel with L in {1, 8, 16} lanes (L=1 has no adder tree).

  python scripts/softmax_scale128.py verify | implement | accuracy
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import softmax_hw_variants as base  # noqa: E402

ROOT = base.ROOT
HW_OUT = ROOT / "docs/measurements/softmax-scale128--xc7a200t.json"
ACC_OUT = ROOT / "docs/measurements/softmax-scale128-accuracy--tinybert-sst2.json"
TF, EF, N, D_HEAD, ZW = 4, 12, 128, 26, 12
TB = 4 + TF                       # t in [0, 16), TF fraction bits
EW = EF + 1                       # e, p in U1.EF
ONE = 1 << EF
SW = EW + (N - 1).bit_length()    # row sum
OW = (N - 1).bit_length() + EF + 9  # signed P.V accumulator (int8 V)
KR = SW                           # reciprocal R = floor(2**(EF+KR) / S)
RW = KR + 1
LOG2E = 1.4426950408889634
TMAX = (1 << TB) - 1


def frac_mid(j: int) -> float:
    """Midpoint of the t-fraction bin addressed by the top 4 of TF fraction bits."""
    return j / 16 + (1 / 16 - 2.0 ** -TF) / 2


ROM = [round(2 ** (-c / (1 << TF)) * ONE) for c in range(1 << TB)]
A4 = [round(2 ** (-frac_mid(j)) * ONE) for j in range(16)]
R4 = [round(ONE / (1 + (j + 0.5) / 16)) for j in range(16)]
L4 = [round(math.log2(1 + (j + 0.5) / 16) * (1 << TF)) for j in range(16)]
DESIGNS = {"log": ("rom", "log"), "dfr": ("rom", "dfr"), "b2": ("lut", "slut"),
           "dfrb": ("rom", "dfr"), "dfrd": ("rom", "dfr"), "dfrbp": ("rom", "dfr"), "dfrdp": ("rom", "dfr"),
           "logx": ("rom", "log"), "b2x": ("lut", "slut"), "dfrbpx": ("rom", "dfr"), "dfrdpx": ("rom", "dfr")}
RADIX = {"dfr": 1, "dfrb": 2, "dfrd": 4, "dfrbp": 2, "dfrdp": 4, "dfrbpx": 2, "dfrdpx": 4}   # reciprocal quotient bits per digit
PIPE = {"dfrbp", "dfrdp", "dfrbpx", "dfrdpx"}   # digit selection split: subtract, then select
PX = {"logx", "b2x", "dfrbpx", "dfrdpx"}   # row setup (LOD -> shift -> table) over 3 cycles, split accumulator
BW = {"log": TB, "dfr": OW, "slut": EW}
PW = {"log": EW, "dfr": OW + 1, "slut": EW}


# ---------------------------------------------------------------- integer model

def exp_code(kind, t):
    return ROM[t] if kind == "rom" else A4[(t & ((1 << TF) - 1)) >> (TF - 4)] >> (t >> TF)


def lod(s):
    msb = s.bit_length() - 1
    return msb, ((s - (1 << msb)) << 16) >> msb


def norm_code(kind, s, x):
    msb, f16 = lod(s)
    if kind == "slut":
        return (x * R4[f16 >> 12]) >> msb
    if kind == "dfr":
        return (x * ((1 << (EF + KR)) // s)) >> KR
    y = max(x + ((msb - EF) << TF) + L4[f16 >> 12], 0)
    yn, yf = y >> TF, y & ((1 << TF) - 1)
    return 0 if yn > EF else A4[yf >> (TF - 4)] >> yn


# ---------------------------------------------------------------- RTL

def _case(sel, out, table, width, bits):
    return base._case(sel, out, table, width, bits)


def rowpar_rtl(lanes: int, exp: str, nk: str, radix: int = 1, pipe: bool = False,
               px: bool = False) -> tuple[str, dict[str, int]]:
    levels = (lanes - 1).bit_length()
    bw, pw = BW[nk], PW[nk]
    fb = f"{TF - 1}:{TF - 4}"
    if exp == "rom":
        exp_blk = (f"  always_comb for (int i = 0; i < {lanes}; i++) begin\n"
                   + _case("ta_r[i]", "aq[i]", ROM, EW, TB)
                   + f"\n  end\n  always_ff @(posedge clk) for (int i = 0; i < {lanes}; i++) ea_v[i] <= aq[i];\n")
    else:
        exp_blk = (f"  logic [3:0] aj [0:{lanes-1}];\n  always_comb for (int i = 0; i < {lanes}; i++) begin\n"
                   f"    aj[i] = ta_r[i][{fb}];\n" + _case("aj[i]", "aq[i]", A4, EW, 4)
                   + f"\n  end\n  always_ff @(posedge clk) for (int i = 0; i < {lanes}; i++) "
                   f"ea_v[i] <= aq[i] >> ta_r[i][{TB - 1}:{TF}];\n")
    tree, width = [], EW
    for lvl in range(levels):
        count, width = lanes >> (lvl + 1), width + 1
        src = "ea_v" if lvl == 0 else f"t{lvl - 1}"
        tree.append(f"  logic [{width - 1}:0] t{lvl} [0:{count - 1}];\n"
                    f"  always_ff @(posedge clk) for (int i = 0; i < {count}; i++) "
                    f"t{lvl}[i] <= {src}[2*i] + {src}[2*i+1];\n")
    root = f"t{levels - 1}[0]" if levels else "ea_v[0]"
    lod = (f"  logic [4:0] msb;\n  always_comb begin msb = 5'd{EF - 1}; for (int i = {EF - 1}; i < {SW}; i++) "
           f"if (s_r[i]) msb = i; end\n  wire [{SW + 15}:0] sh = {{s_r, 16'b0}} >> msb;\n  wire [3:0] fj = sh[15:12];\n")
    if px:
        # LOD, normalizing shift and table lookup each get their own cycle
        lod = (f"  logic [4:0] msb_c, msb;\n  always_comb begin msb_c = 5'd{EF - 1}; for (int i = {EF - 1}; i < {SW}; i++) "
               f"if (s_r[i]) msb_c = i; end\n  wire [{SW + 15}:0] shc = {{s_r, 16'b0}} >> msb;\n  logic [3:0] fj; logic g2, g3;\n"
               "  always_ff @(posedge clk) begin if (g1) msb <= msb_c; if (g2) fj <= shc[15:12]; g2 <= g1; g3 <= g2; end\n")
    ready = "  always_ff @(posedge clk) if (f1) s_ready <= 1'b0; else if (g1) s_ready <= 1'b1;\n"
    if nk == "slut":
        setup = (lod + f"  logic [{EW - 1}:0] rtq, rt; logic [4:0] kk;\n  always_comb begin\n"
                 + _case("fj", "rtq", R4, EW, 4)
                 + "\n  end\n  always_ff @(posedge clk) if (g1) begin rt <= rtq; kk <= msb; end\n" + ready)
        lat_s = 2
        if px:
            setup, lat_s = setup.replace("if (g1)", "if (g3)").replace("if (g3) msb <= msb_c", "if (g1) msb <= msb_c"), 4
        norm = (f"  logic [{EW - 1}:0] rtr; logic [4:0] kr; logic [{2 * EW - 1}:0] p1 [0:{lanes-1}]; "
                f"logic [{2 * EW - 1}:0] p2 [0:{lanes-1}];\n"
                f"  always_ff @(posedge clk) begin rtr <= rt; kr <= kk;\n"
                f"    for (int i = 0; i < {lanes}; i++) begin p1[i] <= xb_r[i] * rtr; p2[i] <= p1[i]; "
                f"pb[i*{pw} +: {pw}] <= p2[i] >> kr; end end\n")
        lat_b = 4
    elif nk == "log":
        setup = (lod + "  logic [8:0] lgq; logic signed [13:0] bias;\n  always_comb begin\n"
                 + _case("fj", "lgq", L4, 9, 4)
                 + f"\n  end\n  always_ff @(posedge clk) if (g1) bias <= "
                 f"$signed({{9'b0, msb}} <<< {TF}) - 14'sd{EF << TF} + $signed({{5'b0, lgq}});\n" + ready)
        lat_s = 2
        if px:
            setup, lat_s = setup.replace("if (g1)", "if (g3)").replace("if (g3) msb <= msb_c", "if (g1) msb <= msb_c"), 4
        yw = TB + 3
        norm = (f"  logic signed [14:0] ys [0:{lanes-1}]; logic [{yw - 1}:0] y3 [0:{lanes-1}]; "
                f"logic [3:0] yj [0:{lanes-1}]; logic [{EW - 1}:0] oq [0:{lanes-1}];\n"
                f"  always_comb for (int i = 0; i < {lanes}; i++) ys[i] = $signed({{{15 - TB}'b0, xb_r[i]}}) + bias;\n"
                f"  always_ff @(posedge clk) for (int i = 0; i < {lanes}; i++) "
                f"y3[i] <= (ys[i] < 0) ? {yw}'d0 : ys[i][{yw - 1}:0];\n"
                f"  always_comb for (int i = 0; i < {lanes}; i++) begin\n    yj[i] = y3[i][{fb}];\n"
                + _case("yj[i]", "oq[i]", A4, EW, 4)
                + f"\n  end\n  always_ff @(posedge clk) for (int i = 0; i < {lanes}; i++) "
                f"pb[i*{pw} +: {pw}] <= (y3[i][{yw - 1}:{TF}] > {EF}) ? {EW}'d0 : (oq[i] >> y3[i][{yw - 1}:{TF}]);\n")
        lat_b = 3
    elif radix > 1 and pipe:
        # same radix-2**k restoring divider, each digit split over two cycles: cycle A
        # forms and registers every difference rem<<k - j*S, cycle B picks the largest
        # non-negative one. The rem -> rem loop no longer contains a subtract and a mux.
        k, digits = radix, -(-RW // radix)
        qw, xw = digits * radix, SW + radix
        setup = (f"  logic [{xw - 1}:0] mul [1:{(1 << k) - 1}]; logic [{SW - 1}:0] rem; logic [{qw - 1}:0] q;\n"
                 "  logic [4:0] cnt; logic busy, phase;\n"
                 f"  wire [{xw - 1}:0] xs = {{rem, {k}'b0}};\n"
                 f"  logic signed [{xw}:0] dif_r [0:{(1 << k) - 1}]; logic [{k - 1}:0] jsel; logic [{SW - 1}:0] rsel;\n"
                 f"  always_comb begin\n    jsel = 0; rsel = dif_r[0][{SW - 1}:0];\n"
                 f"    for (int j = 1; j < {1 << k}; j++) if (!dif_r[j][{xw}]) begin jsel = j; rsel = dif_r[j][{SW - 1}:0]; end\n"
                 "  end\n"
                 "  always_ff @(posedge clk) begin\n"
                 "    if (f1) s_ready <= 1'b0;\n"
                 f"    if (g1) begin\n      for (int j = 1; j < {1 << k}; j++) mul[j] <= j * s_r;\n"
                 f"      rem <= {SW}'d{(1 << (EF + KR)) >> qw}; q <= 0; cnt <= 5'd{digits - 1}; busy <= 1'b1; phase <= 1'b0;\n    end\n"
                 "    else if (busy && !phase) begin\n"
                 "      dif_r[0] <= $signed({1'b0, xs});\n"
                 f"      for (int j = 1; j < {1 << k}; j++) dif_r[j] <= $signed({{1'b0, xs}}) - $signed({{1'b0, mul[j]}});\n"
                 "      phase <= 1'b1;\n    end\n"
                 "    else if (busy) begin\n"
                 f"      rem <= rsel; q <= {{q[{qw - k - 1}:0], jsel}}; phase <= 1'b0;\n"
                 "      if (cnt == 5'd0) begin busy <= 1'b0; s_ready <= 1'b1; end\n"
                 "      cnt <= cnt - 5'd1;\n    end\n  end\n")
        lat_s = 1 + 2 * digits
        prod = OW + RW + 1
        norm = (f"  logic [{RW - 1}:0] rr; logic signed [{prod - 1}:0] p1 [0:{lanes-1}]; "
                f"logic signed [{prod - 1}:0] p2 [0:{lanes-1}];\n"
                f"  always_ff @(posedge clk) begin rr <= q[{RW - 1}:0];\n"
                f"    for (int i = 0; i < {lanes}; i++) begin p1[i] <= $signed(xb_r[i]) * $signed({{1'b0, rr}}); "
                f"p2[i] <= p1[i]; pb[i*{pw} +: {pw}] <= p2[i] >>> {KR}; end end\n")
        lat_b = 4
    elif radix > 1:
        # restoring divider, `radix` quotient bits per cycle: the multiples j*S are formed
        # once per row, then every cycle compares rem << radix against all of them in
        # parallel and keeps the largest that fits -- one subtract of delay per cycle.
        k, digits = radix, -(-RW // radix)
        qw, xw = digits * radix, SW + radix
        setup = (f"  logic [{xw - 1}:0] mul [1:{(1 << k) - 1}]; logic [{SW - 1}:0] rem; logic [{qw - 1}:0] q;\n"
                 f"  logic [4:0] cnt; logic busy;\n"
                 f"  wire [{xw - 1}:0] xs = {{rem, {k}'b0}};\n"
                 f"  logic signed [{xw}:0] dif [1:{(1 << k) - 1}]; logic [{k - 1}:0] jsel; logic [{SW - 1}:0] rsel;\n"
                 f"  always_comb begin\n    jsel = 0; rsel = xs[{SW - 1}:0];\n"
                 f"    for (int j = 1; j < {1 << k}; j++) begin\n"
                 f"      dif[j] = $signed({{1'b0, xs}}) - $signed({{1'b0, mul[j]}});\n"
                 f"      if (!dif[j][{xw}]) begin jsel = j; rsel = dif[j][{SW - 1}:0]; end\n    end\n  end\n"
                 "  always_ff @(posedge clk) begin\n"
                 "    if (f1) s_ready <= 1'b0;\n"
                 f"    if (g1) begin\n      for (int j = 1; j < {1 << k}; j++) mul[j] <= j * s_r;\n"
                 f"      rem <= {SW}'d{(1 << (EF + KR)) >> qw}; q <= 0; cnt <= 5'd{digits - 1}; busy <= 1'b1;\n    end\n"
                 "    else if (busy) begin\n"
                 f"      rem <= rsel; q <= {{q[{qw - k - 1}:0], jsel}};\n"
                 "      if (cnt == 5'd0) begin busy <= 1'b0; s_ready <= 1'b1; end\n"
                 "      cnt <= cnt - 5'd1;\n    end\n  end\n")
        lat_s = 1 + digits
        prod = OW + RW + 1
        norm = (f"  logic [{RW - 1}:0] rr; logic signed [{prod - 1}:0] p1 [0:{lanes-1}]; "
                f"logic signed [{prod - 1}:0] p2 [0:{lanes-1}];\n"
                f"  always_ff @(posedge clk) begin rr <= q[{RW - 1}:0];\n"
                f"    for (int i = 0; i < {lanes}; i++) begin p1[i] <= $signed(xb_r[i]) * $signed({{1'b0, rr}}); "
                f"p2[i] <= p1[i]; pb[i*{pw} +: {pw}] <= p2[i] >>> {KR}; end end\n")
        lat_b = 4
    else:
        qbits = RW
        setup = (f"  logic [{SW}:0] rem; logic [{qbits - 1}:0] q; logic [4:0] cnt; logic busy;\n"
                 "  always_ff @(posedge clk) begin\n"
                 "    if (f1) s_ready <= 1'b0;\n"
                 f"    if (g1) begin rem <= {SW + 1}'d{(1 << (EF + KR)) >> qbits}; q <= 0; cnt <= 5'd{qbits - 1}; busy <= 1'b1; end\n"
                 "    else if (busy) begin\n"
                 f"      if ({{rem[{SW - 1}:0], 1'b0}} >= {{1'b0, s_r}}) begin rem <= {{rem[{SW - 1}:0], 1'b0}} - {{1'b0, s_r}}; "
                 f"q <= {{q[{qbits - 2}:0], 1'b1}}; end\n"
                 f"      else begin rem <= {{rem[{SW - 1}:0], 1'b0}}; q <= {{q[{qbits - 2}:0], 1'b0}}; end\n"
                 "      if (cnt == 5'd0) begin busy <= 1'b0; s_ready <= 1'b1; end\n"
                 "      cnt <= cnt - 5'd1;\n    end\n  end\n")
        lat_s = 1 + qbits
        prod = OW + RW + 1
        norm = (f"  logic [{RW - 1}:0] rr; logic signed [{prod - 1}:0] p1 [0:{lanes-1}]; "
                f"logic signed [{prod - 1}:0] p2 [0:{lanes-1}];\n"
                "  always_ff @(posedge clk) begin rr <= q;\n"
                f"    for (int i = 0; i < {lanes}; i++) begin p1[i] <= $signed(xb_r[i]) * $signed({{1'b0, rr}}); "
                f"p2[i] <= p1[i]; pb[i*{pw} +: {pw}] <= p2[i] >>> {KR}; end end\n")
        lat_b = 4
    if px:
        # 20-bit accumulate as two halves; the low half's carry is registered into the high half
        hb = SW // 2
        acc_blk = (f"  logic [{hb - 1}:0] slo; logic [{SW - hb - 1}:0] shi, rhi; logic cy, fqd, vqd, lqd, sdone;\n"
                   f"  wire [{SW - 1}:0] rootw = {SW}'({root});\n"
                   "  always_ff @(posedge clk) begin\n"
                   f"    if (vq[{levels}]) {{cy, slo}} <= fq[{levels}] ? {{1'b0, rootw[{hb - 1}:0]}} : "
                   f"{{1'b0, slo}} + {{1'b0, rootw[{hb - 1}:0]}};\n"
                   f"    rhi <= rootw[{SW - 1}:{hb}]; fqd <= fq[{levels}]; vqd <= vq[{levels}]; lqd <= lq[{levels}] & vq[{levels}];\n"
                   "    if (vqd) shi <= fqd ? rhi : shi + rhi + cy;\n"
                   "    sdone <= lqd;\n  end\n"
                   f"  wire [{SW - 1}:0] ssum = {{shi, slo}};\n")
    else:
        acc_blk = (f"  logic [{SW - 1}:0] ssum; logic sdone;\n  always_ff @(posedge clk) begin\n"
                   f"    if (vq[{levels}]) ssum <= fq[{levels}] ? {SW}'({root}) : ssum + {SW}'({root});\n"
                   f"    sdone <= lq[{levels}] & vq[{levels}];\n  end\n")
    sv = f"""// Generated by scripts/softmax_scale128.py -- {exp}/{nk} x{lanes}, TF={TF} EF={EF} N={N}
module softmax_rowpar (
  input  logic                    clk,
  input  logic [{lanes*TB-1}:0]   ta,
  input  logic                    a_valid,
  input  logic                    a_first,
  input  logic                    a_last,
  output logic [{lanes*EW-1}:0]   ea,
  output logic                    s_ready,
  input  logic [{lanes*bw-1}:0]   xb,
  output logic [{lanes*pw-1}:0]   pb
);
  logic [{TB - 1}:0] ta_r [0:{lanes-1}];
  logic [{bw - 1}:0] xb_r [0:{lanes-1}];
  logic v1, f1, l1;
  always_ff @(posedge clk) begin
    for (int i = 0; i < {lanes}; i++) begin ta_r[i] <= ta[i*{TB} +: {TB}]; xb_r[i] <= xb[i*{bw} +: {bw}]; end
    v1 <= a_valid; f1 <= a_first & a_valid; l1 <= a_last & a_valid;
  end
  logic [{EW - 1}:0] aq [0:{lanes-1}];
  logic [{EW - 1}:0] ea_v [0:{lanes-1}];
{exp_blk}  always_comb for (int i = 0; i < {lanes}; i++) ea[i*{EW} +: {EW}] = ea_v[i];
  logic v2, f2, l2;
  always_ff @(posedge clk) begin v2 <= v1; f2 <= f1; l2 <= l1; end
{"".join(tree)}  logic vq [0:{levels}]; logic fq [0:{levels}]; logic lq [0:{levels}];
  always_comb begin vq[0] = v2; fq[0] = f2; lq[0] = l2; end
  always_ff @(posedge clk) for (int k = 1; k <= {levels}; k++) begin vq[k] <= vq[k-1]; fq[k] <= fq[k-1]; lq[k] <= lq[k-1]; end
{acc_blk}  logic [{SW - 1}:0] s_r; logic g1;
  always_ff @(posedge clk) begin if (sdone) s_r <= ssum; g1 <= sdone; end
{setup}{norm}endmodule
"""
    return sv, {"exp": 2, "tree": levels, "setup": lat_s, "norm": lat_b, "acc": 2 if px else 1}


MAXTAP = f"""module maxtap (input logic clk, input logic signed [{ZW - 1}:0] z, input logic first,
               output logic signed [{ZW - 1}:0] m);
  logic signed [{ZW - 1}:0] z_r; logic f_r;
  always_ff @(posedge clk) begin z_r <= z; f_r <= first; m <= (f_r || z_r > m) ? z_r : m; end
endmodule
"""


# ---------------------------------------------------------------- verification

def pack(vals, w):
    return sum((v & ((1 << w) - 1)) << (w * i) for i, v in enumerate(vals))


def testbench(lanes, exp, nk, lat, rng) -> str:
    rows = [[0] * N, [TMAX] * (N - 1) + [0], [0]]  # full, far tail, single live element (rest masked)
    for _ in range(24):
        n = rng.choice([N, rng.randint(1, N)])
        spread = rng.choice([16, 64, 128, TMAX])
        ts = [rng.randint(0, spread) for _ in range(n)]
        ts[rng.randrange(n)] = 0
        rows.append(ts)
    bw, pw = BW[nk], PW[nk]
    body = []
    for ts in rows:
        ts = ts + [TMAX] * (-len(ts) % lanes)       # unused lanes: t = TMAX, whose exp is exactly 0
        es = [exp_code(exp, t) for t in ts]
        s = sum(es)
        chunks = len(ts) // lanes
        for c in range(chunks):
            ch = ts[c * lanes:(c + 1) * lanes]
            body.append(f"    ta = {lanes*TB}'h{pack(ch, TB):x}; a_valid = 1; a_first = {int(c == 0)}; "
                        f"a_last = {int(c == chunks - 1)}; e_valid = 1; "
                        f"e_want = {lanes*EW}'h{pack([exp_code(exp, t) for t in ch], EW):x}; @(negedge clk);\n")
        body.append("    a_valid = 0; a_first = 0; a_last = 0; e_valid = 0; repeat (6) @(negedge clk);\n"
                    "    while (!s_ready) @(negedge clk);\n")
        if nk == "dfr":
            xs = [rng.randint(-(1 << (OW - 1)), (1 << (OW - 1)) - 1) for _ in range(D_HEAD)]
            xs += [-(1 << (OW - 1)), (1 << (OW - 1)) - 1]
        else:
            xs = list(ts if nk == "log" else es)
        xs = xs + [0] * (-len(xs) % lanes)
        for c in range(len(xs) // lanes):
            ch = xs[c * lanes:(c + 1) * lanes]
            want = [norm_code(nk, s, x) for x in ch]
            body.append(f"    xb = {lanes*bw}'h{pack(ch, bw):x}; in_valid = 1; in_want = {lanes*pw}'h{pack(want, pw):x}; "
                        "@(negedge clk);\n")
        body.append("    in_valid = 0; repeat (10) @(negedge clk);\n")
    w = lanes * pw
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [{lanes*TB-1}:0] ta = 0; logic a_valid = 0, a_first = 0, a_last = 0;
  logic [{lanes*EW-1}:0] ea; logic [{lanes*bw-1}:0] xb = 0; logic [{w-1}:0] pb; logic s_ready;
  softmax_rowpar dut(.*);
  integer errs = 0, checked = 0;
  logic in_valid = 0, e_valid = 0; logic [{w-1}:0] in_want = 0; logic [{lanes*EW-1}:0] e_want = 0;
  logic vq [0:15]; logic [{w-1}:0] dq [0:15]; logic evq [0:15]; logic [{lanes*EW-1}:0] edq [0:15];
  initial for (int k = 0; k < 16; k++) begin vq[k] = 0; evq[k] = 0; end
  always_ff @(posedge clk) begin
    for (int k = 15; k > 0; k--) begin vq[k] <= vq[k-1]; dq[k] <= dq[k-1]; evq[k] <= evq[k-1]; edq[k] <= edq[k-1]; end
    vq[0] <= in_valid; dq[0] <= in_want; evq[0] <= e_valid; edq[0] <= e_want;
  end
  always @(negedge clk) begin
    if (evq[{lat['exp']-1}]) begin checked++; if (ea !== edq[{lat['exp']-1}]) begin errs++; if (errs < 5) $display("EXP MISMATCH %h %h", ea, edq[{lat['exp']-1}]); end end
    if (vq[{lat['norm']-1}]) begin checked++; if (pb !== dq[{lat['norm']-1}]) begin errs++; if (errs < 5) $display("NORM MISMATCH %h %h", pb, dq[{lat['norm']-1}]); end end
  end
  initial begin
    @(negedge clk);
{"".join(body)}    repeat (20) @(negedge clk);
    $display("CHECKED %0d ERRORS %0d", checked, errs);
    $finish;
  end
endmodule
"""


NAMES = [f"{k}{l}" for k in ("log", "dfr", "b2") for l in (1, 8, 16)]


def parse(name):
    kind = next(k for k in sorted(DESIGNS, key=len, reverse=True) if name.startswith(k))
    return kind, int(name[len(kind):])


def verify(names) -> int:
    rng = random.Random(5)
    fails = 0
    for name in names:
        kind, lanes = parse(name)
        exp, nk = DESIGNS[kind]
        sv, lat = rowpar_rtl(lanes, exp, nk, RADIX.get(kind, 1), kind in PIPE, kind in PX)
        d = base.BUILD / "scale128" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
        (d / "tb.sv").write_text(testbench(lanes, exp, nk, lat, rng), encoding="utf-8", newline="")
        cmd = f"cd {base.to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
        p = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        text = (p.stdout + p.stderr).strip()
        last = [l for l in text.splitlines() if l.startswith("CHECKED")]
        ok = bool(last) and last[-1].endswith("ERRORS 0") and not last[-1].startswith("CHECKED 0 ")
        fails += not ok
        print(f"{name:6s} {'PASS' if ok else 'FAIL'}  {last[-1] if last else text[-600:]}  lat={lat}", flush=True)
    return fails


def row_cycles(kind, lanes, lat, n=N):
    chunks = -(-n // lanes)
    tail = -(-D_HEAD // lanes) if kind.startswith("dfr") else chunks
    return (lat["exp"] + chunks + lat["tree"] + lat.get("acc", 1)) + 1 + lat["setup"] + (tail + lat["norm"])


def implement_all(names) -> None:
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import implement

    def run(name):
        if name == "maxtap":
            sv, top, lat = MAXTAP, "maxtap", {}
        else:
            kind, lanes = parse(name)
            sv, lat = rowpar_rtl(lanes, *DESIGNS[kind], RADIX.get(kind, 1), kind in PIPE, kind in PX)
            top = "softmax_rowpar"
        r = implement(sv, top, base.BUILD / "vivado-scale128" / name, part=base.PART, target_ns=2.5,
                      clocked=True, out_of_context=True)
        row = {"design": name, "luts": r.luts, "lut_memory": r.lut_memory, "flip_flops": r.flip_flops,
               "dsps": r.dsps, "bram": r.bram, "wns_ns": r.wns_ns, "achieved_ns": r.achieved_ns,
               "fmax_mhz": r.fmax_mhz, "latency": lat,
               "pct": {k: 100.0 * getattr(r, k) / cap for k, cap in base.DEVICE.items()}}
        if name != "maxtap":
            kind, lanes = parse(name)
            row.update(lanes=lanes, row128_cycles=row_cycles(kind, lanes, lat),
                       row128_ns=row_cycles(kind, lanes, lat) * r.achieved_ns)
        print(f"{name:6s} LUT {r.luts:5d} LUTRAM {r.lut_memory:3d} FF {r.flip_flops:5d} DSP {r.dsps:3d} "
              f"BRAM {r.bram:4.1f} F_max {r.fmax_mhz:6.1f}" + (f"  row128 {row['row128_ns']:.0f} ns" if 'row128_ns' in row else ""),
              flush=True)
        return row

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, names))
    if HW_OUT.exists():
        rows = [r for r in json.loads(HW_OUT.read_text())["results"] if r["design"] not in names] + rows
    HW_OUT.write_text(json.dumps({
        "description": f"Softmax designs at TF={TF}, EF={EF}, rows up to N={N} (widths from real TinyBERT "
        "statistics). Row-parallel with L lanes. Vivado 2019.1 OOC, 2.5 ns target. row128 = exp pass + "
        "tree + accumulate + setup + normalize pass (dfr: 26 outputs) for one 128-element row, max supplied "
        "by the QK^T producer (maxtap row).",
        "part": base.PART, "widths": {"TF": TF, "EF": EF, "N": N, "SW": SW, "OW": OW, "ZW": ZW},
        "results": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {HW_OUT}")


# ---------------------------------------------------------------- accuracy

def torch_model(kind):
    import torch

    exp, nk = DESIGNS[kind]
    rom, a4, r4, l4 = (torch.tensor(t, dtype=torch.int64) for t in (ROM, A4, R4, L4))

    def fn(x):
        live = x > -1e30
        d = (x - x.amax(-1, keepdim=True)) * LOG2E
        t = torch.clamp(torch.round(-d.double() * (1 << TF)), 0, TMAX).to(torch.int64)
        e = rom[t] if exp == "rom" else a4[(t & ((1 << TF) - 1)) >> (TF - 4)] >> (t >> TF)
        e = torch.where(live, e, torch.zeros_like(e))
        s = e.sum(-1, keepdim=True)
        msb = torch.floor(torch.log2(s.double())).to(torch.int64)
        f16 = ((s - (1 << msb)) << 16) >> msb
        if nk == "slut":
            p = (e * r4[f16 >> 12]) >> msb
            p = p.double()
        elif nk == "dfr":
            p = e.double() * ((1 << (EF + KR)) // s).double() / 2.0 ** KR   # rounding moves to the 26 outputs
        else:
            y = (t + ((msb - EF) << TF) + l4[f16 >> 12]).clamp(min=0)
            yn, yf = y >> TF, y & ((1 << TF) - 1)
            p = torch.where(yn > EF, torch.zeros_like(y), a4[yf >> (TF - 4)] >> yn.clamp(max=EF)).double()
        return torch.where(live, p / ONE, torch.zeros_like(p)).to(x.dtype)

    return fn


def accuracy() -> None:
    import softmax_scale_stats as st
    torch, model, tok, ds, batches, spec = st.load(N)
    import torch.nn.functional as F
    from lutc.trained_benchmark import _mcnemar_exact

    original = F.softmax

    def run(fn):
        def patched(inp, dim=None, *a, **kw):
            if fn is not None and dim in (-1, inp.ndim - 1):
                return fn(inp)
            return original(inp, dim, *a, **kw)
        torch.nn.functional.softmax = patched
        out, labels = [], []
        try:
            with torch.inference_mode():
                for b in batches:
                    out += model(**{k: v for k, v in b.items() if k != "labels"}).logits.argmax(-1).tolist()
                    labels += b["labels"].tolist()
        finally:
            torch.nn.functional.softmax = original
        return out, labels

    ref, labels = run(None)
    base_c = sum(p == l for p, l in zip(ref, labels))
    rows = [{"design": "fp32", "correct": base_c, "accuracy": base_c / len(labels)}]
    print(f"fp32   {100 * base_c / len(labels):.2f}%")
    for kind in DESIGNS:
        pr, _ = run(torch_model(kind))
        c = sum(p == l for p, l in zip(pr, labels))
        flips = sum(a != b for a, b in zip(pr, ref))
        g = (flips + c - base_c) // 2
        rows.append({"design": kind, "correct": c, "accuracy": c / len(labels), "flips": flips,
                     "mcnemar_p": _mcnemar_exact(g, flips - g)})
        print(f"{kind:6s} {100 * c / len(labels):.2f}%  flips {flips}  p={rows[-1]['mcnemar_p']:.3f}", flush=True)
    ACC_OUT.write_text(json.dumps({"widths": {"TF": TF, "EF": EF, "N": N}, "max_length": N, "results": rows},
                                  indent=2) + "\n", encoding="utf-8")
    print(f"wrote {ACC_OUT}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    names = sys.argv[2:] or NAMES
    if cmd == "verify":
        sys.exit(1 if verify(names) else 0)
    if cmd == "implement":
        implement_all(names + (["maxtap"] if not sys.argv[2:] else []))
    else:
        accuracy()
