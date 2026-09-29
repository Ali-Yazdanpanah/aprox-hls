"""QKᵀ and P·V engines for integer TinyBERT attention: generate, verify, place and route.

Both engines are organised the same way at every lane count; only the per-MAC arithmetic changes.

  QKᵀ   one lane = one 26-wide dot product (head dim), q broadcast to all lanes, a different key row
        per lane; one score per lane per cycle (II = 1), adder tree registered per level
  P·V   one lane = one output row, output-stationary: 26 accumulators (one per V channel); each cycle
        the lane takes its probability p_ij and the broadcast value row v_j; a row of L keys takes
        L cycles, and the lane's 26 outputs are registered after its last key

Arithmetic methods (Q, K, V INT8 and P 8-bit unless noted; all exact integer arithmetic):
  qkdsp     one DSP48E1 per multiply
  qklut     LUT multipliers (DSP use disabled)
  qkpack    two multiplies per DSP48E1 sharing the q operand (two lanes: k_b * 2**17 + k_a), products
            unpacked with a borrow fix; lanes in pairs
  qkbs      bit-serial over the bits of q: 8 cycles per score, each cycle adds the k's selected by one
            bit plane (no multipliers)
  qklut6    6-bit Q and K, LUT multipliers
  pvdsp     one DSP per multiply, P as a 9-bit code (P * 256, 1.0 representable)
  pvlut     LUT multipliers
  pvpack    two multiplies per DSP sharing p (two V channels: v_b * 2**17 + v_a)
  pvlog     4-bit log2 P (code c, P = 2**-c): the product is v << (15 - c), no multiplier
  pvdsp12   12-bit P (13-bit code), DSP
  pvlog is exact for its format; each design's accuracy is that of its operand format.

  python scripts/attn_rtl.py verify [names...]      # iverilog against the integer model
  python scripts/attn_rtl.py implement [names...]   # Vivado 2019.1 OOC, 2.5 ns target
names: <method><lanes>, e.g. qkdsp8, pvlog16.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import softmax_hw_variants as base  # noqa: E402

ROOT = base.ROOT
HW_OUT = ROOT / "docs/measurements/attn-hw--xc7a200t.json"
BUILD = base.BUILD / "attn"
DH = 26
QK = ["qkdsp", "qklut", "qkpack", "qkbs", "qklut6"]
PV = ["pvdsp", "pvlut", "pvpack", "pvlog", "pvdsp12"]
METHODS = QK + PV
LANES = {m: ((2, 8, 16) if m == "qkpack" else (1, 8, 16)) for m in METHODS}


def parse(name):
    m = next(k for k in sorted(METHODS, key=len, reverse=True) if name.startswith(k) and name[len(k):].isdigit())
    return m, int(name[len(m):])


def qk_bits(m):
    return 6 if m == "qklut6" else 8


def p_bits(m):
    """(code width, fraction bits of the product term) for the P·V methods."""
    return {"pvdsp": (9, 8), "pvlut": (9, 8), "pvpack": (9, 8), "pvlog": (4, 15), "pvdsp12": (13, 12)}[m]


AW = 28   # P·V accumulator width (covers Σ p ≤ 1.5 with 15 fraction bits and |v| ≤ 128, L ≤ 128)


def tree(prefix, n, w, src, lat_name="lt"):
    """Registered adder tree over src[0..n-1] (signed, width w growing by one per level). Returns (sv, levels, out)."""
    out, level, cur, cw = [], 0, src, w
    while n > 1:
        m = (n + 1) // 2
        cw += 1
        nm = f"{prefix}{level}"
        out.append(f"  logic signed [{cw - 1}:0] {nm} [0:{m - 1}];\n"
                   f"  always_ff @(posedge clk) for (int i = 0; i < {m}; i++) "
                   f"{nm}[i] <= (2*i+1 < {n}) ? {cw}'({cur}[2*i]) + {cw}'({cur}[2*i+1]) : {cw}'({cur}[2*i]);\n")
        cur, n, level = nm, m, level + 1
    return "".join(out), level, f"{cur}[0]", cw


def rtl(name):
    m, lanes = parse(name)
    if m in QK:
        return rtl_qk(m, lanes)
    return rtl_pv(m, lanes)


def rtl_qk(m, lanes):
    b = qk_bits(m)
    pw = 2 * b
    attr = '(* use_dsp = "no" *) ' if m in ("qklut", "qklut6", "qkbs") else ''
    if m == "qkbs":
        # bit-serial over q: 8 cycles per score. Cycle t adds sum_d (q_d[t] ? k_d : 0) << t (bit 7 negative)
        ts, lv, tout, tw = tree("t", DH, b, "sel")
        lane = f"""{attr}module qk_lane (
  input  logic clk, input logic [2:0] bit_i, input logic first_i,
  input  logic [{DH}-1:0] qb,
  input  logic signed [{b - 1}:0] k [0:{DH - 1}],
  output logic signed [{2 * b + 4}:0] s
);
  logic signed [{b - 1}:0] sel [0:{DH - 1}];
  always_ff @(posedge clk) for (int d = 0; d < {DH}; d++) sel[d] <= qb[d] ? k[d] : '0;
  logic [2:0] bq [0:{lv}]; logic fq [0:{lv}];
  always_ff @(posedge clk) begin bq[0] <= bit_i; fq[0] <= first_i; for (int i = 1; i <= {lv}; i++) begin bq[i] <= bq[i-1]; fq[i] <= fq[i-1]; end end
{ts}  logic signed [{2 * b + 4}:0] term;
  always_comb term = (bq[{lv}] == 3'd{b - 1}) ? -({2 * b + 5}'({tout}) <<< {b - 1}) : ({2 * b + 5}'({tout}) <<< bq[{lv}]);
  always_ff @(posedge clk) s <= fq[{lv}] ? term : s + term;
endmodule
"""
        top = f"""module qk_unit (
  input  logic clk,
  input  logic [{DH * b - 1}:0] q,
  input  logic [{lanes * DH * b - 1}:0] k,
  input  logic valid,
  output logic [{lanes * (2 * b + 5) - 1}:0] s,
  output logic s_valid
);
  // a (q, k) pair is held for {b} cycles; bit counter and first flag run with it
  logic [{DH * b - 1}:0] qr; logic [{lanes * DH * b - 1}:0] kr; logic [2:0] bc = 0; logic busy = 0, fst;
  always_ff @(posedge clk) begin
    if (valid && (!busy || bc == 3'd{b - 1})) begin qr <= q; kr <= k; busy <= 1; bc <= 0; fst <= 1; end
    else if (busy) begin bc <= bc + 1; fst <= 0; if (bc == 3'd{b - 1}) busy <= 0; end
  end
  logic [{DH}-1:0] qb; always_comb for (int d = 0; d < {DH}; d++) qb[d] = qr[d*{b} + bc];
  genvar i;
  generate for (i = 0; i < {lanes}; i++) begin : g
    logic signed [{b - 1}:0] kk [0:{DH - 1}];
    for (genvar d = 0; d < {DH}; d++) begin : u assign kk[d] = kr[(i*{DH} + d)*{b} +: {b}]; end
    qk_lane l (.clk(clk), .bit_i(bc), .first_i(fst), .qb(qb), .k(kk), .s(s[i*{2 * b + 5} +: {2 * b + 5}]));
  end endgenerate
  // a score is complete {lv + 2} cycles after its last bit plane enters
  logic [{lv + 1}:0] lastq; always_ff @(posedge clk) lastq <= {{lastq[{lv}:0], busy && bc == 3'd{b - 1}}};
  assign s_valid = lastq[{lv + 1}];
endmodule
"""
        return lane + top, dict(ii=b, latency=b + lv + 2, sw=2 * b + 5)

    ts, lv, tout, tw = tree("t", DH, pw, "m2")
    if m == "qkpack":
        lane = f"""module qk_pair (
  input  logic clk,
  input  logic signed [7:0] q [0:{DH - 1}],
  input  logic signed [7:0] ka [0:{DH - 1}], input logic signed [7:0] kb [0:{DH - 1}],
  output logic signed [{tw - 1}:0] sa, output logic signed [{tw - 1}:0] sb
);
  // one DSP per d: (kb * 2**17 + ka) * q, products split with a borrow fix
  logic signed [24:0] ap [0:{DH - 1}]; logic signed [7:0] qr [0:{DH - 1}];
  (* use_dsp = "yes" *) logic signed [32:0] pr [0:{DH - 1}]; logic signed [32:0] pr2 [0:{DH - 1}];
  logic signed [15:0] m2a [0:{DH - 1}], m2b [0:{DH - 1}];
  always_ff @(posedge clk) for (int d = 0; d < {DH}; d++) begin
    ap[d] <= ($signed({{kb[d], 16'b0}})) + 25'(ka[d]); qr[d] <= q[d];
    pr[d] <= ap[d] * qr[d]; pr2[d] <= pr[d];
    m2a[d] <= 16'($signed(pr2[d][15:0])); m2b[d] <= 16'((pr2[d] >>> 16) + $signed(33'(pr2[d][15])));
  end
{tree("ta", DH, pw, "m2a")[0]}{tree("tb", DH, pw, "m2b")[0]}  assign sa = {tree("ta", DH, pw, "m2a")[2]}; assign sb = {tree("tb", DH, pw, "m2b")[2]};
endmodule
"""
        top = f"""module qk_unit (
  input  logic clk,
  input  logic [{DH * 8 - 1}:0] q,
  input  logic [{lanes * DH * 8 - 1}:0] k,
  input  logic valid,
  output logic [{lanes * tw - 1}:0] s,
  output logic s_valid
);
  logic signed [7:0] qv [0:{DH - 1}];
  always_ff @(posedge clk) for (int d = 0; d < {DH}; d++) qv[d] <= q[d*8 +: 8];
  genvar i;
  generate for (i = 0; i < {lanes // 2}; i++) begin : g
    logic signed [7:0] ka [0:{DH - 1}], kb [0:{DH - 1}];
    for (genvar d = 0; d < {DH}; d++) begin : u
      always_ff @(posedge clk) begin ka[d] <= k[((2*i)*{DH} + d)*8 +: 8]; kb[d] <= k[((2*i+1)*{DH} + d)*8 +: 8]; end
    end
    logic signed [{tw - 1}:0] sa, sb;
    qk_pair p (.clk(clk), .q(qv), .ka(ka), .kb(kb), .sa(sa), .sb(sb));
    assign s[(2*i)*{tw} +: {tw}] = sa; assign s[(2*i+1)*{tw} +: {tw}] = sb;
  end endgenerate
  logic [{lv + 4}:0] vq; always_ff @(posedge clk) vq <= {{vq[{lv + 3}:0], valid}};
  assign s_valid = vq[{lv + 4}];
endmodule
"""
        return lane + top, dict(ii=1, latency=lv + 5, sw=tw)

    lane = f"""{attr}module qk_lane (
  input  logic clk,
  input  logic signed [{b - 1}:0] q [0:{DH - 1}],
  input  logic signed [{b - 1}:0] k [0:{DH - 1}],
  output logic signed [{tw - 1}:0] s
);
  logic signed [{b - 1}:0] kr [0:{DH - 1}];
  {'' if attr else '(* use_dsp = "yes" *) '}logic signed [{pw - 1}:0] m1 [0:{DH - 1}]; logic signed [{pw - 1}:0] m2 [0:{DH - 1}];
  always_ff @(posedge clk) for (int d = 0; d < {DH}; d++) begin kr[d] <= k[d]; m1[d] <= q[d] * kr[d]; m2[d] <= m1[d]; end
{ts}  assign s = {tout};
endmodule
"""
    top = f"""module qk_unit (
  input  logic clk,
  input  logic [{DH * b - 1}:0] q,
  input  logic [{lanes * DH * b - 1}:0] k,
  input  logic valid,
  output logic [{lanes * tw - 1}:0] s,
  output logic s_valid
);
  logic signed [{b - 1}:0] qv [0:{DH - 1}], qv2 [0:{DH - 1}];
  always_ff @(posedge clk) for (int d = 0; d < {DH}; d++) begin qv[d] <= q[d*{b} +: {b}]; qv2[d] <= qv[d]; end
  genvar i;
  generate for (i = 0; i < {lanes}; i++) begin : g
    logic signed [{b - 1}:0] kk [0:{DH - 1}];
    for (genvar d = 0; d < {DH}; d++) begin : u always_ff @(posedge clk) kk[d] <= k[(i*{DH} + d)*{b} +: {b}]; end
    qk_lane l (.clk(clk), .q(qv2), .k(kk), .s(s[i*{tw} +: {tw}]));
  end endgenerate
  logic [{lv + 3}:0] vq; always_ff @(posedge clk) vq <= {{vq[{lv + 2}:0], valid}};
  assign s_valid = vq[{lv + 3}];
endmodule
"""
    return lane + top, dict(ii=1, latency=lv + 4, sw=tw)


def rtl_pv(m, lanes):
    cw, fb = p_bits(m)
    attr = '(* use_dsp = "no" *) ' if m in ("pvlut", "pvlog") else ''
    if m == "pvlog":
        prod = (f"  always_ff @(posedge clk) for (int d = 0; d < {DH}; d++) begin "
                f"m1[d] <= {AW}'(vr[d]) <<< (4'd15 - pr); m2[d] <= m1[d]; end\n")
    elif m == "pvpack":
        prod = (f"  logic signed [24:0] ap [0:{DH // 2 - 1}]; (* use_dsp = \"yes\" *) logic signed [34:0] pk [0:{DH // 2 - 1}]; logic signed [34:0] pk2 [0:{DH // 2 - 1}];\n"
                f"  logic [{cw - 1}:0] pr2;\n"
                "  always_ff @(posedge clk) begin\n"
                "    pr2 <= pr;\n"
                f"    for (int j = 0; j < {DH // 2}; j++) begin\n"
                "      ap[j] <= ($signed({vr[2*j+1], 16'b0})) + 25'(vr[2*j]);\n"
                f"      pk[j] <= ap[j] * $signed({{1'b0, pr2}}); pk2[j] <= pk[j];\n"
                f"      m2[2*j] <= {AW}'($signed(pk2[j][15:0])); m2[2*j+1] <= {AW}'((pk2[j] >>> 16) + $signed(35'(pk2[j][15])));\n"
                "    end\n  end\n")
    else:
        prod = (f"  always_ff @(posedge clk) for (int d = 0; d < {DH}; d++) begin "
                f"m1[d] <= $signed({{1'b0, pr}}) * vr[d]; m2[d] <= m1[d]; end\n")
    extra = 2 if m == "pvpack" else 0       # pvpack: pr2/ap and pk2 registers add two stages
    lane = f"""{attr}module pv_lane (
  input  logic clk,
  input  logic [{cw - 1}:0] p,
  input  logic signed [7:0] v [0:{DH - 1}],
  input  logic first, last,
  output logic [{DH * AW - 1}:0] o
);
  logic [{cw - 1}:0] pr; logic signed [7:0] vr [0:{DH - 1}];
  {'' if attr or m == 'pvpack' else '(* use_dsp = "yes" *) '}logic signed [{AW - 1}:0] m1 [0:{DH - 1}]; logic signed [{AW - 1}:0] m2 [0:{DH - 1}], acc [0:{DH - 1}];
  logic [{3 + extra}:0] fq, lq;
  always_ff @(posedge clk) begin pr <= p; for (int d = 0; d < {DH}; d++) vr[d] <= v[d]; end
{prod}  always_ff @(posedge clk) begin
    fq <= {{fq[{2 + extra}:0], first}}; lq <= {{lq[{2 + extra}:0], last}};
    for (int d = 0; d < {DH}; d++) begin
      acc[d] <= fq[{2 + extra}] ? m2[d] : acc[d] + m2[d];
      if (lq[{3 + extra}]) o[d*{AW} +: {AW}] <= acc[d];
    end
  end
endmodule
"""
    top = f"""module pv_unit (
  input  logic clk,
  input  logic [{lanes * cw - 1}:0] p,
  input  logic [{DH * 8 - 1}:0] v,
  input  logic valid, first, last,
  output logic [{lanes * DH * AW - 1}:0] o,
  output logic o_valid
);
  logic signed [7:0] vv [0:{DH - 1}]; logic f1, l1;
  always_ff @(posedge clk) begin for (int d = 0; d < {DH}; d++) vv[d] <= v[d*8 +: 8]; f1 <= valid & first; l1 <= valid & last; end
  genvar i;
  generate for (i = 0; i < {lanes}; i++) begin : g
    logic [{cw - 1}:0] pp; always_ff @(posedge clk) pp <= p[i*{cw} +: {cw}];
    pv_lane l (.clk(clk), .p(pp), .v(vv), .first(f1), .last(l1), .o(o[i*{DH * AW} +: {DH * AW}]));
  end endgenerate
  logic [{5 + extra}:0] lq; always_ff @(posedge clk) lq <= {{lq[{4 + extra}:0], valid & last}};
  assign o_valid = lq[{5 + extra}];
endmodule
"""
    return lane + top, dict(ii=1, latency=6 + extra, aw=AW)


# ---------------------------------------------------------------- verification

def model_qk(q, k):
    return sum(a * b for a, b in zip(q, k))


def model_pv(m, ps, vs):
    """ps: list of p codes over keys, vs: list of V rows. Returns the 26 accumulators."""
    cw, fb = p_bits(m)
    out = [0] * DH
    for p, v in zip(ps, vs):
        for d in range(DH):
            out[d] += (v[d] << (15 - p)) if m == "pvlog" else p * v[d]
    return out


def pack(vals, w):
    return sum((x & ((1 << w) - 1)) << (w * i) for i, x in enumerate(vals))


def testbench(name, rng):
    m, lanes = parse(name)
    _, info = rtl(name)
    lines = []
    if m in QK:
        b = qk_bits(m)
        lo, hi = -(1 << (b - 1)), (1 << (b - 1)) - 1
        sw = info["sw"]
        exp = []
        for t in range(60):
            ext = t % 6 == 0
            q = [rng.choice((lo, hi)) if ext else rng.randint(lo, hi) for _ in range(DH)]
            ks = [[rng.choice((lo, hi)) if ext else rng.randint(lo, hi) for _ in range(DH)] for _ in range(lanes)]
            if t % 6 == 3:
                q, ks = [lo] * DH, [[lo] * DH for _ in range(lanes)]
            exp.append(pack([model_qk(q, kk) for kk in ks], sw))
            flat = [x for kk in ks for x in kk]
            lines.append(f"    q = {DH * b}'h{pack(q, b):x}; k = {lanes * DH * b}'h{pack(flat, b):x}; valid = 1; "
                         f"@(negedge clk);" + (f" valid = 0; repeat ({info['ii'] - 1}) @(negedge clk);" if info["ii"] > 1 else "")
                         + "\n")
        chk = [f"      if (k2 == {i} && s !== {lanes * sw}'h{e:x}) begin errs++; $display(\"MISMATCH %0d %h\", k2, s); end\n"
               for i, e in enumerate(exp)]
        return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [{DH * b - 1}:0] q = 0; logic [{lanes * DH * b - 1}:0] k = 0; logic valid = 0;
  logic [{lanes * sw - 1}:0] s; logic s_valid;
  qk_unit dut(.*);
  integer errs = 0, k2 = 0;
  always @(negedge clk) if (s_valid) begin
{"".join(chk)}      k2++;
  end
  initial begin
    @(negedge clk);
{"".join(lines)}    valid = 0; repeat (40) @(negedge clk);
    $display("CHECKED %0d ERRORS %0d", k2 * {lanes}, errs); $finish;
  end
endmodule
"""
    cw, fb = p_bits(m)
    pmax = 15 if m == "pvlog" else (1 << fb)
    exp = []
    for row in range(12):
        L = rng.choice((1, 2, 5, 25, 64, 128))
        ps = [[rng.randint(0, pmax) for _ in range(L)] for _ in range(lanes)]
        if row == 3:
            ps = [[pmax if m != "pvlog" else 0] * L for _ in range(lanes)]
        vs = [[rng.randint(-128, 127) for _ in range(DH)] for _ in range(L)]
        if row == 3:
            vs = [[-128] * DH for _ in range(L)]
        exp.append(pack([x for lane in range(lanes) for x in model_pv(m, ps[lane], vs)], AW))
        for j in range(L):
            lines.append(f"    p = {lanes * cw}'h{pack([ps[l][j] for l in range(lanes)], cw):x}; v = {DH * 8}'h{pack(vs[j], 8):x}; "
                         f"valid = 1; first = {int(j == 0)}; last = {int(j == L - 1)}; @(negedge clk);\n")
    chk = [f"      if (k2 == {i} && o !== {lanes * DH * AW}'h{e:x}) begin errs++; $display(\"MISMATCH row %0d\", k2); end\n"
           for i, e in enumerate(exp)]
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [{lanes * cw - 1}:0] p = 0; logic [{DH * 8 - 1}:0] v = 0; logic valid = 0, first = 0, last = 0;
  logic [{lanes * DH * AW - 1}:0] o; logic o_valid;
  pv_unit dut(.*);
  integer errs = 0, k2 = 0;
  always @(negedge clk) if (o_valid) begin
{"".join(chk)}      k2++;
  end
  initial begin
    @(negedge clk);
{"".join(lines)}    valid = 0; first = 0; last = 0; repeat (40) @(negedge clk);
    $display("CHECKED %0d ERRORS %0d", k2 * {lanes * DH}, errs); $finish;
  end
endmodule
"""


def all_names():
    return [f"{m}{l}" for m in METHODS for l in LANES[m]]


def verify(names) -> int:
    rng = random.Random(5)
    fails = 0
    for name in names:
        d = BUILD / "sim" / name
        d.mkdir(parents=True, exist_ok=True)
        sv, info = rtl(name)
        (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
        (d / "tb.sv").write_text(testbench(name, rng), encoding="utf-8", newline="")
        cmd = f"cd {base.to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
        p = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        text = (p.stdout + p.stderr).strip()
        last = [l for l in text.splitlines() if l.startswith("CHECKED")]
        ok = bool(last) and last[-1].endswith("ERRORS 0") and not last[-1].startswith("CHECKED 0 ")
        fails += not ok
        print(f"{name:10s} {'PASS' if ok else 'FAIL'}  {last[-1] if last else text[-1500:]}  {info}", flush=True)
    return fails


def implement_all(names) -> None:
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import VivadoError, _parse_utilization, implement

    def run(name):
        d = BUILD / "vivado" / name
        cached = d / "result.json"
        if cached.exists():
            return json.loads(cached.read_text())
        m, lanes = parse(name)
        sv, info = rtl(name)
        top = "qk_unit" if m in QK else "pv_unit"
        done = (d / "slack.rpt").exists() and (d / "utilization.rpt").exists()
        for attempt in range(0 if done else 2):
            (d / "slack.rpt").unlink(missing_ok=True)
            try:
                implement(sv, top, d, part=base.PART, target_ns=2.5, clocked=True, out_of_context=True)
                break
            except VivadoError:
                if (d / "slack.rpt").exists():
                    break
                if attempt:
                    raise
        u = _parse_utilization((d / "utilization.rpt").read_text(errors="replace"))
        wns = float((d / "slack.rpt").read_text().split()[0])
        per = 2.5 - wns
        row = dict(design=name, method=m, lanes=lanes, luts=u.get("luts", 0), lut_memory=u.get("lut_memory", 0),
                   flip_flops=u.get("flip_flops", 0), dsps=u.get("dsps", u.get("dsp48", 0)), bram=u.get("bram", 0),
                   wns_ns=wns, achieved_ns=per, fmax_mhz=1000 / per, **info)
        row["pct"] = {k: 100.0 * row[k] / cap for k, cap in base.DEVICE.items()}
        print(f"{name:10s} LUT {row['luts']:6d} FF {row['flip_flops']:6d} DSP {row['dsps']:4d} BRAM {row['bram']:5} "
              f"F_max {row['fmax_mhz']:6.1f}", flush=True)
        cached.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, names))
    if HW_OUT.exists():
        rows = [r for r in json.loads(HW_OUT.read_text())["results"] if r["design"] not in names] + rows
    HW_OUT.write_text(json.dumps(dict(description="QKᵀ and P·V engines (scripts/attn_rtl.py), Vivado 2019.1 OOC, "
                                      "2.5 ns target.", part=base.PART, results=rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {HW_OUT}")


if __name__ == "__main__":
    cmd, names = sys.argv[1], sys.argv[2:] or all_names()
    if cmd == "verify":
        sys.exit(1 if verify(names) else 0)
    implement_all(names)
