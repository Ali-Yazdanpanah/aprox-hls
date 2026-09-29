"""8- and 16-lane softmax units, verified bit-exact and routed like softmax_hw_variants.

  rowpar_{kind}{L}  L lanes on the same row: L exp units, a pipelined L-input adder
                    tree into one accumulator, one row setup, L normalizers
                      kind = log  exact exp ROM, log domain with 16-entry tables
                             dfr  exact exp ROM, deferred divide (1/S scales d=26 P.V outputs)
                             b2   base-2 exp 16-entry table + shift, shift + reciprocal table
  repl_b2{L}        L independent single-lane b2 units, each with its own sum accumulator
                    (checks the "L x one lane" projection)
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import softmax_hw_new_methods as new  # noqa: E402
import softmax_hw_variants as base  # noqa: E402

ROOT = base.ROOT
OUT = ROOT / "docs/measurements/softmax-hw-lanes--xc7a200t.json"
A4, R4, L4, ROM = base.atab(4), base.rtab(4), base.ltab(4), base.EXP_ROM
N_ROW, D_HEAD = 64, 26
KINDS = {"log": ("rom", "log"), "dfr": ("rom", "dfr"), "b2": ("lut", "slut")}
BW = {"log": 12, "dfr": 31, "slut": 17}   # pass-B input width per lane
PW = {"log": 17, "dfr": 32, "slut": 17}   # output width per lane


def exp_code(kind: str, t: int) -> int:
    return ROM[t] if kind == "rom" else A4[(t & 255) >> 4] >> (t >> 8)


def norm_code(kind: str, s: int, x: int) -> int:
    msb, f16 = new.lod(s)
    if kind == "slut":
        return (x * R4[f16 >> 12]) >> msb
    if kind == "dfr":
        return (x * ((1 << 39) // s)) >> 23
    y = max(x + msb * 256 - 4096 + L4[f16 >> 12], 0)
    yn, yf = y >> 8, y & 255
    return 0 if yn > 16 else A4[yf >> 4] >> yn


def rowpar_rtl(lanes: int, exp: str, nk: str) -> tuple[str, dict[str, int]]:
    levels = (lanes - 1).bit_length()
    bw, pw = BW[nk], PW[nk]
    if exp == "rom":
        exp_blk = ("  always_comb for (int i = 0; i < %d; i++) begin\n" % lanes
                   + base._case("ta_r[i]", "aq[i]", ROM, 17, 12)
                   + f"\n  end\n  always_ff @(posedge clk) for (int i = 0; i < {lanes}; i++) ea_v[i] <= aq[i];\n")
    else:
        exp_blk = ("  logic [3:0] aj [0:%d];\n  always_comb for (int i = 0; i < %d; i++) begin\n"
                   "    aj[i] = ta_r[i][7:4];\n" % (lanes - 1, lanes)
                   + base._case("aj[i]", "aq[i]", A4, 17, 4)
                   + f"\n  end\n  always_ff @(posedge clk) for (int i = 0; i < {lanes}; i++) "
                   "ea_v[i] <= aq[i] >> ta_r[i][11:8];\n")
    tree, width = [], 17
    for lvl in range(levels):
        count, width = lanes >> (lvl + 1), width + 1
        src = "ea_v" if lvl == 0 else f"t{lvl - 1}"
        tree.append(f"  logic [{width - 1}:0] t{lvl} [0:{count - 1}];\n"
                    f"  always_ff @(posedge clk) for (int i = 0; i < {count}; i++) "
                    f"t{lvl}[i] <= {src}[2*i] + {src}[2*i+1];\n")
    lod = ("  logic [4:0] msb;\n  always_comb begin msb = 5'd15; for (int i = 15; i < 23; i++) "
           "if (s_r[i]) msb = i; end\n  wire [38:0] sh = {s_r, 16'b0} >> msb;\n  wire [3:0] fj = sh[15:12];\n")
    if nk == "slut":
        setup = (lod + "  logic [16:0] rtq, rt; logic [4:0] kk;\n  always_comb begin\n"
                 + base._case("fj", "rtq", R4, 17, 4)
                 + "\n  end\n  always_ff @(posedge clk) begin if (g1) begin rt <= rtq; kk <= msb; end\n"
                 "    if (f1) s_ready <= 1'b0; else if (g1) s_ready <= 1'b1; end\n")
        lat_s = 2
        norm = (f"  logic [16:0] rtr; logic [4:0] kr; logic [33:0] p1 [0:{lanes-1}]; logic [33:0] p2 [0:{lanes-1}];\n"
                "  always_ff @(posedge clk) begin rtr <= rt; kr <= kk;\n"
                f"    for (int i = 0; i < {lanes}; i++) begin p1[i] <= xb_r[i] * rtr; p2[i] <= p1[i]; "
                "pb[i*17 +: 17] <= p2[i] >> kr; end end\n")
        lat_b = 4
    elif nk == "log":
        setup = (lod + "  logic [8:0] lgq; logic signed [13:0] bias;\n  always_comb begin\n"
                 + base._case("fj", "lgq", L4, 9, 4)
                 + "\n  end\n  always_ff @(posedge clk) begin\n"
                 "    if (g1) bias <= $signed({1'b0, msb, 8'b0}) - 14'sd4096 + $signed({5'b0, lgq});\n"
                 "    if (f1) s_ready <= 1'b0; else if (g1) s_ready <= 1'b1; end\n")
        lat_s = 2
        norm = (f"  logic [12:0] y3 [0:{lanes-1}]; logic [3:0] yj [0:{lanes-1}]; logic [16:0] oq [0:{lanes-1}];\n"
                f"  logic signed [14:0] ys [0:{lanes-1}];\n"
                f"  always_comb for (int i = 0; i < {lanes}; i++) ys[i] = $signed({{3'b0, xb_r[i]}}) + bias;\n"
                f"  always_ff @(posedge clk) for (int i = 0; i < {lanes}; i++) "
                "y3[i] <= (ys[i] < 0) ? 13'd0 : ys[i][12:0];\n"
                f"  always_comb for (int i = 0; i < {lanes}; i++) begin\n    yj[i] = y3[i][7:4];\n"
                + base._case("yj[i]", "oq[i]", A4, 17, 4)
                + f"\n  end\n  always_ff @(posedge clk) for (int i = 0; i < {lanes}; i++) "
                "pb[i*17 +: 17] <= (y3[i][12:8] > 5'd16) ? 17'd0 : (oq[i] >> y3[i][12:8]);\n")
        lat_b = 3
    else:
        setup = ("  logic [24:0] rem; logic [23:0] q; logic [4:0] cnt; logic busy;\n"
                 "  always_ff @(posedge clk) begin\n"
                 "    if (f1) s_ready <= 1'b0;\n"
                 "    if (g1) begin rem <= 25'd32768; q <= 24'd0; cnt <= 5'd23; busy <= 1'b1; end\n"
                 "    else if (busy) begin\n"
                 "      if ({rem[23:0], 1'b0} >= {2'b0, s_r}) begin rem <= {rem[23:0], 1'b0} - {2'b0, s_r}; "
                 "q <= {q[22:0], 1'b1}; end\n"
                 "      else begin rem <= {rem[23:0], 1'b0}; q <= {q[22:0], 1'b0}; end\n"
                 "      if (cnt == 5'd0) begin busy <= 1'b0; s_ready <= 1'b1; end\n"
                 "      cnt <= cnt - 5'd1;\n    end\n  end\n")
        lat_s = 1 + 24
        norm = (f"  logic [23:0] rr; logic signed [55:0] p1 [0:{lanes-1}]; logic signed [55:0] p2 [0:{lanes-1}];\n"
                "  always_ff @(posedge clk) begin rr <= q;\n"
                f"    for (int i = 0; i < {lanes}; i++) begin p1[i] <= $signed(xb_r[i]) * $signed({{1'b0, rr}}); "
                "p2[i] <= p1[i]; pb[i*32 +: 32] <= p2[i] >>> 23; end end\n")
        lat_b = 4
    sv = f"""// Generated by scripts/softmax_hw_lanes.py -- rowpar {exp}/{nk} x{lanes}
module softmax_rowpar (
  input  logic                   clk,
  input  logic [{lanes*12-1}:0]  ta,
  input  logic                   a_valid,
  input  logic                   a_first,
  input  logic                   a_last,
  output logic [{lanes*17-1}:0]  ea,
  output logic                   s_ready,
  input  logic [{lanes*bw-1}:0]  xb,
  output logic [{lanes*pw-1}:0]  pb
);
  logic [11:0] ta_r [0:{lanes-1}];
  logic [{bw-1}:0] xb_r [0:{lanes-1}];
  logic v1, f1, l1;
  always_ff @(posedge clk) begin
    for (int i = 0; i < {lanes}; i++) begin ta_r[i] <= ta[i*12 +: 12]; xb_r[i] <= xb[i*{bw} +: {bw}]; end
    v1 <= a_valid; f1 <= a_first & a_valid; l1 <= a_last & a_valid;
  end
  logic [16:0] aq [0:{lanes-1}];
  logic [16:0] ea_v [0:{lanes-1}];
{exp_blk}  always_comb for (int i = 0; i < {lanes}; i++) ea[i*17 +: 17] = ea_v[i];
  logic v2, f2, l2;
  always_ff @(posedge clk) begin v2 <= v1; f2 <= f1; l2 <= l1; end
{"".join(tree)}  logic vq [0:{levels}]; logic fq [0:{levels}]; logic lq [0:{levels}];
  always_comb begin vq[0] = v2; fq[0] = f2; lq[0] = l2; end
  always_ff @(posedge clk) for (int k = 1; k <= {levels}; k++) begin vq[k] <= vq[k-1]; fq[k] <= fq[k-1]; lq[k] <= lq[k-1]; end
  logic [22:0] ssum; logic sdone;
  always_ff @(posedge clk) begin
    if (vq[{levels}]) ssum <= fq[{levels}] ? {{{23 - width}'b0, t{levels - 1}[0]}} : ssum + {{{23 - width}'b0, t{levels - 1}[0]}};
    sdone <= lq[{levels}] & vq[{levels}];
  end
  logic [22:0] s_r; logic g1;
  always_ff @(posedge clk) begin if (sdone) s_r <= ssum; g1 <= sdone; end
{setup}{norm}endmodule
"""
    return sv, {"exp": 2, "tree": levels, "setup": lat_s, "norm": lat_b}


def repl_rtl(lanes: int) -> str:
    unit, _ = base.rtl(base.BY_NAME["b2exp_lut4+shift_lut4"])
    unit = unit.replace("module softmax_unit", "module softmax_lane")
    return f"""{unit}
{new.rtl("sumacc")[0]}
// Generated by scripts/softmax_hw_lanes.py -- repl_b2 x{lanes}
module softmax_repl (
  input  logic                  clk,
  input  logic [{lanes*12-1}:0] ta,
  input  logic [{lanes-1}:0]    a_first,
  input  logic [{lanes-1}:0]    a_valid,
  input  logic [{lanes-1}:0]    s_load,
  output logic [{lanes-1}:0]    s_ready,
  output logic [{lanes*17-1}:0] ea,
  input  logic [{lanes*17-1}:0] eb,
  output logic [{lanes*17-1}:0] pb
);
  genvar i;
  generate for (i = 0; i < {lanes}; i++) begin : lane
    wire [22:0] s;
    logic f1, f2, v1, v2;
    always_ff @(posedge clk) begin f1 <= a_first[i]; f2 <= f1; v1 <= a_valid[i]; v2 <= v1; end
    sumacc acc (.clk(clk), .e(v2 ? ea[i*17 +: 17] : 17'd0), .first(f2), .s(s));
    softmax_lane u (.clk(clk), .ta(ta[i*12 +: 12]), .ea(ea[i*17 +: 17]), .s(s), .s_load(s_load[i]),
                    .s_ready(s_ready[i]), .eb(eb[i*17 +: 17]), .tb(12'd0), .pb(pb[i*17 +: 17]));
  end endgenerate
endmodule
"""


def pack(values, width):
    return sum((v & ((1 << width) - 1)) << (width * i) for i, v in enumerate(values))


def rowpar_tb(lanes, exp, nk, lat, rng) -> str:
    rows = [[0] * N_ROW, [4095] * (N_ROW - 1) + [0]]
    for _ in range(30):
        spread = rng.choice([64, 512, 2048, 4095])
        ts = [rng.randint(0, spread) for _ in range(N_ROW)]
        ts[rng.randrange(N_ROW)] = 0
        rows.append(ts)
    bw, pw, w = BW[nk], PW[nk], lanes * PW[nk]
    body = []
    for ts in rows:
        es = [exp_code(exp, t) for t in ts]
        s = sum(es)
        for c in range(N_ROW // lanes):
            ch = ts[c * lanes:(c + 1) * lanes]
            body.append(f"    ta = {lanes*12}'h{pack(ch, 12):x}; a_valid = 1; a_first = {int(c == 0)}; "
                        f"a_last = {int(c == N_ROW // lanes - 1)}; e_valid = 1; "
                        f"e_want = {lanes*17}'h{pack([exp_code(exp, t) for t in ch], 17):x}; @(negedge clk);\n")
        body.append("    a_valid = 0; a_first = 0; a_last = 0; e_valid = 0; repeat (6) @(negedge clk);\n"
                    "    while (!s_ready) @(negedge clk);\n")
        if nk == "dfr":
            xs = [rng.randint(-(1 << 30), (1 << 30) - 1) for _ in range(D_HEAD)] + [-(1 << 30), (1 << 30) - 1]
        else:
            xs = ts if nk == "log" else es
        xs = xs + [0] * (-len(xs) % lanes)
        for c in range(len(xs) // lanes):
            ch = xs[c * lanes:(c + 1) * lanes]
            want = [norm_code(nk, s, x) for x in ch]
            body.append(f"    xb = {lanes*bw}'h{pack(ch, bw):x}; in_valid = 1; in_want = {w}'h{pack(want, pw):x}; "
                        "@(negedge clk);\n")
        body.append("    in_valid = 0; repeat (10) @(negedge clk);\n")
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [{lanes*12-1}:0] ta = 0; logic a_valid = 0, a_first = 0, a_last = 0;
  logic [{lanes*17-1}:0] ea; logic [{lanes*bw-1}:0] xb = 0; logic [{w-1}:0] pb; logic s_ready;
  softmax_rowpar dut(.*);
  integer errs = 0, checked = 0;
  logic in_valid = 0, e_valid = 0; logic [{w-1}:0] in_want = 0; logic [{lanes*17-1}:0] e_want = 0;
  logic vq [0:15]; logic [{w-1}:0] dq [0:15]; logic evq [0:15]; logic [{lanes*17-1}:0] edq [0:15];
  initial for (int k = 0; k < 16; k++) begin vq[k] = 0; evq[k] = 0; end
  always_ff @(posedge clk) begin
    for (int k = 15; k > 0; k--) begin vq[k] <= vq[k-1]; dq[k] <= dq[k-1]; evq[k] <= evq[k-1]; edq[k] <= edq[k-1]; end
    vq[0] <= in_valid; dq[0] <= in_want; evq[0] <= e_valid; edq[0] <= e_want;
  end
  always @(negedge clk) begin
    if (evq[{lat['exp']-1}]) begin checked++; if (ea !== edq[{lat['exp']-1}]) begin errs++; if (errs < 5) $display("EXP MISMATCH"); end end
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


def repl_tb(lanes, rng) -> str:
    rows = []
    for _ in range(lanes):
        ts = [rng.randint(0, rng.choice([64, 512, 4095])) for _ in range(N_ROW)]
        ts[rng.randrange(N_ROW)] = 0
        rows.append(ts)
    sums = [sum(exp_code("lut", t) for t in r) for r in rows]
    body = []
    for j in range(N_ROW):
        body.append(f"    ta = {lanes*12}'h{pack([r[j] for r in rows], 12):x}; "
                    f"a_first = {{{lanes}{{1'b{int(j == 0)}}}}}; a_valid = {{{lanes}{{1'b1}}}}; @(negedge clk);\n")
    body.append(f"    a_first = 0; a_valid = 0; repeat (4) @(negedge clk); s_load = {{{lanes}{{1'b1}}}}; @(negedge clk); s_load = 0;\n"
                f"    repeat (2) @(negedge clk); while (s_ready != {{{lanes}{{1'b1}}}}) @(negedge clk);\n")
    for j in range(N_ROW):
        es = [exp_code("lut", r[j]) for r in rows]
        want = [norm_code("slut", sums[i], e) for i, e in enumerate(es)]
        body.append(f"    eb = {lanes*17}'h{pack(es, 17):x}; in_valid = 1; in_want = {lanes*17}'h{pack(want, 17):x}; "
                    "@(negedge clk);\n")
    body.append("    in_valid = 0;\n")
    w = lanes * 17
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [{lanes*12-1}:0] ta = 0; logic [{lanes-1}:0] a_first = 0, a_valid = 0, s_load = 0, s_ready;
  logic [{w-1}:0] ea, eb = 0, pb;
  softmax_repl dut(.*);
  integer errs = 0, checked = 0;
  logic in_valid = 0; logic [{w-1}:0] in_want = 0;
  logic vq [0:15]; logic [{w-1}:0] dq [0:15];
  initial for (int k = 0; k < 16; k++) vq[k] = 0;
  always_ff @(posedge clk) begin
    for (int k = 15; k > 0; k--) begin vq[k] <= vq[k-1]; dq[k] <= dq[k-1]; end
    vq[0] <= in_valid; dq[0] <= in_want;
  end
  always @(negedge clk) if (vq[3]) begin checked++; if (pb !== dq[3]) begin errs++; if (errs < 5) $display("MISMATCH %h %h", pb, dq[3]); end end
  initial begin
    @(negedge clk);
{"".join(body)}    repeat (20) @(negedge clk);
    $display("CHECKED %0d ERRORS %0d", checked, errs);
    $finish;
  end
endmodule
"""


DESIGNS = [f"rowpar_{k}{l}" for k in ("log", "dfr", "b2") for l in (8, 16)] + ["repl_b28", "repl_b216"]


def build(name: str):
    if name.startswith("rowpar_"):
        kind, lanes = name[7:-2] if name.endswith("16") else name[7:-1], int(name[-2:] if name.endswith("16") else name[-1])
        exp, nk = KINDS[kind]
        sv, lat = rowpar_rtl(lanes, exp, nk)
        return sv, "softmax_rowpar", lat, lanes, exp, nk
    lanes = 16 if name.endswith("16") else 8
    return repl_rtl(lanes), "softmax_repl", {"exp": 2, "setup": 2, "norm": 4}, lanes, "lut", "slut"


def verify(names) -> int:
    rng = random.Random(3)
    fails = 0
    for name in names:
        sv, _, lat, lanes, exp, nk = build(name)
        tb = rowpar_tb(lanes, exp, nk, lat, rng) if name.startswith("rowpar") else repl_tb(lanes, rng)
        d = base.BUILD / "lanes" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
        (d / "tb.sv").write_text(tb, encoding="utf-8", newline="")
        cmd = f"cd {base.to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
        p = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        text = (p.stdout + p.stderr).strip()
        last = [l for l in text.splitlines() if l.startswith("CHECKED")]
        ok = bool(last) and last[-1].endswith("ERRORS 0") and not last[-1].startswith("CHECKED 0 ")
        fails += not ok
        print(f"{name:14s} {'PASS' if ok else 'FAIL'}  {last[-1] if last else text[-800:]}  lat={lat}", flush=True)
    return fails


def implement_all(names) -> None:
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import implement

    def run(name: str):
        sv, top, lat, lanes, exp, nk = build(name)
        r = implement(sv, top, base.BUILD / "vivado-lanes" / name, part=base.PART, target_ns=2.5,
                      clocked=True, out_of_context=True)
        per = r.achieved_ns
        if name.startswith("rowpar"):
            chunks = N_ROW // lanes
            tail = -(-D_HEAD // lanes) if nk == "dfr" else chunks
            cycles = (lat["exp"] + chunks + lat["tree"] + 1) + 1 + lat["setup"] + (tail + lat["norm"])
        else:
            cycles = (lat["exp"] + N_ROW + 1) + lat["setup"] + (N_ROW + lat["norm"])
        row = {"design": name, "lanes": lanes, "luts": r.luts, "lut_memory": r.lut_memory,
               "flip_flops": r.flip_flops, "dsps": r.dsps, "bram": r.bram, "wns_ns": r.wns_ns,
               "achieved_ns": per, "fmax_mhz": r.fmax_mhz, "latency": lat, "row64_cycles": cycles,
               "row64_ns": cycles * per,
               "pct": {k: 100.0 * getattr(r, k) / cap for k, cap in base.DEVICE.items()}}
        print(f"{name:14s} LUT {r.luts:5d} FF {r.flip_flops:5d} DSP {r.dsps:3d} BRAM {r.bram:4.1f} "
              f"F_max {r.fmax_mhz:6.1f}  row64 {cycles} cyc {cycles * per:.0f} ns", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, names))
    OUT.write_text(json.dumps({
        "description": "8/16-lane softmax. rowpar: lanes share a row (adder tree, one setup, L normalizers); "
        "repl: independent single-lane units each with a sum accumulator. Vivado 2019.1 OOC, 2.5 ns target. "
        "row64 = exp pass + tree + accumulate + setup + normalize pass (deferred: 26 outputs) for one "
        "64-element row, max supplied by the QK^T producer.",
        "part": base.PART, "results": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    names = sys.argv[2:] or DESIGNS
    if cmd == "verify":
        sys.exit(1 if verify(names) else 0)
    implement_all(names)
