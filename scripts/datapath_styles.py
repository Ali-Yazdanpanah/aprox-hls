"""Interconnect styles for a fixed-latency datapath, compared on identical work at growing bus widths.

The work: S = 4 integer stages applied to a stream of vectors of W lanes x 16 bit. Stage s, lane l:
    t = x + (x >>> (s + 1))            (17 bit, register)
    y = sat16(t + b[s][l])             (register)      b[s][l] = ((17 s + 5 l) mod 64) - 20
i.e. a fixed-latency elementwise unit (2 cycles), like the cheap integer units of the model datapath.

Styles (same function, same ports: in_valid/in_ready/in_data, out_valid/out_ready/out_data):
  static     registers between stages, a shifted valid bit; no handshake (in_ready = 1, out_ready ignored)
  fifo       a FIFO (depth 4) after every stage, credit flow control, full back-pressure
  pingpong   a 2 x 64-vector double buffer in front of the static stage chain: the input fills one bank while
             the chain streams the other (block decoupling; banks could be read in any order)
  shared     one memory of 64 vectors and ONE reconfigurable stage, run over the block S times
             (load, S read-modify-write passes, unload): the time-multiplexed / sequencer style

  python scripts/datapath_styles.py verify|route [--widths 8,32,128] [--styles static,fifo,pingpong,shared]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encoder_hybrid_rtl as EH  # noqa: E402
import softmax_hw_variants as base  # noqa: E402

ROOT = base.ROOT
BUILD = base.BUILD / "datapath-styles"
OUT = ROOT / "docs/measurements/datapath-styles--xc7a200t.json"
S, D, B = 4, 4, 64
STYLES = ["static", "fifo", "pingpong", "shared"]


def bconst(s, l):
    return ((17 * s + 5 * l) % 64) - 20


def model(x, W):
    y = list(x)
    for s in range(S):
        for l in range(W):
            t = y[l] + (y[l] >> (s + 1))
            y[l] = max(-32768, min(32767, t + bconst(s, l)))
    return y


def common(W):
    return f"""  function automatic logic signed [16:0] f1(input logic signed [15:0] x, input int k);
    return 17'(x) + 17'(x >>> k);
  endfunction
  function automatic logic signed [15:0] f2(input logic signed [16:0] t, input logic signed [7:0] b);
    logic signed [17:0] u; u = 18'(t) + 18'(b);
    return (u > 18'sd32767) ? 16'sd32767 : (u < -18'sd32768) ? -16'sd32768 : 16'(u);
  endfunction
"""


def bconst_sv(s, l):
    v = bconst(s, l)
    return f"-8'sd{-v}" if v < 0 else f"8'sd{v}"


def stage_regs(name, s, W, src, vsrc, en=None):
    """Two-register stage s on vector src; returns (sv, out vector name, out valid name)."""
    g = f"if ({en}) " if en else ""
    body = "".join(f"      {name}_t[{l}] <= f1({src}[{l}], {s + 1});\n" for l in range(W))
    body2 = "".join(f"      {name}_y[{l}] <= f2({name}_t[{l}], {bconst_sv(s, l)});\n" for l in range(W))
    sv = f"""  logic signed [16:0] {name}_t [0:{W - 1}]; logic signed [15:0] {name}_y [0:{W - 1}]; logic {name}_v1 = 1'b0, {name}_v2 = 1'b0;
  always_ff @(posedge clk) {g}begin
    {name}_v1 <= {vsrc}; {name}_v2 <= {name}_v1;
{body}{body2}  end
"""
    return sv, f"{name}_y", f"{name}_v2"


def unpack(name, bus, W):
    return f"  logic signed [15:0] {name} [0:{W - 1}];\n" + "".join(f"  assign {name}[{l}] = {bus}[{16 * l} +: 16];\n" for l in range(W))


def pack(bus, arr, W):
    return "".join(f"  assign {bus}[{16 * l} +: 16] = {arr}[{l}];\n" for l in range(W))


def ports(W):
    return (f"module dut(input logic clk, input logic in_valid, output logic in_ready, input logic [{16 * W - 1}:0] in_data,\n"
            f"           output logic out_valid, input logic out_ready, output logic [{16 * W - 1}:0] out_data);\n")


def rtl_static(W):
    sv = ports(W) + common(W) + unpack("x0", "in_data", W) + "  assign in_ready = 1'b1;\n"
    src, v = "x0", "in_valid"
    for s in range(S):
        st, src, v = stage_regs(f"s{s}", s, W, src, v)
        sv += st
    return sv + f"  assign out_valid = {v};\n" + pack("out_data", src, W) + "endmodule\n"


def rtl_fifo(W):
    """Credit-based elastic chain: FIFO -> stage -> FIFO -> ... -> FIFO; a stage pops only when the next FIFO
    has room for everything already in flight."""
    sv = ports(W) + common(W)
    n = 16 * W
    fifo = lambda i: f"""  logic [{n - 1}:0] f{i}_mem [0:{D - 1}]; logic [1:0] f{i}_wp = 0, f{i}_rp = 0; logic [2:0] f{i}_n = 0;
  logic f{i}_push, f{i}_pop; logic [{n - 1}:0] f{i}_din;
  always_ff @(posedge clk) begin
    if (f{i}_push) begin f{i}_mem[f{i}_wp] <= f{i}_din; f{i}_wp <= f{i}_wp + 2'd1; end
    if (f{i}_pop) f{i}_rp <= f{i}_rp + 2'd1;
    f{i}_n <= f{i}_n + 3'(f{i}_push) - 3'(f{i}_pop);
  end
  wire [{n - 1}:0] f{i}_dout = f{i}_mem[f{i}_rp];
"""
    for i in range(S + 1):
        sv += fifo(i)
    sv += f"  assign in_ready = (f0_n < 3'd{D}); assign f0_push = in_valid && in_ready; assign f0_din = in_data;\n"
    for s in range(S):
        sv += unpack(f"x{s}", f"f{s}_dout", W)
        st, y, v = stage_regs(f"s{s}", s, W, f"x{s}", f"f{s}_pop")
        sv += st
        sv += f"  wire [1:0] fl{s} = 2'(s{s}_v1) + 2'(s{s}_v2);\n"
        sv += f"  assign f{s}_pop = (f{s}_n != 3'd0) && (3'(f{s + 1}_n) + 3'(fl{s}) < 3'd{D});\n"
        sv += f"  assign f{s + 1}_push = {v};\n" + "".join(f"  assign f{s + 1}_din[{16 * l} +: 16] = {y}[{l}];\n" for l in range(W))
    sv += f"  assign out_valid = (f{S}_n != 3'd0); assign f{S}_pop = out_valid && out_ready; assign out_data = f{S}_dout;\n"
    return sv + "endmodule\n"


def rtl_pingpong(W):
    n = 16 * W
    sv = ports(W) + common(W)
    sv += f"""  (* ram_style = "block" *) logic [{n - 1}:0] bank [0:{2 * B - 1}];
  logic wb = 0, rb = 0; logic [5:0] wi = 0, ri = 0; logic full0 = 0, full1 = 0;
  wire wfull = wb ? full1 : full0; wire rfull = rb ? full1 : full0;
  assign in_ready = !wfull;
  wire acc = in_valid && in_ready; wire rd = rfull;
  logic [{n - 1}:0] rdata; logic rv = 1'b0;
  always_ff @(posedge clk) begin
    if (acc) bank[{{wb, wi}}] <= in_data;
    rdata <= bank[{{rb, ri}}]; rv <= rd;
    if (acc) begin wi <= wi + 6'd1; if (wi == 6'd{B - 1}) begin if (wb) full1 <= 1'b1; else full0 <= 1'b1; wb <= ~wb; end end
    if (rd) begin ri <= ri + 6'd1; if (ri == 6'd{B - 1}) begin if (rb) full1 <= 1'b0; else full0 <= 1'b0; rb <= ~rb; end end
  end
"""
    sv += unpack("x0", "rdata", W)
    src, v = "x0", "rv"
    for s in range(S):
        st, src, v = stage_regs(f"s{s}", s, W, src, v)
        sv += st
    return sv + f"  assign out_valid = {v};\n" + pack("out_data", src, W) + "endmodule\n"


def rtl_shared(W):
    """Load B vectors, S read-modify-write passes through ONE stage whose shift and offsets follow the pass,
    then unload. One block at a time; in_ready only while loading."""
    n = 16 * W
    sv = ports(W) + common(W)
    bsel = "".join(f"      bl[{l}] <= (pd == 2'd0) ? {bconst_sv(0, l)} : (pd == 2'd1) ? {bconst_sv(1, l)} : (pd == 2'd2) ? {bconst_sv(2, l)} : {bconst_sv(3, l)};\n" for l in range(W))
    sv += f"""  (* ram_style = "block" *) logic [{n - 1}:0] mem [0:{B - 1}];
  typedef enum logic [1:0] {{LOAD, RUN, UNLOAD}} st_t; st_t st = LOAD;
  logic [5:0] i = 0; logic [1:0] pass_ = 0; logic [5:0] wa1, wa2, wa3; logic v1 = 0, v2 = 0, v3 = 0;
  logic [{n - 1}:0] rdata; logic [1:0] pd = 0; logic [5:0] ua = 0; logic uv = 0;
  assign in_ready = (st == LOAD);
  wire ld = in_valid && in_ready; wire rdv = (st == RUN); wire un = (st == UNLOAD);
  logic signed [7:0] bl [0:{W - 1}];
  logic signed [16:0] t [0:{W - 1}]; logic signed [15:0] y [0:{W - 1}];
  always_ff @(posedge clk) begin
    rdata <= mem[i]; wa1 <= i; v1 <= rdv; pd <= pass_;
{bsel}    for (int l = 0; l < {W}; l++) t[l] <= f1($signed(rdata[16*l +: 16]), 4'(pd) + 4'd1);
    wa2 <= wa1; v2 <= v1;
    for (int l = 0; l < {W}; l++) y[l] <= f2(t[l], bl[l]);
    wa3 <= wa2; v3 <= v2;
    if (ld) mem[i] <= in_data;
    else if (v3) mem[wa3] <= {{{", ".join(f"y[{W - 1 - l}]" for l in range(W))}}};
    case (st)
      LOAD:   if (ld) begin i <= i + 6'd1; if (i == 6'd{B - 1}) begin st <= RUN; i <= 0; pass_ <= 0; end end
      RUN:    begin i <= i + 6'd1; if (i == 6'd{B - 1}) begin i <= 0; if (pass_ == 2'd{S - 1}) st <= UNLOAD; pass_ <= pass_ + 2'd1; end end
      UNLOAD: begin i <= i + 6'd1; if (i == 6'd{B - 1}) begin i <= 0; st <= LOAD; end end
    endcase
    uv <= un; ua <= i;
  end
  // unload reads mem[i] (registered); the last pass's writes complete 3 cycles after its last read, before
  // the first unload read reaches the same address
  assign out_valid = uv; assign out_data = rdata;
"""
    return sv + "endmodule\n"


RTL = {"static": rtl_static, "fifo": rtl_fifo, "pingpong": rtl_pingpong, "shared": rtl_shared}


def tb(style, W, n, stall):
    rng = random.Random(W * 7 + len(style))
    vecs = [[rng.randint(-32768, 32767) for _ in range(W)] for _ in range(n)]
    exp = [model(v, W) for v in vecs]
    hx = lambda v: f"{16 * W}'h" + "".join(f"{x & 0xFFFF:04x}" for x in reversed(v))  # noqa: E731
    ins = "\n".join(f"    in_vec[{i}] = {hx(v)};" for i, v in enumerate(vecs))
    outs = "\n".join(f"    exp_vec[{i}] = {hx(v)};" for i, v in enumerate(exp))
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic in_valid = 0, out_ready = 1; logic [{16 * W - 1}:0] in_data = 0; wire in_ready, out_valid; wire [{16 * W - 1}:0] out_data;
  dut d(.*);
  logic [{16 * W - 1}:0] in_vec [0:{n - 1}], exp_vec [0:{n - 1}];
  integer k = 0, errs = 0, sent = 0, first = -1, last = -1, cyc = 0, seed = 1;
  always @(posedge clk) begin
    cyc++;
    if (in_valid && in_ready) begin sent++; if (first < 0) first = cyc; end
    if (out_valid && out_ready) begin
      if (out_data !== exp_vec[k]) begin errs++; if (errs < 4) $display("MISMATCH %0d", k); end
      k++; last = cyc;
    end
  end
  always @(negedge clk) begin
    out_ready <= {"($urandom % 100) >= " + str(stall) if stall else "1'b1"};
    if (!in_valid || in_ready) begin
      if (sent + (in_valid && in_ready ? 0 : 0) < {n} && ($urandom % 100) >= 10) begin in_valid <= 1; in_data <= in_vec[sent]; end
      else in_valid <= 0;
    end
  end
  initial begin
{ins}
{outs}
    repeat ({n * 12 + 2000}) @(negedge clk);
    if (k == {n} && errs == 0) $display("PASS vectors=%0d cycles=%0d", k, last - first + 1); else $display("FAIL got=%0d of {n} errors=%0d", k, errs);
    $finish;
  end
endmodule
"""


def verify(styles, widths, n=640):
    res = load()
    for W in widths:
        for st in styles:
            for stall in ([0, 20] if st == "fifo" else [0]):
                d = BUILD / "sim" / f"{st}-W{W}-stall{stall}"
                d.mkdir(parents=True, exist_ok=True)
                out = EH.xsim_run(d, RTL[st](W), tb(st, W, n, stall))
                key = f"{st}-W{W}"
                res.setdefault(key, {})[f"sim_stall{stall}"] = out
                cyc = int(out.split("cycles=")[1])
                print(f"{st:9s} W={W:3d} stall {stall:2d}%: {out}  -> {n / cyc:.3f} vectors/cycle", flush=True)
                save(res)


def load():
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save(res):
    OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


def route(styles, widths):
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import _parse_utilization, implement
    res = load()

    def one(job):
        st, W = job
        d = BUILD / "vivado" / f"{st}-W{W}"
        d.mkdir(parents=True, exist_ok=True)
        sv = RTL[st](W)
        try:
            implement(sv, "dut", d, part=base.PART, target_ns=2.5, clocked=True, out_of_context=True)
        except Exception:
            if not (d / "slack.rpt").exists():
                raise
        u = _parse_utilization((d / "utilization.rpt").read_text(errors="replace"))
        wns = float((d / "slack.rpt").read_text().split()[0])
        return st, W, dict(luts=u.get("luts", 0), lut_memory=u.get("lut_memory", 0), flip_flops=u.get("flip_flops", 0),
                           bram=u.get("bram", 0), dsps=u.get("dsps", 0), wns_ns=wns, fmax_mhz=1000 / (2.5 - wns))
    jobs = [(st, W) for W in widths for st in styles]
    with ThreadPoolExecutor(max_workers=3) as ex:
        for st, W, r in ex.map(one, jobs):
            res.setdefault(f"{st}-W{W}", {})["routed"] = r
            print(f"{st:9s} W={W:3d}: LUT {r['luts']:6d} (mem {r['lut_memory']}) FF {r['flip_flops']:6d} BRAM {r['bram']} "
                  f"DSP {r['dsps']} F_max {r['fmax_mhz']:.1f} MHz", flush=True)
            save(res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "route"])
    ap.add_argument("--widths", default="8,32,128")
    ap.add_argument("--styles", default=",".join(STYLES))
    a = ap.parse_args()
    ws, ss = [int(v) for v in a.widths.split(",")], a.styles.split(",")
    verify(ss, ws) if a.cmd == "verify" else route(ss, ws)
