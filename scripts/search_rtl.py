"""LUT-LLM-style centroid search baselines: runtime-loaded codebook, one assignment per cycle, fully pipelined.

Matched against the compiled encoders (scripts/pool_encoder_rtl.py, maddness_rtl.py): one 2-D activation pair in,
the index of its nearest of 64 centroids (L-infinity, lowest index on ties) out, every cycle.

  i8         INT8 pair and centroids. 64 distance units (|dx|, |dy|, max) and a 6-level argmin tree, registered
             at every level.
  fp32dsp    FP32 pair and centroids, as LUT-LLM: 128 Xilinx floating-point subtractors (floating_point v7.1,
  fp32lut    maximum latency) on DSPs / on LUTs only. |d| is the result with the sign cleared; max and argmin
             compare the magnitudes as integers (exact for non-negative floats), so no FP comparators.

Codebook residency is double-buffered: the next position's codebook is written into a shadow bank, 8 centroids per
cycle (so 8 cycles per codebook, overlapped with the current position's tokens), and `swap` makes it active.

  verify     i8: iverilog against the Python model; fp32*: Vivado post-synthesis functional netlist (IP included)
             in xsim against numpy float32. Batches of 8-30 tokens per codebook, shadow loads overlapped.
  route      Vivado 2019.1 OOC, xc7a200t, 4 ns.

  uv run python scripts/search_rtl.py verify|route [i8 fp32dsp fp32lut]
"""

from __future__ import annotations

import json
import os
import random
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import softmax_hw_variants as base  # noqa: E402

ROOT = base.ROOT
BUILD = base.BUILD / "search"
OUT = ROOT / "docs/measurements/search-baselines--xc7a200t.json"
C, PER = 64, 8                      # centroids, centroids written per load cycle
VIVADO = Path(os.environ.get("LUTC_VIVADO", r"H:\Xilinx\Vivado\2019.1\bin\vivado.bat"))
XBIN = VIVADO.parent
DESIGNS = ["i8", "fp32dsp", "fp32lut"]


def width(name):
    return 8 if name == "i8" else 32


def rtl(name: str) -> str:
    w = width(name)
    mw = 8 if name == "i8" else 31            # distance magnitude width
    head = f"""module search (
  input  logic clk,
  input  logic in_valid,
  input  logic [{w - 1}:0] x, y,
  input  logic cb_we,
  input  logic [2:0] cb_addr,
  input  logic [{PER * 2 * w - 1}:0] cb_data,
  input  logic swap,
  output logic out_valid,
  output logic [5:0] idx
);
  logic [{2 * w - 1}:0] shadow [0:{C - 1}];
  logic [{2 * w - 1}:0] active [0:{C - 1}];
  always_ff @(posedge clk) begin
    if (cb_we) for (int k = 0; k < {PER}; k++) shadow[cb_addr * {PER} + k] <= cb_data[k*{2 * w} +: {2 * w}];
    if (swap) for (int c = 0; c < {C}; c++) active[c] <= shadow[c];
  end
  logic [{w - 1}:0] xr, yr; logic vr;
  always_ff @(posedge clk) begin xr <= x; yr <= y; vr <= in_valid; end
  logic [{mw - 1}:0] d [0:{C - 1}]; logic vd;
"""
    if name == "i8":
        dist = f"""  function automatic logic [7:0] absdiff(input logic [7:0] a, input logic [7:0] b);
    logic signed [8:0] t;
    t = $signed({{a[7], a}}) - $signed({{b[7], b}});
    return t[8] ? 8'(-t) : t[7:0];
  endfunction
  logic [7:0] ax [0:{C - 1}], ay [0:{C - 1}]; logic va;
  always_ff @(posedge clk) begin
    va <= vr; vd <= va;
    for (int c = 0; c < {C}; c++) begin
      ax[c] <= absdiff(xr, active[c][7:0]);
      ay[c] <= absdiff(yr, active[c][15:8]);
      d[c] <= (ax[c] > ay[c]) ? ax[c] : ay[c];
    end
  end
"""
    else:
        subs = "".join(
            f"  fsub ux{c} (.aclk(clk), .s_axis_a_tvalid(vr), .s_axis_a_tdata(xr), .s_axis_b_tvalid(vr), "
            f".s_axis_b_tdata(active[{c}][31:0]), .m_axis_result_tvalid(vx[{c}]), .m_axis_result_tdata(rx[{c}]));\n"
            f"  fsub uy{c} (.aclk(clk), .s_axis_a_tvalid(vr), .s_axis_a_tdata(yr), .s_axis_b_tvalid(vr), "
            f".s_axis_b_tdata(active[{c}][63:32]), .m_axis_result_tvalid(vy[{c}]), .m_axis_result_tdata(ry[{c}]));\n"
            for c in range(C))
        dist = f"""  logic [31:0] rx [0:{C - 1}], ry [0:{C - 1}]; logic [{C - 1}:0] vx, vy;
{subs}  always_ff @(posedge clk) begin
    vd <= vx[0];
    for (int c = 0; c < {C}; c++) d[c] <= (rx[c][30:0] > ry[c][30:0]) ? rx[c][30:0] : ry[c][30:0];
  end
"""
    tree, n, cur_d, cur_i, cur_v = [], C, "d", None, "vd"
    lv = 0
    while n > 1:
        m = n // 2
        nd, ni, nv = f"td{lv}", f"ti{lv}", f"tv{lv}"
        li = (f"{cur_i}[2*j]" if cur_i else "6'(2*j)")
        ri = (f"{cur_i}[2*j+1]" if cur_i else "6'(2*j+1)")
        tree.append(f"""  logic [{mw - 1}:0] {nd} [0:{m - 1}]; logic [5:0] {ni} [0:{m - 1}]; logic {nv};
  always_ff @(posedge clk) begin
    {nv} <= {cur_v};
    for (int j = 0; j < {m}; j++)
      if ({cur_d}[2*j+1] < {cur_d}[2*j]) begin {nd}[j] <= {cur_d}[2*j+1]; {ni}[j] <= {ri}; end
      else begin {nd}[j] <= {cur_d}[2*j]; {ni}[j] <= {li}; end
  end
""")
        cur_d, cur_i, cur_v, n, lv = nd, ni, nv, m, lv + 1
    tail = f"""  assign idx = {cur_i}[0];
  assign out_valid = {cur_v};
endmodule
"""
    return head + dist + "".join(tree) + tail


# ---------------------------------------------------------------- test vectors

def f2u(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def vectors(name, batches=40, seed=7):
    rng = random.Random(seed)
    w = width(name)
    out = []
    for b in range(batches):
        T = rng.randint(PER, 30)
        if name == "i8":
            cb = [(rng.randint(-128, 127), rng.randint(-128, 127)) for _ in range(C)]
            if b % 4 == 0:
                cb[rng.randrange(C)] = cb[rng.randrange(C)]        # duplicate centroids: tie rule
            xs = [(rng.choice((-128, 127, rng.randint(-128, 127))), rng.randint(-128, 127)) for _ in range(T)]
            cbx = np.array(cb, dtype=np.int64)
            exp = [int(np.argmin(np.maximum(abs(x - cbx[:, 0]), abs(y - cbx[:, 1])))) for x, y in xs]
            enc = lambda v: v & 255                                                     # noqa: E731
        else:
            if b % 2 == 0:      # grid values: exact differences and many ties
                g = lambda: rng.randint(-4096, 4096) / 64.0                             # noqa: E731
            else:               # general normal floats
                g = lambda: float(np.float32(rng.choice((-1, 1)) * 10 ** rng.uniform(-3, 2)))  # noqa: E731
            cb = [(g(), g()) for _ in range(C)]
            xs = [(g(), g()) for _ in range(T)]
            cbx = np.array(cb, dtype=np.float32)
            exp = []
            for x, y in xs:
                dx = np.abs(np.float32(x) - cbx[:, 0]).astype(np.float32)
                dy = np.abs(np.float32(y) - cbx[:, 1]).astype(np.float32)
                exp.append(int(np.argmin(np.maximum(dx, dy))))
            enc = f2u
        out.append(dict(cb=[(enc(a), enc(c)) for a, c in cb], xs=[(enc(a), enc(c)) for a, c in xs], exp=exp))
    return out, w


def testbench(name):
    vs, w = vectors(name)
    lines = []
    # batch 0's codebook first, then each batch's tokens with the next batch's codebook loaded underneath
    def cbword(cb, a):
        return sum(((cb[a * PER + k][1] << w) | cb[a * PER + k][0]) << (2 * w * k) for k in range(PER))
    for a in range(C // PER):
        lines.append(f"    cb_we = 1; cb_addr = {a}; cb_data = {PER * 2 * w}'h{cbword(vs[0]['cb'], a):x}; @(negedge clk);")
    lines.append("    cb_we = 0; swap = 1; @(negedge clk); swap = 0;")
    exp = []
    for b, v in enumerate(vs):
        nxt = vs[b + 1]["cb"] if b + 1 < len(vs) else None
        for i, (x, y) in enumerate(v["xs"]):
            ld = f" cb_we = 1; cb_addr = {i}; cb_data = {PER * 2 * w}'h{cbword(nxt, i):x};" if nxt and i < C // PER else " cb_we = 0;"
            lines.append(f"    in_valid = 1; x = {w}'h{x:x}; y = {w}'h{y:x};{ld} @(negedge clk);")
        lines.append("    in_valid = 0; cb_we = 0; swap = 1; @(negedge clk); swap = 0;")
        exp += v["exp"]
    chk = "\n".join(f"    exp[{i}] = 6'd{e};" for i, e in enumerate(exp))
    return f"""`timescale 1ns/1ps
module tb;
  reg clk = 0; always #5 clk = ~clk;
  reg in_valid = 0, cb_we = 0, swap = 0; reg [{w - 1}:0] x = 0, y = 0; reg [2:0] cb_addr = 0;
  reg [{PER * 2 * w - 1}:0] cb_data = 0; wire out_valid; wire [5:0] idx;
  search dut(.clk(clk), .in_valid(in_valid), .x(x), .y(y), .cb_we(cb_we), .cb_addr(cb_addr), .cb_data(cb_data),
             .swap(swap), .out_valid(out_valid), .idx(idx));
  reg [5:0] exp [0:{len(exp) - 1}]; integer k = 0, errs = 0;
  always @(posedge clk) if (out_valid === 1'b1) begin
    if (k < {len(exp)} && idx !== exp[k]) begin errs = errs + 1; if (errs < 5) $display("MISMATCH %0d got %0d want %0d", k, idx, exp[k]); end
    k = k + 1;
  end
  initial begin
{chk}
    repeat (20) @(negedge clk);   // past the 100 ns global set/reset of the gate-level netlist
{chr(10).join(lines)}
    repeat (60) @(negedge clk);
    $display("CHECKED %0d OF {len(exp)} ERRORS %0d", k, errs); $finish;
  end
endmodule
"""


# ---------------------------------------------------------------- Vivado flows (fp32 needs the FP IP)

def fp_tcl(name, d: Path, route: bool):
    usage = "Full_Usage" if name == "fp32dsp" else "No_Usage"
    p = lambda f: str((d / f).resolve()).replace("\\", "/")  # noqa: E731
    impl = f"""
create_clock -name clk -period 4.0 [get_ports clk]
set_input_delay 0 -clock clk [get_ports * -filter {{DIRECTION == IN && NAME != clk}}]
set_output_delay 0 -clock clk [get_ports * -filter {{DIRECTION == OUT}}]
opt_design
place_design
route_design
report_utilization -file {p('utilization.rpt')}
report_timing_summary -file {p('timing.rpt')}
set fh [open {p('slack.rpt')} w]; puts $fh [get_property SLACK [get_timing_paths -delay_type max]]; close $fh
""" if route else f"""
write_verilog -force -mode funcsim {p('funcsim.v')}
"""
    return f"""create_project -in_memory -part {base.PART}
set_property target_language Verilog [current_project]
file mkdir {p('ip')}
create_ip -name floating_point -vendor xilinx.com -library ip -version 7.1 -module_name fsub -dir {p('ip')}
set_property -dict [list CONFIG.Operation_Type {{Add_Subtract}} CONFIG.Add_Sub_Value {{Subtract}} \\
  CONFIG.A_Precision_Type {{Single}} CONFIG.C_Mult_Usage {{{usage}}} CONFIG.Flow_Control {{NonBlocking}} \\
  CONFIG.Maximum_Latency {{true}} CONFIG.Has_RESULT_TREADY {{false}}] [get_ips fsub]
set fh [open {p('ip_latency.txt')} w]; puts $fh [get_property CONFIG.C_Latency [get_ips fsub]]; close $fh
generate_target all [get_ips fsub]
synth_ip [get_ips fsub]
read_verilog -sv {p('design.sv')}
synth_design -top search -part {base.PART} -mode out_of_context
{impl}
exit
"""


def run_vivado(tcl: str, d: Path, tag: str, timeout=4 * 3600):
    (d / f"{tag}.tcl").write_text(tcl, encoding="utf-8")
    r = subprocess.run([str(VIVADO), "-mode", "batch", "-nolog", "-nojournal", "-source", str(d / f"{tag}.tcl")],
                       cwd=d, capture_output=True, text=True, timeout=timeout)
    (d / f"{tag}.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"vivado {tag} failed: {(r.stdout + r.stderr)[-3000:]}")


def xsim(d: Path, sources):
    glbl = XBIN.parent / "data/verilog/src/glbl.v"
    def x(tool, *a):
        r = subprocess.run([str(XBIN / f"{tool}.bat"), *a], cwd=d, capture_output=True, text=True, timeout=7200)
        if r.returncode:
            raise RuntimeError(f"{tool}: {(r.stdout + r.stderr)[-3000:]}")
        return r.stdout
    x("xvlog", "-sv", *sources, str(glbl))
    x("xelab", "-L", "unisims_ver", "-L", "secureip", "tb", "glbl", "-s", "tbsim", "--timescale", "1ns/1ps")
    return x("xsim", "tbsim", "-R")


def verify(name):
    d = BUILD / "sim" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "design.sv").write_text(rtl(name), encoding="utf-8", newline="")
    (d / "tb.sv").write_text(testbench(name), encoding="utf-8", newline="")
    if name == "i8":
        cmd = f"cd {base.to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
        p = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        text = p.stdout + p.stderr
    else:
        run_vivado(fp_tcl(name, d, route=False), d, "funcsim")
        text = xsim(d, ["funcsim.v", "tb.sv"])
    last = [l for l in text.splitlines() if l.startswith("CHECKED")]
    ok = bool(last) and last[-1].endswith("ERRORS 0") and last[-1].split()[1] == last[-1].split()[3]
    print(f"{name:8s} {'PASS' if ok else 'FAIL'}  {last[-1] if last else text[-1500:]}", flush=True)
    return ok, (last[-1] if last else text[-500:])


def route(name):
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import _parse_utilization, implement
    d = BUILD / "vivado" / name
    d.mkdir(parents=True, exist_ok=True)
    sv = rtl(name)
    (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
    if name == "i8":
        try:
            implement(sv, "search", d, part=base.PART, target_ns=4.0, clocked=True, out_of_context=True)
        except Exception:
            if not (d / "slack.rpt").exists():
                raise
    else:
        run_vivado(fp_tcl(name, d, route=True), d, "route")
    u = _parse_utilization((d / "utilization.rpt").read_text(errors="replace"))
    wns = float((d / "slack.rpt").read_text().split()[0])
    row = dict(design=name, luts=u.get("luts", 0), lut_memory=u.get("lut_memory", 0), flip_flops=u.get("flip_flops", 0),
               dsps=u.get("dsps", u.get("dsp48", 0)), bram=u.get("bram", 0), wns_ns=wns, fmax_mhz=1000 / (4.0 - wns),
               codebook_bits=C * 2 * width(name), load_cycles_per_codebook=C // PER)
    if (d / "ip_latency.txt").exists():
        row["fsub_latency"] = int((d / "ip_latency.txt").read_text().split()[0])
    print(f"{name:8s} LUT {row['luts']:6d} FF {row['flip_flops']:6d} DSP {row['dsps']:4d} BRAM {row['bram']} "
          f"F_max {row['fmax_mhz']:.1f} MHz", flush=True)
    return row


def main():
    cmd, names = sys.argv[1], sys.argv[2:] or DESIGNS
    res = json.loads(OUT.read_text()) if OUT.exists() else dict(part=base.PART, target_ns=4.0, designs={})
    for n in names:
        r = res["designs"].setdefault(n, {})
        if cmd == "verify":
            ok, line = verify(n)
            r["verify"] = line
        else:
            r.update(route(n))
        OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
