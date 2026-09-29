"""Four softmax methods from the 2020-2026 literature, in the softmax_hw_variants framework.

Same widths, same bit-exact-model -> RTL -> iverilog -> Vivado -> SST-2 flow as
``scripts/softmax_hw_variants.py``:

  deferred_recip   divide after P.V: one 1/S per row, then d=26 head outputs scaled
                   (SWAT DAC'24, FlashAttention-2, TeLLMe)
  deferred_slut4   same, with the shift + 16-entry reciprocal table
  online_loglut4   running max folded into the exp+sum pass; max kept as an integer
                   in log2 units so rescaling the sum is a shift (Softermax DAC'21,
                   ITA ISLPED'23, SOLE ICCAD'23); normalize = log_lut4
  log2p4           probabilities emitted as 4-bit -log2 codes so P.V is shift-add
                   (SOLE/E2Softmax, FQ-ViT IJCAI'22, RepQ-ViT ICCV'23)

"Max from the QK^T stream" (DFX MICRO'22) and "row overlap" (SSR FPGA'24, NPE FPGA'21)
change scheduling, not the unit; they are applied to every row as latency and
throughput columns, and the blocks they need are measured here as common blocks:
running-max tap, sum accumulator, 64-entry row buffer, and one P.V lane (multiply vs
shift) so the log2p4 saving outside the softmax unit is measured too.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import softmax_hw_variants as base  # noqa: E402

ROOT = base.ROOT
HW_OUT = ROOT / "docs/measurements/softmax-hw-new-methods--xc7a200t.json"
ACC_OUT = ROOT / "docs/measurements/softmax-hw-new-methods-accuracy--tinybert-sst2.json"
ONE, LOG2E, EXP_ROM = base.ONE, base.LOG2E, base.EXP_ROM
A4, R4, L4 = base.atab(4), base.rtab(4), base.ltab(4)
N_ROW, D_HEAD = 64, 26
NEW = ["deferred_recip", "deferred_slut4", "online_loglut4", "log2p4"]
COMMON = ["maxtap", "sumacc", "rowbuf", "pv_lane_mul", "pv_lane_shift"]


# ---------------------------------------------------------------- integer models

def lod(s: int):
    msb = s.bit_length() - 1
    return msb, ((s - (1 << msb)) << 16) >> msb


def deferred(kind: str, s: int, o: int) -> int:
    msb, f16 = lod(s)
    if kind == "recip":
        return (o * ((1 << 39) // s)) >> 23
    return (o * R4[f16 >> 12]) >> msb


def log2p4(s: int, t: int) -> int:
    msb, f16 = lod(s)
    y = t + ((msb - 16) << 8) + L4[f16 >> 12]
    return min((y + 128) >> 8, 15)


def online_pass1(zs: list[int]) -> tuple[int, int]:
    m = s = None
    for z in zs:
        zc = (z + 255) >> 8
        mn = zc if m is None else max(m, zc)
        d = 0 if m is None else min(mn - m, 31)
        e = EXP_ROM[min(mn * 256 - z, 4095)]
        s = e if s is None else (s >> d) + e
        m = mn
    return m, s


def online_pass2(m: int, s: int, z: int) -> int:
    msb, f16 = lod(s)
    t = min(max(m * 256 - z, 0), 4095)
    y = max(t + msb * 256 - 4096 + L4[f16 >> 12], 0)
    yn, yf = y >> 8, y & 255
    return 0 if yn > 16 else A4[yf >> 4] >> yn


# ---------------------------------------------------------------- RTL

REG_READY = (
    "  logic s_ready_d;\n  always_ff @(posedge clk) begin\n"
    "    s_ready_d <= !s_load; s_ready <= s_ready_d & !s_load;\n  end\n"
)
LOD = (
    "  logic [4:0] msb;\n  always_comb begin\n    msb = 5'd15;\n"
    "    for (int i = 15; i < 23; i++) if (s_r[i]) msb = i;\n  end\n"
    "  wire [2:0] kc = msb - 5'd16;\n"
    "  wire [38:0] sh = {s_r, 16'b0} >> msb;\n  wire [15:0] f16c = sh[15:0];\n"
)
RECIP = (
    "  logic [24:0] rem;\n  logic [23:0] q;\n  logic [4:0] cnt;\n  logic busy, go;\n"
    "  always_ff @(posedge clk) begin\n"
    "    go <= s_load;\n"
    "    if (s_load) begin s_ready <= 1'b0; busy <= 1'b0; end\n"
    "    else if (go) begin rem <= 25'd32768; q <= 24'd0; cnt <= 5'd23; busy <= 1'b1; end\n"
    "    else if (busy) begin\n"
    "      if ({rem[23:0], 1'b0} >= {2'b0, s_r}) begin\n"
    "        rem <= {rem[23:0], 1'b0} - {2'b0, s_r}; q <= {q[22:0], 1'b1};\n"
    "      end else begin\n"
    "        rem <= {rem[23:0], 1'b0}; q <= {q[22:0], 1'b0};\n"
    "      end\n"
    "      if (cnt == 5'd0) begin busy <= 1'b0; s_ready <= 1'b1; end\n"
    "      cnt <= cnt - 5'd1;\n"
    "    end\n"
    "  end\n"
)


def _case(sel, out, table, width, bits):
    return base._case(sel, out, table, width, bits)


def exp_rom(sel="ta_r", out="ea"):
    return (
        f"  logic [16:0] rom_q;\n  always_comb begin\n" + _case(sel, "rom_q", EXP_ROM, 17, 12)
        + f"\n  end\n  always_ff @(posedge clk) {out} <= rom_q;\n"
    )


def rtl(name: str) -> tuple[str, str, dict[str, int]]:
    """(sv, top, latencies)."""
    if name in ("deferred_recip", "deferred_slut4"):
        if name == "deferred_recip":
            setup, lat_s = RECIP, 26
            norm = (
                "  logic signed [55:0] p1, p2;\n  logic [23:0] rr;\n"
                "  always_ff @(posedge clk) begin rr <= q; p1 <= ob_r * $signed({1'b0, rr}); "
                "p2 <= p1; pb <= p2 >>> 23; end\n"
            )
        else:
            setup, lat_s = LOD + (
                "  logic [4:0] kk;\n  logic [16:0] rtq, rt;\n  wire [3:0] fj = f16c[15:12];\n"
                "  always_comb begin\n" + _case("fj", "rtq", R4, 17, 4)
                + "\n  end\n  always_ff @(posedge clk) begin kk <= msb; rt <= rtq; end\n" + REG_READY
            ), 2
            norm = (
                "  logic signed [48:0] p1, p2;\n  logic [16:0] rtr;\n  logic [4:0] kr;\n"
                "  always_ff @(posedge clk) begin rtr <= rt; kr <= kk; "
                "p1 <= ob_r * $signed({1'b0, rtr}); p2 <= p1; pb <= p2 >>> kr; end\n"
            )
        sv = f"""// Generated by scripts/softmax_hw_new_methods.py -- {name}
module softmax_unit (
  input  logic               clk,
  input  logic        [11:0] ta,
  output logic        [16:0] ea,
  input  logic        [22:0] s,
  input  logic               s_load,
  output logic               s_ready,
  input  logic signed [30:0] ob,
  output logic signed [31:0] pb
);
  logic [11:0] ta_r;
  logic signed [30:0] ob_r;
  logic [22:0] s_r;
  always_ff @(posedge clk) begin
    ta_r <= ta; ob_r <= ob;
    if (s_load) s_r <= s;
  end
{exp_rom()}{setup}{norm}endmodule
"""
        return sv, "softmax_unit", {"exp": 2, "setup": lat_s, "norm": 4}

    if name == "log2p4":
        sv = f"""// Generated by scripts/softmax_hw_new_methods.py -- log2p4
module softmax_unit (
  input  logic        clk,
  input  logic [11:0] ta,
  output logic [16:0] ea,
  input  logic [22:0] s,
  input  logic        s_load,
  output logic        s_ready,
  input  logic [11:0] tb,
  output logic [3:0]  pb
);
  logic [11:0] ta_r, tb_r;
  logic [22:0] s_r;
  always_ff @(posedge clk) begin
    ta_r <= ta; tb_r <= tb;
    if (s_load) s_r <= s;
  end
{exp_rom()}{LOD}  logic [11:0] bias;
  logic [8:0] lq;
  wire [3:0] fj = f16c[15:12];
  always_comb begin
{_case("fj", "lq", L4, 9, 4)}
  end
  always_ff @(posedge clk) bias <= {{1'b0, kc, 8'b0}} + {{3'b0, lq}};
{REG_READY}  logic [12:0] y;
  always_ff @(posedge clk) y <= {{1'b0, tb_r}} + {{1'b0, bias}};
  wire [13:0] yr = {{1'b0, y}} + 14'd128;
  always_ff @(posedge clk) pb <= (yr[13:8] > 6'd15) ? 4'd15 : yr[11:8];
endmodule
"""
        return sv, "softmax_unit", {"exp": 2, "setup": 2, "norm": 3}

    if name == "online_loglut4":
        sv = f"""// Generated by scripts/softmax_hw_new_methods.py -- online_loglut4
module softmax_unit (
  input  logic               clk,
  input  logic signed [15:0] za,
  input  logic               a_valid,
  input  logic               a_first,
  input  logic               a_last,
  output logic               s_ready,
  input  logic signed [15:0] zb,
  output logic        [16:0] pb
);
  logic signed [15:0] za_r, zb_r;
  logic v1, f1, l1;
  always_ff @(posedge clk) begin
    za_r <= za; zb_r <= zb; v1 <= a_valid; f1 <= a_first & a_valid; l1 <= a_last & a_valid;
  end
  // pass 1: running max as ceil(z/256), sum rescaled by a shift when it grows
  logic signed [8:0] m;
  wire signed [16:0] zp = za_r + 17'sd255;
  wire signed [8:0] zc = zp >>> 8;
  wire signed [8:0] mn = (f1 || zc > m) ? zc : m;
  wire [8:0] dfull = mn - m;
  wire [4:0] dd = f1 ? 5'd0 : ((dfull > 9'd31) ? 5'd31 : dfull[4:0]);
  wire signed [17:0] mn256 = $signed({{mn, 8'b0}});
  wire signed [17:0] tfull = mn256 - za_r;
  wire [11:0] tcl = (tfull > 18'sd4095) ? 12'd4095 : tfull[11:0];
  logic [11:0] t2; logic [4:0] d2, d3; logic v2, f2, l2, v3, f3, l3, l4;
  always_ff @(posedge clk) begin
    if (v1) m <= mn;
    t2 <= tcl; d2 <= dd; v2 <= v1; f2 <= f1; l2 <= l1;
  end
  logic [16:0] e3;
  logic [16:0] rom_q;
  always_comb begin
{_case("t2", "rom_q", EXP_ROM, 17, 12)}
  end
  always_ff @(posedge clk) begin e3 <= rom_q; d3 <= d2; v3 <= v2; f3 <= f2; l3 <= l2; end
  logic [22:0] ssum;
  always_ff @(posedge clk) begin
    if (v3) ssum <= f3 ? {{6'b0, e3}} : ((ssum >> d3) + {{6'b0, e3}});
    l4 <= l3 & v3;
  end
  // row setup: LOD on the final sum, signed log2 bias (the sum may be just under 2**16)
  logic [22:0] s_r; logic signed [8:0] mf; logic g1, g2;
  always_ff @(posedge clk) begin
    if (l4) begin s_r <= ssum; mf <= m; end
    g1 <= l4; g2 <= g1;
    if (f1) s_ready <= 1'b0; else if (g2) s_ready <= 1'b1;
  end
{LOD}  logic [8:0] lq;
  wire [3:0] fj = f16c[15:12];
  always_comb begin
{_case("fj", "lq", L4, 9, 4)}
  end
  logic signed [13:0] bias;
  always_ff @(posedge clk) if (g1) bias <= $signed({{1'b0, msb, 8'b0}}) - 14'sd4096 + $signed({{5'b0, lq}});
  // pass 2: t from the final max, log-domain normalize
  wire signed [17:0] mf256 = $signed({{mf, 8'b0}});
  wire signed [17:0] t2full = mf256 - zb_r;
  logic [11:0] tb2;
  always_ff @(posedge clk) tb2 <= (t2full < 0) ? 12'd0 : ((t2full > 18'sd4095) ? 12'd4095 : t2full[11:0]);
  wire signed [14:0] ys = $signed({{3'b0, tb2}}) + bias;
  logic [12:0] y3;
  always_ff @(posedge clk) y3 <= (ys < 0) ? 13'd0 : ys[12:0];
  wire [4:0] yn = y3[12:8];
  wire [3:0] yj = y3[7:4];
  logic [16:0] oq;
  always_comb begin
{_case("yj", "oq", A4, 17, 4)}
  end
  always_ff @(posedge clk) pb <= (yn > 5'd16) ? 17'd0 : (oq >> yn);
endmodule
"""
        return sv, "softmax_unit", {"exp": 4, "setup": 3, "norm": 4}

    common = {
        "maxtap": """module maxtap (input logic clk, input logic signed [15:0] z, input logic first,
               output logic signed [15:0] m);
  logic signed [15:0] z_r; logic f_r;
  always_ff @(posedge clk) begin z_r <= z; f_r <= first; m <= (f_r || z_r > m) ? z_r : m; end
endmodule
""",
        "sumacc": """module sumacc (input logic clk, input logic [16:0] e, input logic first,
               output logic [22:0] s);
  logic [16:0] e_r; logic f_r;
  always_ff @(posedge clk) begin e_r <= e; f_r <= first; s <= f_r ? {6'b0, e_r} : s + {6'b0, e_r}; end
endmodule
""",
        "rowbuf": """module rowbuf (input logic clk, input logic we, input logic [5:0] wa, input logic [16:0] wd,
               input logic [5:0] ra, output logic [16:0] rd);
  logic [16:0] mem [0:63];
  always_ff @(posedge clk) begin if (we) mem[wa] <= wd; rd <= mem[ra]; end
endmodule
""",
        "pv_lane_mul": """module pv_lane_mul (input logic clk, input logic [16:0] p, input logic signed [7:0] v,
               input logic first, output logic signed [30:0] acc);
  logic [16:0] p_r; logic signed [7:0] v_r; logic f_r, f2; logic signed [25:0] prod;
  always_ff @(posedge clk) begin
    p_r <= p; v_r <= v; f_r <= first; f2 <= f_r;
    prod <= $signed({1'b0, p_r}) * v_r;
    acc <= f2 ? {{5{prod[25]}}, prod} : acc + prod;
  end
endmodule
""",
        "pv_lane_shift": """module pv_lane_shift (input logic clk, input logic [3:0] q, input logic signed [7:0] v,
               input logic first, output logic signed [30:0] acc);
  logic [3:0] q_r; logic signed [7:0] v_r; logic f_r, f2; logic signed [24:0] term;
  always_ff @(posedge clk) begin
    q_r <= q; v_r <= v; f_r <= first; f2 <= f_r;
    term <= ($signed({{17{v_r[7]}}, v_r}) <<< 16) >>> q_r;
    acc <= f2 ? {{6{term[24]}}, term} : acc + term;
  end
endmodule
""",
    }
    return common[name], name, {}


# ---------------------------------------------------------------- verification

def hx(value: int, width: int) -> str:
    return f"{width}'h{value & ((1 << width) - 1):x}"


def tb_head(ports: str, lat_norm: int, out_w: int, lat_exp: int | None) -> str:
    exp_check = ""
    if lat_exp is not None:
        exp_check = f"""
    if (evq[{lat_exp - 1}]) begin checked = checked + 1;
      if (ea !== edq[{lat_exp - 1}]) begin errs = errs + 1;
        if (errs < 10) $display("EXP MISMATCH got %0d want %0d", ea, edq[{lat_exp - 1}]); end end"""
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
{ports}
  integer errs = 0, checked = 0;
  logic in_valid = 0; logic [{out_w - 1}:0] in_want = 0;
  logic e_valid = 0; logic [16:0] e_want = 0;
  logic vq [0:31]; logic [{out_w - 1}:0] dq [0:31];
  logic evq [0:31]; logic [16:0] edq [0:31];
  initial for (int k = 0; k < 32; k++) begin vq[k] = 0; evq[k] = 0; end
  always_ff @(posedge clk) begin
    for (int k = 31; k > 0; k--) begin vq[k] <= vq[k-1]; dq[k] <= dq[k-1]; evq[k] <= evq[k-1]; edq[k] <= edq[k-1]; end
    vq[0] <= in_valid; dq[0] <= in_want; evq[0] <= e_valid; edq[0] <= e_want;
  end
  always @(negedge clk) begin{exp_check}
    if (vq[{lat_norm - 1}]) begin checked = checked + 1;
      if (pb !== dq[{lat_norm - 1}]) begin errs = errs + 1;
        if (errs < 10) $display("NORM MISMATCH got %0h want %0h", pb, dq[{lat_norm - 1}]); end end
  end
"""


TB_TAIL = "    repeat (40) @(negedge clk);\n    $display(\"CHECKED %0d ERRORS %0d\", checked, errs);\n    $finish;\n  end\nendmodule\n"


def random_row(rng: random.Random) -> list[int]:
    n = rng.randint(1, N_ROW)
    spread = rng.choice([64, 512, 2048, 4095])
    ts = [rng.randint(0, spread) for _ in range(n)]
    ts[rng.randrange(n)] = 0
    return ts


def testbench(name: str, lat: dict[str, int], rng: random.Random) -> str:
    rows = [[0], [0] * N_ROW, [4095] * (N_ROW - 1) + [0]] + [random_row(rng) for _ in range(60)]
    body = ["  initial begin\n    @(negedge clk);\n"]
    if name == "online_loglut4":
        ports = ("  logic signed [15:0] za = 0, zb = 0; logic a_valid = 0, a_first = 0, a_last = 0;\n"
                 "  logic s_ready; logic [16:0] pb;\n  softmax_unit dut(.*);")
        out = tb_head(ports, lat["norm"], 17, None)
        for r, ts in enumerate(rows):
            offset = rng.randint(-6000, 6000)
            zs = [offset - t for t in ts]
            rng.shuffle(zs)
            m, s = online_pass1(zs)
            for i, z in enumerate(zs):
                body.append(f"    za = {hx(z, 16)}; a_valid = 1; a_first = {int(i == 0)}; "
                            f"a_last = {int(i == len(zs) - 1)}; @(negedge clk);\n")
            body.append("    a_valid = 0; a_first = 0; a_last = 0; repeat (8) @(negedge clk);\n"
                        "    while (!s_ready) @(negedge clk);\n")
            for z in zs:
                body.append(f"    zb = {hx(z, 16)}; in_valid = 1; in_want = {hx(online_pass2(m, s, z), 17)}; "
                            "@(negedge clk);\n")
            body.append("    in_valid = 0; repeat (12) @(negedge clk);\n")
        return out + "".join(body) + TB_TAIL

    deferred_kind = {"deferred_recip": "recip", "deferred_slut4": "slut4"}.get(name)
    out_w = 32 if deferred_kind else 4
    if deferred_kind:
        ports = ("  logic [11:0] ta = 0; logic [16:0] ea; logic [22:0] s = 0; logic s_load = 0, s_ready;\n"
                 "  logic signed [30:0] ob = 0; logic signed [31:0] pb;\n  softmax_unit dut(.*);")
    else:
        ports = ("  logic [11:0] ta = 0, tb = 0; logic [16:0] ea; logic [22:0] s = 0; logic s_load = 0, s_ready;\n"
                 "  logic [3:0] pb;\n  softmax_unit dut(.*);")
    out = tb_head(ports, lat["norm"], out_w, lat["exp"])
    for t in list(range(0, 4096, 7)) + [4095]:
        body.append(f"    ta = 12'd{t}; e_valid = 1; e_want = 17'd{EXP_ROM[t]}; @(negedge clk);\n")
    body.append("    e_valid = 0; repeat (8) @(negedge clk);\n")
    for ts in rows:
        s = sum(EXP_ROM[t] for t in ts)
        body.append(f"    s = 23'd{s}; s_load = 1; @(negedge clk); s_load = 0; @(negedge clk);\n"
                    "    while (!s_ready) @(negedge clk);\n")
        if deferred_kind:
            items = [rng.randint(-(1 << 30), (1 << 30) - 1) for _ in range(D_HEAD)]
            items += [-(1 << 30), (1 << 30) - 1, 0, -1]
            for o in items:
                body.append(f"    ob = {hx(o, 31)}; in_valid = 1; in_want = {hx(deferred(deferred_kind, s, o), 32)}; "
                            "@(negedge clk);\n")
        else:
            for t in ts:
                body.append(f"    tb = 12'd{t}; in_valid = 1; in_want = {hx(log2p4(s, t), 4)}; @(negedge clk);\n")
        body.append("    in_valid = 0; repeat (30) @(negedge clk);\n")
    return out + "".join(body) + TB_TAIL


def verify() -> int:
    rng = random.Random(1)
    fails = 0
    for name in NEW:
        sv, _, lat = rtl(name)
        d = base.BUILD / "new" / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
        (d / "tb.sv").write_text(testbench(name, lat, rng), encoding="utf-8", newline="")
        cmd = f"cd {base.to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
        p = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        text = (p.stdout + p.stderr).strip()
        last = [l for l in text.splitlines() if l.startswith("CHECKED")]
        ok = bool(last) and last[-1].endswith("ERRORS 0")
        fails += not ok
        print(f"{name:18s} {'PASS' if ok else 'FAIL'}  {last[-1] if last else text[-800:]}  lat={lat}")
    return fails


# ---------------------------------------------------------------- implementation

def implement_all(names: list[str], target_ns: float, jobs: int) -> None:
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import implement

    def run(name: str):
        sv, top, lat = rtl(name)
        r = implement(sv, top, base.BUILD / "vivado-new" / name, part=base.PART, target_ns=target_ns,
                      clocked=True, out_of_context=True)
        row = {"variant": name, "luts": r.luts, "lut_memory": r.lut_memory, "flip_flops": r.flip_flops,
               "dsps": r.dsps, "bram": r.bram, "carry": r.carry, "wns_ns": r.wns_ns,
               "achieved_ns": r.achieved_ns, "fmax_mhz": r.fmax_mhz, "latency_cycles": lat,
               "pct": {k: 100.0 * getattr(r, k) / cap for k, cap in base.DEVICE.items()}}
        print(f"{name:18s} LUT {r.luts:5d} FF {r.flip_flops:5d} DSP {r.dsps} BRAM {r.bram} "
              f"LUTRAM {r.lut_memory} F_max {r.fmax_mhz:.1f}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(run, names))
    existing = json.loads(HW_OUT.read_text()) if HW_OUT.exists() else {"results": []}
    keep = [r for r in existing["results"] if r["variant"] not in names]
    HW_OUT.write_text(json.dumps({
        "description": "New-method softmax units and common blocks, Vivado 2019.1 OOC, 2.5 ns target.",
        "part": base.PART, "device_capacity": base.DEVICE, "results": keep + rows}, indent=2) + "\n",
        encoding="utf-8")
    print(f"wrote {HW_OUT}")


# ---------------------------------------------------------------- accuracy

def torch_model(name: str):
    import torch

    rom = torch.tensor(EXP_ROM, dtype=torch.int64)
    a4, r4, l4 = (torch.tensor(t, dtype=torch.int64) for t in (A4, R4, L4))

    def split(s):
        msb = torch.floor(torch.log2(s.double())).to(torch.int64)
        return msb, ((s - (1 << msb)) << 16) >> msb

    def fn(x):
        live = x > -1e30
        if name == "online_loglut4":
            z = torch.clamp(torch.round(x.double() * LOG2E * 256), -32768, 32767).to(torch.int64)
            m = torch.zeros(x.shape[:-1], dtype=torch.int64)
            s = torch.zeros_like(m)
            started = torch.zeros(x.shape[:-1], dtype=torch.bool)
            for j in range(x.shape[-1]):
                zj, lj = z[..., j], live[..., j]
                zc = (zj + 255) >> 8
                mn = torch.where(started, torch.maximum(m, zc), zc)
                d = torch.where(started, (mn - m).clamp(max=31), torch.zeros_like(m))
                e = rom[(mn * 256 - zj).clamp(max=4095)]
                s = torch.where(lj, torch.where(started, (s >> d) + e, e), s)
                m = torch.where(lj, mn, m)
                started = started | lj
            m, s = m[..., None], s[..., None]
            msb, f16 = split(s)
            t = (m * 256 - z).clamp(0, 4095)
            y = (t + msb * 256 - 4096 + l4[f16 >> 12]).clamp(min=0)
            yn, yf = y >> 8, y & 255
            p = torch.where(yn > 16, torch.zeros_like(y), a4[yf >> 4] >> yn.clamp(max=16))
            return torch.where(live, p, torch.zeros_like(p)).double().div(ONE).to(x.dtype)
        d = (x - x.amax(dim=-1, keepdim=True)) * LOG2E
        t = torch.clamp(torch.round(-d.double() * 256), 0, 4095).to(torch.int64)
        e = torch.where(live, rom[t], torch.zeros_like(t))
        s = e.sum(-1, keepdim=True)
        msb, f16 = split(s)
        if name == "deferred_recip":
            p = e.double() * ((1 << 39) // s).double() / 2.0**39
        elif name == "deferred_slut4":
            p = e.double() * r4[f16 >> 12].double() / torch.exp2(msb.double()) / ONE
        else:
            y = t + ((msb - 16) << 8) + l4[f16 >> 12]
            q = ((y + 128) >> 8).clamp(max=15)
            p = torch.exp2(-q.double())
        return torch.where(live, p, torch.zeros_like(p)).to(x.dtype)

    return fn


def accuracy(names: list[str]) -> None:
    sys.path.insert(0, str(ROOT))
    import torch
    import torch.nn.functional as F

    from lutc.trained_benchmark import BenchmarkSpec, _frameworks, _mcnemar_exact, _tokenized_batches

    torch.set_num_threads(4)
    spec = BenchmarkSpec()
    _, load_dataset, model_class, tokenizer_class = _frameworks()
    tok = tokenizer_class.from_pretrained(spec.model_id, revision=spec.model_revision, local_files_only=True)
    model = model_class.from_pretrained(spec.model_id, revision=spec.model_revision, local_files_only=True,
                                        use_safetensors=True, attn_implementation="eager").eval()
    ds = load_dataset(spec.dataset_id, spec.dataset_config, split=spec.dataset_split,
                      revision=spec.dataset_revision)
    batches = _tokenized_batches(ds, tok, spec)
    original = F.softmax

    def run(fn):
        def patched(inp, dim=None, *a, **kw):
            if dim not in (-1, inp.ndim - 1):
                return original(inp, dim, *a, **kw)
            return fn(inp)
        torch.nn.functional.softmax = patched if fn else original
        preds, labels = [], []
        try:
            with torch.inference_mode():
                for b in batches:
                    preds += model(**{k: t for k, t in b.items() if k != "labels"}).logits.argmax(-1).tolist()
                    labels += b["labels"].tolist()
        finally:
            torch.nn.functional.softmax = original
        return preds, labels

    ref, labels = run(None)
    base_correct = sum(p == l for p, l in zip(ref, labels))
    rows = []
    for name in names:
        preds, _ = run(torch_model(name))
        correct = sum(p == l for p, l in zip(preds, labels))
        flips = sum(a != b for a, b in zip(preds, ref))
        gained = (flips + correct - base_correct) // 2
        rows.append({"variant": name, "correct": correct, "accuracy": correct / len(labels),
                     "prediction_flips_vs_fp32": flips, "mcnemar_p": _mcnemar_exact(gained, flips - gained)})
        print(f"{name:18s} {100 * correct / len(labels):6.2f}%  flips={flips}  p={rows[-1]['mcnemar_p']:.3f}",
              flush=True)
    ACC_OUT.write_text(json.dumps({"fp32_correct": base_correct, "total": len(labels), "results": rows},
                                  indent=2) + "\n", encoding="utf-8")
    print(f"wrote {ACC_OUT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["verify", "implement", "accuracy"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--target-ns", type=float, default=2.5)
    a = ap.parse_args()
    if a.command == "verify":
        sys.exit(1 if verify() else 0)
    if a.command == "implement":
        implement_all(a.only or NEW + COMMON, a.target_ns, a.jobs)
    else:
        accuracy(a.only or NEW)


if __name__ == "__main__":
    main()
