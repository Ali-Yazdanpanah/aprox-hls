"""Weight-matmul lanes: INT8 weights on DSPs vs LUT-LLM-style weight VQ (product tables), at equal throughput.

Every design computes, per lane, one output's dot product over a chunk of D = 32 inputs (16 activation pairs) per
cycle and accumulates over the chunks of K; all lanes share the activation input (different outputs).

  int8dsp   INT8 activations x INT8 weights, one DSP48E1 per multiply, registered adder tree, 32-bit accumulator
  int8pack  two multiplies per DSP48E1 (two lanes' weights packed against the shared activation: (w_b << 16) + w_a,
            borrow fix on unpack), lanes in pairs
  vq        weight VQ: input = 16 activation centroid indices (6 bit, from the encoder) + per lane one 4-bit weight
            index per pair; per pair slot a product-table memory (rows {chunk, activation index} -> 16 INT8 products,
            one per weight centroid; shared per-layer scale) is read once per cycle and the row is broadcast to all
            lanes ("extract rows and then copy"); each lane selects its entry with a 16:1 mux, adder tree,
            accumulator. Tables sized for K = 320 (10 chunks); ROM-initialised (a deployed engine loads them per
            layer, with the same BRAM)

  python scripts/wmatmul_rtl.py verify [names]      iverilog against the integer model
  python scripts/wmatmul_rtl.py implement [names]   Vivado 2019.1 OOC, xc7a200t, 2.5 ns
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attn_rtl as A  # noqa: E402
import softmax_hw_variants as base  # noqa: E402

ROOT = base.ROOT
BUILD = base.BUILD / "wmatmul"
HW_OUT = ROOT / "docs/measurements/wmatmul-lanes--xc7a200t.json"
D, P, CHUNKS, CA, CW = 32, 16, 10, 64, 16
ACCW = 32
METHODS = ["int8dsp", "int8pack", "vq"]
LANES = {"int8dsp": (1, 8, 16), "int8pack": (2, 8, 16), "vq": (1, 8, 16)}


def parse(name):
    m = next(k for k in sorted(METHODS, key=len, reverse=True) if name.startswith(k) and name[len(k):].isdigit())
    return m, int(name[len(m):])


def tables(seed=0):
    """Product tables per slot: [P][CHUNKS * CA][CW] INT8."""
    rng = random.Random(seed)
    return [[[rng.randint(-128, 127) for _ in range(CW)] for _ in range(CHUNKS * CA)] for _ in range(P)]


def _mem(path, words, width):
    d = -(-width // 4)
    path.write_text("\n".join(f"{w & ((1 << width) - 1):0{d}x}" for w in words) + "\n", encoding="ascii")


def rtl(name, d: Path, ref):
    m, lanes = parse(name)
    d.mkdir(parents=True, exist_ok=True)
    if m == "vq":
        tb = tables()
        for p in range(P):
            _mem(d / f"tab{p}.mem", [sum((row[w] & 255) << (8 * w) for w in range(CW)) for row in tb[p]], 8 * CW)
        rows = "".join(
            f"  (* rom_style = \"block\" *) logic [{8 * CW - 1}:0] T{p} [0:{CHUNKS * CA - 1}]; "
            f"initial $readmemh(\"{ref(f'tab{p}.mem')}\", T{p});\n"
            f"  logic [{8 * CW - 1}:0] row{p}; always_ff @(posedge clk) row{p} <= T{p}[{{cr, ar[{p}]}}];\n"
            for p in range(P))
        tsv, tlevels, tsum, tw2 = A.tree("t", P, 8, "pr")
        lane = f"""module vq_lane (
  input  logic clk,
  input  logic [{8 * CW * P - 1}:0] rows,
  input  logic [{4 * P - 1}:0] wi,
  input  logic first, last,
  output logic signed [{ACCW - 1}:0] acc
);
  logic signed [7:0] pr [0:{P - 1}];
  always_ff @(posedge clk) for (int p = 0; p < {P}; p++) pr[p] <= $signed(rows[p*{8 * CW} + wi[p*4 +: 4]*8 +: 8]);
{tsv}  logic [{tlevels}:0] fq;
  always_ff @(posedge clk) begin
    fq <= {{fq[{tlevels - 1}:0], first}};
    if (fq[{tlevels}]) acc <= {ACCW}'({tsum}); else acc <= acc + {ACCW}'({tsum});
  end
endmodule
"""
        top = f"""module wm_unit (
  input  logic clk,
  input  logic [{6 * P - 1}:0] aidx,
  input  logic [3:0] chunk,
  input  logic [{lanes * 4 * P - 1}:0] wi,
  input  logic valid, first, last,
  output logic [{lanes * ACCW - 1}:0] y,
  output logic y_valid
);
  logic [5:0] ar [0:{P - 1}]; logic [3:0] cr; logic [{lanes * 4 * P - 1}:0] wd1, wd2; logic f1, f2, l1, l2;
  always_ff @(posedge clk) begin
    for (int p = 0; p < {P}; p++) ar[p] <= aidx[p*6 +: 6];
    cr <= chunk; wd1 <= wi; wd2 <= wd1; f1 <= valid & first; f2 <= f1; l1 <= valid & last; l2 <= l1;
  end
{rows}  logic [{8 * CW * P - 1}:0] allrows;
  always_comb begin {" ".join(f"allrows[{p * 8 * CW} +: {8 * CW}] = row{p};" for p in range(P))} end
  genvar i;
  generate for (i = 0; i < {lanes}; i++) begin : g
    logic signed [{ACCW - 1}:0] acc;
    vq_lane l (.clk(clk), .rows(allrows), .wi(wd2[i*{4 * P} +: {4 * P}]), .first(f2), .last(l2), .acc(acc));
    assign y[i*{ACCW} +: {ACCW}] = acc;
  end endgenerate
  logic [{tlevels + 3}:0] lq; always_ff @(posedge clk) lq <= {{lq[{tlevels + 2}:0], valid & last}};
  assign y_valid = lq[{tlevels + 3}];
endmodule
"""
        return lane + top, dict(latency=tlevels + 4, macs_per_cycle=lanes * D)

    # ---- INT8 lanes (dot product of 32 inputs, accumulator)
    tsv, tlevels, tsum, tw2 = A.tree("t", D, 16, "m2")
    acc_logic = (f"  logic [{tlevels + 1}:0] fq;\n"
                 "  always_ff @(posedge clk) begin\n"
                 f"    fq <= {{fq[{tlevels}:0], first}};\n"
                 f"    if (fq[{tlevels + 1}]) acc <= {ACCW}'(TSUM); else acc <= acc + {ACCW}'(TSUM);\n  end\n")
    if m == "int8dsp":
        lane = f"""module i8_lane (
  input  logic clk,
  input  logic signed [7:0] x [0:{D - 1}],
  input  logic [{8 * D - 1}:0] w,
  input  logic first,
  output logic signed [{ACCW - 1}:0] acc
);
  (* use_dsp = "yes" *) logic signed [15:0] m1 [0:{D - 1}]; logic signed [15:0] m2 [0:{D - 1}];
  logic signed [7:0] wr [0:{D - 1}];
  always_ff @(posedge clk) for (int d = 0; d < {D}; d++) begin wr[d] <= $signed(w[d*8 +: 8]); m1[d] <= x[d] * wr[d]; m2[d] <= m1[d]; end
{tsv}{acc_logic.replace("TSUM", tsum)}endmodule
"""
        inst = f"""    logic signed [{ACCW - 1}:0] acc;
    i8_lane l (.clk(clk), .x(xv), .w(w[i*{8 * D} +: {8 * D}]), .first(f1), .acc(acc));
    assign y[i*{ACCW} +: {ACCW}] = acc;"""
        gen = f"generate for (i = 0; i < {lanes}; i++) begin : g\n{inst}\n  end endgenerate"
        lat = tlevels + 3
    else:
        tsb = A.tree("u", D, 16, "m2b")
        lane = f"""module i8_pair (
  input  logic clk,
  input  logic signed [7:0] x [0:{D - 1}],
  input  logic [{8 * D - 1}:0] wa, wb,
  input  logic first,
  output logic signed [{ACCW - 1}:0] acc, accb
);
  logic signed [24:0] ap [0:{D - 1}];
  (* use_dsp = "yes" *) logic signed [32:0] pp [0:{D - 1}]; logic signed [32:0] pp2 [0:{D - 1}];
  logic signed [15:0] m2 [0:{D - 1}], m2b [0:{D - 1}];
  always_ff @(posedge clk) for (int d = 0; d < {D}; d++) begin
    ap[d] <= ($signed({{wb[d*8 +: 8], 16'b0}})) + 25'($signed(wa[d*8 +: 8]));
    pp[d] <= ap[d] * x[d]; pp2[d] <= pp[d];
    m2[d] <= 16'($signed(pp2[d][15:0])); m2b[d] <= 16'((pp2[d] >>> 16) + $signed(33'(pp2[d][15])));
  end
{tsv}{tsb[0]}  logic [{tlevels + 2}:0] fq;
  always_ff @(posedge clk) begin
    fq <= {{fq[{tlevels + 1}:0], first}};
    if (fq[{tlevels + 2}]) begin acc <= {ACCW}'({tsum}); accb <= {ACCW}'({tsb[2]}); end
    else begin acc <= acc + {ACCW}'({tsum}); accb <= accb + {ACCW}'({tsb[2]}); end
  end
endmodule
"""
        gen = (f"generate for (i = 0; i < {lanes // 2}; i++) begin : g\n"
               f"    logic signed [{ACCW - 1}:0] a0, a1;\n"
               f"    i8_pair l (.clk(clk), .x(xv), .wa(w[(2*i)*{8 * D} +: {8 * D}]), .wb(w[(2*i+1)*{8 * D} +: {8 * D}]), "
               f".first(f1), .acc(a0), .accb(a1));\n"
               f"    assign y[(2*i)*{ACCW} +: {ACCW}] = a0; assign y[(2*i+1)*{ACCW} +: {ACCW}] = a1;\n  end endgenerate")
        lat = tlevels + 4
    top = f"""module wm_unit (
  input  logic clk,
  input  logic [{8 * D - 1}:0] x,
  input  logic [{lanes * 8 * D - 1}:0] w,
  input  logic valid, first, last,
  output logic [{lanes * ACCW - 1}:0] y,
  output logic y_valid
);
  logic signed [7:0] xv [0:{D - 1}]; logic f1;
  always_ff @(posedge clk) begin for (int d = 0; d < {D}; d++) xv[d] <= x[d*8 +: 8]; f1 <= valid & first; end
  genvar i;
  {gen}
  logic [{lat}:0] lq; always_ff @(posedge clk) lq <= {{lq[{lat - 1}:0], valid & last}};
  assign y_valid = lq[{lat}];
endmodule
"""
    return lane + top, dict(latency=lat + 1, macs_per_cycle=lanes * D)


# ---------------------------------------------------------------- verification

def pack(vals, w):
    return sum((v & ((1 << w) - 1)) << (w * i) for i, v in enumerate(vals))


def testbench(name, d: Path):
    m, lanes = parse(name)
    rng = random.Random(3)
    lines, exp = [], []
    if m == "vq":
        tb = tables()
        for t in range(40):
            nch = rng.choice((1, 3, CHUNKS))
            acc = [0] * lanes
            for c in range(nch):
                a = [rng.randrange(CA) for _ in range(P)]
                wi = [[rng.randrange(CW) for _ in range(P)] for _ in range(lanes)]
                for l in range(lanes):
                    acc[l] += sum(tb[p][c * CA + a[p]][wi[l][p]] for p in range(P))
                lines.append(f"    aidx = {6 * P}'h{pack(a, 6):x}; chunk = 4'd{c}; wi = {lanes * 4 * P}'h{pack([v for row in wi for v in row], 4):x}; "
                             f"valid = 1; first = {int(c == 0)}; last = {int(c == nch - 1)}; @(negedge clk);\n")
            exp.append(pack(acc, ACCW))
        ports = f"  logic [{6 * P - 1}:0] aidx = 0; logic [3:0] chunk = 0; logic [{lanes * 4 * P - 1}:0] wi = 0;\n"
    else:
        for t in range(40):
            nch = rng.choice((1, 3, CHUNKS))
            ext = t % 3 == 0
            acc = [0] * lanes
            for c in range(nch):
                x = [rng.choice((-128, 127)) if ext else rng.randint(-128, 127) for _ in range(D)]
                w = [[rng.choice((-128, 127)) if ext else rng.randint(-128, 127) for _ in range(D)] for _ in range(lanes)]
                for l in range(lanes):
                    acc[l] += sum(a * b for a, b in zip(x, w[l]))
                lines.append(f"    x = {8 * D}'h{pack(x, 8):x}; w = {lanes * 8 * D}'h{pack([v for row in w for v in row], 8):x}; "
                             f"valid = 1; first = {int(c == 0)}; last = {int(c == nch - 1)}; @(negedge clk);\n")
            exp.append(pack(acc, ACCW))
        ports = f"  logic [{8 * D - 1}:0] x = 0; logic [{lanes * 8 * D - 1}:0] w = 0;\n"
    chk = "".join(f"      if (k == {i} && y !== {lanes * ACCW}'h{e:x}) begin errs++; $display(\"MISMATCH %0d %h\", k, y); end\n"
                  for i, e in enumerate(exp))
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
{ports}  logic valid = 0, first = 0, last = 0;
  logic [{lanes * ACCW - 1}:0] y; logic y_valid;
  wm_unit dut(.*);
  integer errs = 0, k = 0;
  always @(negedge clk) if (y_valid) begin
{chk}    k++;
  end
  initial begin
    @(negedge clk);
{"".join(lines)}    valid = 0; first = 0; last = 0; repeat (40) @(negedge clk);
    $display("CHECKED %0d ERRORS %0d", k * {lanes}, errs); $finish;
  end
endmodule
"""


def all_names():
    return [f"{m}{l}" for m in METHODS for l in LANES[m]]


def verify(names):
    fails = 0
    for name in names:
        d = BUILD / "sim" / name
        sv, info = rtl(name, d, lambda f: f)
        (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
        (d / "tb.sv").write_text(testbench(name, d), encoding="utf-8", newline="")
        cmd = f"cd {base.to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
        p = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd], capture_output=True, text=True)
        text = (p.stdout + p.stderr).strip()
        last = [l for l in text.splitlines() if l.startswith("CHECKED")]
        ok = bool(last) and last[-1].endswith("ERRORS 0") and not last[-1].startswith("CHECKED 0 ")
        fails += not ok
        print(f"{name:12s} {'PASS' if ok else 'FAIL'}  {last[-1] if last else text[-1200:]}  {info}", flush=True)
    return fails


def implement_all(names):
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import VivadoError, _parse_utilization, implement

    def run(name):
        d = BUILD / "vivado" / name
        cached = d / "result.json"
        if cached.exists():
            return json.loads(cached.read_text())
        sv, info = rtl(name, d, lambda f: str((d / f).resolve()).replace("\\", "/"))
        for attempt in range(2):
            (d / "slack.rpt").unlink(missing_ok=True)
            try:
                implement(sv, "wm_unit", d, part=base.PART, target_ns=2.5, clocked=True, out_of_context=True)
                break
            except VivadoError:
                if (d / "slack.rpt").exists():
                    break
                if attempt:
                    raise
        u = _parse_utilization((d / "utilization.rpt").read_text(errors="replace"))
        wns = float((d / "slack.rpt").read_text().split()[0])
        per = 2.5 - wns
        m, lanes = parse(name)
        row = dict(design=name, method=m, lanes=lanes, luts=u.get("luts", 0), lut_memory=u.get("lut_memory", 0),
                   flip_flops=u.get("flip_flops", 0), dsps=u.get("dsps", u.get("dsp48", 0)), bram=u.get("bram", 0),
                   wns_ns=wns, fmax_mhz=1000 / per, gmacs=info["macs_per_cycle"] / per, **info)
        row["pct"] = {k: 100.0 * row[k] / cap for k, cap in base.DEVICE.items()}
        print(f"{name:12s} LUT {row['luts']:6d} FF {row['flip_flops']:6d} DSP {row['dsps']:4d} BRAM {row['bram']:6} "
              f"F_max {row['fmax_mhz']:6.1f}  {row['gmacs']:.1f} GMAC/s", flush=True)
        cached.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        return row

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, names))
    HW_OUT.write_text(json.dumps(dict(description=__doc__.strip().splitlines()[0], part=base.PART, results=rows),
                                 indent=2) + "\n", encoding="utf-8")
    print(f"wrote {HW_OUT}")


if __name__ == "__main__":
    cmd, names = sys.argv[1], sys.argv[2:] or all_names()
    if cmd == "verify":
        sys.exit(1 if verify(names) else 0)
    implement_all(names)
