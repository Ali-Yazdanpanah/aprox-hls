"""Softmax exp/normalize variants as hardware: bit-exact model, RTL, sim, P&R, accuracy.

Each variant is one pipelined unit with a fixed interface:

  exp pass    ta (12-bit code, t = -ta/256, log2(e) folded upstream) -> ea (U1.16)
  row setup   s (23-bit row sum of ea codes) latched by s_load; s_ready when done
  normalize   eb (U1.16 exp) or tb (12-bit code) -> pb (U1.16 probability)

The max unit, the scaler producing ``t``, the sum accumulator and the row buffer
are identical across variants and are not part of the measured unit.

Subcommands:
  verify     iverilog (WSL) simulation of every variant against the integer model
  implement  Vivado out-of-context place and route, utilization and F_max
  accuracy   TinyBERT SST-2 with the bit-exact integer model in every attention softmax
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build-synth" / "softmax-hw"
HW_OUT = ROOT / "docs/measurements/softmax-hw-variants--xc7a200t.json"
ACC_OUT = ROOT / "docs/measurements/softmax-hw-variants-accuracy--tinybert-sst2.json"
PART = "xc7a200tfbg676-2"
DEVICE = {"luts": 134600, "flip_flops": 269200, "dsps": 740, "bram": 365, "lut_memory": 46200}

TB, EW, SW = 12, 17, 23
ONE = 1 << 16
LOG2E = 1.4426950408889634


def atab(m: int) -> list[int]:
    return [round(2 ** (-(j + 0.5) / 2**m) * ONE) for j in range(2**m)]


def rtab(m: int) -> list[int]:
    return [round(ONE / (1 + (j + 0.5) / 2**m)) for j in range(2**m)]


def ltab(m: int) -> list[int]:
    return [round(math.log2(1 + (j + 0.5) / 2**m) * 256) for j in range(2**m)]


EXP_ROM = [round(2 ** (-c / 256) * ONE) for c in range(1 << TB)]


@dataclass(frozen=True)
class Variant:
    name: str
    exp: str  # rom | mitchell | lut
    norm: str  # div | recip | floor | round | slut | logm | loglut
    m: int = 0

    @property
    def uses_t(self) -> bool:
        return self.norm in ("logm", "loglut")


VARIANTS = [
    Variant("exact_div", "rom", "div"),
    Variant("exact_recip", "rom", "recip"),
    Variant("shift_floor", "rom", "floor"),
    Variant("shift_round", "rom", "round"),
    *[Variant(f"shift_lut{m}", "rom", "slut", m) for m in (2, 4, 6)],
    Variant("log_mitchell", "rom", "logm"),
    *[Variant(f"log_lut{m}", "rom", "loglut", m) for m in (2, 4, 6)],
    Variant("b2exp_mitchell", "mitchell", "recip"),
    *[Variant(f"b2exp_lut{m}+shift_lut{m}", "lut", "slut", m) for m in (2, 4, 6)],
]
BY_NAME = {v.name: v for v in VARIANTS}


# ---------------------------------------------------------------- integer model

def exp_code(v: Variant, t: int) -> int:
    n, fb = t >> 8, t & 255
    if v.exp == "rom":
        return EXP_ROM[t]
    if v.exp == "mitchell":
        return (ONE - fb * 128) >> n
    return atab(v.m)[fb >> (8 - v.m)] >> n


def setup(v: Variant, s: int) -> dict[str, int]:
    msb = s.bit_length() - 1
    k = msb - 16
    f16 = ((s - (1 << msb)) << 16) >> msb
    out = {"k": k, "f16": f16}
    if v.norm == "recip":
        out["r"] = (1 << 39) // s
    elif v.norm == "round":
        out["k2"] = k + (1 if (f16 >> 8) >= 106 else 0)
    elif v.norm == "slut":
        out["rt"] = rtab(v.m)[f16 >> (16 - v.m)]
    elif v.norm == "logm":
        out["bias"] = (k << 8) + (f16 >> 8)
    elif v.norm == "loglut":
        out["bias"] = (k << 8) + ltab(v.m)[f16 >> (16 - v.m)]
    return out


def norm_code(v: Variant, st: dict[str, int], s: int, e: int, t: int) -> int:
    if v.norm == "div":
        return (e << 16) // s
    if v.norm == "recip":
        return (e * st["r"]) >> 23
    if v.norm == "floor":
        return e >> st["k"]
    if v.norm == "round":
        return e >> st["k2"]
    if v.norm == "slut":
        return (e * st["rt"]) >> (16 + st["k"])
    y = t + st["bias"]
    n, fr = y >> 8, y & 255
    if v.norm == "logm":
        return (ONE - fr * 128) >> n
    return atab(v.m)[fr >> (8 - v.m)] >> n


# ---------------------------------------------------------------- RTL generation

def _case(sel: str, out: str, table: list[int], width: int, sel_bits: int) -> str:
    rows = "\n".join(f"      {sel_bits}'d{i}: {out} = {width}'d{val};" for i, val in enumerate(table))
    return f"    case ({sel})\n{rows}\n      default: {out} = {width}'d0;\n    endcase"


def rtl(v: Variant) -> tuple[str, dict[str, int]]:
    """SystemVerilog for one variant, and its fixed latencies (cycles)."""
    parts: list[str] = []
    top = "softmax_unit"
    # ---- exp pass: ta_r (1) -> ea (2)
    exp_logic = ""
    if v.exp == "rom":
        exp_logic = (
            "  logic [16:0] rom_q;\n  always_comb begin\n"
            + _case("ta_r", "rom_q", EXP_ROM, 17, 12)
            + "\n  end\n  always_ff @(posedge clk) ea <= rom_q;\n"
        )
    elif v.exp == "mitchell":
        exp_logic = (
            "  wire [3:0] an = ta_r[11:8];\n  wire [7:0] af = ta_r[7:0];\n"
            "  wire [16:0] am = 17'd65536 - {2'b0, af, 7'b0};\n"
            "  always_ff @(posedge clk) ea <= am >> an;\n"
        )
    else:
        exp_logic = (
            f"  wire [3:0] an = ta_r[11:8];\n  wire [{v.m-1}:0] aj = ta_r[7:{8-v.m}];\n"
            "  logic [16:0] aq;\n  always_comb begin\n"
            + _case("aj", "aq", atab(v.m), 17, v.m)
            + "\n  end\n  always_ff @(posedge clk) ea <= aq >> an;\n"
        )

    # ---- setup: s_r latched on s_load; lod stage; s_ready
    lod = (
        "  logic [4:0] msb;\n  always_comb begin\n    msb = 5'd15;\n"
        "    for (int i = 15; i < 23; i++) if (s_r[i]) msb = i;\n  end\n"
        "  wire [2:0] kc = msb - 5'd16;\n"
        "  wire [38:0] sh = {s_r, 16'b0} >> msb;\n"
        "  wire [15:0] f16c = sh[15:0];\n"
    )
    setup_logic = ""
    lat_s = 2
    if v.norm == "div":
        setup_logic = "  always_ff @(posedge clk) s_ready <= s_ready_d;\n  logic s_ready_d;\n" \
            "  always_ff @(posedge clk) s_ready_d <= s_load ? 1'b0 : 1'b1;\n"
        lat_s = 2
    elif v.norm == "recip":
        # sequential restoring divider, R = floor(2**39 / s), one quotient bit per cycle
        setup_logic = (
            "  logic [24:0] rem;\n  logic [23:0] q;\n  logic [4:0] cnt;\n  logic busy, go;\n"
            "  logic [23:0] r_reg;\n"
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
            "  always_comb r_reg = q;\n"
        )
        lat_s = 2 + 24
    else:
        setup_logic = lod
        if v.norm == "floor":
            setup_logic += "  logic [2:0] kk;\n  always_ff @(posedge clk) kk <= kc;\n"
        elif v.norm == "round":
            setup_logic += (
                "  logic [3:0] kk;\n"
                "  always_ff @(posedge clk) kk <= {1'b0, kc} + ((f16c[15:8] >= 8'd106) ? 4'd1 : 4'd0);\n"
            )
        elif v.norm == "slut":
            # (e * R) >> (16 + k) == >> msb; msb may be 15 when the 2**m exp table
            # makes a one-element row sum fall just below 2**16
            setup_logic += (
                "  logic [4:0] kk;\n  logic [16:0] rtq, rt;\n"
                f"  wire [{v.m-1}:0] fj = f16c[15:{16-v.m}];\n  always_comb begin\n"
                + _case("fj", "rtq", rtab(v.m), 17, v.m)
                + "\n  end\n  always_ff @(posedge clk) begin kk <= msb; rt <= rtq; end\n"
            )
        elif v.norm == "logm":
            setup_logic += (
                "  logic [11:0] bias;\n"
                "  always_ff @(posedge clk) bias <= {1'b0, kc, 8'b0} + {4'b0, f16c[15:8]};\n"
            )
        elif v.norm == "loglut":
            setup_logic += (
                "  logic [11:0] bias;\n  logic [8:0] lq;\n"
                f"  wire [{v.m-1}:0] fj = f16c[15:{16-v.m}];\n  always_comb begin\n"
                + _case("fj", "lq", ltab(v.m), 9, v.m)
                + "\n  end\n  always_ff @(posedge clk) bias <= {1'b0, kc, 8'b0} + {3'b0, lq};\n"
            )
        setup_logic += "  logic s_ready_d;\n  always_ff @(posedge clk) begin\n" \
            "    s_ready_d <= !s_load; s_ready <= s_ready_d & !s_load;\n  end\n"

    # ---- normalize pass: eb_r/tb_r (1) -> ... -> pb
    lat_b = 2
    if v.norm == "div":
        stages = 17
        norm = [
            "  logic [22:0] dv [0:17];\n  logic [23:0] rm [0:17];\n  logic [16:0] qq [0:17];\n"
            "  logic [16:0] lo [0:17];\n"
            "  always_comb begin rm[0] = {8'b0, eb_r[16:1]}; qq[0] = 17'd0; dv[0] = s_r; "
            "lo[0] = {eb_r[0], 16'b0}; end\n"
        ]
        norm.append(
            "  genvar gi;\n  generate for (gi = 0; gi < 17; gi++) begin : dstage\n"
            "    wire [24:0] trial = {rm[gi], lo[gi][16]};\n"
            "    wire ge = trial >= {2'b0, dv[gi]};\n"
            "    always_ff @(posedge clk) begin\n"
            "      rm[gi+1] <= ge ? (trial - {2'b0, dv[gi]}) : trial[23:0];\n"
            "      qq[gi+1] <= {qq[gi][15:0], ge};\n"
            "      lo[gi+1] <= {lo[gi][15:0], 1'b0};\n"
            "      dv[gi+1] <= dv[gi];\n"
            "    end\n  end endgenerate\n"
            "  always_ff @(posedge clk) pb <= qq[17];\n"
        )
        norm_logic = "".join(norm)
        lat_b = 1 + stages + 1
    elif v.norm == "recip":
        norm_logic = (
            "  logic [40:0] p1, p2;\n  logic [23:0] rr;\n"
            "  always_ff @(posedge clk) begin rr <= r_reg; p1 <= eb_r * rr; p2 <= p1; "
            "pb <= p2[39:23]; end\n"
        )
        lat_b = 4
    elif v.norm in ("floor", "round"):
        norm_logic = "  always_ff @(posedge clk) pb <= eb_r >> kk;\n"
        lat_b = 2
    elif v.norm == "slut":
        norm_logic = (
            "  logic [33:0] p1, p2;\n  logic [16:0] rtr;\n  logic [4:0] kr;\n"
            "  always_ff @(posedge clk) begin rtr <= rt; kr <= kk; p1 <= eb_r * rtr; p2 <= p1; "
            "pb <= p2 >> kr; end\n"
        )
        lat_b = 4
    else:
        tail = (
            "  wire [16:0] om = 17'd65536 - {2'b0, yf, 7'b0};\n"
            "  always_ff @(posedge clk) pb <= (yn > 5'd16) ? 17'd0 : (om >> yn);\n"
        ) if v.norm == "logm" else (
            f"  wire [{v.m-1}:0] yj = yf[7:{8-v.m}];\n  logic [16:0] oq;\n  always_comb begin\n"
            + _case("yj", "oq", atab(v.m), 17, v.m)
            + "\n  end\n  always_ff @(posedge clk) pb <= (yn > 5'd16) ? 17'd0 : (oq >> yn);\n"
        )
        norm_logic = (
            "  logic [12:0] y;\n  always_ff @(posedge clk) y <= {1'b0, tb_r} + {1'b0, bias};\n"
            "  wire [4:0] yn = y[12:8];\n  wire [7:0] yf = y[7:0];\n" + tail
        )
        lat_b = 3

    sv = f"""// Generated by scripts/softmax_hw_variants.py -- variant {v.name}
module {top} (
  input  logic        clk,
  input  logic [11:0] ta,
  output logic [16:0] ea,
  input  logic [22:0] s,
  input  logic        s_load,
  output logic        s_ready,
  input  logic [16:0] eb,
  input  logic [11:0] tb,
  output logic [16:0] pb
);
  logic [11:0] ta_r, tb_r;
  logic [16:0] eb_r;
  logic [22:0] s_r;
  always_ff @(posedge clk) begin
    ta_r <= ta; eb_r <= eb; tb_r <= tb;
    if (s_load) s_r <= s;
  end
{exp_logic}{setup_logic}{norm_logic}endmodule
"""
    parts.append(sv)
    return "".join(parts), {"exp": 2, "setup": lat_s, "norm": lat_b}


# ---------------------------------------------------------------- verification

def vectors(v: Variant, rng: random.Random, rows: int = 60):
    exp_vec = [(t, exp_code(v, t)) for t in list(range(0, 4096, 7)) + [0, 4095, 255, 256, 257]]
    row_list = []
    shapes = [[0], [0] * 64, [4095] * 63 + [0]] + [None] * rows
    for shape in shapes:
        if shape is None:
            n = rng.randint(1, 64)
            spread = rng.choice([64, 512, 2048, 4095])
            ts = [rng.randint(0, spread) for _ in range(n)]
            ts[rng.randrange(n)] = 0
        else:
            ts = shape
        es = [exp_code(v, t) for t in ts]
        s = sum(es)
        st = setup(v, s)
        row_list.append((s, [(e, t, norm_code(v, st, s, e, t)) for e, t in zip(es, ts)]))
    return exp_vec, row_list


def testbench(v: Variant, lat: dict[str, int], exp_vec, rows) -> str:
    """Stimulus on negedges; expected values ride a shift register of the DUT's latency."""
    return f"""`timescale 1ns/1ps
module tb;
  logic clk = 0; always #5 clk = ~clk;
  logic [11:0] ta = 0, tb = 0; logic [16:0] ea, eb = 0, pb; logic [22:0] s = 0;
  logic s_load = 0, s_ready;
  softmax_unit dut(.*);
  integer errs = 0, checked = 0;
  logic in_valid = 0;
  logic [16:0] in_want = 0;
  logic vq [0:31]; logic [16:0] dq [0:31];
  always_ff @(posedge clk) begin
    for (int k = 31; k > 0; k--) begin vq[k] <= vq[k-1]; dq[k] <= dq[k-1]; end
    vq[0] <= in_valid; dq[0] <= in_want;
  end
  logic evq [0:31]; logic [16:0] edq [0:31]; logic e_valid = 0; logic [16:0] e_want = 0;
  always_ff @(posedge clk) begin
    for (int k = 31; k > 0; k--) begin evq[k] <= evq[k-1]; edq[k] <= edq[k-1]; end
    evq[0] <= e_valid; edq[0] <= e_want;
  end
  initial begin for (int k = 0; k < 32; k++) begin vq[k] = 0; evq[k] = 0; end end
  always @(negedge clk) begin
    if (evq[{lat['exp']-1}]) begin checked = checked + 1;
      if (ea !== edq[{lat['exp']-1}]) begin errs = errs + 1;
        if (errs < 10) $display("EXP MISMATCH got %0d want %0d", ea, edq[{lat['exp']-1}]); end end
    if (vq[{lat['norm']-1}]) begin checked = checked + 1;
      if (pb !== dq[{lat['norm']-1}]) begin errs = errs + 1;
        if (errs < 10) $display("NORM MISMATCH got %0d want %0d", pb, dq[{lat['norm']-1}]); end end
  end
  initial begin
    @(negedge clk);
{chr(10).join(f"    ta = 12'd{t}; e_valid = 1; e_want = 17'd{w}; @(negedge clk);" for t, w in exp_vec)}
    e_valid = 0;
    repeat (8) @(negedge clk);
{"".join(_row_neg(s, el) for s, el in rows)}
    repeat ({lat['norm'] + 4}) @(negedge clk);
    $display("CHECKED %0d ERRORS %0d", checked, errs);
    $finish;
  end
endmodule
"""


def _row_neg(s: int, elems) -> str:
    out = [f"    s = 23'd{s}; s_load = 1; @(negedge clk); s_load = 0; @(negedge clk);\n"
           "    while (!s_ready) @(negedge clk);\n"]
    for e, t, want in elems:
        out.append(f"    eb = 17'd{e}; tb = 12'd{t}; in_valid = 1; in_want = 17'd{want}; @(negedge clk);\n")
    out.append("    in_valid = 0; repeat (30) @(negedge clk);\n")
    return "".join(out)


def to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    return "/mnt/" + s[0].lower() + s[2:]


def verify(names: list[str]) -> int:
    rng = random.Random(0)
    failures = 0
    for v in [BY_NAME[n] for n in names]:
        sv, lat = rtl(v)
        exp_vec, rows = vectors(v, rng)
        d = BUILD / v.name.replace("+", "_")
        d.mkdir(parents=True, exist_ok=True)
        (d / "design.sv").write_text(sv, encoding="utf-8", newline="")
        (d / "tb.sv").write_text(testbench(v, lat, exp_vec, rows), encoding="utf-8", newline="")
        cmd = (
            f"cd {to_wsl(d)} && iverilog -g2012 -o sim design.sv tb.sv 2>&1 && vvp -n sim"
        )
        proc = subprocess.run(["wsl", "-d", "Ubuntu", "-e", "bash", "-lc", cmd],
                              capture_output=True, text=True)
        out = (proc.stdout + proc.stderr).strip()
        last = [l for l in out.splitlines() if l.startswith("CHECKED")]
        ok = bool(last) and last[-1].endswith("ERRORS 0")
        failures += not ok
        print(f"{v.name:26s} {'PASS' if ok else 'FAIL'}  {last[-1] if last else out[-600:]}  lat={lat}")
    return failures


# ---------------------------------------------------------------- implementation

def implement_all(names: list[str], target_ns: float, jobs: int) -> None:
    sys.path.insert(0, str(ROOT))
    from lutc.vivado import implement

    def run(v: Variant):
        sv, lat = rtl(v)
        d = BUILD / "vivado" / v.name.replace("+", "_")
        r = implement(sv, "softmax_unit", d, part=PART, target_ns=target_ns, clocked=True,
                      out_of_context=True)
        period = r.achieved_ns
        row = {
            "variant": v.name, "exp": v.exp, "norm": v.norm, "m": v.m,
            "luts": r.luts, "lut_memory": r.lut_memory, "flip_flops": r.flip_flops,
            "dsps": r.dsps, "bram": r.bram, "carry": r.carry, "muxf": r.muxf,
            "target_ns": target_ns, "wns_ns": r.wns_ns, "achieved_ns": period,
            "fmax_mhz": r.fmax_mhz, "latency_cycles": lat,
            "pct": {k: 100.0 * getattr(r, k) / cap for k, cap in DEVICE.items()},
        }
        for n in (64, 128):
            cycles = lat["exp"] + n + 1 + lat["setup"] + n + lat["norm"]
            row[f"row{n}_cycles"] = cycles
            row[f"row{n}_ns"] = cycles * period
        print(f"{v.name:26s} LUT {r.luts:6d} FF {r.flip_flops:5d} DSP {r.dsps:2d} BRAM {r.bram:4.1f} "
              f"F_max {r.fmax_mhz:6.1f} MHz  row64 {row['row64_ns']:.0f} ns", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(run, [BY_NAME[n] for n in names]))
    existing = json.loads(HW_OUT.read_text()) if HW_OUT.exists() else {"results": []}
    keep = [r for r in existing["results"] if r["variant"] not in names]
    order = {v.name: i for i, v in enumerate(VARIANTS)}
    payload = {
        "description": "Softmax exp + row setup + normalize unit per variant, Vivado 2019.1 OOC "
        "place and route. Max, scaler, sum accumulator and row buffer are common and excluded. "
        "Row latency = exp pass + accumulate + setup + normalize pass, in achieved-period cycles.",
        "part": PART, "device_capacity": DEVICE,
        "results": sorted(keep + rows, key=lambda r: order[r["variant"]]),
    }
    HW_OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {HW_OUT}")


# ---------------------------------------------------------------- accuracy

def torch_model(v: Variant):
    import torch

    at = {m: torch.tensor(atab(m), dtype=torch.int64) for m in (2, 4, 6)}
    rt = {m: torch.tensor(rtab(m), dtype=torch.int64) for m in (2, 4, 6)}
    lt = {m: torch.tensor(ltab(m), dtype=torch.int64) for m in (2, 4, 6)}
    rom = torch.tensor(EXP_ROM, dtype=torch.int64)

    def fn(x):
        live = x > -1e30
        d = (x - x.amax(dim=-1, keepdim=True)) * LOG2E
        t = torch.clamp(torch.round(-d.double() * 256), 0, 4095).to(torch.int64)
        n, fb = t >> 8, t & 255
        if v.exp == "rom":
            e = rom[t]
        elif v.exp == "mitchell":
            e = (ONE - fb * 128) >> n
        else:
            e = at[v.m][fb >> (8 - v.m)] >> n
        e = torch.where(live, e, torch.zeros_like(e))
        s = e.sum(-1, keepdim=True)
        msb = torch.floor(torch.log2(s.double())).to(torch.int64)
        k = msb - 16
        f16 = ((s - (1 << msb)) << 16) >> msb
        if v.norm == "div":
            p = (e << 16) // s
        elif v.norm == "recip":
            p = (e * ((1 << 39) // s)) >> 23
        elif v.norm == "floor":
            p = e >> k
        elif v.norm == "round":
            p = e >> (k + ((f16 >> 8) >= 106).to(torch.int64))
        elif v.norm == "slut":
            p = (e * rt[v.m][f16 >> (16 - v.m)]) >> (16 + k)
        else:
            bias = (k << 8) + ((f16 >> 8) if v.norm == "logm" else lt[v.m][f16 >> (16 - v.m)])
            y = t + bias
            yn, yf = y >> 8, y & 255
            om = (ONE - yf * 128) if v.norm == "logm" else at[v.m][yf >> (8 - v.m)]
            p = torch.where(yn > 16, torch.zeros_like(om), om >> yn.clamp(max=16))
        p = torch.where(live, p, torch.zeros_like(p))
        return (p.double() / ONE).to(x.dtype)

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
                    inputs = {k: t for k, t in b.items() if k != "labels"}
                    preds += model(**inputs).logits.argmax(-1).tolist()
                    labels += b["labels"].tolist()
        finally:
            torch.nn.functional.softmax = original
        return preds, labels

    ref, labels = run(None)
    base = sum(p == l for p, l in zip(ref, labels))
    rows = [{"variant": "fp32_softmax", "correct": base, "accuracy": base / len(labels)}]
    print(f"{'fp32_softmax':26s} {100*base/len(labels):6.2f}%")
    for v in [BY_NAME[n] for n in names]:
        preds, _ = run(torch_model(v))
        correct = sum(p == l for p, l in zip(preds, labels))
        flips = sum(a != b for a, b in zip(preds, ref))
        gained = (flips + correct - base) // 2
        row = {"variant": v.name, "correct": correct, "accuracy": correct / len(labels),
               "prediction_flips_vs_fp32": flips, "mcnemar_p": _mcnemar_exact(gained, flips - gained)}
        rows.append(row)
        print(f"{v.name:26s} {100*row['accuracy']:6.2f}%  flips={flips}  p={row['mcnemar_p']:.3f}", flush=True)
    ACC_OUT.write_text(json.dumps({
        "description": "TinyBERT SST-2 with the bit-exact integer model of each hardware softmax variant "
        "in every attention layer; rest of the model FP32. t quantized to 1/256 (12 bits), e/p U1.16.",
        "model_id": spec.model_id, "model_revision": spec.model_revision,
        "results": rows}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {ACC_OUT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["verify", "implement", "accuracy"])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--target-ns", type=float, default=2.5)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    names = a.only or [v.name for v in VARIANTS]
    if a.command == "verify":
        sys.exit(1 if verify(names) else 0)
    if a.command == "implement":
        implement_all(names, a.target_ns, a.jobs)
    else:
        accuracy(names)


if __name__ == "__main__":
    main()
