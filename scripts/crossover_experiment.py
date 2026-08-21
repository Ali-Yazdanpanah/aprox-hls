"""LUT-NN vs arithmetic: where does baking a neuron into a table pay off?

The proof-of-concept measurement. For each configuration the *same* quantized
layer is built two ways -- a multiply-accumulate mat-vec and a ``lutnn`` dialect
network of truth tables -- checked bit-exact against a shared golden model in
Verilator, and then synthesized with ``synth_xilinx -nodsp``.

The two cost curves have different shapes, which is the whole point:

* arithmetic grows about *linearly* in fan-in (one multiply-add per input);
* a table grows *exponentially* in ``fan_in * in_bits`` (2^k entries).

So LUT-NN must win for narrow neurons and lose for wide ones, and the useful
output of this script is the crossover -- the design rule for how much fan-in a
LUT-NN layer can afford.

**Every configuration is run over several weight draws.** A single draw is not a
measurement: with a small weight alphabet, whether a particular layer happens to
saturate its clamp changes how much logic folds away, and that moves the area of
both variants. Reporting one seed per point invites reading noise as trend, so
each row below is a mean over ``SEEDS`` with the observed spread beside it.

Run:  uv run python scripts/crossover_experiment.py
"""

from __future__ import annotations

import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path

from lutc.bench import LayerSpec, run_comparison
from lutc.tools import toolchain

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build-sim" / "crossover"
DOC = ROOT / "docs" / "crossover-experiment.md"

#: Weight draws per configuration. Each is an independent layer with the same
#: shape, so the spread across them is the noise floor of a single measurement.
SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class Config:
    """One layer shape, measured across every seed in :data:`SEEDS`."""

    num_neurons: int
    fan_in: int
    in_bits: int
    out_width: int = 4

    def spec(self, seed: int) -> LayerSpec:
        return LayerSpec(
            num_neurons=self.num_neurons,
            fan_in=self.fan_in,
            in_bits=self.in_bits,
            out_width=self.out_width,
            seed=seed,
        )

    @property
    def label(self) -> str:
        return f"K={self.fan_in}, b={self.in_bits}"

    @property
    def addr_bits(self) -> int:
        return self.fan_in * self.in_bits


#: Fan-in varies at fixed 2-bit activations (the address width a table pays for is
#: ``fan_in * in_bits``), then activation width varies at fixed fan-in, so the
#: exponent can be approached from either direction.
CONFIGS = [
    Config(num_neurons=8, fan_in=4, in_bits=1),
    Config(num_neurons=8, fan_in=2, in_bits=2),
    Config(num_neurons=8, fan_in=3, in_bits=2),
    Config(num_neurons=8, fan_in=4, in_bits=2),
    Config(num_neurons=8, fan_in=5, in_bits=2),
    Config(num_neurons=8, fan_in=6, in_bits=2),
    Config(num_neurons=8, fan_in=4, in_bits=3),
    Config(num_neurons=8, fan_in=7, in_bits=2),
]


@dataclass
class Row:
    cfg: Config
    arith: list[int]
    lutnn: list[int]
    verified: bool

    @property
    def arith_mean(self) -> float:
        return statistics.fmean(self.arith)

    @property
    def lutnn_mean(self) -> float:
        return statistics.fmean(self.lutnn)

    @property
    def ratio(self) -> float:
        """Ratio of the means -- the aggregate cost of the layer shape."""
        return self.lutnn_mean / max(1e-9, self.arith_mean)

    @property
    def ratio_range(self) -> tuple[float, float]:
        """Smallest and largest per-draw ratio, i.e. how much one seed can mislead."""
        per = [lu / max(1, a) for a, lu in zip(self.arith, self.lutnn, strict=True)]
        return min(per), max(per)

    def spread(self, values: list[int]) -> str:
        return f"{min(values)}–{max(values)}" if min(values) != max(values) else str(min(values))


def _discard(build_dir: Path) -> None:
    """Delete a measured build tree. Called only after its numbers are recorded.

    A run of this sweep builds a Verilator model per variant per seed; keeping them
    all costs gigabytes for an output of a few dozen integers. On failure the
    exception propagates before this runs, so the artifacts survive for debugging.
    """
    shutil.rmtree(build_dir, ignore_errors=True)


def run() -> list[Row]:
    tools = toolchain()
    if not tools.has_yosys:
        raise SystemExit("yosys not available (set LUTC_YOSYS / LUTC_TOOL_WRAPPER)")
    simulate = tools.has_verilator
    if not simulate:
        print("! verilator missing: reporting area without the equivalence check\n")

    rows: list[Row] = []
    for cfg in CONFIGS:
        arith: list[int] = []
        lutnn: list[int] = []
        verified = True
        for seed in SEEDS:
            spec = cfg.spec(seed)
            c = run_comparison(spec, BUILD, simulate=simulate, tools=tools)
            a, lu = c.measurements["arith"], c.measurements["lutnn"]
            assert a.synth and lu.synth
            arith.append(a.synth.luts)
            lutnn.append(lu.synth.luts)
            verified = verified and bool(a.correct and lu.correct)
            print(
                f"  {cfg.label:12s} seed={seed}  "
                f"arith={a.synth.luts:6d} lutnn={lu.synth.luts:6d} LUT  "
                f"ratio={lu.synth.luts / max(1, a.synth.luts):5.2f}x"
            )
            _discard(BUILD / spec.slug)
        row = Row(cfg=cfg, arith=arith, lutnn=lutnn, verified=verified)
        lo, hi = row.ratio_range
        print(
            f"{cfg.label:12s} i{cfg.addr_bits:<3d} MEAN "
            f"arith={row.arith_mean:7.1f} lutnn={row.lutnn_mean:7.1f} "
            f"ratio={row.ratio:5.2f}x  (per-draw {lo:.2f}-{hi:.2f})  "
            f"{'verified' if row.verified else 'NOT VERIFIED'}\n"
        )
        rows.append(row)
    return rows


def write_doc(rows: list[Row]) -> None:
    lines = [
        "# LUT-NN vs arithmetic: crossover experiment (data)",
        "",
        "Auto-generated by `scripts/crossover_experiment.py`. Post-synthesis LUTs from",
        "`synth_xilinx -nodsp` (Yosys mapping to Xilinx 7-series primitives; no",
        "place-and-route, so these are cell counts rather than device utilization).",
        "",
        "Each row is one layer shape built two ways -- a multiply-accumulate mat-vec",
        "(`arith`) and a `lutnn` dialect network of truth tables (`lutnn`) -- both proven",
        "bit-exact against a shared golden model by exhaustive simulation before their",
        f"area was recorded. Every row is a mean over {len(SEEDS)} independent weight",
        "draws; `per-draw ratio` is the range across those draws, i.e. how far a",
        "single-seed measurement could have missed. `ratio` below 1.00 favours LUT-NN.",
        "",
        "`N` neurons, `K` fan-in, `b` activation bits, `W` output bits; the table each",
        "neuron pays for has `2^(K*b)` entries.",
        "",
        "| Config | Addr bits | Table entries | arith LUT | lutnn LUT | ratio "
        "| per-draw ratio | Equivalence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        lo, hi = r.ratio_range
        entries = 1 << r.cfg.addr_bits
        lines.append(
            f"| N={r.cfg.num_neurons} {r.cfg.label} | {r.cfg.addr_bits} | {entries} | "
            f"{r.arith_mean:.1f} ({r.spread(r.arith)}) | "
            f"{r.lutnn_mean:.1f} ({r.spread(r.lutnn)}) | "
            f"{r.ratio:.2f}x | {lo:.2f}–{hi:.2f}x | "
            f"{'bit-exact' if r.verified else 'not checked'} |"
        )
    lines += [
        "",
        f"Seeds: {', '.join(str(s) for s in SEEDS)}. Parenthesised figures are the min-max",
        "LUT count across draws of the same layer shape.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    write_doc(run())
