# Phase 1 findings

Scope: the back-end spine only. MLIR text in `hw`/`comb`/`seq` in, synthesizable
SystemVerilog out, verified in simulation and smoke-tested through synthesis. No
`lutnn` dialect, no optimization passes, no AMD toolchain.

---

## 1. The gate question

> **Does CIRCT parse, without modification, the MLIR text that xDSL prints for the
> `hw`/`comb`/`seq` dialects?**

### **Yes.**

13 of the 14 probed ops round-trip cleanly. The one exception, `seq.firreg`, is not
a syntax disagreement: xDSL 0.69.0 has no definition for that op at all, so it
fails at *xDSL's own parser*, before CIRCT is ever consulted. CIRCT parsed the
identical text in the control stage. On every op that xDSL can represent, the two
tools agree.

The stronger claim also holds: for all 13 passing ops, the SystemVerilog produced
via xDSL is **byte-identical** to the SystemVerilog produced from the original
source. The detour through xDSL changes nothing that reaches the hardware.

Per-op evidence, including the exact error text, is in
[`roundtrip-matrix.md`](roundtrip-matrix.md).

### How this was measured

Trusting a bare "it parsed" would have been too weak, so each op runs through six
stages ([`src/lutc/roundtrip.py`](../src/lutc/roundtrip.py)):

1. **CIRCT parses the source** — a control. Without it, a stage-4 failure could
   just mean the hand-written fixture was wrong.
2. **xDSL parses** the same text.
3. **xDSL prints** it back.
4. **CIRCT parses xDSL's output** — the gate.
5. **Verilog exports** from xDSL's output, through `lower-seq-to-sv` + ExportVerilog.
6. **Verilog is byte-identical** to the Verilog from the original source.

Stage 6 is what turns "accepted" into "equivalent". Stage 1 is what makes a
failure attributable.

---

## 2. Divergences found

### 2.1 Textual differences (all cosmetic, all accepted)

xDSL never reproduces the input byte-for-byte:

| Divergence | Source | xDSL output |
| --- | --- | --- |
| Top-level wrapper | implicit top-level module | explicit `builtin.module { ... }` |
| Port declarations | `in %a : i8` | `in %a: i8` (no space before the colon) |
| `comb.extract` type | `from 2 : (i8) -> i4` | `from 2 :  (i8) -> i4` (double space) |

None affect the parsed IR. Stage 6 proves it: the emitted Verilog is identical
either way. The double space in `comb.extract` is a cosmetic bug in xDSL's
declarative assembly format, worth an upstream one-liner but harmless here.

### 2.2 `seq.firreg` is missing from xDSL

```
ParseError: Operation seq.firreg is not registered
```

Not a blocker. `seq.compreg` covers the same ground for this project, with and
without synchronous reset, and both round-trip and simulate correctly. It is kept
in the corpus as an `xfail` so that a future xDSL that adds the op shows up as an
unexpected pass rather than going unnoticed.

### 2.3 The real gap is coverage, not correctness

The gate is about syntax agreement, and that is clean. The more consequential
finding is how *little* of CIRCT xDSL 0.69.0 models:

| Dialect | Ops in xDSL 0.69.0 |
| --- | --- |
| `comb` | 19 — `add, and, concat, divs, divu, extract, icmp, mods, modu, mul, mux, or, parity, replicate, shl, shrs, shru, sub, xor` |
| `hw` | 8 — `array_create, array_get, bitcast, constant, instance, module, module.extern, output` |
| `seq` | 3 — `clock_div, compreg, const_clock` |
| `sv` | **absent entirely** |

`comb` is effectively complete. `hw` covers what structural generation needs.
`seq` is the thin one, and `sv` is simply not there.

Three consequences for later phases, none of which affect the Phase 1 verdict:

* **No memory ops.** There is no `seq.hlmem`, `seq.firmem`, or equivalent. Phase 4's
  "LUT-vs-BRAM mapping" has nothing to target through xDSL today. Either those op
  definitions get added, or memories get expressed some other way.
* **No `sv` dialect.** Synthesis-attribute pragmas (`ram_style`, `dont_touch`)
  are carried by `sv.attributes` in CIRCT. Without the dialect there is no way to
  attach them from xDSL.
* **No `seq.firreg`.** Only relevant if FIRRTL-flavoured registers are wanted;
  `seq.compreg` is sufficient otherwise.

Adding an op to xDSL is a small IRDL class, not a fork — `seq.compreg` in xDSL is
about 45 lines. These are additions, not repairs.

### 2.4 Confirmation of the stated environment facts

Both independently re-checked in this environment:

* No xDSL transform imports `hw`, `comb`, or `seq` — these dialects are parse/print
  shells with no pass producing or consuming them.
* The string "verilog" does not appear anywhere in the `xdsl` package. There is no
  emitter.

So xDSL contributes **no** back-end capability. Its value to this project is the
dialect-definition and pass-rewriting framework, which is where Phase 4's
contribution lives — not its `hw`/`comb`/`seq` shells.

---

## 3. What was built and verified on top of the gate

| Result | Evidence |
| --- | --- |
| int8xint8 -> int32 matmul, generated as MLIR text, parameterized on shape | [`src/lutc/ir/matmul.py`](../src/lutc/ir/matmul.py) |
| Bit-exact vs a NumPy golden model, 1000 random vectors, N in {4, 8, 16} | `tests/test_matmul_sim.py` |
| Synchronous reset verified to actually clear the register | `test_sync_reset_forces_the_output_to_zero` |
| Survives Yosys at all three sizes | [`phase1-results.md`](phase1-results.md) |
| Generator emits only ops that passed the gate | `test_only_gated_ops_are_emitted` |

Stimulus deliberately includes the all-`-128` case, which is where sign extension
and the asymmetry of two's complement fail if they are going to.

Headline synthesis numbers (`synth_xilinx -nodsp`, untuned):

| Shape | MACs | LUT | FF |
| --- | --- | --- | --- |
| 4x4x4 | 64 | 13,600 | 512 |
| 8x8x8 | 512 | 118,080 | 2,048 |
| 16x16x16 | 4,096 | 975,360 | 8,192 |

With DSP inference left on, every multiplier becomes a DSP48E1 (64 / 512 / 4096)
and the LUT count drops to zero. Both are reported because either alone misleads.

---

## 4. Back-end recommendation

### Recommendation: **(a) print MLIR text from xDSL and hand it to CIRCT.**

One correction to how the option is phrased in the brief: nothing is "shelled" to
CIRCT. xDSL and CIRCT's Python bindings live in the *same process*, so the hand-off
is a Python string passed to `ir.Module.parse` — no subprocess, no temp file, no
`circt-opt` binary. See [`src/lutc/backend/verilog.py`](../src/lutc/backend/verilog.py).

### Why

**The gate passed, so the cheapest option is also a correct one.** Options (b) and
(c) are both costs incurred to solve a problem that measurement says does not
exist.

**Text is not the bottleneck.** Emitting the 16x16x16 design — MLIR generation plus
CIRCT parse, lower, and export — takes **17 ms** for 53 KiB of MLIR. Yosys spends
33 *seconds* on the same design. Serialization is roughly 0.05% of the flow. Trading
it for a tighter coupling would be optimizing the wrong end.

**Text is a debuggable seam.** Every intermediate is a file a human can read,
diff, and feed to `circt-opt` by hand. For a research compiler whose contribution
is a set of optimization passes, being able to inspect the IR before and after each
pass is worth more than the milliseconds.

**It keeps the two halves independent.** The back end takes a `str`. It does not
know or care whether that string came from a text generator (Phase 1), a `lutnn`
dialect lowering (Phase 3), or a hand-written file. The Phase 4 pass pipeline can be
built and rebuilt without the emitter ever changing.

### Why not (b), use CIRCT's Python builder and skip xDSL's `hw` dialect

This misreads which part of xDSL is load-bearing. The value of xDSL here is *not*
its `hw`/`comb`/`seq` shells — as section 2.4 shows, those contribute nothing. It is
the framework for defining the `lutnn` dialect and writing the rewrite passes that
constitute the research contribution. CIRCT's Python bindings expose IR
*construction*, not a pattern-rewrite driver; choosing (b) would mean either
writing the Phase 4 passes in C++ against CIRCT proper, or hand-rolling a rewrite
engine in Python. Both are far more expensive than the 17 ms this saves.

There is a narrower version of (b) worth keeping in mind: build the `lutnn` dialect
and passes in xDSL, but emit `hw`/`comb`/`seq` through CIRCT's builder rather than
through xDSL's shells. That would be a reasonable fallback *if* xDSL's dialects
turned out to be a liability. Right now they are not, and going through them keeps
the whole pipeline in one IR framework with one printer.

### Why not (c), patch xDSL's `hw`/`comb` printers

There is nothing to patch. The printers produce output CIRCT accepts, and the only
two cosmetic quirks found are harmless. The one genuine gap — missing ops — is an
*addition* (a new IRDL class), not a printer fix, and it is orthogonal to the
text-hand-off question.

If and when Phase 4 needs memory ops or `sv` attributes, the move is to add those
op definitions to xDSL, ideally upstream. That is compatible with (a) and does not
change the architecture.

### Conditions this recommendation depends on

The gate result is **specific to `pycde==0.11.0` / `xdsl==0.69.0`**. CIRCT's assembly
formats are not stable across releases, and the wheel version determines them.

| Risk | Mitigation, already in place |
| --- | --- |
| A pycde or xDSL upgrade silently breaks parsing | Both pinned exactly; transitive pins in `uv.lock` |
| A regression slips in unnoticed | The round-trip probe runs in CI on every push |
| The generator drifts onto an unprobed op | `test_only_gated_ops_are_emitted` fails the build |
| The committed matrix goes stale | CI regenerates it and fails on any diff |

Upgrading either package should be a deliberate change whose first step is
re-running `scripts/gen_roundtrip_matrix.py` and reading the diff.

---

## 5. Recommended next step

Phase 2 can proceed on the assumption that emitting `hw`/`comb`/`seq` text from
xDSL is a solved problem. The first thing worth doing before the `lutnn` dialect
lands is closing the `seq` coverage gap identified in 2.3 — specifically a memory
op — because it is the one place where the Phase 4 plan currently has no target to
lower to.

---

## Reproducing

```bash
uv sync --extra dev
uv run pytest
uv run python scripts/gen_roundtrip_matrix.py
uv run python scripts/run_synthesis.py
```
