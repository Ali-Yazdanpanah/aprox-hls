# Aequitas compiler structure

The MLIR/CIRCT backend of Aequitas: the `fpga` dialect, the conversions between it and its
neighbours, and the `lutnn-hw-opt` driver. This document says where things live and where the
boundaries between *analysis*, *decision* and *conversion* are.

## Kinds of pass, and where each lives

| Kind | Question it answers | Reads / writes | Where |
|---|---|---|---|
| **Dialect (fpga) transformation** | "Rewrite this fpga op into another form of fpga, or record how it will be built." | fpga -> fpga | `lib/FPGA/Transforms/` |
| **Conversion** | "Take this already decided fpga operation and express it in another dialect." | fpga -> hw/comb/seq, fpga -> Calyx, linalg -> fpga | `lib/Conversion/<Source>To<Target>/` |
| **Selection / scheduling** | "Which implementation is best under this cost model and budget?" | (decides) | *does not exist yet* |

* **`FPGA/Transforms`: same-dialect decomposition, approximation-plan application and mapping.**
  Nothing leaves the fpga dialect. `ApplyLUTLinearPlan` (`convert-fpga-matmul-lutllm-to-fpga`)
  replaces an `fpga.matmul {lut, lutllm, plan}` by `fpga.centroid_encode` + `fpga.lut_accumulate`;
  it applies an existing plan, generates none, and is approximate only because a plan is explicitly
  present. `MapLUTLinear` (`fpga-lutllm-map`) and `MapMatmul` (`fpga-matmul-map`) only add mapping
  attributes (`impl`, `tile_outputs`, `lut_method`, `da_group`) and never overwrite one.
* **`Conversion/FPGAToHW`: cross-dialect lowering from fpga operations to hw/comb/seq**
  (LUT-linear engine, distributed arithmetic).
* **`Conversion/FPGAToCalyx`: cross-dialect lowering from fpga operations to Calyx.**

Whether a pass is a *dialect conversion* is an architectural question (does it cross dialects?), not
a question of which MLIR infrastructure it is written with. A pass may use MLIR's
`ConversionPattern` / `applyPartialConversion` machinery to rewrite ops and still belong under
`FPGA/Transforms` if its input and output are the same dialect; conversely a conversion may be a
plain walk. Directory placement follows the dialects touched.

A conversion never chooses. An op whose decision is missing (`impl`, `lut_method`, `da_group`,
`tile_outputs`, ...) is rejected with a diagnostic; nothing is assumed. The two `Map*` passes today
only copy decisions from pass options into the IR: they are the entry point for a future selection
pass, not that pass. A `Scheduling/` tree (`include/Scheduling`, `lib/Scheduling`) is to be
introduced when a real cost model or automatic selection exists, and must not live under
`Conversion/`. ("Transforms" here means ordinary C++ passes, not MLIR's Transform dialect.)

## Directory layout

```text
include/
  FPGA/                       the fpga dialect: ops, enums, verifiers' declarations
    LutllmBuilder.h           builds the encode + accumulate fpga ops of a LUT-LLM layer
                              (shared by every front end that produces such a layer)
    Transforms/               Passes.td / Passes.h: the fpga -> fpga passes (FPGATransforms)
  Conversion/
    Passes.td / Passes.h      ONE tablegen file for all conversion passes (Passes.h.inc,
                              FPGAConversion), and the registration header
    FPGAToCalyx/              public declarations: pass, pattern populators, CalyxBuilder.h
    FPGAToHW/                 public declarations of the fpga -> hw pass and pattern sets
    CalyxToHW/                the float-unit companions of --lower-calyx-to-hw
    LinalgToFPGA/             public declarations (patterns, target, pass)
  Lutnn/                      the LUTNN spec-op / torch front-end passes (own Passes.td)

lib/
  FPGA/                       the dialect implementation
    Transforms/               same-dialect passes (MLIRFPGATransforms)
      ApplyLUTLinearPlan.cpp  fpga.matmul {lut, lutllm, plan} -> centroid_encode + lut_accumulate
                              (approximate by design: it applies the plan, generates none)
      MapLUTLinear.cpp        fpga-lutllm-map: search impl, tile_outputs
      MapMatmul.cpp           fpga-matmul-map: impl, lut_method, da_group
  Conversion/
    FPGAToCalyx/              fpga -> Calyx (a component per function)
      FPGAToCalyx.cpp         the pass: orchestrates the patterns below as one full conversion
      CalyxBuilder.cpp        scaffolding shared by the lowerings: component, memory ports, groups
      Lowerings/              one file per operator family
        Matmul.cpp            fpga.matmul / fpga.batch_matmul (impl = dsp)
        Elementwise.cpp       fpga.add / mul / and
        Transpose.cpp         fpga.transpose
    FPGAToHW/                 fpga -> hw / comb / seq
      DAG/                    reusable algorithm, no pass registration
        CentroidDAG.{h,cpp}   the reduced ordered decision DAG of the nearest-centroid function
                              (private to this library)
      Lowerings/
        LUTLinearToHW.cpp     centroid_encode + lut_accumulate (impl = dag) -> streaming engine
        DAToHW.cpp            fpga.matmul {lut, da} -> bit-plane-serial distributed arithmetic
    CalyxToHW/
      FloatUnits/             calyx-externalize-float-cells (Calyx -> Calyx, before
                              --lower-calyx-to-hw) and hw-instantiate-float-units (hw -> hw, after)
    LinalgToFPGA/             linalg -> fpga (matchers, lowering patterns, chain recognizers)
  Lutnn/                      spec op / torch op -> fpga (or -> hw)

tools/lutnn-hw-opt/           the driver; links every library above
test/                         mirrors lib/: FPGA/, FPGA/Transforms/, Conversion/<Path>/[Lowerings]/...
docs/                         this file
examples/                     inputs and runnable flows (matmul, da, lutllm, ...)
```

## Dependencies between libraries

```
MLIRFPGA  <-  MLIRFPGATransforms, MLIRFPGAToHW, MLIRFPGAToCalyx, MLIRLinalgToFPGA, LutnnCIRCT
CIRCT Calyx/HW  <-  MLIRFPGAToCalyx, MLIRCalyxToHW
CIRCT HW/Comb/Seq  <-  MLIRFPGAToHW
```

Only `MLIRFPGAToCalyx` and `MLIRCalyxToHW` depend on Calyx; the dialect itself does not. There are
no dependencies between the conversion libraries, and `MLIRFPGATransforms` depends on the dialect only.

## Rules kept by this layout

1. A conversion translates an already decided representation into another IR.
1a. A pass whose input and output are both the fpga dialect is a dialect transformation (`FPGA/Transforms`), not a conversion.
2. Reusable algorithms (`DAG/CentroidDAG`, `CalyxBuilder`, `LutllmBuilder.h`) do not register passes.
3. Public declarations are under `include/`; what only one library uses (`CentroidDAG.h`) is private under `lib/`.
4. Tests mirror the implementation directory they exercise.
5. The `fpga` dialect must stay on every path: nothing lowers a LUT-LLM or DA layer to hw without
   passing through its ops.

## Names retained on purpose

* Pass arguments, options, dialect and attribute names (`convert-fpga-to-calyx`, `fpga-lutllm-map`,
  `lutnn.float_units`, `lutnn.centroid_linear_lutllm`, ...), the tool name `lutnn-hw-opt`, and the C++
  namespaces (`mlir`, `mlir::lutnn`, `mlir::fpga_hw`, ...): they are user-visible interfaces.
* The LUTNN domain terms (LUT-LLM, lutc, the `Lutnn` front-end directory) name a method and a
  representation, not the project.
* `lib/Lutnn` and `include/Lutnn` keep their place: they hold the front ends of the spec op and the
  torch op. Moving them under `Conversion/` (as `LutnnToFPGA`, `LutnnToHW`, `TorchToFPGA`) is left as
  follow-up; their tests already sit in `test/Conversion/LutnnToFPGA` and `test/Conversion/TorchToFPGA`.
