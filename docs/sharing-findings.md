# Table sharing: two experiments, one conclusion

**Question.** Can sharing neuron tables at the IR level reduce FPGA LUTs? Two
flavors were tested: exact identical-table sharing, and NPN sharing (tables equal
up to an input-field permutation — a symmetry a structural-hashing synthesizer
cannot merge).

> **Archived result.** The code behind this study (`layer.py`, `npn.py`, and the
> experiment script) was removed once the answer was settled — the conclusion below
> is definitive and structural, so re-running it would cost time and tell us nothing
> new. The numbers are preserved here; `git log` has the implementation if the
> sequential/BRAM regime ever makes P-class counting relevant again.

## Results

Ternary-weighted neurons behind one shared address bus, post `synth_xilinx -nodsp`:

| Config | Neurons | Unique tables | P-classes | Naive LUT | Shared LUT | NPN LUT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32n / K6 | 32 | 16 | 6 | 50 | 50 | 50 |
| 64n / K6 | 64 | 19 | 7 | 107 | 107 | 107 |
| 64n / K8 | 64 | 42 | 10 | 227 | 227 | 227 |

Both experiments give **0%**. Exact sharing dedups 32 neurons to 16 tables;
NPN sharing goes further, collapsing them to as few as **6 P-classes** — the
permutation symmetry is real and large. Neither changes the LUT count at all.

## The conclusion: sharing can't reduce LUTs in a fully-unrolled design

The two zeros are the same fact seen twice, and it generalizes:

**In a fully-unrolled, combinational LUT-NN, IR-level table sharing — identical or
NPN — cannot reduce LUTs.** The reason is structural, not a tooling artifact:

- Every one of the N neurons runs in parallel, so each needs its **own logic cone**
  in hardware. Sharing a *module* in the netlist does not create shared *hardware*:
  synthesis either flattens it (re-specializing each instance back to its own
  function) or replicates the instance. Either way, N parallel neurons cost N cones.
- A table whose address is ≤ 6 bits is **one LUT6 per output bit**, and a LUT6
  **absorbs any input permutation for free** — the permutation is just a pin/truth-table
  relabeling. So a table and its permuted twin map to the same number of LUTs whether
  or not we share them.
- Sharing reduces the **description**, not the **circuit**. Yosys already erases the
  description-level redundancy (that is the first 0%); NPN redundancy is invisible at
  the LUT level for the same reason (the second 0%).

Only **sequential reuse** — time-multiplexing one physical unit, or a shared memory
read — turns description-level sharing into hardware savings, and that trades away
the single-cycle latency that is the entire point of this design style.

## What this means for the project

- **Drop cross-table sharing as a LUT-reduction lever.** Identical and NPN sharing
  are both ruled out, for a clear structural reason. This also explains the
  literature: the 2025 survey lists cross-table/inter-layer sharing only as
  *speculative future work*, and the real compile-time tools (CompressedLUT,
  ReducedLUT) instead shrink **each table** — which does cut LUTs, because it makes
  the individual cone smaller.
- **The remaining compile-time levers are two:**
  1. **Within-table compression** — don't-cares + decomposition (ReducedLUT /
     CompressedLUT). Proven to work (up to 1.63× / 36–39% on JSC), but already owned;
     our angle there would be to extend or compose, not reinvent.
  2. **The sequential / BRAM regime** — deliberately trade latency for area by
     time-multiplexing shared tables or mapping them to block RAM. This is where the
     large NPN redundancy we measured (6 classes vs 16 tables) could finally pay off,
     because a shared physical unit *is* reused. Unstudied for this family.

The NPN machinery itself (`npn.py`) is not wasted: the P-class count is exactly the
number of distinct physical tables a time-multiplexed or BRAM-backed design would
need to store, so it directly quantifies the opportunity in lever (2).
