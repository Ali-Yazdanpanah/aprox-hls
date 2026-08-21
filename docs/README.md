# Docs

Cross-phase documentation for the lutnn-compiler project. The `.html` files are
self-contained, styled reports — open them directly in a browser. Per-phase
deliverables (round-trip matrix, results, findings) live under each phase's own
`docs/` folder.

## Project overview

- [`project-brief.html`](reports/project-brief.html) — **start here.** Motivation
  (low-bit LLMs → LUT hardware), what's built, and the plan.
- [`architecture.md`](architecture.md) — the compiler architecture and the
  xDSL → CIRCT seam (Mermaid diagrams).
- [`architecture-flow.html`](reports/architecture-flow.html) — a flowchart of the
  architecture as built plus where it's headed (the planned extensions).
- [`roadmap.html`](reports/roadmap.html) — the path from the current spine to the
  Phase 4 research contribution.

## For engineers changing the code

- [`dev-guide.html`](reports/dev-guide.html) — **the developer onboarding.** Mental
  model, repo map, full API reference for the core and both phases, setup, change
  recipes, and the invariants not to break. Enough to start modifying the repo.

## Phase reports

- [`phase1-stage-reports.html`](reports/phase1-stage-reports.html) — Phase 1
  (back-end spine) stage-by-stage retrospective.
- [`phase2-report.html`](reports/phase2-report.html) — Phase 2 groundwork: the
  lookup-table primitive, proven bit-exact.
- [`sharing-report.html`](reports/sharing-report.html) — the table-sharing result:
  identical and NPN-permutation sharing both give 0% LUTs, why, and what remains.

## Reference

- [`toolchain.html`](reports/toolchain.html) — the tools involved at each stage and
  what each is responsible for.
- [`lut-nn-triage.html`](reports/lut-nn-triage.html) — competitive map of LUT-based NN
  FPGA inference (LogicNets, PolyLUT, NeuraLUT, NeuraLUT-Assemble, DWN …) and
  where this project's contribution must land.

> The HTML reports are point-in-time snapshots generated during development.
> The source of truth for current status is always the code, the tests, and each
> phase's `README.md`.
