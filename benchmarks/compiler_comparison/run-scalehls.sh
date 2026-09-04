#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/results/scalehls"
mkdir -p "$OUT"

cgeist "$ROOT/scalehls_projection.c" \
  -function=projection -S -memref-fullrank -raise-scf-to-affine \
  > "$OUT/projection.mlir"

scalehls-opt "$OUT/projection.mlir" -debug-only=scalehls \
  -scalehls-dse-pipeline="top-func=projection target-spec=$ROOT/scalehls-config.json" \
  2> "$OUT/dse.log" \
  | scalehls-translate -scalehls-emit-hlscpp \
  > "$OUT/projection_dse.cpp"

