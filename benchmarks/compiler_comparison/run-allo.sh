#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="$ROOT/results/allo"
mkdir -p "$OUT"
python "$ROOT/allo_projection.py" > "$OUT/projection.cpp"

