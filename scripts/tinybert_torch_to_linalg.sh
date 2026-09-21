#!/usr/bin/env bash
# Lower the TinyBERT Torch-dialect module to linalg-on-tensors with torch-mlir-opt.
#
# The same two stages torch_mlir.fx uses for its "linalg-on-tensors" output:
#   1. torchdynamo-export-to-torch-backend-pipeline
#        Torch IR -> the Torch "backend contract": ops decomposed to what the
#        next stage supports, shapes and dtypes refined.
#   2. torch-backend-to-linalg-on-tensors-backend-pipeline
#        backend contract -> linalg / arith / tensor / math on builtin tensors.
#
# Input: the module scripts/import_tinybert_torch_dialect.py writes.
#   *.mlir    text, but with NO weight data (structure only) -- fine for reading
#             and for checking the lowering, not for running.
#   *.mlirbc  bytecode WITH the weights (import script's --bytecode flag).
# The output format follows the output file's extension.
#
# Usage:
#   scripts/tinybert_torch_to_linalg.sh [-i INPUT] [-o OUTPUT] [-k] [-h]
#     -i INPUT   default: models/TinyBERT_General_4L_312D/tinybert_torch_dialect.mlir
#     -o OUTPUT  default: tinybert_linalg.<ext> next to the input, same extension
#     -k         also keep the stage-1 (Torch backend contract) IR, as
#                <output>.torch-backend.<ext>
#
# Environment:
#   TORCH_MLIR_OPT    path to torch-mlir-opt (default: $TORCH_MLIR_BUILD/bin/torch-mlir-opt)
#   TORCH_MLIR_BUILD  torch-mlir build dir (default: third_party/torch-mlir/build)
#
# Exits non-zero if either stage fails or any Torch op/type survives in the result.
set -euo pipefail

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
MODEL_DIR="$REPO/models/TinyBERT_General_4L_312D"
OPT="${TORCH_MLIR_OPT:-${TORCH_MLIR_BUILD:-$REPO/third_party/torch-mlir/build}/bin/torch-mlir-opt}"

IN="$MODEL_DIR/tinybert_torch_dialect.mlir"
OUT=""
KEEP=0

usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }

while getopts "i:o:kh" opt; do
  case "$opt" in
    i) IN="$OPTARG" ;;
    o) OUT="$OPTARG" ;;
    k) KEEP=1 ;;
    h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

[[ -x "$OPT" ]] || { echo "error: torch-mlir-opt not found or not executable: $OPT (set TORCH_MLIR_OPT)" >&2; exit 1; }
[[ -f "$IN" ]]  || { echo "error: input not found: $IN" >&2; echo "       generate it with scripts/import_tinybert_torch_dialect.py" >&2; exit 1; }

EXT="${IN##*.}"
[[ -n "$OUT" ]] || OUT="$(dirname "$IN")/tinybert_linalg.$EXT"

# Format flags follow the file extension: .mlirbc is bytecode, anything else is text.
fmt_flags() { if [[ "$1" == *.mlirbc ]]; then echo "--emit-bytecode"; fi; }

STAGE1='builtin.module(func.func(torch-match-quantized-custom-ops),torchdynamo-export-to-torch-backend-pipeline{extra-library=})'
STAGE2='builtin.module(torch-backend-to-linalg-on-tensors-backend-pipeline{allow-non-finites=true})'

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if (( KEEP )); then
  MID="${OUT%.*}.torch-backend.${OUT##*.}"
else
  MID="$TMP/stage1.${OUT##*.}"
fi

# Text input with no weight data: say so up front, so nobody mistakes the result for runnable.
if [[ "$IN" != *.mlirbc ]] && grep -q 'dense_resource<' "$IN" && ! grep -q '"0x' "$IN"; then
  echo "note: $IN has no weight data (structure only); the result will not either."
  echo "      For real weights: scripts/import_tinybert_torch_dialect.py --bytecode, then -i ....mlirbc"
fi

SECONDS=0
echo "[1/2] Torch -> Torch backend contract"
# shellcheck disable=SC2046  # fmt_flags is empty or a single flag, by construction
"$OPT" "$IN" --pass-pipeline="$STAGE1" $(fmt_flags "$MID") -o "$MID"

echo "[2/2] Torch backend contract -> linalg-on-tensors"
# shellcheck disable=SC2046
"$OPT" "$MID" --pass-pipeline="$STAGE2" $(fmt_flags "$OUT") -o "$OUT"

# Verify on a text rendering of the result with weights elided (cheap for either format):
# no Torch op or type may remain. Weight-resource *keys* contain the string "torch." (e.g.
# dense_resource<torch_tensor_312_torch.float32>), so those lines are excluded from the check.
"$OPT" "$OUT" --mlir-elide-resource-strings-if-larger=8 --mlir-elide-elementsattrs-if-larger=8 > "$TMP/out.txt"
LEFTOVER="$(grep -v 'dense_resource<' "$TMP/out.txt" | grep -cE '!torch|torch_c\.|^[[:space:]]*(%[^=]*= )?"?torch\.' || true)"
if [[ "$LEFTOVER" != "0" ]]; then
  echo "error: $LEFTOVER line(s) with Torch ops/types survived the lowering:" >&2
  grep -v 'dense_resource<' "$TMP/out.txt" | grep -E '!torch|torch_c\.|^[[:space:]]*(%[^=]*= )?"?torch\.' | head -5 >&2
  exit 1
fi

echo
echo "done in ${SECONDS}s -> $OUT ($(du -h "$OUT" | cut -f1))"
(( KEEP )) && echo "kept stage 1 -> $MID ($(du -h "$MID" | cut -f1))"
echo "no Torch ops or types remain. linalg-on-tensors op mix:"
grep -oE '\b(linalg|arith|tensor|math|cf|func)\.[a-z_]+' "$TMP/out.txt" | sort | uniq -c | sort -rn | head -14 | sed 's/^/  /'
