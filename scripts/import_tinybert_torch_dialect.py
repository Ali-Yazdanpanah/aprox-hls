"""Import the whole TinyBERT model into the Torch dialect, and write it to disk.

Loads models/TinyBERT_General_4L_312D (see SOURCE.txt there), runs it through
``torch.export`` and torch-mlir's FX importer, verifies the resulting module,
prints an op histogram, and writes the IR next to the weights as
``tinybert_torch_dialect.mlir``.

The text file has **no weight data**: its ``{-# ... #-}`` resource section is
empty, so it is structure only -- for reading, not for running. Pass
``--bytecode`` to also write ``tinybert_torch_dialect.mlirbc``, the same module
*with* the 71 weight tensors (~57 MB, and torch-mlir-opt reads it directly).

Needs, in one Python environment: ``torch`` and ``transformers`` (neither is
one of this project's main dependencies; use a separate venv, as
lutc/torch_ops.py's docstring says) and this project's own torch-mlir build's
Python bindings (see mlir/README.md), located via ``--torch-mlir-python-packages``
or $TORCH_MLIR_PYTHON_PACKAGES.

Usage::

    python scripts/import_tinybert_torch_dialect.py [--seq 128] [--attn eager|sdpa]
"""

from __future__ import annotations

import argparse
import collections
import io
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO / "models" / "TinyBERT_General_4L_312D"
TORCH_MLIR_BUILD = Path(os.environ.get("TORCH_MLIR_BUILD", REPO / "third_party/torch-mlir/build"))
DEFAULT_BINDINGS = str(TORCH_MLIR_BUILD / "tools/torch-mlir/python_packages/torch_mlir")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seq", type=int, default=128, help="sequence length (static)")
    parser.add_argument("--attn", choices=("eager", "sdpa"), default="eager",
                        help="HF attention implementation; both import cleanly")
    parser.add_argument("--torch-mlir-python-packages",
                        default=os.environ.get("TORCH_MLIR_PYTHON_PACKAGES", DEFAULT_BINDINGS))
    parser.add_argument("--out", type=Path, default=MODEL_DIR / "tinybert_torch_dialect.mlir")
    parser.add_argument("--bytecode", nargs="?", const=MODEL_DIR / "tinybert_torch_dialect.mlirbc",
                        type=Path, default=None, metavar="PATH",
                        help="also write the module WITH weights as MLIR bytecode")
    args = parser.parse_args()

    if not (MODEL_DIR / "pytorch_model.bin").exists():
        sys.exit(f"missing weights: fetch them first (see {MODEL_DIR}/SOURCE.txt)")
    sys.path.insert(0, args.torch_mlir_python_packages)

    import torch
    from torch_mlir import fx
    from transformers import BertModel

    model = BertModel.from_pretrained(str(MODEL_DIR), attn_implementation=args.attn).eval()

    # torch-mlir's frozen importer maps buffers through state_dict(), which omits
    # non-persistent buffers (BERT's position_ids / token_type_ids), and then fails
    # with "Could not find state mapping for buffer". Making them persistent
    # changes no math, only whether the importer can see them.
    for module in model.modules():
        module._non_persistent_buffers_set.clear()

    class Wrap(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids, return_dict=False)[0]

    wrapped = Wrap(model)
    ids = torch.randint(0, model.config.vocab_size, (1, args.seq))
    mask = torch.ones(1, args.seq, dtype=torch.int64)
    token_types = torch.zeros(1, args.seq, dtype=torch.int64)

    ir_module = fx.export_and_import(wrapped, ids, mask, token_types)
    ir_module.operation.verify()

    histogram: collections.Counter[str] = collections.Counter()

    def walk(op) -> None:
        histogram[op.name] += 1
        for region in op.regions:
            for block in region.blocks:
                for inner in block.operations:
                    walk(inner.operation)

    walk(ir_module.operation)
    print(f"verified; {sum(histogram.values())} ops, "
          f"{histogram.get('torch.operator', 0)} torch.operator fallbacks")
    for name, count in histogram.most_common(12):
        print(f"  {count:6d}  {name}")

    buf = io.StringIO()
    ir_module.operation.print(file=buf, large_elements_limit=8, large_resource_limit=8)
    args.out.write_text(buf.getvalue())
    print(f"wrote {args.out} ({len(buf.getvalue()) / 1e6:.2f} MB, structure only: no weight data)")

    if args.bytecode is not None:
        with open(args.bytecode, "wb") as f:
            ir_module.operation.write_bytecode(f)
        print(f"wrote {args.bytecode} ({args.bytecode.stat().st_size / 1e6:.1f} MB, with weights)")


if __name__ == "__main__":
    main()
