"""TinyBERT (4 layers, 312 wide) with its 24 encoder Linears in LUT-LLM's own format, traced to the torch dialect.

Every query / key / value / attention-output / FFN-up / FFN-down Linear becomes lutnn::lutllm_linear
(lutc/torch_ops.py): FP32 activation codebooks, one per pair position (64 centroids of 2), 16 weight
centroids per group of 512 output vectors, INT8 (uint8 + zero point) product tables per (pair position,
output block), one per-tensor scale. Everything else (embeddings, attention, softmax, LayerNorm, GELU,
pooler) stays FP32, as in LUT-LLM.

THE TABLES ARE DUMMY DATA (random, seed 0): the point is the shape of the compiled IR, not accuracy.
The real ones come from LUT-LLM's training recipe (scripts/tinybert_lutllm.py, QAT + GPTVQ).

    PYTHONPATH=<torch-mlir python_packages/torch_mlir> python export_tinybert.py --out tinybert.raw.mlir [--seq 16]
"""
import argparse
import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "models" / "TinyBERT_General_4L_312D"
V, CA, CW, OUT_GROUP = 2, 64, 16, 512
LINEARS = ["attention.self.query", "attention.self.key", "attention.self.value",
           "attention.output.dense", "intermediate.dense", "output.dense"]


def load_ops():
    spec = importlib.util.spec_from_file_location("lutnn_torch_ops", ROOT / "lutc" / "torch_ops.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dummy_lutllm(ops, lin: torch.nn.Linear, gen: torch.Generator):
    n, k = lin.out_features, lin.in_features
    g = k // V
    nb = -(-n // OUT_GROUP)
    return ops.LutllmLinear(
        codebooks=torch.randn(g, CA, V, generator=gen),
        weight_assignment=torch.randint(0, CW, (n, g), generator=gen),
        tables=torch.randint(0, 256, (g, nb, CA, CW), generator=gen, dtype=torch.uint8),
        bias=lin.bias.detach().clone(),
        scale=1e-3, zero_point=128, output_group=OUT_GROUP)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq", type=int, default=16)
    args = ap.parse_args()
    from torch_mlir import fx
    from transformers import BertModel

    ops = load_ops()
    model = BertModel.from_pretrained(str(MODEL), attn_implementation="eager").eval()
    # torch-mlir's frozen importer cannot see non-persistent buffers (position_ids, token_type_ids);
    # making them persistent changes no math (as in scripts/import_tinybert_torch_dialect.py).
    for module in model.modules():
        module._non_persistent_buffers_set.clear()
    gen = torch.Generator().manual_seed(0)
    swapped = 0
    for layer in model.encoder.layer:
        for path in LINEARS:
            parent_path, attr = path.rsplit(".", 1)
            parent = layer.get_submodule(parent_path)
            setattr(parent, attr, dummy_lutllm(ops, getattr(parent, attr), gen))
            swapped += 1

    ids = torch.randint(0, model.config.vocab_size, (1, args.seq), generator=gen)
    mask = torch.ones(1, args.seq, dtype=torch.int64)

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).pooler_output

    w = Wrapper(model).eval()
    with torch.no_grad():
        y = w(ids, mask)
    mod = fx.export_and_import(w, ids, mask, func_name="tinybert", output_type="raw")
    args.out.write_text(mod.operation.get_asm(large_elements_limit=None))
    print(f"{swapped} Linears -> lutnn::lutllm_linear; eager output {tuple(y.shape)}; wrote {args.out}")


if __name__ == "__main__":
    main()
