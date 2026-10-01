"""Globally shared centroid DAGs on a Qwen3 model: how few shared codebooks keep accuracy?

LUT-LLM (Qwen3-1.7B on V80) encodes every Linear input pair against its own 64-centroid codebook with a
runtime search: 6,144 codebooks per layer (q/k/v input, o_proj input, gate/up input, down_proj input, one
per activation pair), 172,032 for the model. A compiled DAG replaces the search, but one DAG per codebook
does not fit on chip (docs: ~23-49 kbit per DAG). This experiment tests the alternative: one global pool
of R shared codebooks (so R DAGs), each position keeping only its own INT8 scale and a pool index.

Pipeline (activation side only; weights stay in the model's dtype):
  1. calibration: capture S sampled tokens of every Linear-group input on WikiText-2 train text; each
     activation pair position gets a scale (max |x| / 127) and its INT8 code samples
  2. per-position features: a 16x16 density histogram of its codes (sqrt-normalized)
  3. pool assignment: k-means on the features into R groups
  4. pool codebooks: L-infinity k-means (64 centroids, midrange update, as scripts/coquant_codebook.py)
     on each group's pooled code samples
  5. evaluation: WikiText-2 test perplexity with every Linear input replaced by its nearest (L-infinity)
     centroid in its assigned codebook, decoded with the position's own scale

Configurations: fp (no replacement), int8 (codes only, no centroids), exact (one codebook per position,
LUT-LLM's setting on INT8 codes), and pool R for each R in --pools. DAG storage per configuration is
estimated from the TinyBERT measurement (56.3 kbit per representative DAG, clustered-64 compact) plus
per-position metadata (pool index + 16-bit scale); it is an estimate until Qwen DAGs are compiled.

  python scripts/qwen_shared_dag.py --model Qwen/Qwen3-1.7B            # needs the model and wikitext-2-raw-v1
  python scripts/qwen_shared_dag.py --smoke                            # tiny random Qwen3, random tokens
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DAG_KBIT = 56.3          # measured: 3,602,600 bits / 64 representative DAGs (TinyBERT Q input, compact refs)
GROUPS = {"qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), "o": ("self_attn.o_proj",),
          "gate_up": ("mlp.gate_proj", "mlp.up_proj"), "down": ("mlp.down_proj",)}


# ---------------------------------------------------------------- batched L-infinity k-means

def assign_linf(points: torch.Tensor, cents: torch.Tensor) -> torch.Tensor:
    """points [B, P, 2], cents [B, K, 2] -> nearest index [B, P] (L-infinity, lowest index on ties)."""
    d = (points[:, :, None, :] - cents[:, None, :, :]).abs().amax(-1)
    return d.argmin(-1)


def batched_kmeans(points: torch.Tensor, k: int = 64, iters: int = 12, seed: int = 0,
                   init: torch.Tensor | None = None, round_out: bool = True) -> torch.Tensor:
    """L-infinity Lloyd's with the midrange update, for B independent codebooks at once. points [B, P, 2];
    init [B, k, 2] warm-starts the centroids."""
    B, P, _ = points.shape
    if init is not None:
        cents = init.clone().float()
    else:
        g = torch.Generator().manual_seed(seed)
        pick = torch.stack([torch.randperm(P, generator=g)[:k] for _ in range(B)]) if P >= k else \
            torch.randint(0, P, (B, k), generator=g)
        cents = torch.gather(points, 1, pick[:, :, None].expand(-1, -1, 2)).clone()
    for _ in range(iters):
        a = assign_linf(points, cents)                                   # [B, P]
        idx = (a + torch.arange(B)[:, None] * k).reshape(-1)[:, None].expand(-1, 2)
        flat = points.reshape(-1, 2)
        lo = torch.full((B * k, 2), float("inf"))
        hi = torch.full((B * k, 2), float("-inf"))
        lo.scatter_reduce_(0, idx, flat, reduce="amin", include_self=True)
        hi.scatter_reduce_(0, idx, flat, reduce="amax", include_self=True)
        live = torch.isfinite(lo).all(1)
        c = cents.reshape(-1, 2)
        c[live] = (lo[live] + hi[live]) / 2
        cents = c.reshape(B, k, 2)
    # inputs must be INT8 (the DAG's address domain); centroids need not be: round_out=False keeps them real
    return (torch.round(cents) if round_out else cents).clamp(-128, 127)


def feature_kmeans(feat: torch.Tensor, r: int, iters: int = 15, seed: int = 0) -> torch.Tensor:
    """Plain L2 k-means on per-position features; returns the group index of every position."""
    g = torch.Generator().manual_seed(seed)
    cent = feat[torch.randperm(feat.shape[0], generator=g)[:r]].clone()
    for _ in range(iters):
        a = torch.cat([torch.cdist(feat[i:i + 8192], cent).argmin(1) for i in range(0, feat.shape[0], 8192)])
        s = torch.zeros_like(cent).index_add_(0, a, feat)
        n = torch.bincount(a, minlength=r).clamp(min=1)[:, None]
        cent = torch.where(n > 0, s / n, cent)
    return a


# ---------------------------------------------------------------- model plumbing

def group_modules(model):
    layers = model.model.layers
    return [{g: [layer.get_submodule(n) for n in names] for g, names in GROUPS.items()} for layer in layers]


def calibrate(model, batches, samples: int, seed: int = 0):
    """Per group: scales [npos] and INT8 code samples [npos, S, 2]."""
    mods = group_modules(model)
    store = {}
    g = torch.Generator().manual_seed(seed)

    def hook(key):
        def f(_m, inputs):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            st = store.setdefault(key, dict(amax=torch.zeros(x.shape[1]), rows=[], seen=0))
            st["amax"] = torch.maximum(st["amax"], x.abs().amax(0))
            # running uniform subset of at most `samples` token rows (memory stays bounded for long calibration)
            st["seen"] += x.shape[0]
            pool = torch.cat(st["rows"] + [x]) if st["rows"] else x
            keep = min(samples, pool.shape[0])
            st["rows"] = [pool[torch.randperm(pool.shape[0], generator=g)[:keep]]]
        return f

    hs = [m[gname][0].register_forward_pre_hook(hook((li, gname))) for li, m in enumerate(mods) for gname in GROUPS]
    with torch.inference_mode():
        for b in batches:
            model.model(input_ids=b)   # decoder only: the hooks are inside the layers; skip the 151,936-wide lm_head
    for h in hs:
        h.remove()
    out = {}
    for key, st in store.items():
        x = torch.cat(st["rows"])
        x = x[torch.randperm(x.shape[0], generator=g)[:samples]]
        pair_max = st["amax"].reshape(-1, 2).amax(1).clamp(min=1e-8)
        scale = pair_max / 127
        codes = torch.round(x.reshape(x.shape[0], -1, 2) / scale[None, :, None]).clamp(-127, 127)
        out[key] = dict(scale=scale, codes=codes.transpose(0, 1).contiguous())      # [npos, S, 2]
    return out


def density_features(codes: torch.Tensor, bins: int = 16) -> torch.Tensor:
    """codes [N, S, 2] -> sqrt-normalized 2-D histogram [N, bins*bins] over the INT8 code grid."""
    out = []
    for i in range(0, codes.shape[0], 8192):          # chunked: the int64 cell index is 4x the codes' size
        q = ((codes[i:i + 8192] + 128) * bins / 256).long().clamp(0, bins - 1)
        cell = q[..., 0] * bins + q[..., 1]
        h = torch.zeros(cell.shape[0], bins * bins).scatter_add_(1, cell, torch.ones_like(cell, dtype=torch.float))
        out.append((h / codes.shape[1]).sqrt())
    return torch.cat(out)


class Replacer:
    """Forward pre-hooks replacing each Linear-group input by its nearest centroid (per position codebook)."""

    def __init__(self, model, books: dict | None, calib: dict, mode: str):
        self.handles = []
        for li, m in enumerate(group_modules(model)):
            for gname, mods in m.items():
                key = (li, gname)
                scale = calib[key]["scale"]
                cb = books[key] if books is not None else None           # [npos, 64, 2] INT8 codes
                for mod in mods:
                    self.handles.append(mod.register_forward_pre_hook(self._hook(scale, cb, mode)))

    @staticmethod
    def _hook(scale, cb, mode):
        def f(_m, inputs):
            x = inputs[0]
            shp = x.shape
            xf = x.float().reshape(-1, shp[-1] // 2, 2)
            codes = torch.round(xf / scale[None, :, None]).clamp(-127, 127)
            if mode == "int8":
                y = codes
            else:
                y = torch.empty_like(codes)
                for i in range(0, codes.shape[0], 64):
                    c = codes[i:i + 64]                                   # [t, npos, 2]
                    d = (c[:, :, None, :] - cb[None]).abs().amax(-1)      # [t, npos, 64]
                    y[i:i + 64] = torch.gather(cb[None].expand(c.shape[0], -1, -1, -1), 2,
                                               d.argmin(-1)[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
            return ((y * scale[None, :, None]).reshape(shp).to(x.dtype),)
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


def perplexity(model, batches) -> float:
    nll, n = 0.0, 0
    with torch.inference_mode():
        for b in batches:
            out = model(input_ids=b, labels=b)
            nll += float(out.loss) * (b.numel() - b.shape[0])
            n += b.numel() - b.shape[0]
    return math.exp(nll / n)


# ---------------------------------------------------------------- main

def load(args):
    if args.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(0)
        cfg = Qwen3Config(vocab_size=512, hidden_size=64, intermediate_size=192, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=256)
        model = Qwen3ForCausalLM(cfg).eval()
        g = torch.Generator().manual_seed(1)
        mk = lambda n: [torch.randint(0, 512, (1, args.seq_len), generator=g) for _ in range(n)]   # noqa: E731
        return model, mk(args.calib_seqs), mk(args.eval_seqs)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # load in the checkpoint's own dtype (bfloat16) and cast afterwards: on this Windows setup, converting
    # to float32 inside from_pretrained crashes intermittently with an access violation (2 of 3 standalone
    # loads), while the bfloat16 load then .float() succeeded every time
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = model.to(getattr(torch, args.dtype)).eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")

    def chunks(split, n):
        ids = tok("\n\n".join(ds[split]["text"]), return_tensors="pt").input_ids[0]
        return [ids[i * args.seq_len:(i + 1) * args.seq_len][None] for i in range(n)]
    return model, chunks("train", args.calib_seqs), chunks("test", args.eval_seqs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--smoke", action="store_true", help="tiny random Qwen3 and random tokens (no downloads)")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--calib-seqs", type=int, default=8)
    ap.add_argument("--eval-seqs", type=int, default=32)
    ap.add_argument("--samples", type=int, default=256, help="calibration samples per position")
    ap.add_argument("--pools", default="64,256,1024,4096")
    ap.add_argument("--no-exact", action="store_true", help="skip the per-position (LUT-LLM) baseline")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/measurements/qwen-shared-dag--wikitext2.json")
    args = ap.parse_args()
    torch.manual_seed(0)

    model, calib_b, eval_b = load(args)
    t0 = time.time()
    calib = calibrate(model, calib_b, args.samples)
    keys = sorted(calib)
    npos = {k: calib[k]["codes"].shape[0] for k in keys}
    total = sum(npos.values())
    print(f"calibrated {total:,} pair positions ({len(keys)} groups) in {time.time() - t0:.0f} s", flush=True)
    allcodes = torch.cat([calib[k]["codes"] for k in keys])              # [total, S, 2]
    feat = density_features(allcodes)

    rows = []

    def run(label, books, mode, dag_count):
        t = time.time()
        rep = Replacer(model, books, calib, mode) if mode != "fp" else None
        try:
            ppl = perplexity(model, eval_b)
        finally:
            if rep:
                rep.remove()
        meta_bits = total * ((math.ceil(math.log2(dag_count)) if dag_count and dag_count < total else 0) + 16)
        dag_mbit = (dag_count * DAG_KBIT * 1e3 + meta_bits) / 1e6 if dag_count else 0.0
        rows.append(dict(config=label, perplexity=ppl, dags=dag_count, est_dag_storage_mbit=dag_mbit,
                         seconds=time.time() - t))
        print(f"{label:14s} ppl {ppl:10.3f}   DAGs {dag_count or 0:>8,}   est. storage {dag_mbit:10,.1f} Mbit"
              f"   ({time.time() - t:.0f} s)", flush=True)

    def split(cb_all):
        out, i = {}, 0
        for k in keys:
            out[k] = cb_all[i:i + npos[k]]
            i += npos[k]
        return out

    run("fp", None, "fp", 0)
    run("int8 codes", None, "int8", 0)
    if not args.no_exact:
        cb = torch.cat([batched_kmeans(allcodes[i:i + 128]) for i in range(0, total, 128)])
        run("exact", split(cb), "cent", total)
    for r in [int(v) for v in args.pools.split(",")]:
        r = min(r, total)
        grp = feature_kmeans(feat, r)
        pool_pts = []
        g = torch.Generator().manual_seed(r)
        for j in range(r):
            members = (grp == j).nonzero()[:, 0]
            if members.numel() == 0:
                members = torch.randint(0, total, (1,), generator=g)
            pts = allcodes[members].reshape(-1, 2)
            pool_pts.append(pts[torch.randint(0, pts.shape[0], (8192,), generator=g)])
        pool = torch.cat([batched_kmeans(torch.stack(pool_pts[i:i + 32])) for i in range(0, r, 32)])
        run(f"pool {r}", split(pool[grp]), "cent", r)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(model="smoke" if args.smoke else args.model, seq_len=args.seq_len,
                                        calib_seqs=args.calib_seqs, eval_seqs=args.eval_seqs,
                                        samples_per_position=args.samples, positions=total,
                                        dag_kbit_assumed=DAG_KBIT, results=rows), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
