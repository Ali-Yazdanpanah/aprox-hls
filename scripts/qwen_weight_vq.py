"""Weight-only VQ for batch-1 decode on Qwen3-1.7B: pair VQ (LUT-LLM's weight side) vs additive two-codebook VQ.

Motivation: in LUT-LLM's decode path every input pair streams its full 64 x 16 product table (4-bit entries) plus
4-bit weight indices and uses one row: ~6 bits per weight per token. With weight-only VQ, the one row needed per
token can be built on chip (activation x weight centroids), so per-token traffic is just the indices + codebooks and
activations need no quantization. This measures what that costs in accuracy at ~2 bits per weight.

Schemes (all post-training, activations exact, every Linear in the 28 decoder layers; embeddings / lm_head untouched):
  bf16     reference
  int4     round-to-nearest, asymmetric, group 128 along the input dim (4.25 bits/weight incl. scale+zero)
  pairvq   v = 2 (adjacent input dims), 16 centroids per group of 512 vectors (512 consecutive outputs at one input
           pair), as LUT-LLM's GPTVQ layout; plain k-means (2 bits/weight + codebooks)
  addvq    v = 8, two additive codebooks of 256 entries shared per Linear, residual k-means + 2 refinement rounds
           (AQLM's 2x8 format, simpler fit; 2 bits/weight)
  Both VQ fits weight input dim j by sqrt(E[x_j^2]) from calibration activations (importance-weighted k-means).

  python scripts/qwen_weight_vq.py --schemes bf16,int4,pairvq,addvq    (GPU venv)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/measurements/qwen-weight-vq--wikitext2.json"
DEV = "cuda"
MODEL = "Qwen/Qwen3-1.7B"


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(DEV).eval()
    return tok, model


def data(tok, split, n, L):
    from datasets import load_dataset
    ids = tok("\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split=split)["text"]), return_tensors="pt").input_ids[0]
    return [ids[i * L:(i + 1) * L] for i in range(min(n, len(ids) // L))]


def linears(model):
    return [(n, m) for n, m in model.model.layers.named_modules() if isinstance(m, torch.nn.Linear)]


@torch.no_grad()
def importance(model, seqs):
    acc, hooks = {}, []
    for n, m in linears(model):
        def f(mod, inp, n=n):
            x = inp[0].float().reshape(-1, inp[0].shape[-1])
            acc[n] = acc.get(n, 0) + (x * x).sum(0)
        hooks.append(m.register_forward_pre_hook(f))
    tok_count = 0
    for s in seqs:
        model(s[None].to(DEV))
        tok_count += len(s)
    for h in hooks:
        h.remove()
    return {n: (v / tok_count).sqrt().clamp(min=1e-6) for n, v in acc.items()}


def kmeans(x, k, iters=20, init=None, seed=0, sample=262144):
    """x [n, d] (GPU) -> centroids [k, d], fitted on a sample, assignments for all."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    xs = x[torch.randperm(x.shape[0], generator=g, device=x.device)[:sample]] if x.shape[0] > sample else x
    c = init.clone() if init is not None else xs[torch.randperm(xs.shape[0], generator=g, device=x.device)[:k]].clone()
    for _ in range(iters):
        a = assign(xs, c)
        oh = torch.zeros(xs.shape[0], k, device=x.device).scatter_(1, a[:, None], 1.0)
        cnt = oh.sum(0)
        c = torch.where(cnt[:, None] > 0, oh.t() @ xs / cnt.clamp(min=1)[:, None], c)
    return c, assign(x, c)


def assign(x, c, chunk=65536):
    return torch.cat([torch.cdist(x[i:i + chunk], c).argmin(-1) for i in range(0, x.shape[0], chunk)])


def q_int4(W, s):
    N, D = W.shape
    g = W.reshape(N, D // 128, 128)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    sc = (hi - lo).clamp(min=1e-8) / 15
    return (torch.round((g - lo) / sc).clamp(0, 15) * sc + lo).reshape(N, D)


def q_pairvq(W, s, G=512, K=16):
    N, D = W.shape
    Ws = W * s[None]
    out = torch.empty_like(Ws)
    pairs = Ws.reshape(N, D // 2, 2)
    for g0 in range(0, N, G):
        blk = pairs[g0:g0 + G].transpose(0, 1)                         # [D/2, n, 2]
        for b0 in range(0, blk.shape[0], 128):
            x = blk[b0:b0 + 128]                                         # [b, n, 2]
            B, n, _ = x.shape
            gen = torch.Generator(device=x.device).manual_seed(b0)
            c = torch.gather(x, 1, torch.stack([torch.randperm(n, generator=gen, device=x.device)[:K] for _ in range(B)])[..., None].expand(-1, -1, 2)).clone()
            for _ in range(20):
                a = torch.cdist(x, c).argmin(-1)
                oh = torch.nn.functional.one_hot(a, K).float()
                cnt = oh.sum(1)
                c = torch.where(cnt[..., None] > 0, oh.transpose(1, 2) @ x / cnt.clamp(min=1)[..., None], c)
            a = torch.cdist(x, c).argmin(-1)
            rec = torch.gather(c, 1, a[..., None].expand(-1, -1, 2))     # [b, n, 2]
            out[g0:g0 + n].view(n, D // 2, 2)[:, b0:b0 + B] = rec.transpose(0, 1)
    return out / s[None]


def q_addvq(W, s, v=8, K=256, books=2, rounds=2):
    N, D = W.shape
    x = (W * s[None]).reshape(-1, v)                                    # vectors along the input dim
    cbs, codes = [], []
    res = x.clone()
    for b in range(books):                                               # residual init
        c, a = kmeans(res, K, seed=b)
        cbs.append(c)
        codes.append(a)
        res = res - c[a]
    for _ in range(rounds):                                              # refine each book on the others' residual
        for b in range(books):
            other = sum(cbs[o][codes[o]] for o in range(books) if o != b)
            c, a = kmeans(x - other, K, init=cbs[b], iters=10, seed=b)
            cbs[b], codes[b] = c, a
    rec = sum(cbs[b][codes[b]] for b in range(books))
    return rec.reshape(N, D) / s[None]


BITS = {"bf16": 16.0, "int4": 4.25, "pairvq": 2 + 16 * 2 * 16 / (512 * 2), "addvq": 2.0}


@torch.no_grad()
def ppl(model, seqs):
    nll, n = 0.0, 0
    for s in seqs:
        x = s[None].to(DEV)
        logits = model(x).logits[0, :-1].float()
        nll += torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="sum").item()
        n += x.shape[1] - 1
    return math.exp(nll / n), nll / n


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schemes", default="bf16,int4,pairvq,addvq")
    ap.add_argument("--calib", type=int, default=32)
    ap.add_argument("--test", type=int, default=64)
    ap.add_argument("--len", type=int, default=512)
    args = ap.parse_args()
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    tok, model = load()
    calib, test = data(tok, "train", args.calib, args.len), data(tok, "test", args.test, args.len)
    imp = importance(model, calib)
    orig = {n: m.weight.detach().cpu().clone() for n, m in linears(model)}   # CPU: GPU has room for one copy
    for sch in args.schemes.split(","):
        t = time.time()
        if sch != "bf16":
            fn = {"int4": q_int4, "pairvq": q_pairvq, "addvq": q_addvq}[sch]
            for n, m in linears(model):
                m.weight.copy_(fn(orig[n].to(DEV).float(), imp[n]).to(m.weight.dtype))
        p, l = ppl(model, test)
        res[sch] = dict(ppl=p, nll=l, bits_per_weight=BITS[sch], tokens=args.test * (args.len - 1),
                        minutes=(time.time() - t) / 60)
        print(f"{sch:7s} ppl {p:8.3f}  nll {l:.4f}  ~{BITS[sch]:.2f} bits/weight  ({(time.time() - t) / 60:.1f} min)", flush=True)
        for n, m in linears(model):
            m.weight.copy_(orig[n].to(DEV))
        OUT.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
