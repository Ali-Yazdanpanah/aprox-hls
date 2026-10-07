"""Can the output layer read far fewer bytes? Product-quantized top-C retrieval over Qwen3-1.7B's vocabulary.

Decode reads the whole output layer (151,936 x 2048, tied with the embeddings) every token, but sampling needs only
the top few tokens. Here: product-quantize the vocabulary rows (M subspaces of 2048/M dims, 256 centroids each,
k-means), score every word for a token's final hidden state by table lookups (asymmetric: hidden state exact), keep
the top C, and check the candidates against the exact logits.

  capture   WikiText-2 test, final hidden states after the last RMSNorm (GPU, bf16 weights)
  eval      for M in --ms and C in --cs: greedy-token recall, top-10 recall, softmax mass covered by the C
            candidates; bytes per token = codes (V x M bytes) + exact INT8 rows for the C candidates, against the
            full layer at INT8 and at LUT-LLM's 2 bits per weight

  python scripts/lmhead_pq.py capture|eval      (GPU venv)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build-synth/lmhead-pq"
OUT = ROOT / "docs/measurements/lmhead-pq--qwen3-1.7b-wikitext2.json"
DEV = "cuda"


def capture(args):
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", torch_dtype=torch.bfloat16).to(DEV).eval()
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    hs = []
    with torch.inference_mode():
        for s in range(args.seqs):
            x = ids[s * args.len:(s + 1) * args.len][None].to(DEV)
            h = model.model(x).last_hidden_state[0]                      # after the final RMSNorm
            hs.append(h.float().cpu())
    BUILD.mkdir(parents=True, exist_ok=True)
    E = model.lm_head.weight.detach().float().cpu()
    torch.save(dict(h=torch.cat(hs), E=E), BUILD / "hidden.pt")
    print(f"captured {sum(h.shape[0] for h in hs)} tokens, E {tuple(E.shape)}")


def pq_fit(E, M, K=256, iters=12, sample=60000):
    V, D = E.shape
    d = D // M
    sub = E.view(V, M, d).transpose(0, 1).contiguous()                   # [M, V, d]
    g = torch.Generator(device=DEV).manual_seed(0)
    pick = torch.randperm(V, generator=g, device=DEV)[:sample]
    codes = torch.empty(M, V, dtype=torch.int64, device=DEV)
    cents = torch.empty(M, K, d, device=DEV)
    for m in range(M):
        x = sub[m]
        c = x[pick[:K]].clone()
        xs = x[pick]
        for _ in range(iters):
            a = torch.cdist(xs, c).argmin(-1)
            oh = torch.nn.functional.one_hot(a, K).float()
            cnt = oh.sum(0)
            c = torch.where(cnt[:, None] > 0, oh.t() @ xs / cnt.clamp(min=1)[:, None], c)
        for s in range(0, V, 50000):
            codes[m, s:s + 50000] = torch.cdist(x[s:s + 50000], c).argmin(-1)
        cents[m] = c
    return cents, codes


def evaluate(args):
    d = torch.load(BUILD / "hidden.pt")
    H, E = d["h"].to(DEV), d["E"].to(DEV)
    V, D = E.shape
    T = H.shape[0]
    res = dict(tokens=T, vocab=V, hidden=D, results=[])
    full_int8 = V * D            # bytes
    full_2bit = V * D * 2 / 8
    for M in [int(v) for v in args.ms.split(",")]:
        cents, codes = pq_fit(E, M)
        d_ = D // M
        stats = {C: dict(top1=0, top10=0, mass=0.0) for C in [int(v) for v in args.cs.split(",")]}
        for s in range(0, T, 64):
            h = H[s:s + 64]                                              # [b, D]
            exact = h @ E.t()                                            # [b, V]
            p = torch.softmax(exact, -1)
            top1 = exact.argmax(-1)
            top10 = exact.topk(10, -1).indices
            lut = torch.einsum("bmd,mkd->bmk", h.view(-1, M, d_), cents)  # [b, M, 256]
            approx = torch.zeros_like(exact)
            for m in range(M):
                approx += lut[:, m, :].gather(1, codes[m][None].expand(h.shape[0], -1))
            for C, st in stats.items():
                cand = approx.topk(C, -1).indices
                st["top1"] += (cand == top1[:, None]).any(-1).sum().item()
                st["top10"] += torch.isin(top10, cand).float().mean(-1).sum().item() if False else \
                    sum(torch.isin(top10[i], cand[i]).float().mean().item() for i in range(h.shape[0]))
                st["mass"] += p.gather(1, cand).sum(-1).sum().item()
        for C, st in stats.items():
            bytes_tok = V * M + C * D                                    # 8-bit codes + exact INT8 rows
            r = dict(M=M, sub_dims=d_, C=C, greedy_recall=st["top1"] / T, top10_recall=st["top10"] / T,
                     mass_covered=st["mass"] / T, bytes_per_token=bytes_tok,
                     vs_int8_full=full_int8 / bytes_tok, vs_2bit_full=full_2bit / bytes_tok)
            res["results"].append(r)
            print(f"M={M:4d} (dims {d_:3d}) C={C:5d}: greedy {100 * r['greedy_recall']:6.2f}%  top-10 "
                  f"{100 * r['top10_recall']:6.2f}%  mass {100 * r['mass_covered']:6.2f}%  bytes/token "
                  f"{bytes_tok / 1e6:6.2f} MB  ({r['vs_int8_full']:.1f}x less than INT8, {r['vs_2bit_full']:.1f}x less than 2-bit)",
                  flush=True)
        OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["capture", "eval"])
    ap.add_argument("--seqs", type=int, default=8)
    ap.add_argument("--len", type=int, default=512)
    ap.add_argument("--ms", default="32,64,128,256")
    ap.add_argument("--cs", default="16,64,256,1024")
    args = ap.parse_args()
    {"capture": capture, "eval": evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
