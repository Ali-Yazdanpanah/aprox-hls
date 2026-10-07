"""How many bits do LUT-LLM-style weight VQ indices really need? (entropy-coding headroom)

Weight VQ as in LUT-LLM's code: vectors are weight pairs along the input dimension; a group is 512 consecutive
outputs at one input pair, with 16 centroids (4-bit index). Centroids here are plain k-means (L2), not GPTVQ's
Hessian-weighted fit, so the index statistics are an estimate.

Reported per linear:
  per-group entropy   mean over groups of the entropy of that group's index histogram (ideal static code per group)
  rank-coded entropy  each group's centroids ranked by frequency, one histogram over ranks for all groups (one shared
                      code, practical in hardware: a single fixed decoder)
  both in bits per index (raw: 4) and bits per weight (raw: 2)

  python scripts/vq_index_entropy.py           (GPU venv)
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/measurements/vq-index-entropy.json"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
G, K = 512, 16


def kmeans_groups(x: torch.Tensor, iters: int = 15) -> torch.Tensor:
    """x [B, n, 2] -> assignment [B, n] with K centroids per group (init: random points of the group)."""
    B, n, _ = x.shape
    g = torch.Generator(device=x.device).manual_seed(0)
    idx = torch.stack([torch.randperm(n, generator=g, device=x.device)[:K] for _ in range(B)]) if n >= K else \
        torch.randint(0, n, (B, K), generator=g, device=x.device)
    c = torch.gather(x, 1, idx[..., None].expand(-1, -1, 2)).clone()
    for _ in range(iters):
        a = torch.cdist(x, c).argmin(-1)
        oh = torch.nn.functional.one_hot(a, K).float()                  # [B, n, K]
        cnt = oh.sum(1)
        c = torch.where(cnt[..., None] > 0, oh.transpose(1, 2) @ x / cnt.clamp(min=1)[..., None], c)
    return torch.cdist(x, c).argmin(-1)


def entropy(counts: torch.Tensor) -> torch.Tensor:
    p = counts / counts.sum(-1, keepdim=True)
    return -(p * torch.log2(p.clamp(min=1e-30))).sum(-1)


def analyse(W: torch.Tensor):
    """W [N_out, K_in] -> stats."""
    N, Kin = W.shape
    pairs = W.reshape(N, Kin // 2, 2).transpose(0, 1)                    # [Kin/2, N, 2]
    per_group, ranks = [], torch.zeros(K, device=DEV)
    for s in range(0, N, G):
        blk = pairs[:, s:s + G].to(DEV).float()                          # [P, n, 2]
        for b0 in range(0, blk.shape[0], 256):
            a = kmeans_groups(blk[b0:b0 + 256])
            cnt = torch.nn.functional.one_hot(a, K).sum(1).float()        # [b, K]
            per_group.append(entropy(cnt))
            ranks += cnt.sort(-1, descending=True).values.sum(0)
    pg = torch.cat(per_group).mean().item()
    rk = entropy(ranks).item()
    return dict(shape=[N, Kin], groups=len(torch.cat(per_group)), per_group_bits_per_index=pg,
                rank_coded_bits_per_index=rk, per_group_bits_per_weight=pg / 2, rank_coded_bits_per_weight=rk / 2,
                rank_histogram=(ranks / ranks.sum()).tolist())


def tensors_qwen(layers=(0, 13, 27)):
    files = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/*/*.safetensors"))
    names = [f"model.layers.{l}.{m}.weight" for l in layers for m in
             ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
              "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    for f in files:
        with safe_open(f, "pt") as h:
            for n in names:
                if n in h.keys():
                    yield "qwen3-1.7b/" + n, h.get_tensor(n).float()


def tensors_tinybert():
    from transformers import AutoModelForSequenceClassification
    m = AutoModelForSequenceClassification.from_pretrained("Vishnou/TinyBERT_SST2", revision="5aa94d561e626f70a4380e2a51c786e64f3acad7", local_files_only=True)
    for n, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear) and ".encoder.layer." in n:
            yield "tinybert/" + n, mod.weight.detach().float()


def main():
    res = {}
    for name, W in list(tensors_tinybert()) + list(tensors_qwen()):
        r = analyse(W)
        res[name] = r
        print(f"{name:55s} {str(r['shape']):14s} per-group {r['per_group_bits_per_index']:.3f}  rank-coded "
              f"{r['rank_coded_bits_per_index']:.3f} bits/index (raw 4)", flush=True)
    for fam in ("tinybert", "qwen3-1.7b"):
        rows = [v for k, v in res.items() if k.startswith(fam)]
        w = [v["shape"][0] * v["shape"][1] for v in rows]
        for key in ("per_group_bits_per_index", "rank_coded_bits_per_index"):
            avg = sum(x * v[key] for x, v in zip(w, rows)) / sum(w)
            res[f"{fam}/weighted_{key}"] = avg
            print(f"{fam:12s} weighted {key}: {avg:.3f}  ({avg / 2:.3f} bits/weight; raw 2)")
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
