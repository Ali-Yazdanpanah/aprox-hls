"""Globally shared centroid DAGs on TinyBERT: one pool of R codebooks for all 24 encoder Linears.

The Qwen experiment (scripts/qwen_shared_dag.py) asks whether one global pool of R shared codebooks
(hence R DAGs) keeps accuracy, instead of one codebook per activation pair position. This runs the same
method on TinyBERT, where the model and data are local:

  positions  every activation pair of every encoder Linear-group input: q/k/v (shared input), attention
             output dense, FFN-up, FFN-down -> 156 + 156 + 156 + 600 = 1,068 per layer, 4,272 in all
  calib      256 SST-2 training sentences, live tokens; per position an INT8 scale (max|x| / 127) and
             up to --samples code samples
  pool       positions grouped by k-means on 16x16 code-density histograms into R groups; each group's
             codebook = L-infinity k-means (64 centroids) on its pooled codes. Each position stores only
             its scale and a pool index (the pool's centroids are used directly, so no label remap).
  eval       SST-2 validation (872), every Linear input replaced by its nearest (L-infinity) centroid in its
             assigned codebook; flips vs FP32 and exact McNemar
  storage    each pool's R assignment functions compiled into one shared multi-root decision DAG with the
             DAG compiler of the dag-interpreter branch (lutc/centroid.py, loaded from git); bits =
             nodes x 2 references x ceil(log2(nodes + 64)) + roots, the fixed-reference encoding, plus
             per-position metadata (pool index + 16-bit scale)

Configurations: fp32, int8 codes, exact (one codebook per position), pool R for R in --pools.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as LS  # noqa: E402
import qwen_shared_dag as Q  # noqa: E402

ROOT = LS.ROOT
OUT = ROOT / "docs/measurements/tinybert-shared-dag--sst2.json"
GROUPS = {"qkv": ("attention.self.query", "attention.self.key", "attention.self.value"),
          "attn_out": ("attention.output.dense",), "ffn_up": ("intermediate.dense",), "ffn_down": ("output.dense",)}


def load_dag_compiler():
    src = subprocess.run(["git", "show", "dag-interpreter:lutc/centroid.py"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    path = ROOT / "build-synth" / "centroid_dag_compiler.py"
    path.parent.mkdir(exist_ok=True)
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("centroid_dag_compiler", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["centroid_dag_compiler"] = mod      # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(mod)
    return mod


def assignment_tables(books: torch.Tensor) -> torch.Tensor:
    """books [R, 64, 2] INT8 centroids -> [R, 65536] nearest index (L-infinity, lowest index on ties).
    Address packs x in the low 8 bits and y in the high 8 bits (as lutc/centroid.py)."""
    a = torch.arange(1 << 16)
    xy = torch.stack((a & 255, a >> 8), 1)
    xy = torch.where(xy >= 128, xy - 256, xy).float()
    out = torch.empty(books.shape[0], 1 << 16, dtype=torch.int64)
    for r in range(books.shape[0]):
        for s in range(0, 1 << 16, 8192):
            d = (xy[s:s + 8192, None, :] - books[r][None]).abs().amax(-1)
            out[r, s:s + 8192] = d.argmin(-1)
    return out


def dag_bits(C, books: torch.Tensor) -> dict:
    tables = assignment_tables(books)
    probe = [t.tolist() for t in tables[:min(8, len(tables))]]
    _, orders = C.select_multi_dag(probe, 8)
    names = {"interleaved": tuple(v for b in range(7, -1, -1) for v in (b, 8 + b)),
             "x_first": tuple(range(7, -1, -1)) + tuple(8 + b for b in range(7, -1, -1)),
             "y_first": tuple(8 + b for b in range(7, -1, -1)) + tuple(range(7, -1, -1))}
    best = min(orders, key=lambda o: o["nodes"])["order"]
    dag = C.compile_multi_dag([t.tolist() for t in tables], names[best], share=True)
    n = len(dag.nodes)
    ref = math.ceil(math.log2(n + 64 + 1))
    return dict(order=best, nodes=n, ref_bits=ref, bits=n * 2 * ref + len(dag.roots) * ref)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=2048)
    ap.add_argument("--pools", default="16,64,256,1024")
    ap.add_argument("--variants", default="density,error", help="pool assignment: density features and/or error")
    ap.add_argument("--error-iters", type=int, default=3)
    ap.add_argument("--no-exact", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--dump-pools", type=Path, default=None,
                    help="save each density pool (centroids [R, 64, 2] + position -> pool index) for the RTL build")
    args = ap.parse_args()
    torch, model, batches = LS.load()
    from lutc.trained_benchmark import _mcnemar_exact
    torch.manual_seed(0)
    enc = model.bert.encoder.layer

    # ---- calibration (live tokens of 256 training sentences)
    _, _, cal = LS.load("train", 256)
    rows, amax, mask = {}, {}, {}

    def hook(key):
        def f(_m, inputs):
            x = inputs[0][mask["m"].bool()].float()
            amax[key] = torch.maximum(amax.get(key, torch.zeros(x.shape[1])), x.abs().amax(0))
            rows.setdefault(key, []).append(x)
        return f

    hs = [layer.get_submodule(names[0]).register_forward_pre_hook(hook((l, g)))
          for l, layer in enumerate(enc) for g, names in GROUPS.items()]
    with torch.inference_mode():
        for bt in cal:
            mask["m"] = bt["attention_mask"]
            model(**{k: v for k, v in bt.items() if k != "labels"})
    for h in hs:
        h.remove()
    gen = torch.Generator().manual_seed(0)
    calib, keys = {}, sorted(rows)
    for k in keys:
        x = torch.cat(rows[k])
        x = x[torch.randperm(x.shape[0], generator=gen)[:args.samples]]
        scale = amax[k].reshape(-1, 2).amax(1).clamp(min=1e-8) / 127
        codes = torch.round(x.reshape(x.shape[0], -1, 2) / scale[None, :, None]).clamp(-127, 127)
        calib[k] = dict(scale=scale, codes=codes.transpose(0, 1).contiguous())
    npos = {k: calib[k]["codes"].shape[0] for k in keys}
    total = sum(npos.values())
    allcodes = torch.cat([calib[k]["codes"] for k in keys])
    feat = Q.density_features(allcodes)
    print(f"{total:,} pair positions, {allcodes.shape[1]} samples each", flush=True)

    # ---- evaluation
    def predict():
        p, l = [], []
        with torch.inference_mode():
            for bt in batches:
                p += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
                l += bt["labels"].tolist()
        return p, l

    ref, labels = predict()
    fp32 = sum(a == b for a, b in zip(ref, labels))

    def replace(books, mode):
        hs = []
        for l, layer in enumerate(enc):
            for g, names in GROUPS.items():
                k = (l, g)
                f = Q.Replacer._hook(calib[k]["scale"], books[k] if books else None, mode)
                hs += [layer.get_submodule(n).register_forward_pre_hook(f) for n in names]
        return hs

    def split(cb_all):
        out, i = {}, 0
        for k in keys:
            out[k] = cb_all[i:i + npos[k]]
            i += npos[k]
        return out

    C = load_dag_compiler()
    results = []

    def run(label, books, mode, dag=None, dags=0):
        hs = replace(books, mode) if mode != "fp" else []
        try:
            pr, _ = predict()
        finally:
            for h in hs:
                h.remove()
        c = sum(a == b for a, b in zip(pr, labels))
        fl = sum(a != b for a, b in zip(pr, ref))
        g = (fl + c - fp32) // 2
        meta = total * ((math.ceil(math.log2(dags)) if 1 < dags < total else 0) + 16) if dags else 0
        r = dict(config=label, correct=c, accuracy=c / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g),
                 dags=dags, dag=dag, metadata_bits=meta,
                 storage_mbit=((dag["bits"] if dag else 0) + meta) / 1e6 if dags else 0.0)
        results.append(r)
        print(f"{label:12s} {100 * c / len(labels):6.2f}%  flips {fl:3d}  p={r['mcnemar_p']:.3f}   DAGs {dags:5d}  "
              f"nodes {dag['nodes'] if dag else '-':>8}  storage {r['storage_mbit']:8.2f} Mbit", flush=True)

    run("fp32", None, "fp")
    run("int8 codes", None, "int8")
    if not args.no_exact:
        t = time.time()
        exact = torch.cat([Q.batched_kmeans(allcodes[i:i + 64]) for i in range(0, total, 64)])
        print(f"exact codebooks fitted in {time.time() - t:.0f} s", flush=True)
        run("exact", split(exact), "cent", dag=None, dags=total)
    def refit(grp, R, seed, init=None):
        g2 = torch.Generator().manual_seed(seed)
        pts = []
        for j in range(R):
            m = (grp == j).nonzero()[:, 0]
            if m.numel() == 0:                      # empty group: keep a codebook fitted to a random position
                m = torch.randint(0, total, (1,), generator=g2)
            p = allcodes[m].reshape(-1, 2)
            pts.append(p[torch.randint(0, p.shape[0], (8192,), generator=g2)])
        return torch.cat([Q.batched_kmeans(torch.stack(pts[i:i + 16]), init=None if init is None else init[i:i + 16])
                          for i in range(0, R, 16)])

    sub = allcodes[:, :256]                          # samples used for error-based assignment

    def error_assign(pool):
        """Each position -> the pool codebook with the lowest mean L-infinity quantization error on its samples."""
        best = torch.empty(total, dtype=torch.int64)
        step = max(1, 2048 // pool.shape[0])
        for i in range(0, total, step):
            x = sub[i:i + step]                                               # [p, S, 2]
            d = (x[:, None, :, None, :] - pool[None, :, None, :, :]).abs().amax(-1)   # [p, R, S, 64]
            best[i:i + step] = d.amin(-1).mean(-1).argmin(-1)
        return best

    variants = args.variants.split(",")
    for R in [int(v) for v in args.pools.split(",")]:
        t = time.time()
        grp = Q.feature_kmeans(feat, R)
        pool = refit(grp, R, R)
        if "density" in variants:
            dag = dag_bits(C, pool)
            print(f"  pool {R} (density): fitted + DAG compiled in {time.time() - t:.0f} s", flush=True)
            if args.dump_pools:
                args.dump_pools.mkdir(parents=True, exist_ok=True)
                torch.save(dict(pool=pool, group=grp, keys=keys, npos=npos), args.dump_pools / f"pool{R}.pt")
            run(f"pool {R}", split(pool[grp]), "cent", dag=dag, dags=R)
        if "error" in variants:
            t = time.time()
            for it in range(args.error_iters):
                grp = error_assign(pool)
                pool = refit(grp, R, R + it + 1, init=pool)
            grp = error_assign(pool)
            used = int(torch.unique(grp).numel())
            dag = dag_bits(C, pool)
            print(f"  pool {R} (error, {args.error_iters} rounds, {used} codebooks used): {time.time() - t:.0f} s",
                  flush=True)
            run(f"pool {R} err", split(pool[grp]), "cent", dag=dag, dags=R)

    args.out.write_text(json.dumps(dict(positions=total, samples=allcodes.shape[1], fp32_correct=fp32, total=len(labels),
                                   results=results), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
