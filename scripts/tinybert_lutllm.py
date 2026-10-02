"""LUT-LLM's activation-weight co-quantization, reproduced on TinyBERT / SST-2.

Recipe from LUT-LLM (arXiv 2511.06174, Section V-A; their training code is not released):
  quantizers   activations: vectors of v = 2 (adjacent input pairs), c_a = 64 FP32 centroids per pair position,
               Chebyshev (L-infinity) nearest-centroid assignment; weights: v = 2 along the input dimension, c_w = 16
               centroids per group of G = 512 weight vectors (here: up to 512 output rows of one input-column pair --
               our reading of "an M x D matrix is divided into groups of G vectors, each with its own codebook")
  stage 1      "a fine-grained, layer-wise initialization of K-means ... to obtain the activation centroids", then
               quantization-aware training with a straight-through estimator (LUT-DLA's two-stage scheme): hard
               L-inf assignment forward; backward passes the gradient to the input (STE) and to the selected
               centroid. Trainable: all model weights and the activation centroids. Loss: cross-entropy + KL
               distillation from the FP32 model (our choice; the paper does not give the loss), SST-2 train set.
  stage 2      "reconstruct the weights from the trained lookup tables, then apply GPTVQ": GPTVQ (van Baalen et al.
               2024) with d = 2: column pairs in order, Hessian H = X^T X of the (quantized) layer inputs, 16-centroid
               codebook per group fitted by k-means in the space whitened by the 2x2 block of the inverse-Hessian
               Cholesky factor, GPTQ error feedback to the remaining columns; layers processed sequentially on
               calibration data with the earlier layers already quantized

Evaluation: SST-2 validation (872) after every stage; flips vs FP32 and an exact McNemar test. Also the naive
baseline: weights by plain k-means (16 centroids, same grouping), no GPTVQ.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:                                    # the GPU environment has no hardware tool chain (pycde): register lutc as a
    import pycde  # noqa: F401          # bare package so lutc.trained_benchmark (stdlib only) imports without __init__
except ImportError:
    import types
    _pkg = types.ModuleType("lutc")
    _pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "lutc")]
    sys.modules.setdefault("lutc", _pkg)
import layernorm_stats as LS  # noqa: E402
import qwen_shared_dag as Q  # noqa: E402
import tinybert_shared_dag as T  # noqa: E402

ROOT = LS.ROOT
OUT = ROOT / "docs/measurements/tinybert-lutllm-coquant--sst2.json"
CA, CW, G = 64, 16, 512
DEV = torch.device("cpu")


def dev(bt):
    return {k: v.to(DEV) for k, v in bt.items()}


# ---------------------------------------------------------------- data

def data(split, limit=None, bs=32, shuffle=False, seed=0):
    sys.path.insert(0, str(ROOT))
    from lutc.trained_benchmark import BenchmarkSpec, _frameworks
    spec = BenchmarkSpec(max_length=128)
    _, load_dataset, _, tok_cls = _frameworks()
    tok = tok_cls.from_pretrained(spec.model_id, revision=spec.model_revision, local_files_only=True)
    ds = load_dataset(spec.dataset_id, spec.dataset_config, split=split, revision=spec.dataset_revision)
    idx = list(range(len(ds)))
    if shuffle:
        idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed)).tolist()
    if limit:
        idx = idx[:limit]
    out = []
    for i in range(0, len(idx), bs):
        rows = ds.select(idx[i:i + bs])
        enc = tok(list(rows["sentence"]), padding=True, truncation=True, max_length=128, return_tensors="pt")   # dynamic padding
        enc["labels"] = torch.tensor(list(rows["label"]))
        out.append(dict(enc))
    return out


# ---------------------------------------------------------------- activation VQ (differentiable, STE)

class ActVQ(torch.nn.Module):
    """Per-position activation codebooks for every Linear-group input; forward pre-hooks replace each pair by its
    L-inf nearest centroid. Forward value = centroid; gradient flows to the input (STE) and to the centroid."""

    def __init__(self, model, books: dict):
        super().__init__()
        self.groups = [{g: [layer.get_submodule(n) for n in names] for g, names in T.GROUPS.items()}
                       for layer in model.bert.encoder.layer]
        self.books = torch.nn.ParameterDict({f"{l}_{g}": torch.nn.Parameter(books[(l, g)].clone().to(DEV)) for (l, g) in books})
        self.handles = []
        self.enabled = True

    def install(self):
        for l, m in enumerate(self.groups):
            for g, mods in m.items():
                if f"{l}_{g}" not in self.books:      # layer-wise init: only layers fitted so far are quantized
                    continue
                for mod in mods:
                    self.handles.append(mod.register_forward_pre_hook(self._hook(f"{l}_{g}")))
        return self

    def _hook(self, key):
        def f(_m, inputs):
            if not self.enabled:
                return None
            x = inputs[0]
            shp = x.shape
            xp = x.reshape(-1, shp[-1] // 2, 2)
            cb = self.books[key]
            with torch.no_grad():
                idx = torch.empty(xp.shape[:2], dtype=torch.int64, device=x.device)
                for i in range(0, xp.shape[0], 256):
                    idx[i:i + 256] = (xp[i:i + 256, :, None, :] - cb[None]).abs().amax(-1).argmin(-1)
            sel = cb[torch.arange(cb.shape[0], device=x.device)[None, :], idx]          # [T, npos, 2], grad -> cb
            y = sel + (xp - xp.detach())                                                 # STE to the input
            return (y.reshape(shp),)
        return f

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class CodeVQ(torch.nn.Module):
    """Shared base for encoders that work on INT8 codes (code = round(x / s_p), the DAG's input domain).
    Rounding and the encoder are straight-through for the input gradient."""

    def __init__(self, model, scales: dict):
        super().__init__()
        self.groups = [{g: [layer.get_submodule(n) for n in names] for g, names in T.GROUPS.items()}
                       for layer in model.bert.encoder.layer]
        self.scales = {k: v.to(DEV) for k, v in scales.items()}
        self.handles = []

    def install(self):
        for l, m in enumerate(self.groups):
            for g, mods in m.items():
                for mod in mods:
                    self.handles.append(mod.register_forward_pre_hook(self._hook((l, g))))
        return self

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def encode(self, key, codes):            # -> code-domain replacement (forward value), with grad to parameters
        raise NotImplementedError

    def _hook(self, key):
        def f(_m, inputs):
            x = inputs[0]
            shp = x.shape
            s = self.scales[key]
            cf = x.reshape(-1, shp[-1] // 2, 2) / s[None, :, None]
            codes = torch.round(cf).clamp(-127, 127).detach()
            y = self.encode(key, codes) + (cf - cf.detach())      # STE for the input
            return ((y * s[None, :, None]).reshape(shp),)
        return f


class PoolVQ(CodeVQ):
    """Our encoder: one global pool of R codebooks (trainable), each position assigned to one; L-inf assignment in
    code space; optional outlier pass-through (pairs farther than delta keep their INT8 code)."""

    def __init__(self, model, scales, pool, grp: dict, delta=None):
        super().__init__(model, scales)
        self.pool = torch.nn.Parameter(pool.clone().to(DEV))
        self.grp = {k: v.to(DEV) for k, v in grp.items()}
        self.delta = delta

    def encode(self, key, codes):
        C = self.pool[self.grp[key]]                                        # [npos, 64, 2], grad -> pool
        with torch.no_grad():
            idx = torch.empty(codes.shape[:2], dtype=torch.int64, device=codes.device)
            far = torch.zeros(codes.shape[:2], dtype=torch.bool, device=codes.device)
            Cd = C.detach()
            for i in range(0, codes.shape[0], 256):
                d = (codes[i:i + 256, :, None, :] - Cd[None]).abs().amax(-1)
                m, idx[i:i + 256] = d.min(-1)
                if self.delta is not None:
                    far[i:i + 256] = torch.ceil(m * 2) / 2 > self.delta
        sel = C[torch.arange(C.shape[0], device=codes.device)[None, :], idx]
        return torch.where(far[..., None], codes, sel)


class TreeVQ(CodeVQ):
    """MADDNESS: fixed depth-6 hash trees per position (from calibration codes); trainable leaf prototypes."""

    def __init__(self, model, scales, trees: dict):
        super().__init__(model, scales)
        self.dims = {k: v[0].to(DEV) for k, v in trees.items()}
        self.thr = {k: v[1].to(DEV) for k, v in trees.items()}
        self.protos = torch.nn.ParameterDict({f"{k[0]}_{k[1]}": torch.nn.Parameter(v[2].clone().to(DEV)) for k, v in trees.items()})

    def encode(self, key, codes):
        import maddness_vs_exact as MV
        with torch.no_grad():
            leaf = MV.apply_trees(codes, self.dims[key], self.thr[key])
        P = self.protos[f"{key[0]}_{key[1]}"]
        return P[torch.arange(P.shape[0], device=codes.device)[None, :], leaf]


def code_calibration(model, cal, samples=2048):
    """Per position INT8 scale (max|x| / 127 over calibration) and code samples [npos, S, 2] (FP32 model)."""
    enc = model.bert.encoder.layer
    rows, amax, mask = {}, {}, {}

    def hook(key):
        def f(_m, inputs):
            x = inputs[0][mask["m"].bool()].detach().float().cpu()
            amax[key] = torch.maximum(amax.get(key, torch.zeros(x.shape[1])), x.abs().amax(0))
            rows.setdefault(key, []).append(x)
        return f
    hs = [enc[l].get_submodule(names[0]).register_forward_pre_hook(hook((l, g)))
          for l in range(len(enc)) for g, names in T.GROUPS.items()]
    with torch.no_grad():
        for bt in cal:
            bt = dev(bt)
            mask["m"] = bt["attention_mask"]
            model(**{k: v for k, v in bt.items() if k != "labels"})
    for h in hs:
        h.remove()
    gen = torch.Generator().manual_seed(0)
    scales, codes = {}, {}
    for k in sorted(rows):
        x = torch.cat(rows[k])
        x = x[torch.randperm(x.shape[0], generator=gen)[:samples]]
        scales[k] = amax[k].reshape(-1, 2).amax(1).clamp(min=1e-8) / 127
        codes[k] = torch.round(x.reshape(x.shape[0], -1, 2) / scales[k][None, :, None]).clamp(-127, 127).transpose(0, 1).contiguous()
    return scales, codes


def layerwise_kmeans(model, cal, groups_spec, samples=2048):
    """Layer-wise K-means init: layer l's codebooks are fitted on inputs produced with layers < l already quantized."""
    enc = model.bert.encoder.layer
    books = {}
    vq = None
    for l in range(len(enc)):
        rows, mask = {}, {}

        def hook(key):
            def f(_m, inputs):
                rows.setdefault(key, []).append(inputs[0][mask["m"].bool()].detach().float().cpu())
            return f
        hs = [enc[l].get_submodule(names[0]).register_forward_pre_hook(hook((l, g))) for g, names in groups_spec.items()]
        if books:
            vq = ActVQ(model, books).install()
        with torch.no_grad():
            for bt in cal:
                bt = dev(bt)
                mask["m"] = bt["attention_mask"]
                model(**{k: v for k, v in bt.items() if k != "labels"})
        for h in hs:
            h.remove()
        if vq is not None:
            vq.remove()
        gen = torch.Generator().manual_seed(l)
        for key, r in rows.items():
            x = torch.cat(r)
            x = x[torch.randperm(x.shape[0], generator=gen)[:samples]]
            pts = x.reshape(x.shape[0], -1, 2).transpose(0, 1).contiguous()             # [npos, S, 2]
            books[key] = torch.cat([Q.batched_kmeans(pts[i:i + 64], k=CA, round_out=False) for i in range(0, pts.shape[0], 64)])
        print(f"  layer {l}: activation codebooks fitted", flush=True)
    return books


# ---------------------------------------------------------------- GPTVQ (d = 2)

def wkmeans(z, k, iters=25, seed=0):
    """Plain k-means (k-means++ init) on z [n, 2]; returns centroids [k, 2] and assignment."""
    g = torch.Generator().manual_seed(seed)
    n = z.shape[0]
    k = min(k, n)
    c = z[torch.randint(0, n, (1,), generator=g)]
    for _ in range(1, k):
        d = torch.cdist(z, c).min(1).values ** 2
        c = torch.cat([c, z[torch.multinomial(d / d.sum() if d.sum() > 0 else torch.ones(n) / n, 1, generator=g)]])
    for _ in range(iters):
        a = torch.cdist(z, c).argmin(1)
        s = torch.zeros_like(c).index_add_(0, a, z)
        cnt = torch.bincount(a, minlength=k).clamp(min=1)[:, None]
        c = torch.where(torch.bincount(a, minlength=k)[:, None] > 0, s / cnt, c)
    return c, torch.cdist(z, c).argmin(1)


def gptvq_linear(W, H, cw=CW, group=G, damp=0.01, naive=False):
    """W [N, K] (float64), H [K, K]. Returns the vector-quantized weights (same shape)."""
    W = W.clone()
    N, K = W.shape
    if naive:
        for j in range(0, K, 2):
            for r0 in range(0, N, group):
                blk = W[r0:r0 + group, j:j + 2]
                c, a = wkmeans(blk, cw, seed=j)
                W[r0:r0 + group, j:j + 2] = c[a]
        return W
    dead = torch.diag(H) == 0
    H = H.clone()
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(K, dtype=H.dtype)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)   # Hinv = U^T U
    for j in range(0, K, 2):
        U2 = U[j:j + 2, j:j + 2]
        U2i = torch.linalg.inv(U2)
        W2 = W[:, j:j + 2]
        Q2 = torch.empty_like(W2)
        for r0 in range(0, N, group):
            z = W2[r0:r0 + group] @ U2i                    # whitened: ||(w - q) U2^-1||^2 is GPTVQ's error metric
            c, a = wkmeans(z, cw, seed=j)
            Q2[r0:r0 + group] = c[a] @ U2
        err = (W2 - Q2) @ U2i
        W[:, j:j + 2] = Q2
        W[:, j + 2:] -= err @ U[j:j + 2, j + 2:]
    return W


def gptvq_model(model, vq, cal, naive=False):
    """Sequential GPTVQ over encoder layers; Hessians from the layer inputs with activation VQ active."""
    enc = model.bert.encoder.layer
    for l in range(len(enc)):
        Hs, mask = {}, {}

        def hook(key):
            def f(_m, inputs):
                x = inputs[0][mask["m"].bool()].detach().double()
                Hs[key] = Hs.get(key, 0) + (x.T @ x).cpu()
            return f
        if not naive:
            hs = [enc[l].get_submodule(n).register_forward_pre_hook(hook(n)) for names in T.GROUPS.values() for n in names]
            with torch.no_grad():
                for bt in cal:
                    bt = dev(bt)
                    mask["m"] = bt["attention_mask"]
                    model(**{k: v for k, v in bt.items() if k != "labels"})
            for h in hs:
                h.remove()
        for names in T.GROUPS.values():
            for n in names:
                lin = enc[l].get_submodule(n)
                with torch.no_grad():
                    Wq = gptvq_linear(lin.weight.detach().double().cpu(), Hs.get(n), naive=naive)
                    lin.weight.copy_(Wq.float().to(lin.weight.device))
        print(f"  layer {l}: weights {'naive k-means' if naive else 'GPTVQ'} quantized", flush=True)


# ---------------------------------------------------------------- evaluation

def evaluate(model, batches, ref=None):
    preds, labels = [], []
    model.eval()
    with torch.no_grad():
        for bt in batches:
            bt = dev(bt)
            preds += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
            labels += bt["labels"].tolist()
    acc = sum(a == b for a, b in zip(preds, labels)) / len(labels)
    out = dict(accuracy=acc, preds=preds)
    if ref is not None:
        from lutc.trained_benchmark import _mcnemar_exact
        fl = sum(a != b for a, b in zip(preds, ref["preds"]))
        c, c0 = round(acc * len(labels)), round(ref["accuracy"] * len(labels))
        g = (fl + c - c0) // 2
        out.update(flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr-cent", type=float, default=1e-3)
    ap.add_argument("--kd", type=float, default=1.0)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--encoder", default="perpos", choices=["perpos", "pool", "maddness", "none"],
                    help="perpos = LUT-LLM per-position codebooks (FP32 search); pool = our shared pool on INT8 codes; "
                         "maddness = hash trees; none = FP32 fine-tuning control")
    ap.add_argument("--pool-r", type=int, default=1024)
    ap.add_argument("--delta", type=float, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--time-steps", type=int, default=0, help="only time this many training steps and exit")
    args = ap.parse_args()
    torch.manual_seed(0)
    global DEV
    DEV = torch.device(args.device)
    torch_, model, _ = LS.load()
    model = model.to(DEV)
    print(f"device: {DEV}", flush=True)
    val = data("validation")
    cal = data("train", 256, shuffle=True, seed=1)
    res = dict(recipe=__doc__.strip().splitlines()[0], args=vars(args), stages={})

    def log(name, r):
        res["stages"][name] = dict(r)
        args.out.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
        extra = f"  flips {r['flips']:3d}  p={r['mcnemar_p']:.3f}" if "flips" in r else ""
        print(f"{name:40s} {100 * r['accuracy']:6.2f}%{extra}", flush=True)

    fp = evaluate(model, val)
    log("fp32", fp)
    teacher = copy.deepcopy(model).eval()

    vq = None
    if args.encoder == "perpos":
        t = time.time()
        books = layerwise_kmeans(model, cal, T.GROUPS)
        print(f"activation codebooks (layer-wise k-means) in {time.time() - t:.0f} s", flush=True)
        vq = ActVQ(model, books).install()
        log("stage 1a: activation VQ, k-means init", evaluate(model, val, fp))
        m2 = copy.deepcopy(model)
        vq2 = ActVQ(m2, books).install()
        gptvq_model(m2, vq2, cal, naive=True)
        log("  [contrast] + naive k-means weight VQ (16)", evaluate(m2, val, fp))
        vq2.remove()
        del m2
    elif args.encoder in ("pool", "maddness"):
        import qwen_r_delta_sweep as S
        scales, codes = code_calibration(model, cal)
        keys = sorted(codes)
        if args.encoder == "pool":
            allc = torch.cat([codes[k] for k in keys])
            t = time.time()
            pool, grp = S.pool_fit(allc, Q.density_features(allc), args.pool_r, 0)
            gs, i = {}, 0
            for k in keys:
                gs[k] = grp[i:i + codes[k].shape[0]]
                i += codes[k].shape[0]
            print(f"shared pool R={args.pool_r} fitted in {time.time() - t:.0f} s", flush=True)
            vq = PoolVQ(model, scales, pool, gs, args.delta).install()
            log(f"stage 1a: shared pool R={args.pool_r} delta={args.delta}, init", evaluate(model, val, fp))
        else:
            import maddness_vs_exact as MV
            t = time.time()
            trees = {}
            for k in keys:
                dims, thr, means = [], [], []
                for pidx in range(codes[k].shape[0]):
                    d, th, leaf = MV.learn_tree(codes[k][pidx].contiguous(), 6)
                    cnt = torch.bincount(leaf, minlength=64)
                    mm = torch.zeros(64, 2).index_add_(0, leaf, codes[k][pidx]) / cnt.clamp(min=1)[:, None].float()
                    empty = cnt == 0
                    mm[empty] = mm[torch.arange(64)[empty] ^ 1]
                    dims.append(d)
                    thr.append(th)
                    means.append(mm)
                trees[k] = (torch.stack(dims), torch.stack(thr), torch.stack(means))
            print(f"MADDNESS trees fitted in {time.time() - t:.0f} s", flush=True)
            vq = TreeVQ(model, scales, trees).install()
            log("stage 1a: MADDNESS depth 6, bucket-mean prototypes", evaluate(model, val, fp))

    # ---- stage 1b: QAT with STE
    train = data("train", args.train_limit, bs=args.bs, shuffle=True, seed=0)
    params = [p for n, p in model.named_parameters()]
    groups_ = [dict(params=params, lr=args.lr)] + ([dict(params=list(vq.parameters()), lr=args.lr_cent)] if vq is not None else [])
    opt = torch.optim.AdamW(groups_, weight_decay=0.0)
    steps = int(len(train) * args.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * max(0.0, 1 - s / steps))
    model.train()
    t = time.time()
    for s in range(steps):
        bt = dev(train[s % len(train)])
        inp = {k: v for k, v in bt.items() if k != "labels"}
        logits = model(**inp).logits
        loss = F.cross_entropy(logits, bt["labels"])
        if args.kd > 0:
            with torch.no_grad():
                tl = teacher(**inp).logits
            loss = loss + args.kd * F.kl_div(F.log_softmax(logits, -1), F.softmax(tl, -1), reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if args.time_steps and s + 1 == args.time_steps:
            dt = (time.time() - t) / args.time_steps
            print(f"{dt:.2f} s/step on {DEV}; {steps} steps per {args.epochs} epoch(s) -> {dt * steps / 60:.0f} min", flush=True)
            return
        if (s + 1) % 200 == 0:
            print(f"  step {s + 1}/{steps}  loss {float(loss):.4f}  ({time.time() - t:.0f} s)", flush=True)
    log("stage 1b: + QAT (STE)" + (" [FP32 control: fine-tuning only]" if vq is None else ", weights + encoder"), evaluate(model, val, fp))
    if vq is None:
        print(f"wrote {args.out}")
        return

    # ---- stage 2: GPTVQ on the trained weights
    gptvq_model(model, vq, cal)
    log("stage 2: + GPTVQ weights (c_w = 16, G = 512)", evaluate(model, val, fp))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
