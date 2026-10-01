"""The R x delta (shared pool size x outlier pass-through) sweep on TinyBERT / SST-2, same method as Qwen.

Same encoder model and table-based evaluation as scripts/qwen_r_delta_sweep.py, on all 24 TinyBERT encoder
Linears (4,272 pair positions); calibration as scripts/tinybert_shared_dag.py (256 SST-2 training sentences,
2,048 samples per position, live tokens). SST-2 has no labelled test set, so the 872 validation sentences are
split by index parity: even indices select (R, delta), odd indices report; full-set accuracy, flips vs FP32 and
an exact McNemar test are also given.

Grid: R in {16, 64, 256, 1024} x delta in {2, 4, 8, 16, 32, inf} (seeds 0 and 1); exact per-position codebooks at
delta in {16, inf}; input-width references INT8 / 10 / 12 / 16 codes and mu-law 16 / 64.
Selection: smallest R (then largest delta) with pass-through <= 1% and flips vs FP32 on the selection half no more
than the INT8-codes reference's flips there + 2.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as LS  # noqa: E402
import qwen_r_delta_sweep as S  # noqa: E402
import qwen_shared_dag as Q  # noqa: E402
import tinybert_shared_dag as T  # noqa: E402

OUT = LS.ROOT / "docs/measurements/tinybert-r-delta--sst2.json"
RS = [16, 64, 256, 1024]
DELTAS = [2, 4, 8, 16, 32, None]


def main() -> None:
    torch_, model, batches = LS.load()
    from lutc.trained_benchmark import _mcnemar_exact
    torch.manual_seed(0)
    enc = model.bert.encoder.layer
    groups = [{g: [layer.get_submodule(n) for n in names] for g, names in T.GROUPS.items()} for layer in enc]

    _, _, cal = LS.load("train", 256)
    rows, amax, mask = {}, {}, {}

    def hook(key):
        def f(_m, inputs):
            x = inputs[0][mask["m"].bool()].float()
            amax[key] = torch.maximum(amax.get(key, torch.zeros(x.shape[1])), x.abs().amax(0))
            rows.setdefault(key, []).append(x)
        return f

    hs = [groups[l][g][0].register_forward_pre_hook(hook((l, g))) for l in range(len(enc)) for g in T.GROUPS]
    with torch.inference_mode():
        for bt in cal:
            mask["m"] = bt["attention_mask"]
            model(**{k: v for k, v in bt.items() if k != "labels"})
    for h in hs:
        h.remove()
    gen = torch.Generator().manual_seed(0)
    calib = {}
    for k in sorted(rows):
        x = torch.cat(rows[k])
        x = x[torch.randperm(x.shape[0], generator=gen)[:2048]]
        scale = amax[k].reshape(-1, 2).amax(1).clamp(min=1e-8) / 127
        codes = torch.round(x.reshape(x.shape[0], -1, 2) / scale[None, :, None]).clamp(-127, 127)
        calib[k] = dict(scale=scale, codes=codes.transpose(0, 1).contiguous())
    keys = sorted(calib)
    npos = {k: calib[k]["codes"].shape[0] for k in keys}
    total = sum(npos.values())
    allcodes = torch.cat([calib[k]["codes"] for k in keys])
    feat = Q.density_features(allcodes)

    def split(t):
        out, i = {}, 0
        for k in keys:
            out[k] = t[i:i + npos[k]]
            i += npos[k]
        return out

    def predict():
        p, l = [], []
        with torch.inference_mode():
            for bt in batches:
                p += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
                l += bt["labels"].tolist()
        return p, l

    ref, labels = predict()
    n = len(labels)
    sel_idx, rep_idx = list(range(0, n, 2)), list(range(1, n, 2))
    res = dict(positions=total, fp32_correct=sum(a == b for a, b in zip(ref, labels)), total=n, configs={})

    def stats(pr, idx):
        c = sum(pr[i] == labels[i] for i in idx)
        fl = sum(pr[i] != ref[i] for i in idx)
        c0 = sum(ref[i] == labels[i] for i in idx)
        g = (fl + c - c0) // 2
        return dict(correct=c, n=len(idx), accuracy=c / len(idx), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g))

    def run(name, mk, **meta):
        t = time.time()
        H = mk()
        try:
            pr, _ = predict()
        finally:
            if H is not None:
                H.remove()
        e = dict(meta, full=stats(pr, range(n)), select=stats(pr, sel_idx), report=stats(pr, rep_idx))
        if H is not None and H.pt[1]:
            e["passthrough"] = H.pt[0] / H.pt[1]
        res["configs"][name] = e
        OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"{name:22s} {100 * e['full']['accuracy']:6.2f}%  flips {e['full']['flips']:3d}  p={e['full']['mcnemar_p']:.3f}"
              + (f"  pass-through {100 * e['passthrough']:.3f}%" if "passthrough" in e else "") + f"  ({time.time() - t:.0f} s)",
              flush=True)

    for b in (8, 10, 12, 16):
        run(f"int{b} codes", lambda b=b: S.install(model, calib, "int", bits=b, groups=groups), kind="width")
    for mu in (16, 64):
        run(f"mulaw{mu} codes", lambda mu=mu: S.install(model, calib, "mulaw", mu=mu, groups=groups), kind="width")
    for R in RS:
        for seed in (0, 1):
            pool, grp = S.pool_fit(allcodes, feat, R, seed)
            idx_t, dist_t = S.pool_tables(pool)
            tables = (idx_t, dist_t, pool, split(grp))
            for d in DELTAS:
                run(f"pool {R} s{seed} d{d}", lambda d=d: S.install(model, calib, "table", tables=tables, delta=d, groups=groups),
                    kind="pool", R=R, seed=seed, delta=d)
    exact = split(torch.cat([Q.batched_kmeans(allcodes[i:i + 64], round_out=False) for i in range(0, total, 64)]))
    for d in (16, None):
        run(f"exact d{d}", lambda d=d: S.install(model, calib, "exact", books=exact, delta=d, groups=groups), kind="exact", delta=d)

    cf = res["configs"]
    base = cf["int8 codes"]["select"]["flips"]
    ok = [(k, e) for k, e in cf.items() if e.get("kind") == "pool" and e.get("passthrough", 0) <= 0.01
          and e["select"]["flips"] <= base + 2]
    ok.sort(key=lambda ke: (ke[1]["R"], -(ke[1]["delta"] if ke[1]["delta"] is not None else 1e9)))
    res["selection_rule"] = "smallest R, then largest delta, with pass-through <= 1% and selection-half flips <= INT8-codes flips + 2"
    res["selected"] = ok[0][0] if ok else None
    res["selected_report"] = cf[ok[0][0]]["report"] if ok else None
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"selected: {res['selected']}  report half: {res['selected_report']}")


if __name__ == "__main__":
    main()
