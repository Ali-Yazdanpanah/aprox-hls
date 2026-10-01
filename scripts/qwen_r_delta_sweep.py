"""Statistically backed choice of the shared-pool size R and the outlier pass-through threshold delta (Qwen3-1.7B).

Encoder model (activations): every Linear-group input pair -> INT8 codes with the position's scale -> nearest
(L-infinity) centroid of the position's pool codebook (64 real-valued centroids; inputs INT8, centroids not
rounded) -> unless that centroid is more than delta code units away, in which case the INT8 code passes through.
Evaluation is table-based, as the hardware is: for every pool codebook a table over all 65,536 INT8 pairs gives the
nearest index and its distance, so changing delta needs no refit.

Protocol
  splits      calibration: WikiText-2 train (16 x 512 tokens, 1,024 samples per position + first tokens);
              selection: WikiText-2 validation (8 x 512); reporting: WikiText-2 test (8 x 512, disjoint)
  grid        R in {64, 256, 1024, 4096} x delta in {2, 4, 8, 16, 32, inf}; R = 256 and 1024 refitted with a
              second seed (fitting noise); exact per-position codebooks at delta in {16, inf}; input-width
              references: INT8 / 10 / 12 / 16 codes and 8-bit mu-law codes (mu = 16, 64) without codebooks
  statistics  per-sequence negative log-likelihood sums are stored for every configuration; deltas vs the INT8-
              codes reference are paired over the same sequences, with 95% bootstrap intervals over sequences
              (2,000 resamples); pass-through: overall rate, worst token, share in the top 1% of positions
  selection   on VALIDATION: the smallest R (then the largest delta) whose pass-through rate <= 1% and whose
              paired dNLL vs INT8 codes has an upper 95% bound <= 0.10 nats/token; reported once on TEST, with
              the validation Pareto front (dNLL, R, pass-through)
  weights     finally the selected configuration and its neighbours are re-scored with INT8 per-output-channel
              weights (the model's own weights quantized in place), so the choice is checked with both sides
              quantized

Results are written after every configuration and the script resumes from them; calibration, exact codebooks and
pools are cached under build-synth/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen_outlier_diag as D  # noqa: E402
import qwen_shared_dag as Q  # noqa: E402

ROOT = Q.ROOT
CACHE = ROOT / "build-synth" / "qwen-sweep"
CODES = ROOT / "build-synth" / "qwen-calib-codes.pt"            # shared with scripts/qwen_pool_scaling.py
OUT = ROOT / "docs/measurements/qwen-r-delta-sweep--wikitext2.json"
RS = [64, 256, 1024, 4096]
DELTAS = [2, 4, 8, 16, 32, None]
SEED2 = [256, 1024]


# ---------------------------------------------------------------- data

def load(args):
    if args.smoke:
        model, calib_b, eval_b = Q.load(args)
        return model, calib_b, eval_b, eval_b
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = model.to(torch.float32).eval()
    tok = AutoTokenizer.from_pretrained(args.model)
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")

    def chunks(split, n):
        ids = tok("\n\n".join(ds[split]["text"]), return_tensors="pt").input_ids[0]
        return [ids[i * args.seq_len:(i + 1) * args.seq_len][None] for i in range(n)]
    return model, chunks("train", args.calib_seqs), chunks("validation", args.eval_seqs), chunks("test", args.eval_seqs)


def seq_nll(model, batches):
    out = []
    with torch.inference_mode():
        for b in batches:
            loss = model(input_ids=b, labels=b).loss
            n = b.numel() - b.shape[0]
            out.append([float(loss) * n, n])
    return out


# ---------------------------------------------------------------- encoders as forward pre-hooks

class Hooks:
    def __init__(self):
        self.handles = []
        self.pt = [0, 0]                 # pass-through count, total pairs
        self.worst = 0.0                 # worst per-token pass-through fraction within one group
        self.pos_counts = {}

    def remove(self):
        for h in self.handles:
            h.remove()


def install(model, calib, mode, books=None, tables=None, delta=None, bits=8, mu=None, groups=None):
    """mode: 'int' (b-bit codes), 'mulaw' (8-bit mu-law codes), 'exact' (per-position codebooks, distance search),
    'table' (pool codebooks via precomputed tables)."""
    H = Hooks()
    for li, m in enumerate(groups if groups is not None else Q.group_modules(model)):
        for gname, mods in m.items():
            key = (li, gname)
            c = calib[key]
            pair_max = c["scale"] * 127
            for mod in mods:
                H.handles.append(mod.register_forward_pre_hook(_hook(H, key, pair_max, c["scale"], mode, books, tables,
                                                                       delta, bits, mu)))
    return H


def _hook(H, key, pair_max, scale, mode, books, tables, delta, bits, mu):
    def f(_m, inputs):
        x = inputs[0]
        shp = x.shape
        xf = x.float().reshape(-1, shp[-1] // 2, 2)
        if mode == "int":
            s = pair_max / ((1 << (bits - 1)) - 1)
            y = torch.round(xf / s[None, :, None]).clamp(-((1 << (bits - 1)) - 1), (1 << (bits - 1)) - 1) * s[None, :, None]
            return (y.reshape(shp).to(x.dtype),)
        if mode == "mulaw":
            u = (xf / pair_max[None, :, None]).clamp(-1, 1)
            code = torch.round(127 * torch.sign(u) * torch.log1p(mu * u.abs()) / math.log1p(mu))
            y = torch.sign(code) * (torch.pow(1 + mu, code.abs() / 127) - 1) / mu * pair_max[None, :, None]
            return (y.reshape(shp).to(x.dtype),)
        codes = torch.round(xf / scale[None, :, None]).clamp(-127, 127)
        if mode == "exact":
            cb = books[key]
            y = torch.empty_like(codes)
            far_all = torch.zeros(codes.shape[:2], dtype=torch.bool)
            for i in range(0, codes.shape[0], 64):
                cc = codes[i:i + 64]
                dist = (cc[:, :, None, :] - cb[None]).abs().amax(-1)
                dmin, arg = dist.min(-1)
                near = torch.gather(cb[None].expand(cc.shape[0], -1, -1, -1), 2, arg[:, :, None, None].expand(-1, -1, 1, 2))[:, :, 0]
                # same rule as the tables: distance rounded up to half a code unit
                far = torch.ceil(dmin * 2) / 2 > delta if delta is not None else torch.zeros_like(dmin, dtype=torch.bool)
                far_all[i:i + 64] = far
                y[i:i + 64] = torch.where(far[..., None], cc, near)
        else:
            idx_t, dist_t, cent, grp = tables
            addr = (codes[..., 0].long() + 128) + 256 * (codes[..., 1].long() + 128)        # x low byte, y high byte
            flat = grp[key][None, :] * 65536 + addr
            idx = idx_t.reshape(-1)[flat]
            near = cent[grp[key][None, :].expand_as(idx), idx]                               # [T, npos, 2]
            if delta is not None:
                far_all = dist_t.reshape(-1)[flat].float() / 2 > delta
            else:
                far_all = torch.zeros(idx.shape, dtype=torch.bool)
            y = torch.where(far_all[..., None], codes, near)
        H.pt[0] += int(far_all.sum())
        H.pt[1] += far_all.numel()
        if far_all.numel():
            H.worst = max(H.worst, float(far_all.float().mean(1).max()))
            H.pos_counts[key] = H.pos_counts.get(key, 0) + far_all.sum(0)
        return ((y * scale[None, :, None]).reshape(shp).to(x.dtype),)
    return f


# ---------------------------------------------------------------- pools and tables

def pool_fit(allcodes, feat, R, seed):
    grp = Q.feature_kmeans(feat, R, seed=seed)
    g = torch.Generator().manual_seed(seed * 7919 + R)
    pts = []
    for j in range(R):
        m = (grp == j).nonzero()[:, 0]
        if m.numel() == 0:
            m = torch.randint(0, allcodes.shape[0], (1,), generator=g)
        p = allcodes[m].reshape(-1, 2)
        pts.append(p[torch.randint(0, p.shape[0], (8192,), generator=g)])
    pool = torch.cat([Q.batched_kmeans(torch.stack(pts[i:i + 32]), seed=seed, round_out=False) for i in range(0, R, 32)])
    return pool, grp


def pool_tables(pool):
    """[R, 65536] nearest index (L-infinity, lowest index on ties) and 2x distance (uint8, saturating)."""
    a = torch.arange(1 << 16)
    # offset-binary address, the same as the lookup: addr = (x + 128) + 256 * (y + 128)
    xy = (torch.stack((a & 255, a >> 8), 1) - 128).float().clamp(-127, 127)
    idx = torch.empty(pool.shape[0], 1 << 16, dtype=torch.int64)
    dist = torch.empty(pool.shape[0], 1 << 16, dtype=torch.uint8)
    for r in range(pool.shape[0]):
        for s in range(0, 1 << 16, 16384):
            d = (xy[s:s + 16384, None, :] - pool[r][None]).abs().amax(-1)
            m, i = d.min(-1)
            idx[r, s:s + 16384] = i
            dist[r, s:s + 16384] = torch.clamp(torch.ceil(m * 2), max=255).to(torch.uint8)
    return idx, dist


# ---------------------------------------------------------------- statistics

def paired(a, b, n_boot=2000, seed=0):
    """Per-token mean NLL difference a - b over sequences, with a 95% bootstrap interval (resampling sequences)."""
    da = torch.tensor([s for s, _ in a], dtype=torch.float64)
    db = torch.tensor([s for s, _ in b], dtype=torch.float64)
    n = torch.tensor([t for _, t in a], dtype=torch.float64)
    est = float((da - db).sum() / n.sum())
    g = torch.Generator().manual_seed(seed)
    k = len(a)
    idx = torch.randint(0, k, (n_boot, k), generator=g)
    boots = (da[idx] - db[idx]).sum(1) / n[idx].sum(1)
    lo, hi = torch.quantile(boots, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return est, lo, hi


def ppl(r):
    return math.exp(sum(s for s, _ in r) / sum(t for _, t in r))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--calib-seqs", type=int, default=16)
    ap.add_argument("--eval-seqs", type=int, default=8)
    ap.add_argument("--samples", type=int, default=1024)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    torch.manual_seed(0)
    cache = CACHE if not args.smoke else CACHE / "smoke"
    cache.mkdir(parents=True, exist_ok=True)
    res = json.loads(args.out.read_text()) if args.out.exists() and not args.smoke else dict(configs={})
    done = res["configs"]

    def save():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")

    model, calib_b, val_b, test_b = load(args)
    cf = cache / "calib.pt"
    if cf.exists():
        calib = torch.load(cf)
    else:
        calib = D.calibrate_with_first(model, calib_b, args.samples)
        torch.save(calib, cf)
    keys = sorted(calib)
    npos = {k: calib[k]["codes"].shape[0] for k in keys}
    total = sum(npos.values())
    allcodes = torch.cat([calib[k]["codes"] for k in keys])
    if not args.smoke and not CODES.exists():
        torch.save(allcodes.to(torch.int8), CODES)
    print(f"{total:,} positions, {allcodes.shape[1]} samples each", flush=True)

    def split(t):
        out, i = {}, 0
        for k in keys:
            out[k] = t[i:i + npos[k]]
            i += npos[k]
        return out

    def run(name, mk, **meta):
        if name in done:
            return
        t = time.time()
        entry = dict(meta)
        for sname, batches in (("val", val_b), ("test", test_b)):
            H = mk()
            try:
                entry[sname] = seq_nll(model, batches)
            finally:
                if H is not None:
                    H.remove()
            if H is not None and H.pt[1]:
                top = 0.0
                if H.pos_counts:
                    cnt = torch.cat([v.flatten().float() for v in H.pos_counts.values()])
                    k = max(1, cnt.numel() // 100)
                    top = float(cnt.topk(k).values.sum() / cnt.sum().clamp(min=1))
                entry[f"{sname}_passthrough"] = dict(rate=H.pt[0] / H.pt[1], worst_token=H.worst, top1pct_positions=top)
        done[name] = entry
        save()
        print(f"{name:28s} val ppl {ppl(entry['val']):8.3f}  test ppl {ppl(entry['test']):8.3f}"
              + (f"  pass-through {100 * entry['val_passthrough']['rate']:.3f}%" if "val_passthrough" in entry else "")
              + f"  ({time.time() - t:.0f} s)", flush=True)

    # ---- references
    run("fp", lambda: None, kind="ref")
    for b in (8, 10, 12, 16):
        run(f"int{b} codes", lambda b=b: install(model, calib, "int", bits=b), kind="width", bits=b)
    for mu in (16, 64):
        run(f"mulaw{mu} codes", lambda mu=mu: install(model, calib, "mulaw", mu=mu), kind="width", mu=mu)

    # ---- pools x delta (table-based)
    feat = Q.density_features(allcodes)
    for R in RS:
        for seed in ([0, 1] if R in SEED2 else [0]):
            if all(f"pool {R} s{seed} d{d}" in done for d in DELTAS):
                continue
            pf = cache / f"pool{R}_s{seed}.pt"
            if pf.exists():
                pool, grp, idx_t, dist_t = torch.load(pf)
            else:
                t = time.time()
                pool, grp = pool_fit(allcodes, feat, min(R, total), seed)
                idx_t, dist_t = pool_tables(pool)
                torch.save((pool, grp, idx_t, dist_t), pf)
                print(f"  pool {R} seed {seed}: fitted + tables in {time.time() - t:.0f} s", flush=True)
            tables = (idx_t, dist_t, pool, split(grp))
            for d in DELTAS:
                run(f"pool {R} s{seed} d{d}", lambda d=d: install(model, calib, "table", tables=tables, delta=d),
                    kind="pool", R=R, seed=seed, delta=d)

    # ---- exact per-position codebooks (distance search; slow)
    if not all(f"exact d{d}" in done for d in (16, None)):
        ef = cache / "exact.pt"
        if ef.exists():
            exact = torch.load(ef)
        else:
            exact = torch.cat([Q.batched_kmeans(allcodes[i:i + 128], round_out=False) for i in range(0, total, 128)])
            torch.save(exact, ef)
        eb = split(exact)
        for d in (16, None):
            run(f"exact d{d}", lambda d=d: install(model, calib, "exact", books=eb, delta=d), kind="exact", delta=d)

    # ---- statistics and selection (validation), report on test
    ref = done["int8 codes"]
    summary = {}
    for name, e in done.items():
        s = dict(val_ppl=ppl(e["val"]), test_ppl=ppl(e["test"]))
        s["val_dnll_vs_int8"] = paired(e["val"], ref["val"])
        s["test_dnll_vs_int8"] = paired(e["test"], ref["test"])
        s["val_dnll_vs_fp"] = paired(e["val"], done["fp"]["val"])
        if "val_passthrough" in e:
            s["val_passthrough"] = e["val_passthrough"]
        summary[name] = s
    pools = [(n, done[n]) for n in done if done[n].get("kind") == "pool"]
    ok = [(n, e) for n, e in pools
          if summary[n]["val_dnll_vs_int8"][2] <= 0.10 and e.get("val_passthrough", {}).get("rate", 0) <= 0.01]
    ok.sort(key=lambda ne: (ne[1]["R"], -(ne[1]["delta"] if ne[1]["delta"] is not None else 1e9)))
    selected = ok[0][0] if ok else None
    front = []
    for n, e in sorted(pools, key=lambda ne: summary[ne[0]]["val_dnll_vs_int8"][0]):
        rate = e.get("val_passthrough", {}).get("rate", 0)
        if not any(f["R"] <= e["R"] and f["rate"] <= rate for f in front):
            front.append(dict(config=n, R=e["R"], rate=rate, val_dnll=summary[n]["val_dnll_vs_int8"]))
    res.update(summary=summary, selection_rule="smallest R, then largest delta, with val pass-through <= 1% and the "
               "upper 95% bootstrap bound of val dNLL vs INT8 codes <= 0.10 nats/token", selected=selected,
               selected_test=summary.get(selected), pareto_val=front)
    save()
    print(f"selected on validation: {selected}", flush=True)
    if selected:
        s = summary[selected]
        print(f"  test: ppl {s['test_ppl']:.3f}, dNLL vs INT8 codes {s['test_dnll_vs_int8'][0]:+.4f} "
              f"[{s['test_dnll_vs_int8'][1]:+.4f}, {s['test_dnll_vs_int8'][2]:+.4f}] nats/token", flush=True)

    # ---- with INT8 per-output-channel weights (in place, last)
    cands = [n for n in [selected, "pool 1024 s0 d16", "pool 256 s0 d16", "pool 1024 s0 d8"] if n and n in done]
    if any(f"W8 | {n}" not in done for n in cands + ["int8 codes"]):
        with torch.no_grad():
            for layer in model.model.layers:
                for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                    w = layer.get_submodule(name).weight
                    sc = w.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
                    w.copy_(torch.round(w / sc).clamp(-127, 127) * sc)
        run("W8 | fp", lambda: None, kind="w8")
        run("W8 | int8 codes", lambda: install(model, calib, "int", bits=8), kind="w8")
        for n in dict.fromkeys(cands):
            e = done[n]
            pf = cache / f"pool{e['R']}_s{e['seed']}.pt"
            pool, grp, idx_t, dist_t = torch.load(pf)
            tables = (idx_t, dist_t, pool, split(grp))
            run(f"W8 | {n}", lambda d=e["delta"], tables=tables: install(model, calib, "table", tables=tables, delta=d),
                kind="w8", base=n)
        for n in [k for k in done if k.startswith("W8 | ")]:
            summary[n] = dict(val_ppl=ppl(done[n]["val"]), test_ppl=ppl(done[n]["test"]),
                              test_dnll_vs_w8int8=paired(done[n]["test"], done["W8 | int8 codes"]["test"]))
        save()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
