"""TinyBERT's real GELU statistics, and the fixed-point widths they justify.

TinyBERT applies GELU (exact erf form) to the 1200-wide FFN-up output in each of its 4 layers.
For every layer this records, on the SST-2 validation set at max length 128 (live tokens only):

  * max |x| and percentiles of the GELU input, the fraction of inputs in the saturated tails
    (x < -4: GELU ~ 0, x > 4: GELU ~ x), and the per-channel maxima (outlier channels)
  * max GELU output

Input and output ranges are calibrated on 256 SST-2 *training* sentences (power of two above the
max), then a width sweep measures SST-2 validation accuracy with exact GELU on a quantized input,
or exact GELU with a quantized output, one knob at a time. A clipped-range sweep tests a smaller
input range than the calibrated maximum (the saturating tails make this cheap for GELU).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as LS  # noqa: E402

ROOT = LS.ROOT
OUT = ROOT / "docs/measurements/gelu-stats--tinybert-sst2-len128.json"
N_LAYERS = 4


def acts(model):
    return [layer.intermediate for layer in model.bert.encoder.layer]


def run(torch, model, batches, fn=None):
    """Run the model with every layer's GELU replaced by fn(x, layer_index) (None = original)."""
    mods = acts(model)
    orig = [m.intermediate_act_fn.act for m in mods]
    if fn is not None:
        for i, m in enumerate(mods):
            m.intermediate_act_fn.act = (lambda x, i=i: fn(x, i))
    preds, labels = [], []
    try:
        with torch.inference_mode():
            for b in batches:
                preds += model(**{k: v for k, v in b.items() if k != "labels"}).logits.argmax(-1).tolist()
                labels += b["labels"].tolist()
    finally:
        for m, o in zip(mods, orig):
            m.intermediate_act_fn.act = o
    return preds, labels


def main() -> None:
    torch, model, batches = LS.load()
    import torch.nn.functional as F
    from lutc.trained_benchmark import _mcnemar_exact

    gelu = F.gelu
    st = [dict(x_max=0.0, x_min=0.0, y_max=0.0, n=0, lo4=0, hi4=0, samples=[], ch_max=None) for _ in range(N_LAYERS)]
    mask = {}

    def spy(x, i):
        live = mask["m"]                       # [batch, seq] attention mask of the current batch
        xs = x[live.bool()]                    # [tokens, 1200]
        s = st[i]
        s["x_max"] = max(s["x_max"], float(xs.max())); s["x_min"] = min(s["x_min"], float(xs.min()))
        s["n"] += xs.numel(); s["lo4"] += int((xs < -4).sum()); s["hi4"] += int((xs > 4).sum())
        s["samples"].append(xs.flatten()[:: 97].clone())
        cm = xs.abs().amax(0)
        s["ch_max"] = cm if s["ch_max"] is None else torch.maximum(s["ch_max"], cm)
        y = gelu(x)
        s["y_max"] = max(s["y_max"], float(y[live.bool()].max()))
        return y

    def run_spy(bs):
        mods = acts(model)
        orig = [m.intermediate_act_fn.act for m in mods]
        for i, m in enumerate(mods):
            m.intermediate_act_fn.act = (lambda x, i=i: spy(x, i))
        preds, labels = [], []
        try:
            with torch.inference_mode():
                for b in bs:
                    mask["m"] = b["attention_mask"]
                    preds += model(**{k: v for k, v in b.items() if k != "labels"}).logits.argmax(-1).tolist()
                    labels += b["labels"].tolist()
        finally:
            for m, o in zip(mods, orig):
                m.intermediate_act_fn.act = o
        return preds, labels

    ref, labels = run_spy(batches)
    fp32 = sum(p == l for p, l in zip(ref, labels))
    print(f"fp32 {100 * fp32 / len(labels):.2f}%")
    layers = []
    for i, s in enumerate(st):
        v = torch.cat(s["samples"]).float()
        q = torch.quantile(v, torch.tensor([0.001, 0.01, 0.5, 0.99, 0.999]))
        cm = s["ch_max"]
        top = torch.topk(cm, 5)
        layers.append(dict(layer=i, x_min=s["x_min"], x_max=s["x_max"], y_max=s["y_max"],
                           frac_below_m4=s["lo4"] / s["n"], frac_above_4=s["hi4"] / s["n"],
                           quantiles={k: float(x) for k, x in zip(("p0.1", "p1", "p50", "p99", "p99.9"), q)},
                           channel_max_median=float(cm.median()), top_channels=top.indices.tolist(),
                           top_channel_max=top.values.tolist()))
        L = layers[-1]
        print(f"layer {i}: x in [{L['x_min']:.2f}, {L['x_max']:.2f}]  p0.1 {q[0]:.2f} p99.9 {q[4]:.2f}  "
              f"x<-4 {100 * L['frac_below_m4']:.3f}%  x>4 {100 * L['frac_above_4']:.4f}%  y<{L['y_max']:.2f}  "
              f"ch-max median {L['channel_max_median']:.2f}, top {[round(t, 1) for t in L['top_channel_max']]}")

    # calibration on SST-2 training sentences
    _, _, cal_batches = LS.load("train", 256)
    cal = [dict(x=0.0, y=0.0) for _ in range(N_LAYERS)]

    def cal_fn(x, i):
        y = gelu(x)
        cal[i]["x"] = max(cal[i]["x"], float(x.abs().max())); cal[i]["y"] = max(cal[i]["y"], float(y.max()))
        return y

    run(torch, model, cal_batches, cal_fn)
    xr = [2.0 ** math.ceil(math.log2(c["x"])) for c in cal]
    yr = [2.0 ** math.ceil(math.log2(c["y"])) for c in cal]
    print("calibrated input ranges :", xr)
    print("calibrated output ranges:", yr)

    def score(fn):
        pr, _ = run(torch, model, batches, fn)
        c = sum(p == l for p, l in zip(pr, labels))
        fl = sum(a != b for a, b in zip(pr, ref))
        g = (fl + c - fp32) // 2
        return dict(correct=c, accuracy=c / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g))

    sweep = []

    def rec(knob, bits, r, extra=""):
        sweep.append(dict(knob=knob, bits=bits, **r))
        print(f"{knob:10s} {bits:3d} {extra:10s} acc {100 * r['accuracy']:6.2f}%  flips {r['flips']:3d}  "
              f"p={r['mcnemar_p']:.3f}", flush=True)

    for b in (6, 7, 8, 10, 12, 16):
        rec("in_bits", b, score(lambda x, i, b=b: gelu(LS.quant(x, b, xr[i]))))
    for b in (6, 8, 10, 12):
        rec("out_bits", b, score(lambda x, i, b=b: LS.quant(gelu(x), b, yr[i])))
    # clipped input range: the calibrated range divided by 2**k, 8 bits (values beyond saturate)
    for k in (1, 2, 3):
        r = score(lambda x, i, k=k: gelu(LS.quant(x, 8, xr[i] / 2 ** k)))
        sweep.append(dict(knob="in8_clip", bits=k, **r))
        print(f"in 8 bits, range/2^{k}  acc {100 * r['accuracy']:6.2f}%  flips {r['flips']:3d}  p={r['mcnemar_p']:.3f}",
              flush=True)

    OUT.write_text(json.dumps(dict(
        description="TinyBERT SST-2 GELU statistics (validation, max_length 128, live tokens) per layer; ranges "
        "calibrated on 256 training sentences; accuracy vs widths with exact GELU, one knob at a time.",
        fp32_correct=fp32, total=len(labels), layers=layers, calibrated_input_range=xr,
        calibrated_output_range=yr, width_sweep=sweep), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
