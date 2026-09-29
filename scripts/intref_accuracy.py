"""Build the quantization plan and measure the fully integer reference model on SST-2.

  python scripts/intref_accuracy.py            # calibrate (256 SST-2 training sentences), save the plan,
                                               # run lutc.intref.IntTinyBert on the validation set

Writes docs/plans/tinybert-sst2-int8.json and docs/measurements/intref-accuracy--tinybert-sst2.json.
The number to reproduce is the patched whole-model run with the same designs
(docs/measurements/linear-quant-accuracy--tinybert-sst2.json, "full integer model: smooth0.75": 88.53%);
this model additionally makes the residual adds, embeddings, pooler and classifier integer and uses
integer requantization everywhere, so small differences are expected.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layernorm_stats as LS  # noqa: E402

ROOT = LS.ROOT
PLAN = ROOT / "docs/plans/tinybert-sst2-int8.json"
OUT = ROOT / "docs/measurements/intref-accuracy--tinybert-sst2.json"


def main() -> None:
    torch, model, batches = LS.load()
    sys.path.insert(0, str(ROOT))
    from lutc.intref import IntTinyBert, plan as P
    from lutc.trained_benchmark import BenchmarkSpec, _mcnemar_exact

    spec = BenchmarkSpec(max_length=128)
    _, _, cal = LS.load("train", 256)
    t0 = time.time()
    pl = P.build(model, cal, meta=dict(model=spec.model_id, revision=spec.model_revision, calibration=
                                       "256 SST-2 training sentences, max_length 128, live tokens"))
    P.save(pl, PLAN)
    print(f"plan built in {time.time() - t0:.0f} s -> {PLAN}", flush=True)
    im = IntTinyBert(P.load(PLAN), model)

    ref, preds, labels = [], [], []
    t0 = time.time()
    with torch.inference_mode():
        for bt in batches:
            ref += model(**{k: v for k, v in bt.items() if k != "labels"}).logits.argmax(-1).tolist()
            preds += im.predict(bt)
            labels += bt["labels"].tolist()
    fp32 = sum(a == b for a, b in zip(ref, labels))
    c = sum(a == b for a, b in zip(preds, labels))
    fl = sum(a != b for a, b in zip(preds, ref))
    g = (fl + c - fp32) // 2
    r = dict(correct=c, accuracy=c / len(labels), flips=fl, mcnemar_p=_mcnemar_exact(g, fl - g),
             fp32_correct=fp32, total=len(labels), seconds=time.time() - t0, plan=str(PLAN.relative_to(ROOT)))
    print(f"fp32 {100 * fp32 / len(labels):.2f}%   integer reference {100 * c / len(labels):.2f}%  flips {fl}  "
          f"p={r['mcnemar_p']:.3f}  ({r['seconds']:.0f} s)")
    OUT.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
