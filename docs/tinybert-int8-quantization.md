# Getting a real, tool-validated int8 TinyBERT_SST2

## Why this exists

Every real hardware number this project has reported for TinyBERT so far used
a *float32* checkpoint (`Vishnou/TinyBERT_SST2`), quantized ad hoc per
experiment with our own calibration code (`lutc.trained_benchmark`'s
`calibrate_linear_inputs`, and various one-off scratchpad scripts). That's
fine for measuring hardware, but it means nobody outside this project has
checked whether our int8 numbers are *right* -- and we don't have the
background to be confident in a hand-rolled quantization scheme's
correctness on our own say-so.

This does the opposite: it takes the real checkpoint, quantizes it with a
standard, externally-maintained tool (Hugging Face's `optimum` +
ONNX Runtime), and reports the tool's own accuracy check against the real
SST-2 validation set -- so correctness is checked by code we didn't write
and don't have to trust blindly.

We looked for an already-quantized TinyBERT on the Hub first (so we
wouldn't need to quantize anything ourselves at all). The only real one we
found is
[`Mozilla/tinybert-address-autofill`](https://huggingface.co/Mozilla/tinybert-address-autofill),
fine-tuned from the same `huawei-noah/TinyBERT_General_4L_312D` architecture
family for a different task (address-form field detection, not SST-2
sentiment) with a genuine `onnx/model_quantized.onnx` int8 file. Different
task, so not directly usable here -- but it told us which tool is standard
for this: the same `optimum`/ONNX Runtime path used below.

## What we ran, and a real failure worth keeping

**Script:** [`scripts/quantize_tinybert_int8.py`](../scripts/quantize_tinybert_int8.py).
Run it with `.venv/bin/python3 scripts/quantize_tinybert_int8.py`; it writes
`data/tinybert_sst2_onnx/{fp32,int8}/` (git-ignored, like the rest of
`data/` -- rerun to regenerate) and
`docs/measurements/tinybert-int8-quantization--optimum-onnxruntime.json`.

1. Export the real checkpoint to ONNX: `ORTModelForSequenceClassification.from_pretrained(MODEL_ID, revision=REV, export=True)`.
2. **First attempt, which failed for real:** static post-training
   quantization (`AutoQuantizationConfig.avx512_vnni(is_static=True,
   per_channel=True)`), calibrated on 200 real examples from SST-2's real
   training split via `AutoCalibrationConfig.minmax`. This is the
   textbook-standard PTQ recipe. On the real SST-2 validation set it
   produced a model that predicts **positive for every single one of the
   872 examples** -- not "somewhat worse," a constant classifier. Retrying
   with `per_channel=False` gave the identical collapse (444/872, exactly
   the dataset's positive-label count). We did not paper over this: it's
   recorded as `int8_onnx_static_failure` in the measurement JSON.
3. **What actually works:** dynamic quantization,
   `AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=True)`
   -- no calibration data needed; activation ranges are computed per
   inference call instead of fixed ahead of time. This produced a real,
   input-sensitive model.

We did not root-cause *why* static quantization broke this specific
checkpoint (candidates: TinyBERT's non-power-of-two head dimension, 26,
tripping up ONNX Runtime's transformer-attention fusion pass under static
QDQ insertion; or the LayerNorm weight tensors, 1-D, being fed into a
per-channel quantization path that emitted `Axis 1 is out-of-range for
weight ... with rank 1` warnings and produced garbage scale/bias). Static
quantization is disclosed as broken for this model with this tool, not
explained.

## Real results (glue/sst2 validation, 872 examples, real checkpoint revision `5aa94d561e626f70a4380e2a51c786e64f3acad7`)

| Model | Correct | Accuracy | vs. fp32 |
|---|---|---|---|
| fp32 ONNX (exported, unquantized) | 774/872 | 88.76% | — |
| int8 ONNX, **dynamic**, per-channel (avx512_vnni) | 772/872 | 88.53% | **−0.23 pp** |
| int8 ONNX, **static**, per-channel or per-tensor (avx512_vnni) | 444/872 | 50.92% | broken: constant classifier |

The fp32 number matches this project's existing real reference exactly
(`evaluation.tex`'s Table VII cites 88.76%, 774/872, from the same
checkpoint) -- confirming the ONNX export itself is faithful before any
quantization is applied.

## What this is *not* yet

This produces a real, externally-validated int8 **ONNX** model. It is not
yet wired into `lutc`'s own `ModelManifest`/`EncoderBlockWeights` -- pulling
this checkpoint's real weights and this quantization's real int8 codes into
the compiler's model description (rather than our own
`calibrate_linear_inputs`-based extraction, used for every other real
number in this project so far) is separate, not-yet-done work.
