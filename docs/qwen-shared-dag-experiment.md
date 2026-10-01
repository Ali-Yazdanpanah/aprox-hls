# Globally shared centroid DAGs on Qwen3-1.7B: experiment design

*Written 2026-09-29; status updated 2026-10-01. Run on Qwen3-1.7B. Results are in
`docs/measurements/qwen-*.json`, in this order:*
- *`qwen-shared-dag*`: first sweeps.*
- *`qwen-outlier-diagnostics`: outliers confirmed as the cause.*
- *`qwen-pin-maddness`: pinned extremes and MADDNESS at Qwen scale.*
- *`qwen-r-delta-sweep`: the statistically selected R × δ grid.*
- *`qwen-pool-scaling`: the R-against-N model.*

*Headline result: with ≤ 1% pass-through, 64-centroid post-training codebooks cost about 0.19–0.25 nats per
token against INT8 codes, and R barely matters above 1,024. The codebook, not the sharing, is the
bottleneck.*

## Question

LUT-LLM (Qwen3-1.7B on an AMD V80) encodes every Linear input pair against its own 64-centroid codebook
with a runtime search. By its own analytical model, that search sets 94–99% of on-chip latency, and it
uses 2,048 of the design's 4,162 DSPs (49%, measured from the released post-route report). A compiled
DAG encoder removes the search.

The obstacle is size. Qwen3-1.7B has 172,032 codebooks, and one DAG per codebook is about 4–9 Gbit
(extrapolated from TinyBERT: 23–54 kbit per DAG). That is 5–12× the V80's roughly 0.77 Gbit of on-chip
memory.

The alternative tested here is **one global pool of R shared codebooks, hence R DAGs.** Each activation
pair position keeps only its own INT8 scale and a pool index. With R ≈ 1,000 the encoder would be about
0.12 Gbit, smaller than LUT-LLM's FP32 codebooks (0.70 Gbit).

**What accuracy survives as R shrinks?**

## Method (`scripts/qwen_shared_dag.py`)

1. **Calibration.** Capture sampled tokens of every Linear-group input on WikiText-2 train text. The
   groups follow LUT-LLM's pair positions: q/k/v input, o_proj input, gate/up input and down_proj input.
   That is 6,144 positions per layer × 28 layers.
2. **Normalization.** Each position gets a scale (max |x| / 127) and 256 INT8 code samples.
3. **Features.** Each position is summarized by a 16×16 density histogram of its codes (sqrt-normalized).
4. **Pool assignment.** L2 k-means on the features splits the positions into R groups.
5. **Pool codebooks.** L∞ k-means (64 centroids, midrange update, the same metric as the hardware and
   `scripts/coquant_codebook.py`) on each group's pooled code samples.
6. **Evaluation.** WikiText-2 test perplexity (default 32 × 512 tokens), with every Linear input replaced
   by its nearest (L∞) centroid in its assigned codebook, decoded with the position's own scale.

Configurations:
- **fp:** no replacement.
- **int8 codes:** INT8 codes only, no centroids.
- **exact:** one codebook per position. This is LUT-LLM's setting, but on INT8 codes.
- **pool R:** R ∈ {64, 256, 1024, 4096}.

Storage per configuration is estimated as R × 56.3 kbit (the measured TinyBERT representative DAG), plus
per-position metadata (pool index and a 16-bit scale). The estimate becomes a measurement once the Qwen
pool codebooks are compiled with the DAG compiler (`lutc/centroid.py` on the `dag-interpreter` branch).

Scope: activation side only. Weights stay in the model's dtype, as in our TinyBERT centroid runs.
LUT-LLM also quantizes weights with 16 centroids, so a full comparison must add that on top.

## Running it

```bash
python scripts/qwen_shared_dag.py --model Qwen/Qwen3-1.7B            # full run
python scripts/qwen_shared_dag.py --smoke                            # tiny random Qwen3, no downloads
```

- **Needs:** `Qwen/Qwen3-1.7B` (about 4 GB) and `wikitext-2-raw-v1` (about 13 MB) from the Hugging Face
  Hub, and about 16 GB RAM at float32.
- **Runtime:** a few hours on an 8-core CPU, mostly perplexity evaluation. A CUDA build of PyTorch would
  cut this sharply.
- **Output:** `docs/measurements/qwen-shared-dag--wikitext2.json`.

## Smoke test (done)

`--smoke` builds a 2-layer random Qwen3 (hidden 64, FFN 192) and runs every configuration.

- It checks the position counting: 384 = 2 × (32 + 32 + 32 + 96), which scales to LUT-LLM's 6,144 per
  layer.
- It checks that INT8-code replacement leaves perplexity unchanged.
- It checks that the exact and pool configurations run.

The random model's perplexity (about 520, roughly its vocabulary size) carries no accuracy information.

## How to read the result

- **The decision point:** if pool R ≈ 1k stays within a small perplexity margin of exact, a resident
  shared-DAG encoder beats LUT-LLM on DSPs (frees about 2,048), on on-chip memory, and on prefill
  latency (up to about 5.9× at 128 tokens by LUT-LLM's model).
- **If only exact holds accuracy,** the DAGs must stream from HBM. That slows decode, which is already
  HBM-bound.
- **If even exact on INT8 codes loses accuracy against LUT-LLM's FP32 search,** a DAG needs a wider input
  domain than INT8 pairs.
