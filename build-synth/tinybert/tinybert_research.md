# TinyBERT on ZCU102: analytical research report

This deterministic report contains software-model estimates only. No synthesis,
implementation, timing closure, or hardware measurement was performed.

## Model

| Item | Value |
| --- | ---: |
| Hidden size | 312 |
| Intermediate size | 1,200 |
| Encoder layers | 4 |
| Attention heads | 12 |
| Sequence length used | 128 |
| Parameters | 14,252,592 |
| Dense MACs | 623,640,576 |
| Estimated total operations | 1,253,425,152 |

## Selected tile and projection schedules

Selected shape: **M8 × K16 × N8**. Both precision variants fit the accounted ZCU102 resource limits.

| Precision | Workload | Idealized cycles | MAC utilization | Useful DDR bytes |
| --- | --- | ---: | ---: | ---: |
| W8 | attention_qkv | 37,440 | 0.975 | 9,824,256 |
| W8 | attention_output | 12,480 | 0.975 | 3,274,752 |
| W8 | ffn_expand | 48,000 | 0.975 | 12,595,200 |
| W8 | ffn_project | 46,800 | 1.000 | 12,140,544 |
| W4 | attention_qkv | 37,440 | 0.975 | 7,488,000 |
| W4 | attention_output | 12,480 | 0.975 | 2,496,000 |
| W4 | ffn_expand | 48,000 | 0.975 | 9,600,000 |
| W4 | ffn_project | 46,800 | 1.000 | 9,145,344 |

## Nonlinear candidates

| Candidate | Domain | Entries | Table bytes | Max absolute error | RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| integer_sqrt | unsigned integers 0 through 255 | 256 | 128 | 0.968719 | 0.559706 |
| gelu | all signed INT8 codes at scale 1/16 | 256 | 256 | 0.0311028 | 0.0114767 |
| max_sub_exp | 256 max-subtracted addresses at step 1/16 | 256 | 512 | 7.58548e-06 | 3.9973e-06 |
| reciprocal_1_refine | integer divisors 1 through 256 | 256 | 544 | 1.39138e-08 | 3.59826e-09 |

## Attention storage

- Full score matrix: 786,432 bytes
- Online state: 172,032 bytes
- Full/online ratio: 4.57×

## Roofline latency split

| Precision | Compute (ms) | Bandwidth (ms) | Roofline latency (ms) | Limit |
| --- | ---: | ---: | ---: | --- |
| W8 | 3.045 | 2.444 | 3.045 | compute |
| W4 | 3.045 | 1.302 | 3.045 | compute |

## Encoder schedule

- Events: 13
- Dependency-safe: true
- Serial time: 5.429 ms
- Overlapped makespan: 3.656 ms
- Modeled overlap: 32.7%

## Resource envelope

- Accounted fields fit: true
- Accounted LUTs: 30,720
- Accounted DSPs: 1,024
- BRAM36 lower bound: 1
- Unmodeled: flip-flops, routing, control and address generation, DDR interfaces, timing closure

## Low-bit model study

Deterministic synthetic agreement against the integer reference; this is neither training nor task accuracy.

| Variant | Synthetic prediction agreement |
| --- | ---: |
| W8 clipping | 100.0% |
| symmetric W4 | 87.5% |
| mixed W2/W4 | 53.1% |
| ternary | 75.0% |

## BERT-base extrapolation

| Precision | Encoder weights | Encoder operations | Encoder traffic | PL DDR fit |
| --- | ---: | ---: | ---: | --- |
| W8 | 85,054,464 B | 22,347,251,712 | 87,413,760 B | true |
| W4 | 42,527,232 B | 22,347,251,712 | 44,886,528 B | true |

BERT-base values are encoder-only extrapolations under the same accounting; they
are not benchmark or implementation results.
