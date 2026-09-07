# Related papers

This reading list records the literature used to motivate, design, and evaluate
LUTC. The papers are grouped by their role in the project. Papers in the first
two sections are the most important for positioning the compiler contribution.

## Lookup computation for low-bit neural networks and LLMs

1. **LUTMUL: Exceed Conventional FPGA Roofline Limit by LUT-based Efficient
   Multiplication for Neural Network Inference** (ASP-DAC 2025).
   [arXiv:2411.11852](https://arxiv.org/abs/2411.11852). Uses FPGA LUT primitives
   for low-bit multiplication and is the closest FPGA arithmetic baseline.

2. **LUT Tensor Core: Lookup Table Enables Efficient Low-Bit LLM Inference
   Acceleration** (ISCA 2025).
   [arXiv:2408.06003](https://arxiv.org/abs/2408.06003). Introduces table-based
   mixed-precision matrix multiplication, table symmetrization, precomputation
   fusion, and specialized tiling.

3. **LUT-LLM: Efficient Large Language Model Inference with Memory-based
   Computations on FPGAs** (FCCM 2026).
   [arXiv:2511.06174](https://arxiv.org/abs/2511.06174). Uses vector quantization
   and memory-backed lookup tables, making it relevant to streamed weights,
   BRAM tables, and spatial-temporal scheduling.

4. **LUT-NN: Empower Efficient Neural Network Inference with Centroid Learning
   and Table Lookup** (MobiCom 2023).
   [Microsoft Research](https://www.microsoft.com/en-us/research/publication/lut-nn-empower-efficient-neural-network-inference-with-centroid-learning-and-table-lookup/),
   [DOI:10.1145/3570361.3613285](https://doi.org/10.1145/3570361.3613285).
   Uses learned centroids and product quantization to replace computation with
   table lookup.

5. **T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on
   Edge.** [arXiv:2407.00088](https://arxiv.org/abs/2407.00088). Motivates the
   project's bit-plane-indexed lookup candidate.

## LUT-based neural-network optimization

6. **LogicNets: Co-Designed Neural Networks and Circuits for
   Extreme-Throughput Applications** (FPL 2020).
   [arXiv:2004.03021](https://arxiv.org/abs/2004.03021). Establishes the mapping
   of sparse, low-bit neurons to FPGA truth tables.

7. **PolyLUT: Learning Piecewise Polynomials for Ultra-Low Latency FPGA
   LUT-based Inference** (FPT 2023).
   [arXiv:2309.02334](https://arxiv.org/abs/2309.02334). Places richer polynomial
   neuron functions inside LUTs.

8. **PolyLUT-Add: FPGA-Based LUT Inference with Wide Inputs** (FPT 2024).
   [arXiv:2406.04910](https://arxiv.org/abs/2406.04910). Combines smaller LUT
   neurons with adders to support wider effective fan-in.

9. **NeuraLUT: Hiding Neural Network Density in Boolean Synthesizable
   Functions** (FPL 2024).
   [arXiv:2403.00849](https://arxiv.org/abs/2403.00849). Folds a small neural
   subnetwork into a synthesizable lookup function.

10. **NeuraLUT-Assemble: An Architecture for High-Performance Neural Network
    Inference using LUTs.**
    [arXiv:2504.00592](https://arxiv.org/abs/2504.00592). Builds larger models
    from native-sized LUT functions and studies pipelining.

11. **ReducedLUT: Table Decomposition with "Don't Care" Conditions** (FPGA
    2025). [arXiv:2412.18579](https://arxiv.org/abs/2412.18579). Compresses
    individual neural tables through decomposition and training-derived
    don't-cares; it is the closest prior work to the within-table compression
    direction.

12. **CompressedLUT** (FPGA 2024).
    [Project repository](https://github.com/kiabuzz/CompressedLUT). Performs
    lossless table decomposition using self-similar subtables, shifts, and
    biases. ReducedLUT extends this line of work.

13. **Differentiable Weightless Neural Networks** (ICML 2024).
    [arXiv:2410.11112](https://arxiv.org/abs/2410.11112). Trains networks built
    directly from interconnected lookup tables.

14. **NullaNet Tiny: Ultra-low-latency DNN Inference Through Fixed-function
    Combinational Logic.** [arXiv:2104.05421](https://arxiv.org/abs/2104.05421).
    Uses unobserved input patterns as don't-cares for logic minimization.

15. **TreeLUT: Efficient Decision Tree Based Inference on FPGAs** (FPGA 2025).
    [arXiv:2501.01511](https://arxiv.org/abs/2501.01511). Maps boosted decision
    trees to LUT, multiplexer, and adder structures.

16. **SparseLUT: Learning Sparse Connectivity for LUT-based Neural Networks.**
    [arXiv:2503.12829](https://arxiv.org/abs/2503.12829). Learns sparse
    connectivity instead of relying on random wiring.

17. **A Survey on LUT-based Deep Neural Networks Implemented in FPGAs.**
    [arXiv:2506.07367](https://arxiv.org/abs/2506.07367). Provides the main
    taxonomy used to position the project within LUT-based FPGA inference.

## Compiler and HLS baselines

18. **ScaleHLS: A New Scalable High-Level Synthesis Framework on Multi-Level
    Intermediate Representation.**
    [arXiv:2107.11673](https://arxiv.org/abs/2107.11673). The closest comparison
    for MLIR-based HLS, automatic transformations, scheduling, and design-space
    exploration.

19. **Allo: A Programming Model for Composable Accelerator Design.**
    [arXiv:2404.04815](https://arxiv.org/abs/2404.04815). Separates algorithm
    specification from compute, memory, communication, and datatype schedules.

20. **CIRCT: Circuit IR Compilers and Tools.**
    [Project documentation](https://circt.llvm.org/). CIRCT is backend
    infrastructure for lowering the project's `hw`, `comb`, and `seq` IR to
    SystemVerilog, rather than a competing neural-network compiler.

21. **xDSL: A Python-native Compiler Toolkit.**
    [Project documentation](https://xdsl.dev/). xDSL supplies the Python-native
    IR framework used for the compiler and its LUTNN representation.

## TinyBERT and quantization context

22. **TinyBERT: Distilling BERT for Natural Language Understanding** (Findings
    of EMNLP 2020).
    [ACL Anthology](https://aclanthology.org/2020.findings-emnlp.372/). Defines
    the four-layer TinyBERT architecture used for the encoder dimensions.

23. **TernaryBERT: Distillation-aware Ultra-low Bit BERT.**
    [arXiv:2009.12812](https://arxiv.org/abs/2009.12812). Supplies evidence for
    ternary and low-bit BERT models, while using a different quantization-aware
    distillation methodology from the current LUTC experiments.

24. **ZeroQuant: Efficient and Affordable Post-Training Quantization for
    Large-Scale Transformers** (NeurIPS 2022).
    [arXiv:2206.01861](https://arxiv.org/abs/2206.01861). Provides transformer
    post-training quantization and layer-wise knowledge-distillation context.

25. **BERT: Pre-training of Deep Bidirectional Transformers for Language
    Understanding.** [arXiv:1810.04805](https://arxiv.org/abs/1810.04805).
    Defines the encoder operations implemented by the project: attention,
    projections, feed-forward layers, residuals, and normalization.

## FPGA transformer acceleration

26. **FTRANS: Energy-Efficient Acceleration of Transformers using FPGA.**
    [arXiv:2007.08563](https://arxiv.org/abs/2007.08563). Combines
    block-circulant weight compression with an FPGA architecture for
    transformer language models, establishing an early compressed-inference
    baseline.

27. **DFX: A Low-latency Multi-FPGA Appliance for Accelerating
    Transformer-based Text Generation** (MICRO 2022).
    [arXiv:2209.10797](https://arxiv.org/abs/2209.10797). Maps GPT-2 inference
    end to end across four FPGA cards using model parallelism and a
    model-aware dataflow.

28. **FlightLLM: Efficient Large Language Model Inference with a Complete
    Mapping Flow on FPGAs** (FPGA 2024).
    [arXiv:2401.03868](https://arxiv.org/abs/2401.03868). Provides a complete
    mapping flow for compressed LLMs and explicitly co-designs sparse compute,
    mixed precision, on-chip decoding, and the FPGA memory hierarchy.

29. **EdgeLLM: A Highly Efficient CPU-FPGA Heterogeneous Edge Accelerator for
    Large Language Models.**
    [arXiv:2407.21325](https://arxiv.org/abs/2407.21325). Maps complete LLM
    inference to a CPU-FPGA edge system with mixed-precision compute and a
    compiler-directed data-parallel organization.

30. **ProTEA: Programmable Transformer Encoder Acceleration on FPGA.**
    [arXiv:2409.13975](https://arxiv.org/abs/2409.13975). Implements a
    runtime-programmable dense transformer encoder and studies tiling across
    attention and feed-forward blocks.

31. **SECDA-TFLite: A Toolkit for Efficient Development of FPGA-based DNN
    Accelerators for Edge Inference** (JPDC 2023).
    [DOI:10.1016/j.jpdc.2022.11.005](https://doi.org/10.1016/j.jpdc.2022.11.005).
    Integrates FPGA accelerators with TFLite and evaluates a BERT-family design
    on an edge FPGA, making it relevant to end-to-end framework integration.

## Recommended reading order

For a compact introduction to the project, read TinyBERT, LogicNets, LUTMUL,
LUT Tensor Core, LUT-LLM, ReducedLUT, ScaleHLS, and Allo, in that order.

The closest comparison set for the eventual compiler paper is LUTMUL, LUT
Tensor Core, LUT-LLM, ScaleHLS, and Allo. LogicNets, PolyLUT, NeuraLUT, and
ReducedLUT establish the broader LUT-based neural-network landscape, but do not
implement the same dense TinyBERT compiler problem.
