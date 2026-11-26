# OSAK: A Research Prototype for Jointly Adaptive Graph Computation

**Status:** research proposal and implementation note — not a peer-reviewed paper. No benchmark results are claimed in this document.

## Abstract

We introduce OSAK (Optimized Structural Adaptation Kernel), a small recurrent neural architecture designed to study whether input-conditioned graph message passing, contextual operator selection, and adaptive computation weighting can be trained together. OSAK encodes an example into a latent state, initializes a set of learned computational units, predicts a differentiable dense graph over those units at each recurrent step, mixes a fixed pool of lightweight operators, and predicts a per-example halting distribution. The output is a weighted combination of intermediate states, while a structural trace exposes edge activity, operator weights, and expected depth. The current implementation is a CPU-oriented prototype, not evidence of superior accuracy, latency, or parameter efficiency. Crucially, its adjacency is dense and its bounded loop still executes all configured steps; diagnostic sparsity and expected depth do not imply reduced wall-clock computation. We specify falsifiable experiments against matched static-graph, dynamic-graph/fixed-operator, and Transformer baselines, together with synthetic reasoning tasks and resource measurements. This document states the hypothesis and protocol; results will be added only after executable runs with recorded seeds.

## 1. Introduction

Most neural networks use a computation graph fixed before an input is observed. Conditional computation and adaptive-depth methods instead allocate computation according to input-dependent signals. Graph neural networks provide a natural language for message passing, while mixture-of-experts methods offer conditional operator selection. OSAK is a compact experimental framework for studying their interaction, rather than a claim that these ingredients are individually new.

The central research question is:

> Under controlled parameter and compute budgets, does jointly adapting graph connectivity, operator mixtures, and intermediate readout improve the accuracy–compute trade-off on tasks whose examples vary in computational difficulty?

A positive answer requires reproducible evidence, matched baselines, and ablations. The architecture name and visual trace are not contributions by themselves.

## 2. Hypothesis and contributions under test

**Hypothesis.** On a distribution containing examples with heterogeneous reasoning depth, a learned halting distribution and input-conditioned message passing can reduce *effective expected computation* while maintaining task performance, compared with fixed-depth or partially adaptive controls.

This prototype provides:

1. A small modular PyTorch implementation combining differentiable input-conditioned adjacency, per-unit operator mixtures, and adaptive intermediate readout.
2. A structural trace designed for inspecting topology, operator selection, and halting weights.
3. An experimental protocol that separates expected-depth diagnostics from actual FLOPs and measured latency.

These are implementation goals, not validated scientific findings.

## 3. Architecture

Let an input be encoded as `z ∈ R^d`. OSAK maintains `N` latent units `H_t ∈ R^(N×d)` initialized from learned unit embeddings and `z`.

### 3.1 Input encoder

A learned projection and normalization map vectors or masked sequences to one latent vector. Sequence inputs currently use masked mean pooling; this baseline does not preserve token-level outputs or positional order.

### 3.2 Dynamic topology generator

For each recurrent step, learned query/key maps produce pairwise scores:

`A_t = softmax(Q(H_t) K(H_t)^T / sqrt(d), dim = destination)`.

This gives a differentiable, row-normalized dense adjacency. An importance head estimates a distribution over units for readout. The implementation uses dense matrix multiplication; thresholded edge counts are descriptive only. Top-k routing or sparse kernels are future work.

### 3.3 Adaptive operator engine

Each unit is evaluated by four lightweight candidates (GELU, SiLU, tanh, and linear). A learned softmax gate mixes their outputs per unit and step. This is a soft mixture, not sparse expert dispatch: all four candidates are evaluated.

### 3.4 Recurrent update and computational controller

The state update is residual message passing plus the mixed operator output:

`H_(t+1) = H_t + α A_t H_t + O_t(H_t)`.

A controller predicts a halting hazard `p_t` from the importance-weighted pooled state. Survival mass is propagated across steps; intermediate readouts receive weights `w_t = s_t p_t`, and the final configured step receives the remaining mass. The resulting weights sum to one up to floating-point tolerance. This differentiable weighting is inspired by adaptive-computation-time methods. Current training and inference still execute the full maximum number of steps, so it is not an early-exit speedup.

### 3.5 Output and structural trace

A linear head maps the weighted readout to task logits. The trace returns per-step halt probabilities and weights, expected depth, thresholded edge counts, and per-unit operator-mixture weights. These are diagnostics, not explanations of causal reasoning.

## 4. Training objective

For a supervised task, begin with cross-entropy:

`L_task = CE(y, f_θ(x))`.

A research training objective may add an expected-compute penalty:

`L = L_task + λ_depth E[t] + λ_edge L_edge`,

where `E[t]` is the trace's expected step count and `L_edge` must be defined consistently for each baseline. The repository's minimal XOR example currently uses task loss only; regularization strength must be tuned on validation data and reported. Dense execution means `λ_edge` cannot be interpreted as measured FLOP savings without sparse execution.

## 5. Experimental protocol

### 5.1 Tasks

Implement deterministic train/validation/test generators for XOR, k-bit parity, sequence copy, sequence reversal, and a long-distance dependency task. Vary sequence length and reasoning difficulty at test time. Publish generator seeds, splits, and exact definitions. Avoid train/test leakage and report both in-distribution and length-generalization results.

### 5.2 Baselines and ablations

Compare at least:

- A parameter-matched Transformer encoder/classifier.
- A static-graph recurrent model.
- Dynamic topology with a fixed operator and fixed depth.
- Dynamic topology plus operator mixture, fixed depth.
- Full OSAK with learned halting weights.

Ablate topology adaptation, operator adaptation, and halting separately. Match training data, optimization budget, parameter counts as closely as possible, and report unmatched budgets explicitly.

### 5.3 Metrics

Report test loss/accuracy and generalization by task difficulty; trainable parameters; estimated FLOPs with a stated counting convention; actual CPU latency after warm-up (median and dispersion); peak process memory; edge-count diagnostics; expected steps; gradient failures; and results across at least five independent seeds. Include hardware, OS, Python/PyTorch versions, thread count, command, and wall-clock training time. Never infer speed from expected depth alone.

### 5.4 Reproducibility and reporting

Save raw per-seed metrics as machine-readable CSV/JSON, the exact configuration, seeds, and code revision. Keep failed and negative runs. Do not write performance claims into the abstract until the complete protocol has been executed and independently checked.

## 6. Limitations

The current system is a small classification prototype. It uses dense adjacency, evaluates all operator candidates, executes a fixed maximum number of recurrent steps, and pools sequence inputs without positional encodings. Its four operators are a hand-selected pool, not automatically invented operations. There is no benchmark suite or validated comparison in this repository yet. The method combines established ideas (message passing, mixtures, and adaptive computation), and novelty remains an open empirical and literature-review question.

## 7. Conclusion

OSAK makes a testable experimental question concrete: whether jointly learned structure, operation mixtures, and adaptive readout help when examples require different amounts of computation. The current implementation supplies inspectable modules and trace outputs but does not establish improved efficiency or accuracy. The next scientific milestone is a reliable task/baseline harness and measured CPU results, not stronger claims.

## References

1. Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS. https://arxiv.org/abs/1706.03762
2. Graves, A. (2016). *Adaptive Computation Time for Recurrent Neural Networks*. https://arxiv.org/abs/1603.08983
3. Veličković, P. et al. (2018). *Graph Attention Networks*. ICLR. https://arxiv.org/abs/1710.10903
4. Bengio, Y., Léonard, N., & Courville, A. (2013). *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation*. https://arxiv.org/abs/1308.3432
