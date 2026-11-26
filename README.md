# OSAK

OSAK (**Optimized Structural Adaptation Kernel**) is a CPU-first research prototype studying input-dependent topology, operator mixtures, and adaptive computation depth.

**Scientific status:** no claim of superiority or speedup. Sparse aggregation reduces message aggregation work to O(B·N·K·D), but exact Top-K candidate scoring remains O(B·N²·D); end-to-end speed must be measured.

## Install and run (Windows / CPU)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
pytest -q
python examples/train_xor.py --seed 7
python -m benchmarks.bench_aggregation --repeats 20 --output results/aggregation.csv
```

## Architecture

1. **Input Encoder** validates vectors `[B,F]` or masked sequences `[B,L,F]`, projects to latent features, and pools sequences.
2. **Dynamic Topology Generator** scores candidates one source node at a time, selects Top-K neighbors `[B,N,K]`, and returns differentiable normalized weights. K>N is clamped; K=0 yields empty edges.
3. **Sparse message passing** uses `torch.gather` to fetch selected neighbor states and weighted normalization. The main path does not construct or multiply dense `[B,N,N]` adjacency.
4. **Adaptive Operator Engine** computes four learned operator candidates and uses per-node soft gates to mix them (all candidates are evaluated).
5. **Computational Controller** predicts a halt hazard from the current pooled recurrent state. Training uses weighted intermediate readout; eval performs discrete per-example early stopping.
6. **Output and Structural Trace** returns logits, actual steps executed, edge indices/weights, halt data, and operator gates. `-1` edge indices indicate steps not executed for an example.

Top-K is discrete: gradients do not flow through index ranking, but selected continuous scores/weights remain differentiable. Tests specifically check finite nonzero gradients and an optimizer update of `topology.edge_logits`.

## Status: implemented vs evidence

- **Implemented:** sparse Top-K gather aggregation, adaptive module wiring, train/eval depth semantics, structural traces, CPU benchmark and XOR smoke runner.
- **Automated tests included:** dimensions, K clamping/zero, valid indices, sparse aggregation, invalid/non-finite input, topology gradient/update, controller early/final stop, CPU XOR optimizer step.
- **Measurements:** no raw timings or model results are included until scripts are actually run. Run commands above and commit generated CSVs; do not infer speed from theoretical operation counts.
- **Planned:** parity, copy, reversal, long-distance tasks, and matched Transformer/static-graph/dynamic-fixed/full-OSAK comparisons over multiple seeds. These are not claimed as executed.

See [docs/SPARSE_AGGREGATION.md](docs/SPARSE_AGGREGATION.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md), and [docs/OSAK_PAPER.md](docs/OSAK_PAPER.md).

## Limitations

The row-wise exact Top-K search retains quadratic candidate compute; gather can lose to optimized dense BLAS for small graphs. The operator pool is a soft mixture rather than sparse dispatch. Training unrolls all configured steps; only eval makes early-stop decisions. Sequence handling is pooled classification, not sequence-to-sequence. XOR smoke training is not a convergence or generalization benchmark.
