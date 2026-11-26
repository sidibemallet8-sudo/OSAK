"""CPU aggregation microbenchmark: dense bmm vs Top-K gather aggregation.

Example: python -m benchmarks.bench_aggregation --repeats 20 --output results/aggregation.csv
This measures aggregation only, not topology scoring/selection or the whole model.
"""
import argparse
import csv
import os
import platform
import statistics
import time

import torch

from osak import DynamicTopologyGenerator, sparse_neighbor_aggregate


def measure(fn, repeats, warmup):
    for _ in range(warmup):
        fn().backward()
    fwd, bwd = [], []
    for _ in range(repeats):
        start = time.perf_counter(); loss = fn(); fwd.append(time.perf_counter() - start)
        start = time.perf_counter(); loss.backward(); bwd.append(time.perf_counter() - start)
    return statistics.median(fwd), statistics.median(bwd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[16, 32, 64, 128, 256])
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", default="results/aggregation.csv")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or args.batch < 1 or args.dim < 1:
        parser.error("repeats, batch and dim must be positive; warmup nonnegative")
    torch.manual_seed(1234); torch.set_num_threads(1)
    rows = []
    for n in args.sizes:
        if n < 1: parser.error("sizes must be positive")
        x = torch.randn(args.batch, n, args.dim)
        for requested_k in args.ks:
            if requested_k < 0: parser.error("K must be nonnegative")
            k = min(requested_k, n)
            topology = DynamicTopologyGenerator(args.dim, n, k)
            indices, weights, _ = topology(x)
            dense_adj = x.new_zeros(args.batch, n, n)
            if k:
                dense_adj.scatter_(-1, indices, weights)
            def dense_fn():
                h = x.detach().requires_grad_(True)
                return torch.bmm(dense_adj, h).square().mean()
            def sparse_fn():
                h = x.detach().requires_grad_(True)
                return sparse_neighbor_aggregate(h, indices, weights).square().mean()
            for method, fn, proxy in (("dense", dense_fn, args.batch*n*n*args.dim),
                                      ("topk_gather", sparse_fn, args.batch*n*k*args.dim)):
                fwd, bwd = measure(fn, args.repeats, args.warmup)
                rows.append({"n": n, "k": k, "batch": args.batch, "dim": args.dim,
                    "method": method, "forward_median_seconds": fwd, "backward_median_seconds": bwd,
                    "aggregate_multiply_add_proxy": proxy,
                    "active_edges": args.batch*n*(n if method == "dense" else k),
                    "python": platform.python_version(), "pytorch": torch.__version__,
                    "platform": platform.platform(), "threads": torch.get_num_threads()})
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print(f"Measured aggregation timings written to {args.output}; inspect all rows, no speedup assumed.")


if __name__ == "__main__":
    main()
