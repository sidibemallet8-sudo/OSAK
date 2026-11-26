# Dense vs sparse benchmark

Run `python -m benchmarks.bench_aggregation --sizes 16 32 64 128 256 --ks 1 2 4 8 --repeats 20 --warmup 3 --output results/aggregation.csv`.

The script measures CPU aggregation-only forward/backward median latency using identical states, batch, and selected edges. It reports environment metadata, active-edge counts, and a stated multiply-add proxy. It excludes topology scoring and selection and is not an end-to-end benchmark. Sparse may be slower at small sizes. No timing is reported here until the command is executed on a named machine; generated raw CSV should be committed without editing the measurements.
