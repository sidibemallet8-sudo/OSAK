# Sparse Top-K aggregation

For states H `[B,N,D]`, topology scores candidate neighbors per source, selects K, and returns indices and weights `[B,N,K]`. Candidate scores are processed row-by-row, avoiding a stored dense `[B,N,N]` score/adjacency tensor. The main message path gathers selected states and computes normalized weighted sums.

K>N is clamped to N. K=0 yields an empty selection and zero aggregate. Invalid shapes, devices, dtypes, index ranges, NaN and infinity raise explicit errors. Zero-sum edge weights produce zero messages. Self-connections are eligible. Inputs and edge weights receive gradients. Index selection is discrete; gradients reach continuous selected edge scores, but not the ranking of omitted candidates.

Aggregation compute is O(B·N·K·D), compared with dense aggregation O(B·N²·D). Exact candidate scoring still costs O(B·N²·D); row-wise scoring reduces score storage but not quadratic search complexity. Therefore sparse aggregation does not imply end-to-end speedup. See benchmark script and report every tested size/K.
