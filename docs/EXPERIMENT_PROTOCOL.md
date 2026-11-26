# OSAK experimental conventions

## Protocol

- Use fixed, recorded seeds and save configuration plus code revision.
- Use CPU for the initial reference runs; report OS, processor, Python/PyTorch versions, and thread count.
- Keep train/validation/test data generation separate and publish exact task definitions.
- Use the same data, optimizer budget, and comparable parameter budgets across baselines; document mismatches.
- Report mean and standard deviation over at least five seeds for scientific comparisons.
- Preserve negative, failed, and incomplete runs.

## Required metrics

- test accuracy and loss, including difficulty/length generalization
- trainable parameter count
- estimated FLOPs and the counting convention
- actual CPU latency after warm-up (median and dispersion)
- peak process memory
- gradient health and training time
- active-edge diagnostics, expected steps, operator selection statistics

Diagnostics are not substitutes for actual FLOPs or wall-clock measurements. Dense thresholded adjacency does not mean sparse compute.

## Synthetic tasks

1. XOR
2. k-bit parity
3. sequence copy
4. sequence reversal
5. long-distance dependency

Record generator seeds and sequence lengths. Never commit fabricated or unexecuted results. Store raw per-seed output as CSV/JSON alongside the command and configuration.
