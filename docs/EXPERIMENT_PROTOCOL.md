# OSAK experimental conventions

## Protocol

- fixed random seeds
- CPU device only for base comparisons
- same train/test split
- identical parameter budgets where possible
- report mean and standard deviation over at least five seeds
- retain negative and failed runs

## Initial metrics

- accuracy and loss
- real elapsed latency
- peak RSS where available
- number of active adjacency entries
- number of completed computation steps
- operator selection entropy
- gradient norms

## Synthetic tasks

1. XOR
2. parity
3. copy
4. sequence reversal
5. long-distance dependencies

No experiment result should be committed unless it was produced by executable code with a recorded command and seed.
