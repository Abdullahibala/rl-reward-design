### Deterministic policy (100 held-out episodes x 3 training seeds)

| Variant | Success rate | Original return | Episode length | Off-pad | Crash | Timeout |
|---|---|---|---|---|---|---|
| default | 1.00 ± 0.00 | 255.6 ± 4.7 | 349 ± 23 | 0.00 | 0.00 | 0.00 |
| settle | 0.99 ± 0.01 | 258.5 ± 4.8 | 323 ± 27 | 0.00 | 0.00 | 0.01 |
| sparse | 0.00 ± 0.00 | -162.9 ± 27.8 | 1000 ± 0 | 0.00 | 0.00 | 1.00 |

### Stochastic policy (100 held-out episodes x 3 training seeds)

| Variant | Success rate | Original return | Episode length | Off-pad | Crash | Timeout |
|---|---|---|---|---|---|---|
| default | 0.64 ± 0.45 | 219.7 ± 52.7 | 534 ± 298 | 0.00 | 0.04 | 0.32 |
| settle | 0.31 ± 0.16 | 185.5 ± 17.8 | 844 ± 81 | 0.00 | 0.05 | 0.64 |
| sparse | 0.00 ± 0.00 | -127.3 ± 10.4 | 1000 ± 0 | 0.00 | 0.00 | 1.00 |

Mean ± std across training seeds (population std, ddof=0, of the per-seed values). Outcome rates are means across training seeds.
