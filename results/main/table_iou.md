| Test condition (IOU %, mean ± std) | Concatenation | Subtraction | Attention |
|---|---|---|---|
| LEVIR-CD test, full image | 78.13 ± 0.10 | 77.06 ± 0.26 | 70.70 ± 0.47 |
| LEVIR-CD test, shift 0 px (border 5 px ignored) | 78.93 ± 0.13 | 77.94 ± 0.27 | 71.35 ± 0.49 |
| LEVIR-CD test, shift 2 px (border 5 px ignored) | 71.52 ± 0.10 | 71.19 ± 0.04 | 67.94 ± 0.18 |
| LEVIR-CD test, shift 5 px (border 5 px ignored) | 55.96 ± 0.09 | 56.05 ± 0.18 | 56.82 ± 0.39 |
| WHU-CD test (never seen), full image | 49.68 ± 3.22 | 60.17 ± 1.80 | 42.47 ± 1.91 |
| WHU-CD test (never seen), shift 0 px (border 5 px ignored) | 49.88 ± 3.41 | 60.15 ± 1.87 | 42.11 ± 2.05 |
| WHU-CD test (never seen), shift 2 px (border 5 px ignored) | 47.43 ± 3.13 | 57.81 ± 1.43 | 40.78 ± 2.51 |
| WHU-CD test (never seen), shift 5 px (border 5 px ignored) | 39.86 ± 2.48 | 50.52 ± 1.00 | 35.30 ± 3.15 |
| Drop LEVIR -> WHU (lower is better) | 28.45 ± 3.14 | 16.90 ± 1.87 | 28.24 ± 2.26 |
| Drop on LEVIR when shifted 2 px (lower is better) | 7.41 ± 0.05 | 6.75 ± 0.24 | 3.41 ± 0.34 |
| Drop on LEVIR when shifted 5 px (lower is better) | 22.97 ± 0.11 | 21.90 ± 0.44 | 14.53 ± 0.83 |
| Drop on WHU when shifted 2 px (lower is better) | 2.44 ± 0.27 | 2.34 ± 0.44 | 1.33 ± 0.49 |
| Drop on WHU when shifted 5 px (lower is better) | 10.01 ± 1.20 | 9.63 ± 0.88 | 6.80 ± 1.26 |

Seeds per method: {'concat': 3, 'diff': 3, 'attn': 3}. Std = sample standard deviation over seeds.
