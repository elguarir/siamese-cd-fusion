| Test condition (F1 %, mean ± std) | Concatenation | Subtraction | Attention | Subtraction + attention |
|---|---|---|---|---|
| LEVIR-CD test, full image | 87.72 ± 0.06 | 87.05 ± 0.17 | 82.84 ± 0.32 | 81.71 ± 0.28 |
| LEVIR-CD test, shift 0 px (border 5 px ignored) | 88.22 ± 0.08 | 87.60 ± 0.17 | 83.28 ± 0.33 | 82.17 ± 0.28 |
| LEVIR-CD test, shift 2 px (border 5 px ignored) | 83.40 ± 0.07 | 83.17 ± 0.03 | 80.91 ± 0.12 | 80.05 ± 0.32 |
| LEVIR-CD test, shift 5 px (border 5 px ignored) | 71.76 ± 0.07 | 71.83 ± 0.15 | 72.46 ± 0.31 | 72.21 ± 0.39 |
| WHU-CD test (never seen), full image | 66.34 ± 2.89 | 75.12 ± 1.40 | 59.60 ± 1.87 | 58.91 ± 5.21 |
| WHU-CD test (never seen), shift 0 px (border 5 px ignored) | 66.51 ± 3.06 | 75.11 ± 1.45 | 59.24 ± 2.01 | 58.38 ± 5.32 |
| WHU-CD test (never seen), shift 2 px (border 5 px ignored) | 64.30 ± 2.91 | 73.26 ± 1.15 | 57.91 ± 2.51 | 57.22 ± 5.42 |
| WHU-CD test (never seen), shift 5 px (border 5 px ignored) | 56.97 ± 2.53 | 67.12 ± 0.88 | 52.13 ± 3.42 | 51.46 ± 5.29 |
| Drop LEVIR -> WHU (lower is better) | 21.38 ± 2.84 | 11.93 ± 1.44 | 23.24 ± 2.11 | 22.81 ± 5.45 |
| Drop on LEVIR when shifted 2 px (lower is better) | 4.83 ± 0.03 | 4.43 ± 0.15 | 2.37 ± 0.22 | 2.12 ± 0.10 |
| Drop on LEVIR when shifted 5 px (lower is better) | 16.46 ± 0.07 | 15.77 ± 0.31 | 10.81 ± 0.62 | 9.96 ± 0.26 |
| Drop on WHU when shifted 2 px (lower is better) | 2.21 ± 0.15 | 1.85 ± 0.31 | 1.34 ± 0.53 | 1.17 ± 0.18 |
| Drop on WHU when shifted 5 px (lower is better) | 9.54 ± 0.90 | 7.99 ± 0.58 | 7.11 ± 1.56 | 6.92 ± 0.05 |

Seeds per method: {'concat': 3, 'diff': 3, 'attn': 3, 'diffattn': 3}. Std = sample standard deviation over seeds.
