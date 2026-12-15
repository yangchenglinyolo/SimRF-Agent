# Tier-2 Combined 4-Arm Real-HFSS Report (`v0.8.1` + `v0.8.2`, 36 Trajectories)

- Total trajectories: **36** (`Arm A` n=10, `Arm A+` n=6, `Arm C v0.8.1` n=10, `Arm C v0.8.2` n=10)
- Total converged/charged HFSS 2026.1 solves: **112**

## Overall by Arm
| Arm | n | R1-Pass | Pass@4 (95% Wilson CI) | Solves | Preflight Blocks | Empty/Timeout | Median Margin | Mean Margin | Tool Actions |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| A | 10 | 0/10 | 3/10 (30.0%, [10.8%, 60.3%]) | 31 | 7 | 2 | -0.3332 | -2.1684 | `{}` (opt=0) |
| A+ | 6 | 0/6 | 2/6 (33.3%, [9.7%, 70.0%]) | 19 | 4 | 1 | -0.44 | -3.2547 | `{}` (opt=0) |
| C_v081 | 10 | 0/10 | 3/10 (30.0%, [10.8%, 60.3%]) | 33 | 5 | 1 | -0.3088 | -4.545 | `{"microstrip": 28, "preflight": 33, "prescreen": 143, "diagnose": 23}` (opt=0) |
| C_v082 | 10 | 1/10 | 3/10 (30.0%, [10.8%, 60.3%]) | 29 | 10 | 0 | -1.3529 | -3.3307 | `{"microstrip": 47, "prescreen": 114, "preflight": 34, "diagnose": 19}` (opt=34) |

## Paired Comparisons (n = 10 matched T1-T5 x {opus, ds} pairs)
### Arm C v0.8.2 vs Arm A
- Pass@4 discordant (C_v082-only : A-only) = 2 : 2, exact McNemar p = 1.0
- Margin diffs (C_v082 - A): [-5.0389, -0.0097, 0.09, 0.2362, 0.4306, -0.7648, -0.3165, -9.3683, 3.7049, -0.5864] (+ in 4/10), sign-test p = 0.753906, Wilcoxon W = 18.0 (p = 0.375)
### Arm C v0.8.2 vs Arm C v0.8.1
- Pass@4 discordant (C_v082-only : C_v081-only) = 2 : 2, exact McNemar p = 1.0
- Margin diffs (C_v082 - C_v081): [-0.4328, 0.0371, 0.3181, -0.5457, 0.426, 4.0179, -0.2694, 12.1685, 0.8022] (+ in 6/9), sign-test p = 0.507812, Wilcoxon W = 13.0 (p = 0.300781)
### Arm C v0.8.1 vs Arm A
- Pass@4 discordant (C_v081-only : A-only) = 1 : 1, exact McNemar p = 1.0
- Margin diffs (C_v081 - A): [-4.6061, -0.0468, -0.2281, 0.7819, 0.0046, -4.7827, -0.0471, -21.5368, 2.9027] (+ in 3/9), sign-test p = 0.507812, Wilcoxon W = 12.0 (p = 0.25)

## Per-Cell Trajectory Matrix (All 10 Cells)
| Cell | Arm A | Arm A+ (T2-T4) | Arm C v0.8.1 | Arm C v0.8.2 |
|---|---|---|---|---|
| `T1_opus` | PASS (0.2485, 2s, 1blk) | — | FAIL (-4.3576, 3s, 1blk) | FAIL (-4.7904, 1s, 3blk) |
| `T1_ds` | PASS (0.3143, 3s, 1blk) | — | PASS (0.2675, 4s, 0blk) | PASS (0.3046, 2s, 0blk) |
| `T2_opus` | FAIL (-0.0807, 4s, 0blk) | PASS (0.0969, 5s, 0blk) | FAIL (-0.3088, 4s, 0blk) | PASS (0.0093, 5s, 0blk) |
| `T2_ds` | FAIL (-0.5791, 4s, 0blk) | FAIL (-0.0148, 3s, 1blk) | PASS (0.2028, 4s, 0blk) | FAIL (-0.3429, 4s, 0blk) |
| `T3_opus` | FAIL (-0.0873, 4s, 1blk) | PASS (0.3596, 2s, 1blk) | FAIL (-0.0827, 3s, 1blk) | PASS (0.3433, 3s, 1blk) |
| `T3_ds` | FAIL (-1.5982, 3s, 1blk) | FAIL (-6.8413, 3s, 1blk) | FAIL (-6.3809, 3s, 0blk) | FAIL (-2.363, 3s, 1blk) |
| `T4_opus` | PASS (0.2307, 5s, 0blk) | FAIL (-0.8653, 4s, 0blk) | PASS (0.1836, 4s, 0blk) | FAIL (-0.0858, 4s, 0blk) |
| `T4_ds` | FAIL (-4.4441, 2s, 1blk) | FAIL (-12.2633, 2s, 1blk) | FAIL (-25.9809, 4s, 0blk) | FAIL (-13.8124, 3s, 1blk) |
| `T5_opus` | FAIL (-7.3508, 3s, 1blk) | — | FAIL (-4.4481, 4s, 0blk) | FAIL (-3.6459, 3s, 1blk) |
| `T5_ds` | FAIL (-8.3376, 1s, 1blk) | — | FAIL (None, 0s, 3blk) | FAIL (-8.924, 1s, 3blk) |

> **Methodological note**: Under v0.8.1 layout_preflight, T3_opus_ap round 1 (Arm A+) suffered a binary floating-point boundary block (0.0500 mm < 0.05 mm threshold), which v0.8.2 fixes via a 1e-4 mm tolerance.
