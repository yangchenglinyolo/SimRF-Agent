# Tier-2 5-Arm Real-HFSS Comparison Report (`A` / `A+` / `C v0.8.1` / `C v0.8.2` / `D v0.9.1`, 46 Trajectories)

- Total trajectories: **46** (`A` n=10, `A+` n=6, `C_v081` n=10, `C_v082` n=10, `D_v091` n=10)
- Total HFSS 2026.1 solves across 5 arms: **151** (`D_v091` cache hits = **0**, distinct solved models = **34**)

## Overall by Arm
| Arm | n | R1-Pass | Pass@4 (95% Wilson CI) | Solves | Blocked | Free Retries | Cal Rounds | Median Margin | Mean Margin | Tool Actions |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| A | 10 | 0/10 | 3/10 (30.0%, [10.8%, 60.3%]) | 31 | 7 | 0 | 0 | -0.3332 | -2.1684 | `{}` (opt=0) |
| A+ | 6 | 0/6 | 2/6 (33.3%, [9.7%, 70.0%]) | 19 | 4 | 0 | 0 | -0.44 | -3.2547 | `{}` (opt=0) |
| C_v081 | 10 | 0/10 | 3/10 (30.0%, [10.8%, 60.3%]) | 33 | 5 | 0 | 0 | -0.3088 | -4.545 | `{"microstrip": 28, "preflight": 33, "prescreen": 143, "diagnose": 23}` (opt=0) |
| C_v082 | 10 | 1/10 | 3/10 (30.0%, [10.8%, 60.3%]) | 29 | 10 | 0 | 0 | -1.3529 | -3.3307 | `{"microstrip": 47, "prescreen": 114, "preflight": 34, "diagnose": 19}` (opt=34) |
| D_v091 | 10 | 0/10 | 4/10 (40.0%, [16.8%, 68.7%]) | 39 | 0 | 4 | 34 | -0.3895 | -1.746 | `{"microstrip": 20, "prescreen": 407, "calibrate": 48, "diagnose": 8, "preflight": 36}` (opt=0) |

## Paired Comparisons (n = 10 matched T1-T5 x {opus, ds} pairs)
### Arm D v0.9.1 vs Arm A
- Pass@4 discordant (D_v091-only : A-only) = 2 : 1, exact McNemar p = 1.0
- Margin diffs (D_v091 - A): [-0.004, -0.0629, 0.3185, 0.1871, -0.9503, 1.2112, -4.8065, 4.6919, 6.1918, -2.5527] (+ in 5/10), sign-test p = 1.0, Wilcoxon W = 24.0 (p = 0.769531)
### Arm D v0.9.1 vs Arm C v0.8.1
- Pass@4 discordant (D_v091-only : C_v081-only) = 3 : 2, exact McNemar p = 1.0
- Margin diffs (D_v091 - C_v081): [4.6021, -0.0161, 0.5466, -0.5948, -0.9549, 5.9939, -4.7594, 26.2287, 3.2891] (+ in 5/9), sign-test p = 1.0, Wilcoxon W = 15.0 (p = 0.425781)
### Arm D v0.9.1 vs Arm C v0.8.2
- Pass@4 discordant (D_v091-only : C_v082-only) = 2 : 1, exact McNemar p = 1.0
- Margin diffs (D_v091 - C_v082): [5.0349, -0.0532, 0.2285, -0.0491, -1.3809, 1.976, -4.49, 14.0602, 2.4869, -1.9663] (+ in 5/10), sign-test p = 1.0, Wilcoxon W = 20.0 (p = 0.492188)

## Per-Cell Trajectory Matrix (All 10 Cells)
| Cell | Arm A | Arm A+ (T2-T4) | Arm C v0.8.1 | Arm C v0.8.2 | Arm D v0.9.1 |
|---|---|---|---|---|---|
| `T1_opus` | PASS (0.2485, 2s, 1blk) | — | FAIL (-4.3576, 3s, 1blk) | FAIL (-4.7904, 1s, 3blk) | PASS (0.2445, 3s, 0blk) |
| `T1_ds` | PASS (0.3143, 3s, 1blk) | — | PASS (0.2675, 4s, 0blk) | PASS (0.3046, 2s, 0blk) | PASS (0.2514, 3s, 0blk) |
| `T2_opus` | FAIL (-0.0807, 4s, 0blk) | PASS (0.0969, 5s, 0blk) | FAIL (-0.3088, 4s, 0blk) | PASS (0.0093, 5s, 0blk) | PASS (0.2378, 5s, 0blk) |
| `T2_ds` | FAIL (-0.5791, 4s, 0blk) | FAIL (-0.0148, 3s, 1blk) | PASS (0.2028, 4s, 0blk) | FAIL (-0.3429, 4s, 0blk) | FAIL (-0.392, 4s, 0blk) |
| `T3_opus` | FAIL (-0.0873, 4s, 1blk) | PASS (0.3596, 2s, 1blk) | FAIL (-0.0827, 3s, 1blk) | PASS (0.3433, 3s, 1blk) | FAIL (-1.0376, 4s, 0blk) |
| `T3_ds` | FAIL (-1.5982, 3s, 1blk) | FAIL (-6.8413, 3s, 1blk) | FAIL (-6.3809, 3s, 0blk) | FAIL (-2.363, 3s, 1blk) | FAIL (-0.387, 4s, 0blk) |
| `T4_opus` | PASS (0.2307, 5s, 0blk) | FAIL (-0.8653, 4s, 0blk) | PASS (0.1836, 4s, 0blk) | FAIL (-0.0858, 4s, 0blk) | FAIL (-4.5758, 4s, 0blk) |
| `T4_ds` | FAIL (-4.4441, 2s, 1blk) | FAIL (-12.2633, 2s, 1blk) | FAIL (-25.9809, 4s, 0blk) | FAIL (-13.8124, 3s, 1blk) | PASS (0.2478, 5s, 0blk) |
| `T5_opus` | FAIL (-7.3508, 3s, 1blk) | — | FAIL (-4.4481, 4s, 0blk) | FAIL (-3.6459, 3s, 1blk) | FAIL (-1.159, 4s, 0blk) |
| `T5_ds` | FAIL (-8.3376, 1s, 1blk) | — | FAIL (None, 0s, 3blk) | FAIL (-8.924, 1s, 3blk) | FAIL (-10.8903, 3s, 0blk) |
