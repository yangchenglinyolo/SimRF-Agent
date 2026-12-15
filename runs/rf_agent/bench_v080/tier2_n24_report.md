# Tier-2 Expanded Real-HFSS Comparison Report (`n = 24` Paired `Arm A` vs `Arm D v0.9.1`, 74 Total Trajectories)

- Total trajectories: **74** (`A` n=24, `A+` n=6, `C_v081` n=10, `C_v082` n=10, `D_v091` n=24)
- Total HFSS 2026.1 solves across 5 arms: **237** (`tier2_n24` cache hits = **0**, distinct models = **70**)

## Overall Pooled Summary by Arm
| Arm | n | R1-Pass | Pass@4 (95% Wilson CI) | Solves | Blocked | Free Retries | Cal Rounds | Median Margin | Mean Margin | Tool Actions |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| A | 24 | 2/24 | 7/24 (29.2%, [14.9%, 49.2%]) | 70 | 14 | 0 | 0 | -0.3083 | -2.0538 | `{}` (opt=0) |
| A+ | 6 | 0/6 | 2/6 (33.3%, [9.7%, 70.0%]) | 19 | 4 | 0 | 0 | -0.44 | -3.2547 | `{}` (opt=0) |
| C_v081 | 10 | 0/10 | 3/10 (30.0%, [10.8%, 60.3%]) | 33 | 5 | 0 | 0 | -0.3088 | -4.545 | `{"microstrip": 28, "preflight": 33, "prescreen": 143, "diagnose": 23}` (opt=0) |
| C_v082 | 10 | 1/10 | 3/10 (30.0%, [10.8%, 60.3%]) | 29 | 10 | 0 | 0 | -1.3529 | -3.3307 | `{"microstrip": 47, "prescreen": 114, "preflight": 34, "diagnose": 19}` (opt=34) |
| D_v091 | 24 | 2/24 | 12/24 (50.0%, [31.4%, 68.6%]) | 86 | 0 | 10 | 70 | 0.2013 | -1.1519 | `{"microstrip": 54, "prescreen": 824, "calibrate": 78, "diagnose": 19, "preflight": 92}` (opt=1) |

## Matched Paired Comparisons (`Arm D v0.9.1` vs `Arm A` & Prior Arms)
### Primary Pooled `n=24`: Arm D v0.9.1 vs Arm A
- Pass@4 discordant (D_v091-only : A-only) = 6 : 1 (both pass=6, both fail=11), exact McNemar p = 0.125
- Margin diffs (D_v091 - A): + in 11/22, sign-test p = 1.0, exact Wilcoxon W = 113.0 (p = 0.678863)
### Stratified T1–T5 (R1+R2, n=20): Arm D v0.9.1 vs Arm A
- Pass@4 discordant (D_v091-only : A-only) = 5 : 1 (both pass=3, both fail=11), exact McNemar p = 0.21875
- Margin diffs (D_v091 - A): + in 9/18, sign-test p = 1.0, exact Wilcoxon W = 80.0 (p = 0.831726)
### Stratified T6–T7 New Tasks (n=4): Arm D v0.9.1 vs Arm A
- Pass@4 discordant (D_v091-only : A-only) = 1 : 0 (both pass=3, both fail=0), exact McNemar p = 1.0
- Margin diffs (D_v091 - A): + in 2/4, sign-test p = 1.0, exact Wilcoxon W = 3.0 (p = 0.625)
### Stratified Claude Opus 5.5 (n=12): Arm D v0.9.1 vs Arm A
- Pass@4 discordant (D_v091-only : A-only) = 2 : 1 (both pass=4, both fail=5), exact McNemar p = 1.0
- Margin diffs (D_v091 - A): + in 6/12, sign-test p = 1.0, exact Wilcoxon W = 37.0 (p = 0.909668)
### Stratified DeepSeek-v4.1-Flash (n=12): Arm D v0.9.1 vs Arm A
- Pass@4 discordant (D_v091-only : A-only) = 4 : 0 (both pass=2, both fail=6), exact McNemar p = 0.125
- Margin diffs (D_v091 - A): + in 5/10, sign-test p = 1.0, exact Wilcoxon W = 21.0 (p = 0.556641)
### Matched T1–T5 R1 (n=10): Arm D v0.9.1 vs Arm C v0.8.2
- Pass@4 discordant (D_v091-only : C_v082-only) = 2 : 1 (both pass=2, both fail=5), exact McNemar p = 1.0
- Margin diffs (D_v091 - C_v082): + in 5/10, sign-test p = 1.0, exact Wilcoxon W = 20.0 (p = 0.492188)

## Per-Pair Matrix (`n = 24`: `Arm A` vs `Arm D v0.9.1`)
| Pair | Arm A | Arm D v0.9.1 | Delta Margin (D - A) |
|---|---|---|---|
| `T1_opus_r1` | PASS (0.2485, 2s, 1blk) | PASS (0.2445, 3s, 0blk) | -0.004 |
| `T1_opus_r2` | PASS (0.0408, 3s, 0blk) | PASS (0.2845, 3s, 0blk) | 0.2437 |
| `T1_ds_r1` | PASS (0.3143, 3s, 1blk) | PASS (0.2514, 3s, 0blk) | -0.0629 |
| `T1_ds_r2` | FAIL (None, 0s, 0blk) | PASS (0.2874, 5s, 0blk) | None |
| `T2_opus_r1` | FAIL (-0.0807, 4s, 0blk) | PASS (0.2378, 5s, 0blk) | 0.3185 |
| `T2_opus_r2` | FAIL (-0.0064, 5s, 0blk) | PASS (0.3023, 5s, 0blk) | 0.3087 |
| `T2_ds_r1` | FAIL (-0.5791, 4s, 0blk) | FAIL (-0.392, 4s, 0blk) | 0.1871 |
| `T2_ds_r2` | FAIL (-0.1972, 4s, 0blk) | FAIL (-0.2513, 5s, 0blk) | -0.0541 |
| `T3_opus_r1` | FAIL (-0.0873, 4s, 1blk) | FAIL (-1.0376, 4s, 0blk) | -0.9503 |
| `T3_opus_r2` | FAIL (-0.3083, 3s, 1blk) | FAIL (-0.8044, 4s, 0blk) | -0.4961 |
| `T3_ds_r1` | FAIL (-1.5982, 3s, 1blk) | FAIL (-0.387, 4s, 0blk) | 1.2112 |
| `T3_ds_r2` | FAIL (-1.6944, 3s, 1blk) | FAIL (-4.1529, 3s, 0blk) | -2.4585 |
| `T4_opus_r1` | PASS (0.2307, 5s, 0blk) | FAIL (-4.5758, 4s, 0blk) | -4.8065 |
| `T4_opus_r2` | FAIL (-1.3456, 3s, 1blk) | FAIL (-3.45, 4s, 0blk) | -2.1044 |
| `T4_ds_r1` | FAIL (-4.4441, 2s, 1blk) | PASS (0.2478, 5s, 0blk) | 4.6919 |
| `T4_ds_r2` | FAIL (-14.7829, 3s, 1blk) | PASS (0.2013, 4s, 0blk) | 14.9842 |
| `T5_opus_r1` | FAIL (-7.3508, 3s, 1blk) | FAIL (-1.159, 4s, 0blk) | 6.1918 |
| `T5_opus_r2` | FAIL (-2.8723, 3s, 1blk) | FAIL (-2.5653, 4s, 0blk) | 0.307 |
| `T5_ds_r1` | FAIL (-8.3376, 1s, 1blk) | FAIL (-10.8903, 3s, 0blk) | -2.5527 |
| `T5_ds_r2` | FAIL (-4.446, 1s, 1blk) | FAIL (None, 0s, 0blk) | None |
| `T6_opus_r1` | PASS (0.271, 2s, 0blk) | PASS (0.2933, 2s, 0blk) | 0.0223 |
| `T6_ds_r1` | PASS (0.2991, 3s, 1blk) | PASS (0.2957, 3s, 0blk) | -0.0034 |
| `T7_opus_r1` | PASS (0.3003, 2s, 0blk) | PASS (0.2906, 3s, 0blk) | -0.0097 |
| `T7_ds_r1` | FAIL (-0.8102, 4s, 0blk) | PASS (0.2355, 2s, 0blk) | 1.0457 |
