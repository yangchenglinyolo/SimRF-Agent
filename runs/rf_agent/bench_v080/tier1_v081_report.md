# Tier-1 Zero-Coercion Benchmark Report (`v0.8.1`, N = 162, R = 3)

## Overall Arm Comparison (n = 54 per arm)
| Arm | rc=0 | Adoption (95% CI) | Strict Geom Pass (95% CI) | Preflight | Builder | JSON | Mean s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Arm A | 47/54 | 0/54 (by design) | 32/54 (59.3%, [46.0%, 71.3%]) | 33/54 | 41/54 | 47/54 | 376.36 |
| Arm B | 47/54 | 30/54 (55.6%) | 27/54 (50.0%, [37.1%, 62.9%]) | 27/54 | 38/54 | 47/54 | 371.45 |
| Arm C | 43/54 | 47/54 (87.0%) | 29/54 (53.7%, [40.6%, 66.3%]) | 30/54 | 39/54 | 42/54 | 402.1 |

## Model x Arm Breakdown
| Model | Arm A (Strict/JSON/rc0) | Arm B (Adopt/Strict/JSON/rc0) | Arm C (Adopt/Strict/JSON/rc0) |
|---|---|---|---|
| `opus` | 13/18/18 | 6/12/18/18 | 17/14/18/18 |
| `ds` | 14/18/18 | 13/10/18/18 | 18/11/17/17 |
| `glm` | 5/11/11 | 11/5/11/11 | 12/4/7/8 |

## Pre-Registered Paired & Stratified Tests (Holm-Corrected)
- **Strict Geom C vs A**: RD = -5.6 pp [-22.9%, +11.8%], b:c = 10:13, McNemar p_holm = 1.0, CMH p_holm = 1.0
- **Strict Geom C vs B**: RD = +3.7 pp [-13.3%, +20.7%], b:c = 12:10, McNemar p_holm = 1.0, CMH p_holm = 1.0
- **Strict Geom B vs A**: RD = -9.3 pp [-22.1%, +3.6%], b:c = 4:9, McNemar p_holm = 0.800538, CMH p_holm = 0.924189
- **Voluntary Adoption C vs B**: RD = +31.5 pp [+15.4%, +47.6%], b:c = 21:4, McNemar p = 0.000911, CMH p = 0.000242
- **Pre-Registered Tier-2 Model #2 (Arm A winner)**: `ds` (scores: {'ds': (14, 18), 'glm': (5, 11)})
