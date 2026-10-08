# Exploratory replay results: 36 cells

Nine combiners and item-KNN were evaluated on the saved outputs. The macro mean gives each cell equal weight; it is not a pooled estimate from independent users. All methods within a cell use identical complete test histories.

| Method | Macro MRR | Numerically higher cells | Wins, raw p < .05 | Losses, raw p < .05 |
|---|---:|---:|---:|---:|
| Historical debiased reference | 0.356521 | - | - | - |
| Debiased with flat-answer safeguard | 0.356247 | 9 | 0 | 1 |
| Validation-selected partial correction + safeguard | 0.355485 | 14 | 0 | 2 |
| Z-score mean | 0.349998 | 9 | 0 | 3 |
| Historical recorded RWRA | 0.348851 | 11 | 0 | 8 |
| Corrected score-tau-b RWRA | 0.347639 | 7 | 0 | 6 |
| Naive mean | 0.346675 | 7 | 0 | 8 |
| RRF on raw scores | 0.342225 | 4 | 0 | 10 |
| RRF on historical corrected scores | 0.334432 | 4 | 0 | 13 |
| Item-KNN reference | 0.485486 | - | - | - |

**Supported conclusion:** none of the eight tested alternative combiners produced a significant positive change versus the historical debiased reference in any cell at unadjusted p < .05. This does not demonstrate equivalence, rule out other aggregators, or establish the cause of the performance differences.

The flat-answer safeguard changes macro MRR by -0.000274. Its 3B TV L2 title-only change is -0.007072 MRR (raw p=0.0329), but p=0.0658 after the within-cell correction and p=1 after correction over all 288 tests. Therefore, an unconditional statement that it has no statistically significant effect would be inaccurate without specifying the family.

Use the corrected, flat-safe method going forward. The historical reference retains its bug solely to measure the effect of the correction; its slightly higher macro result does not justify preserving that behavior.

Validation chose lambda=1 in 13 cells, 0.75 in 9, 0.5 in 6, 0.25 in 6, and 0 in 2. This variability does not prove that the choice is entirely noise.

| Valid test responses with all scores equal | Minimum across cells | Maximum across cells |
|---|---:|---:|
| 3B title | 19.85% | 32.33% |
| 3B grounded | 11.65% | 15.29% |
| 7B title | 0.00% | 0.29% |
| 7B grounded | 0.00% | 0.23% |

Flat-response rates count valid individual answers in all attempted test histories, including histories excluded from complete-case accuracy comparisons. They diagnose a model behavior; they do not causally explain a known fraction of the accuracy gap.

The historical baseline MRR reproduced the existing per-cell debiased reports exactly (maximum discrepancy 0). Some alternative-method values differ from the pasted scratchpad table: the scratchpad script was unavailable, and this replay specifies midrank RRF (k=60), the flat safeguard in partial correction, and a fixed five-point lambda grid. These are the reproducible results for that explicit protocol.

The data still use the original leave-one-out and sampled-pool protocol. Temporal exposure and strategy/order confounding remain. No publication-readiness conclusion follows from this aggregation replay alone.

See [protocol and reproduction instructions](README.md), [full results](analysis.json), [per-cell CSV](per_cell.csv), and the repository script `scripts/explore_aggregation.py`.
