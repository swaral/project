# Exploratory aggregation replay, 8 October 2026

This analysis reuses saved Qwen2.5 3B/7B strategy and grounding outputs in
Games, Film and TV, at L1–L3: 36 model/domain/level/context cells. No model
inference, GPU runs or training are performed. Original files are read only.

Reproduce from the repository root:

```powershell
.venv/Scripts/python.exe scripts/explore_aggregation.py
```

`analysis.json` contains input trial/pool SHA-256 hashes, eligible test IDs,
validation/test counts, the selected lambda, no-preference response counts,
per-method MRR, paired bootstrap intervals and sign-flip tests.
`per_cell.csv` is a flat table of the results. See `summary.md` for the
generated descriptive summary.

## Protocol

- The reference explicitly reproduces historical debiasing, including the
  correction of constant answers. It does not call the now-fixed production
  calibration function.
- Within each cell, all methods use identical complete eight-member test
  histories. Different cells can contain different histories. Failed/incomplete
  histories are counted and excluded consistently within a cell.
- Slot priors use validation answers only, including valid answers in otherwise
  incomplete validation histories, matching the historical fitting procedure.
- The safeguard leaves constant answers at zero after normalization. It keeps
  them in the equal-weight mean; it does not silently discard them.
- Partial debiasing applies the safeguard and selects lambda from
  `0, 0.25, 0.5, 0.75, 1` by complete-validation-history MRR. Exact validation
  ties prefer the larger lambda. Slot fitting and lambda selection share the
  validation set; neither uses test labels.
- Corrected RWRA calculates Kendall tau-b directly on aligned score vectors.
  Undefined agreement from constant vectors contributes zero. Shifted agreement
  weights are normalized; a zero total falls back to uniform weights.
- RRF uses `k=60`, equal weights and average ranks for ties. The corrected-score
  RRF condition uses historical slot correction, isolating fusion from that
  correction. Other RRF constants or tie policies are not tested.
- Item-KNN is rebuilt from the existing leave-one-out interaction training data
  and evaluated on each cell's identical test histories and candidate pools.
- All candidate ties are evaluated by expected reciprocal rank over tied
  positions. Deterministic item-order tie breaking is not used for MRR.
- Each non-reference combiner has a two-sided paired sign-flip test with 10,000
  randomizations and a 95% paired percentile bootstrap interval with 2,000
  resamples, seed 0. Results include raw p-values, Holm correction across eight
  comparisons within each cell, and Holm across all 288 comparisons.
- The macro MRR gives equal weight to each of the 36 cells. It is descriptive:
  repeated users, two contexts and the candidate conditions are not independent
  replications. No pooled significance claim is made from that macro mean.

## Interpretation limits

This is an exploratory comparison on previously inspected results, not an
untouched confirmatory test. It tests eight alternative combiners against one
historical reference. It does not test learned prompt weights, conditional
hybrids, other RRF settings, new prompts, other models or fine-tuning.

A failure to find a significant gain does not establish equivalence or show
that no aggregation method can help. Differences among RRF and score fusion
do not by themselves establish why a method lost accuracy. Variation in the
chosen lambda does not prove that all variation is noise. A high flat-answer
rate is a useful diagnostic, but its causal contribution to the accuracy gap
requires a separate controlled analysis.

Existing temporal-exposure, sampled-candidate and strategy/order confounds
remain applicable. These code fixes do not repair those experimental-design
limitations or establish publication readiness.
