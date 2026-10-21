# Exp8 project review and the next experiments

Reviewed 21 October 2026. Repository: [swaral/project](https://github.com/swaral/project), commit `5fcd5eaa5a1be256bba5454118ea312b56ef4500`. Local HEAD and remote main matched when checked.

**Recommendation: fix the second pass's candidate-label/position bias first, then improve the collaborative information available to the same LLM.** The evidence does not support another blanket increase in prompt count, another ratings-only experiment, or a promise that one change will beat KNN everywhere.

This is a review, not an implementation. Project source, experiment specifications, saved runs and published results were not edited. No inference, Kaggle job, commit or push was performed. New files contain review findings and diagnostic analyses only; the diagnostic scripts are in ignored `tmp/`.

## What was checked

- Experiment design and recorded deviations through Addendum v34; earlier grounding, semantic-context and evidence-rule experiments.
- Domain loading, leave-one-out training construction, candidate pools, collaborative fields, prompts, probability extraction, calibration, ensemble aggregation, top-five reranking, metrics and statistical comparisons.
- Kaggle configuration, run manifests and important reproducibility guards.
- All 75 Exp8 rerank files and the corresponding first-pass probability records: five models, five domains, three levels.
- All 75 published paired comparisons: **17,297 paired session-cell observations**. Repeated users across levels/models are not independent observations.
- Recomputed Exp8 MRR and HR@1/5/10 from raw rankings. Rebuilt item-KNN from the local datasets and reproduced its four metrics in every cell; maximum floating-point difference was about `1.1e-16`.
- Verified paired histories, targets and candidate pools agree with Exp6, and that each second pass preserves its first pass's top-five membership and positions 6–20.
- Existing test suite: **218 passed**. This verifies the implemented behavior; it does not establish statistical superiority or eliminate experimental-design limitations.
- Six primary research papers inspected after literature discovery across ranking, collaborative evidence and calibration. Their relevance and limitations are in the companion literature note.

## Where accuracy stands

These are equal-weight means of the 15 full-precision cells per model. KNN uses that model's paired cohort, so the small differences between KNN columns are expected.

| Model | Exp8 MRR | KNN MRR | MRR gap to close | Exp8 HR@1 | KNN HR@1 | HR@1 gap to close |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 7B | 0.4777 | 0.5078 | 0.0301 | 0.3229 | 0.3806 | 0.0578 |
| Gemma 4B | 0.4552 | 0.4973 | 0.0421 | 0.2980 | 0.3678 | 0.0698 |
| Llama 3B | 0.4360 | 0.4973 | 0.0613 | 0.2720 | 0.3678 | 0.0957 |
| Qwen 3B | 0.4240 | 0.4977 | 0.0737 | 0.2762 | 0.3673 | 0.0911 |
| Llama 1B | 0.3318 | 0.4973 | 0.1655 | 0.1591 | 0.3678 | 0.2087 |

Only **two of the 75 cells currently exceed KNN numerically in both MRR and HR@1**: Qwen 7B / Books / L3, and Gemma 4B / Film / L3. Neither establishes a significant joint win: no positive Exp8-versus-KNN MRR difference passes the existing Holm correction, and HR@1 significance is not computed by the current comparison script.

Qwen 7B is the closest overall. Llama 1B requires a much larger improvement. It would be misleading to promise that a prompt change can close all these gaps for every model and domain.

## 1. The current second pass has a substantial position/label problem

[`presented_orders`](C:/Users/user/Desktop/projectclaude/projectt/scripts/rerank_top5.py:70) makes one shuffled ordering and its reverse. With five candidates, the middle item remains at **C in both calls**. Other candidates see only A/E or B/D. This does not balance exposure to all five labels or positions.

The measurements below pool the existing paired test sessions for each model; they are descriptive diagnostics, not new hypothesis tests.

| Model | Final winner was the fixed middle/C item | Wrong first choice rescued | Correct first choice spoiled | Paired session-cell observations |
|---|---:|---:|---:|---:|
| Qwen 7B | 20.1% | 280 | 129 | 2,567 |
| Qwen 3B | 13.7% | 323 | 185 | 3,237 |
| Gemma 4B | 28.9% | 383 | 259 | 3,831 |
| Llama 3B | 25.1% | 318 | 278 | 3,831 |
| Llama 1B | **71.2%** | **277** | **516** | 3,831 |

For Llama 1B, the first-pass winner lands in the middle in only 19.9% of these sessions, but the second pass makes that middle item the winner in 71.2%. Among its 7,662 second-pass calls, B has the highest recorded probability only once. C and D account for approximately 88.3% of highest-probability letters.

The pattern also occurs on validation: 71.5% of Llama 1B's final winners are the fixed C item. This is strong evidence of a systematic presentation problem. A fresh counterbalanced experiment is still needed to measure how much accuracy fixing it recovers; these observations alone do not prove the entire loss is caused by this bias.

**Recommended experiment:** replace shuffle-plus-reverse with five cyclic rotations of one seeded random order. Every candidate then occupies every slot/letter once. Keep all other inputs, prompt wording, model and aggregation fixed in the first ablation. This costs five second-pass calls instead of two: 13 total calls per session rather than 10. That is a 30% call-count increase, not necessarily a 30% runtime increase.

Five rotations balance exposure; they do not exhaust all 120 orderings or guarantee invariance to interactions among neighboring candidates. Measure winner stability across permutations as well as accuracy. Research specifically on recommendation reranking finds that position exposure, preference consistency and accuracy can move differently. [Position Bias Undermines Preference Consistency in Listwise LLM-Based Reranking](https://arxiv.org/html/2608.03091).

**Do not use simple two-call agreement as the repair.** In Llama 1B, 1,387 of its 1,401 agreeing call pairs agree on the fixed middle candidate. Agreement can reflect shared bias. Likewise, token confidence is not a calibrated probability that the held-out target is correct.

## 2. Calibrate the second pass separately; do not impose one aggregation rule on every model

The first pass standardizes and calibrates eight prompt answers. The second pass then [averages two raw probability vectors](C:/Users/user/Desktop/projectclaude/projectt/scripts/rerank_top5.py:99), without its own slot correction. Its ordering replaces the first pass inside the shortlist; first-pass score strength is not retained in the saved first-pass records.

I replayed several fixed alternatives on **validation outputs only**, with five user-ID folds for second-pass slot-prior estimation. The prior for a held-out validation user excludes that user's fold and does not use correctness labels. The following candidate uses within-call standardized log probabilities, removes the estimated slot prior, then averages the two calls.

| Model | Current second pass: validation MRR / HR@1 | Slot-corrected log aggregation: validation MRR / HR@1 |
|---|---:|---:|
| Qwen 7B | 0.4501 / 0.2913 | 0.4609 / 0.3088 |
| Qwen 3B | 0.4094 / 0.2553 | 0.4074 / 0.2464 |
| Gemma 4B | 0.4398 / 0.2818 | 0.4445 / 0.2867 |
| Llama 3B | 0.4185 / 0.2503 | 0.4216 / 0.2575 |
| Llama 1B | 0.3166 / 0.1503 | **0.3527 / 0.1981** |

These are exploratory validation results, **not new test scores, significant improvements or KNN wins**. Original first-pass shortlists already used calibration fitted on the full validation split, so this is not a fully nested evaluation of the whole pipeline. The log floor is fixed at `1e-30`. Full details are saved in the replay JSON.

Implications:

- Calibration is a worthwhile candidate, particularly for Llama 1B. It recovers much of the damage, but Llama 1B's validation first pass was still slightly higher at MRR 0.3575 / HR@1 0.2041.
- Plain log averaging without slot correction made Llama 1B worse. Do not equate “use log probabilities” with “fix the problem.”
- Merely renormalizing over A–E had virtually no effect: the recorded probability mass was already almost entirely on those letters.
- A fixed equal-weight fusion of first-pass ranks and corrected second-pass ranks helped Llama 1B relative to the current second pass, but hurt several other models relative to their current second pass. A blanket 50/50 fusion is therefore not my recommendation.
- Save the first-pass scores so a carefully specified, validation-tested fallback or score-fusion experiment is possible. Freeze any policy before confirmation; never choose between first and second pass using a test target or KNN's correctness.

Five-way balancing and second-pass calibration should first be tested separately, then together. Inference-time treatment of option-label bias has precedent, but multiple-choice QA results do not guarantee recommendation gains. [Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/html/2309.03882v4).

## 3. Give the LLM more informative collaborative evidence

Your [KNN implementation](C:/Users/user/Desktop/projectclaude/projectt/src/llm_session_reco/benchmark.py:579) sums cosine similarity across up to 20 historical items. Your [prompt evidence](C:/Users/user/Desktop/projectclaude/projectt/src/llm_session_reco/context_features.py:295) instead:

1. Finds just the single strongest history-item match for each candidate.
2. Replaces its strength with a pool-relative category: five strongest linked candidates are `strong`, five are `medium`, and the rest are `weak`.
3. Reports one recent history item with any observed following transition, without its count, denominator or time gap.

This loses useful distinctions. One isolated match and support from many different history items can look similar. A very small positive association can receive `strong` simply because it ranks near the top of a weak pool. Equal association strengths can fall into different bins because the binning also sorts by item ID. The tiers are correctly reused from the original 20 candidates in the second pass, but they are still coarse evidence.

**Recommended new context ablation:** give each candidate a compact, fixed-format evidence record containing two or three supporting history references, their co-interaction counts and support denominators, and the number of distinct historical items with support. Separate observed sequential support from general co-consumption. Include missing/low-support indicators rather than implying that every `strong` tier represents robust evidence.

Keep extraction deterministic and target-blind. Preserve each model's identity and all original candidate pools. The LLM must choose the item: do not insert a KNN final score/rank, blend a conventional model score into the output, or instruct it to obey an evidence ordering. This is a richer version of your existing grounding, not a learned second ranker.

An optional follow-up is a small set of anonymized neighboring-user interaction records with all evaluation targets removed. It requires an explicit new context condition and careful information-budget control; it is not my first experiment. Research has shown benefits from clearer collaborative evidence in another setting, but that study uses GPT-4.1-mini, MovieLens-100K and a matrix-factorization comparator. It does not establish gains for these five small models against this KNN. [Do LLMs Understand Collaborative Signals? Diagnosis and Repair](https://arxiv.org/html/2505.20730v4).

For `follows`, same-timestamp training pairs should be excluded from directional claims, but they are extremely rare here (under 0.017% in each domain), so this is unlikely to be a major accuracy lever. More relevant: about 19.6%–34.5% of adjacent training interactions are over 90 days apart. This does not invalidate next-interaction prediction; it means that the field should not imply immediate succession. Test support/time-gap descriptions rather than imposing an arbitrary 90-day cutoff.

Do not prioritize generic “add genre/price/format” prompts. Your earlier semantic-context experiments already tested that direction without consistent gains. Any new metadata condition should resolve a concrete ambiguity, such as a TV season or game edition, and be evaluated separately from the richer collaborative evidence.

## 4. Remove censored candidate probabilities from the first pass

[`TOP_LOGPROBS = 20`](C:/Users/user/Desktop/projectclaude/projectt/src/llm_session_reco/llm_client.py:31) returns the 20 most probable vocabulary tokens, not necessarily all 20 candidate letters. [`choice_scores`](C:/Users/user/Desktop/projectclaude/projectt/scripts/run_ensemble.py:47) assigns zero probability and the minimum score to a letter absent from that list. Absence means “not returned,” not a measured probability of zero.

| Model | First-pass answers missing at least one candidate letter | First-pass answers missing the target letter |
|---|---:|---:|
| Qwen 7B | 90.4% | 3.55% |
| Qwen 3B | 74.1% | 4.27% |
| Gemma 4B | 87.1% | 5.62% |
| Llama 3B | 47.9% | 1.51% |
| Llama 1B | 0.02% | 0.00% |

These percentages are across the eight first-pass answers in the paired cohorts; they are not session failure rates. They show that this is an active measurement limitation for four models and is not the explanation for Llama 1B's second-pass failure.

**Recommended experiment:** expose complete logits for the allowed answer tokens at the same answer position using the same model weights, quantization and chat template. Verify tokenization for every label and whitespace form. If complete scoring requires a new inference backend, first establish parity on fixed prompts; do not attribute a backend/precision change to the scoring fix. Simply increasing `top_logprobs` is not a guarantee of coverage.

This can change shortlist composition and rank separation, but many missing labels are low-probability candidates. The measured missing-target frequency is a reason to test it, not a forecast of an equivalent HR@1 gain.

## 5. Use simpler comparisons if balanced five-way selection remains weak

For Llama 1B in particular, test **pairwise choices using that same 1B model**. Present each shortlisted pair in both orders; combine its two directional preferences with a fixed rule, then aggregate LLM preferences into a ranking. Treat inconsistent decisions as uncertainty; use a predeclared tie policy. Do not fit a preference model using held-out targets.

For a five-item round robin, there are ten unordered pairs, hence 20 calls when both orders are used, plus eight first-pass calls. This is a costly ablation: 28 calls per session versus Exp8's ten. Start on development sessions; it is not a reason to launch all 75 cells immediately. Cheaper tournaments are possible, but can introduce elimination/order effects and need their own controls.

Pairwise and small-set ranking reduce the comparison burden without training or changing the backbone. Their evidence comes mainly from document-ranking experiments, so gains in this recommender are hypotheses. [Pairwise Ranking Prompting](https://aclanthology.org/2024.findings-naacl.97/), [Setwise Ranking](https://arxiv.org/html/2310.09497v2).

Also test a clearer, consistent task objective: every prompt should ultimately ask for the **next positive interaction**, even when it considers recent interests, long-term taste or collaborative patterns. “Enjoy most” and “closest title” are useful views, but are not the same prediction target. Keep this as a new prompt ablation: do not relabel the old strategy experiments. Prompt wording can materially affect zero-shot rankers. [An Investigation of Prompt Variations for Zero-shot LLM-based Rankers](https://arxiv.org/html/2406.14117v1).

## 6. Shortlist coverage: room exists, but it is not an achievable-score forecast

I computed an oracle that puts the target first whenever it is already in the first-pass top five, leaving all other ranks unchanged. It uses the target only for diagnosis, never for ranking or method selection.

**This oracle exceeds KNN in both metrics in every one of the 75 paired cells.** Thus the current shortlist does not make the goal mathematically impossible. It does not show that a zero-shot LLM can reach that ceiling.

| Model | Current HR@1 | Top-five HR@1 ceiling | Current conversion of available top-five hits* | Conversion needed to equal KNN HR@1* |
|---|---:|---:|---:|---:|
| Qwen 7B | 0.323 | 0.663 | 48.7% | 57.4% |
| Gemma 4B | 0.298 | 0.636 | 46.9% | 57.9% |
| Llama 3B | 0.272 | 0.627 | 43.4% | 58.7% |
| Qwen 3B | 0.276 | 0.581 | 47.6% | 63.3% |
| Llama 1B | 0.159 | 0.523 | 30.4% | 70.4% |

*Ratios of equal-cell macro HR@1 to macro HR@5, not pooled-session conditional probabilities. A strict win requires exceeding the displayed threshold. HR@1 alone does not guarantee an MRR win; measure both.*

Individual cells are harder than these averages: Qwen 3B TV L1 needs over 82.5% conversion of its available top-five hits merely to exceed KNN HR@1. Llama 1B's TV cells need roughly 77.9%–79.9%.

Fix discrimination before expanding the shortlist. If validation still shows excessive coverage misses, separately test an LLM-only top-eight shortlist or a fixed union of candidates favored by the existing prompt members. More candidates also make the final choice harder, especially for 1B. Recompute coverage, conditional accuracy and both final metrics; do not assume a larger shortlist improves top-one accuracy.

## Evaluation changes needed for a credible win

1. **Make MRR and HR@1 explicit endpoints.** [`compare_rerank.py`](C:/Users/user/Desktop/projectclaude/projectt/scripts/compare_rerank.py:72) computes inferential comparisons only for reciprocal rank. Existing p-values cannot substantiate HR@1 claims. Use paired resampling/randomization of per-session differences for both. KNN has fractional expected HR@1 under ties, so ordinary binary McNemar counts do not directly apply unless a deterministic tie policy is specified for both rankers.
2. **Freeze a new confirmation cohort after development.** These test results have already informed multiple experiment designs. Continue to label replays exploratory. A fresh untouched cohort is preferable for a final claim about the selected Exp9 protocol. Do not repeatedly inspect test results while changing prompts, thresholds or aggregation.
3. **Use identical cohorts and execution conditions.** The Qwen Film/TV/Books/Music Exp8 files contain 300 sessions per level, including L2, whereas the later v34 runs contain 500 at L2 and 300 at L1/L3. Some Qwen 7B comparisons have only 121–139 paired test sessions. Qwen 7B Film/TV and Qwen 3B Games also have recorded batching differences between relevant baselines and Exp8. The ten v34 runs were full-size; the statement that every Exp8 run used the intended full size is too broad.
4. **Correct across the family actually claimed.** Existing families of 12 non-Games cells and three Games cells per model support those specified comparisons. They do not automatically provide simultaneous evidence for a new “both metrics, all 75 cells” claim. Preregister a suitable family; Holm over 150 cell-by-metric comparisons is one conservative, transparent option. Distinguish numerical wins, corrected significant wins and macro improvements. Cluster by user/domain when aggregating repeated levels or models rather than treating all 17,297 observations as independent.
5. **Keep tie and failure policies explicit.** LLM orders are made strict using pool/first-pass order, while KNN uses expected metrics over score ties. This is documented, but should be retained consistently and accompanied by a tie-rate sensitivity check. Keep failed sessions in the evaluation under a frozen fallback; do not improve scores by dropping difficult cases.
6. **Keep the task's scope precise.** These are positive-target, sampled-20-candidate rankings. They do not demonstrate full-catalog recommendation superiority. Per-user leave-one-out removes evaluated targets, but does not create a globally chronological deployment simulation: another user's later interactions may contribute to the shared training matrix. If deployment-time claims are added, run a separate temporal robustness study for both methods rather than silently changing the main benchmark.

## Claims in the current write-up to tighten

- “Ratings alone change nothing” should be “no statistically detectable improvement from adding ratings was established in these comparisons.” Exp8 dropped the second-pass-without-ratings condition before running. The interaction between ratings and a second pass is therefore not isolated by a full factorial design. See [Addendum v32](C:/Users/user/Desktop/projectclaude/projectt/EXPERIMENT_SPEC.md:2151).
- “Not significantly below KNN” is not equivalence or a win. An equivalence/noninferiority claim needs a prespecified margin and the appropriate analysis.
- “The second look needs a model of about 3B or more” is too causal. The present Llama 1B method has a severe label/position failure, and families/quantizations also differ. State the observed model-specific results.
- Within an Exp8 run, reordering only the top five **cannot change HR@5 or HR@10 at all**. Differences between Exp8 and Exp6 at those cutoffs come from first-pass changes and/or cohort differences, not the top-five reordering itself.
- `RESULTS_SUMMARY.md` still has an October 12 header, identifies v31 as latest, and describes the one-pass architecture as final. Update those only when preparing the next documentation revision; they were left unchanged in this review.

## Reproducibility and code recommendations

These are recommendations, not edits, and are lower priority than fixing the measured ranking problem.

- In `rerank_top5.py`, preserve model/digest, complete configuration and prompt hashes, first-pass scores/prior provenance, full raw log probabilities and token usage. Resume currently recognizes a session ID without validating that the configuration matches. Reuse the stronger model/resume checks already present in the first-pass runner.
- Require the declared eight prompt IDs rather than inferring completeness from the union of observed IDs; validate every output order is a permutation of its pool. The current saved outputs checked out, but those guards would catch future incomplete runs.
- Validate nonzero allowed-letter mass explicitly. No zero-mass calls were found in the audited paired data, so this is a preventative guard, not an explanation for current accuracy.
- Add prefix equality to the paired evaluator's pool/target checks. My independent audit found no prefix mismatches in the present 75 comparisons.
- In the Kaggle runner, model-digest mismatch currently logs a warning, and a failed pinned-runtime install can fall back to latest. For confirmatory runs, fail on such mismatches. Record the actual runtime and preserve hardware/batching settings. These are potential future confounds, not proof that the current runs used different models.
- Add a root README with the exact reproduction path, dependency versions, data preparation, source/result manifests, cohort definitions and current architecture. The detailed experiment spec is valuable, but a new reader currently has to navigate historical addenda to reconstruct the final pipeline.

## Suggested experiment sequence

Keep the existing experiments and original sensitivity research question intact. Add the following as explicitly named accuracy/reliability extensions.

| Order | Experiment | What changes | What stays fixed | Decision it answers |
|---|---|---|---|---|
| 1 | Exp9-A: balanced exposure | Five cyclic top-five presentations | First-pass outputs, context, task prompt, raw aggregation | Does removing the fixed-C advantage improve both metrics and stability? |
| 2 | Exp9-B: calibrated second pass | Fixed log-score/slot correction, separately and with A | Model weights, data, candidates; no target-trained weights | Does correction help beyond balanced exposure? |
| 3 | Exp9-C: simpler decisions | Counterbalanced pairwise top-five choices, initially on development sessions | Same model and evidence | Can the weaker model make better local choices? |
| 4 | Exp10-A: fuller score extraction | Complete allowed-label logits | Weights, tokenizer/template, context, pools | Does censoring materially damage first-stage recall or order? |
| 5 | Exp10-B: richer grounding | Several support references, counts/denominators and reliable transition evidence | LLM-only output ranking; no KNN score/rank fusion | Does recovering lost collaborative information close the remaining gap? |

Use a small, fixed development panel spanning all five domains and all five models, with L1 and L3 included; do not select an algorithm only on the easiest dataset or the largest model. Freeze the successful protocol once, then run the complete 75-cell confirmation with MRR and HR@1 together. Report latency/calls as well as accuracy. Avoid launching every combination of these factors at once.

**The strongest supported next step is balanced, calibrated comparison by the same LLM.** Clearer multi-item collaborative evidence is the next substantive accuracy hypothesis. Pairwise comparison is especially worth testing for Llama 1B, but none of the present evidence warrants a guarantee of beating KNN for every dataset/model.

## Review evidence

- [Raw-output audit and all 75 cell diagnostics](C:/Users/user/Desktop/projectclaude/projectt/reviews/exp8_audit_2026-10-21.json)
- [Validation-only aggregation replay](C:/Users/user/Desktop/projectclaude/projectt/reviews/exp8_validation_replay_2026-10-21.json)
- [Rebuilt KNN verification](C:/Users/user/Desktop/projectclaude/projectt/reviews/exp8_knn_verification_2026-10-21.json)
- [Training-transition diagnostic](C:/Users/user/Desktop/projectclaude/projectt/reviews/exp8_transition_audit_2026-10-21.json)
- [Primary literature and applicability](C:/Users/user/Desktop/projectclaude/projectt/exa-results/zero-shot-recommendation-2026-10-21.md)

Diagnostic scripts: `tmp/review_exp8_20261021.py`, `tmp/review_exp8_validation_20261021.py`, and `tmp/review_exp8_knn_20261021.py`. These replay local files only. Nothing in this report changes the source algorithm or retroactively changes an experimental result.
