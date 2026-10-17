**Evidence formula recommendation — 10 October 2026**

I recommend testing a continuous evidence score that sums support across history, discounts associations based on few users, and uses transition rates instead of a binary follows bonus. Keep the LLM title-only, calculate its debiased ensemble as before, and add a small validation-selected semantic contribution after calculating evidence. A strict evidence-first variant remains a useful control.

This recommendation follows inspection of the supplied pasted chat, the actual evidence construction and saved title-only outputs for Qwen2.5 3B, Qwen2.5 7B, Llama3.2 3B and Gemma3 4B on Games L1/L2/L3. I ran an exploratory CPU study of 12 model/level cells. The source code used to run your original experiments was not edited. All new scripts, plans and results are separate files in `reviews/`.

**Why the old arithmetic is limiting**

The original evidence score is E_i = 2 L_i + F_i. L is a pool-relative tier, with strong/medium/weak/none encoded as 3/2/1/0. F is 1 when any positive recent-history transition is found, and 0 otherwise. The final proposed ranking in the pasted chat compares E first and the title-only debiased ensemble second.

Changing 2 to 3 or 5 cannot improve that ranking. For a positive coefficient a > 1, a one-level increase in L outweighs every possible change in binary F. Thus all such coefficients produce exactly the same strict ordering and ties. A strictly increasing rescaling of E likewise changes nothing in this grouping design. Changing the coefficient to 1 can merge some groups; this was tested, but its average improvement was only about 0.001 MRR.

The more substantial problems are loss of numerical detail and rigid precedence:

- Link tiers compress a maximum cosine over the latest 50 history items into four values. A numerical gap within a tier disappears, while a tiny difference across a tier boundary creates an absolute ordering. Equal cosines can even fall in different tiers because the original bucket construction uses item ID to break ties.
- A maximum captures only one matching history item. Several moderately associated history items may be stronger combined evidence than one exceptional association.
- Cosine alone does not say how much data support the association. A similarity estimated from one common user can receive the same treatment as a well-supported association.
- Binary follows treats one observed transition and many transitions identically. It also ignores how many transitions originated from the history item overall.
- Strict integer groups prevent semantic information from overcoming even an unreliable group boundary.

Removing the buckets alone was insufficient: raw maximum cosine with LLM tie-breaking averaged 0.460 MRR versus 0.457 for the old groups. The useful change involves the underlying evidence calculation.

**The tested replacement**

Let n_hi be the number of training users who interacted with both history item h and candidate i. Let n_h and n_i be their individual user counts. The existing binary interaction cosine is:

\[
\operatorname{sim}(h,i)=\frac{n_{hi}}{\sqrt{n_h n_i}}.
\]

Calculate support-weighted collaborative evidence over the last 20 history items:

\[
C_i=\sum_{h\in H_{20}}\frac{n_{hi}}{n_{hi}+\lambda}\operatorname{sim}(h,i).
\]

For lambda=0, use the existing item-KNN score exactly, with zero similarity contributing zero. Positive lambda discounts evidence supported by few co-interacting users. The shared validation choice in this diagnostic was lambda=20 from {0,5,20}. This is a selected setting for these data, not a universally correct value. Since 20 was the upper grid endpoint and nearby settings scored similarly, it should not be presented as a precisely identified optimum.

For transitions, let a_hi count consecutive observed transitions from h to i, and b_h count all outgoing transitions from h. Use the latest m=min(5, history length) history items, indexed with d=0 for the most recent:

\[
T_i=\frac{\sum_{d=0}^{m-1}\frac{1}{d+1}\frac{a_{h_{t-d},i}}{b_{h_{t-d}}+5}}{\sum_{d=0}^{m-1}\frac{1}{d+1}}.
\]

The denominator offset of 5 and the recency weights were fixed design choices, not tuned in this study. This is a regularized transition-rate feature, not a calibrated probability of this user's next choice. The events are chronological reviews/interactions, not established purchases or browsing-session clicks.

Let Z standardize one score vector across the 20 candidates: subtract its mean and divide by its standard deviation. A constant vector maps to zeros. The revised evidence score is:

\[
E_i^{\mathrm{new}}=Z(C)_i+0.25 Z(T)_i.
\]

The transition weight was chosen from {0,0.25,0.5,1} using validation only. The 0.25 choice beat zero by just 0.00052 validation MRR, so retain the zero-transition ablation rather than claiming the coefficient is strongly established.

Let S_i be the existing title-only debiased ensemble score. The tested final score is:

\[
R_i=E_i^{\mathrm{new}}+0.10 Z(S)_i.
\]

Candidates rank by R, with S used only if R ties exactly. The semantic weight was chosen from {0,0.1,0.25,0.5,1}, after selecting the evidence settings on validation. It is not 10% probability or a guaranteed 10% share of each decision: it is a coefficient on standardized scores. It allows the LLM to overcome a small evidence difference. For a strict control, rank by the tuple (E_new, S), which allows the LLM to resolve exact evidence ties only.

The LLM still sees only the history and candidate titles. All the new evidence calculations occur after inference. No new GPU run is necessary to replay these methods on saved scores. Z-scoring, slot calibration and prompt averaging remain defined over the original complete candidate list; do not renormalize each prompt independently inside new groups.

An illustrative example: two history-to-candidate associations both have cosine 0.20. One is supported by one common user, the other by 20 common users. With lambda=20, their contributions are 0.20*(1/21)=0.0095 and 0.20*(20/40)=0.1000. This makes the difference in support explicit. Summing across history also rewards candidates supported by multiple history items. These are invented example values, not extracted recommendations or proof that the second candidate is correct.

Support shrinkage has precedent in neighborhood recommenders. For example, the official [Surprise similarity documentation](https://surprise.readthedocs.io/en/v1.1.5/similarities.html) describes shrinkage for Pearson-baseline correlations to reduce overfitting with few ratings. This study's binary-cosine formula is a separate adaptation; it is not that library's Pearson formula and is not claimed as a new mathematical principle.

**How selection and checking were performed**

Every condition retains its existing 20 candidates, target and history. Per-model evaluation includes every session with eight successfully parsed title-only answers. There are 1,566 validation and 2,826 test rows across the 12 cells. These counts include repeated users across models and levels and must not be reported as independent users.

Slot priors for validation predictions are cross-fitted in three folds: a validation session is calibrated with priors from the other two validation folds. Test predictions use priors fitted on all complete validation sessions. Formula settings maximize the equally weighted mean validation MRR across the 12 cells, giving one shared setting rather than choosing a winner for each test column. Search choices are saved separately before printing the new test table.

The scripted assertions reproduced all 695 per-session Gemma reciprocal ranks from the previous restricted-cohort evidence replay. They also checked candidate/target alignment, the eight title-only members, pool uniqueness and size, equivalence of the lambda=0 sum to the current KNN score, and the invariance of changing the original coefficient from 2 to 3 or 5.

After inspecting the first table, I added attribution controls: the selected new evidence without an LLM, the support adjustment without transitions, and the transition adjustment without support shrinkage. Their weights were kept fixed. This is documented as an adaptive exploratory addition, not preregistration.

**Results**

Values below are arithmetic means of the 12 cell MRRs. They are descriptive averages, not pooled independent estimates or percentages of correct recommendations.

| Method | Mean MRR |
|---|---:|
| Original evidence rule alone | 0.4292 |
| Original evidence groups, LLM inside | 0.4567 |
| Change coefficient to 1, LLM inside | 0.4576 |
| Item-KNN alone | 0.4758 |
| Item-KNN, LLM for exact ties | 0.4817 |
| Original rule, then KNN, then LLM | 0.4843 |
| New evidence alone | 0.4874 |
| Support adjustment only, then LLM ties | 0.4888 |
| Transition adjustment only, then LLM ties | 0.4890 |
| New evidence, LLM for exact ties | 0.4935 |
| New evidence plus 0.10 standardized LLM score | 0.4953 |

The last method is descriptively higher than the old grouping method in all 12 cells and higher than item-KNN in 10 of 12. Neither statement means significance in every cell. The important attribution is that much of the improvement is already present in the revised non-LLM evidence. The LLM's incremental mean gain over new evidence alone is 0.00794, and its soft contribution beyond exact tie-breaking is only 0.00178.

| Model | Level | Test n | Old groups + LLM | New evidence + 0.10 LLM | Item-KNN |
|---|---|---:|---:|---:|---:|
| Qwen2.5 3B | L1 | 191 | 0.6158 | 0.6265 | 0.5818 |
| Qwen2.5 3B | L2 | 323 | 0.4452 | 0.4709 | 0.4628 |
| Qwen2.5 3B | L3 | 190 | 0.3370 | 0.3866 | 0.3805 |
| Qwen2.5 7B | L1 | 191 | 0.6048 | 0.6275 | 0.5818 |
| Qwen2.5 7B | L2 | 326 | 0.4672 | 0.4830 | 0.4618 |
| Qwen2.5 7B | L3 | 191 | 0.3554 | 0.3908 | 0.3837 |
| Llama3.2 3B | L1 | 191 | 0.5510 | 0.6158 | 0.5818 |
| Llama3.2 3B | L2 | 325 | 0.4065 | 0.4608 | 0.4628 |
| Llama3.2 3B | L3 | 190 | 0.3103 | 0.3846 | 0.3850 |
| Gemma3 4B | L1 | 191 | 0.5964 | 0.6305 | 0.5818 |
| Gemma3 4B | L2 | 326 | 0.4588 | 0.4793 | 0.4618 |
| Gemma3 4B | L3 | 191 | 0.3320 | 0.3874 | 0.3837 |

The previous Gemma table used 187/322/186 sessions because it also required complete grounded outputs. This study uses 191/326/191 title-only sessions, so its old-method and KNN means differ slightly. Comparisons within each new table row use identical cases; the earlier overlapping per-session scores reproduce exactly.

For Gemma, the exploratory paired bootstrap intervals for new evidence plus LLM versus KNN are:

| Level | MRR difference | Unadjusted 95% interval |
|---|---:|---:|
| L1 | +0.0487 | [+0.0262, +0.0716] |
| L2 | +0.0175 | [-0.0022, +0.0381] |
| L3 | +0.0037 | [-0.0154, +0.0218] |

Thus the clearest advantage over KNN is on L1. L2/L3 do not establish superiority. This distinction matters because the question is whether the formula improves a recommender, rather than whether it can recover performance lost by the old coarse rule.

**Corrections to the pasted chat**

- “Best-performing design” was too broad. The old groups-first design was not the best comparison at L3, and stronger collaborative controls were already competitive elsewhere.
- Title-only scores are not pure semantic judgment. They can also reflect model priors, residual position effects and mistakes. The measured contribution is ranking information, without a causal claim about reasoning.
- “Group then ensemble” equals “ensemble then group” only when the same full-pool calibrated member scores and weights are retained. Recomputing normalization or calibration inside a group changes the calculation.
- No evidence is unknown preference, not a verified negative. A candidate with no link is not inevitably in group 0 if a follows signal exists, and its rank depends on the other candidates. In this study's Gemma cohorts, 25.8–27.2% of targets have no positive link; the chat's 32% should not be applied universally.
- The model weights stay frozen, but slot priors are fitted and formula weights are tuned. Use “no LLM fine-tuning; validation-calibrated reranking.” Claiming there are no estimated parameters is inaccurate.
- The per-user leave-one-out data excludes each user's final event but may include later events from other users. It is not automatically a globally time-valid historical snapshot.
- Other saved model/level settings cannot automatically be called fresh independent evidence. They reuse users and data and may have been examined for other decisions. A plan written after viewing the original results should be called an exploratory analysis plan, not retroactive preregistration.

**Recommendation and limits**

Use the formula above as the next frozen candidate, with the strict (E_new, S) version and new-evidence-only version retained as controls. If preserving hard precedence is central to the drift experiment, the strict version is close in average MRR and easier to characterize. If recommendation accuracy is the primary objective, the validation-selected soft contribution is a reasonable candidate for a fresh evaluation. Do not select a different winner separately for each test level.

The families were proposed after observing earlier project results, all conditions are from Games, and these test results have already been examined. Validation selection improves discipline but does not convert this analysis into independent confirmation. Freeze the next protocol before evaluating another untouched cohort or a time-valid split. Rebuild KNN and all new evidence under the same cutoff, and give a validation-tuned non-LLM baseline comparable tuning effort.

Support shrinkage can favor well-observed items. Check whether improvements persist under popularity matching and for lower-support items before calling it a general debiasing improvement. The largest current improvement over KNN is on random negatives. The transition feature still uses consecutive reviews without a bounded time gap, so it should not be described as immediate session behavior.

Nothing here guarantees that the new formula improves every user, domain or metric. It gives a concrete, reproducible replacement with promising exploratory results and a clear way to separate collaborative gains from the LLM contribution.

Artifacts: [diagnostic script](C:/Users/user/Desktop/projectclaude/projectt/reviews/check_evidence_formulas_2026_10_10.py), [analysis plan](C:/Users/user/Desktop/projectclaude/projectt/reviews/evidence_formula_plan_2026-10-10.json), [validation choices](C:/Users/user/Desktop/projectclaude/projectt/reviews/evidence_formula_validation_choices_2026-10-10.json), [full results](C:/Users/user/Desktop/projectclaude/projectt/reviews/evidence_formula_results_2026-10-10.json), and [per-session results](C:/Users/user/Desktop/projectclaude/projectt/reviews/evidence_formula_results_2026-10-10.jsonl).

Reproduce from the repository root with `python reviews/check_evidence_formulas_2026_10_10.py`.
