**Evidence rules and collaborative grounding: project review, 10 October 2026**

The useful next experiment is to make the collaborative evidence explicit and give the LLM a restricted, measurable role. Replacing the current grounding text with the evidence-rule score is possible, but the rule is calculated from that grounding. It is a different representation of the same information, not an independent source of recommendation knowledge.

I read the supplied pasted chat, traced the feature construction, prompt rendering, KNN scoring and ensemble evaluation, checked the saved Gemma results, and ran a CPU-only replay on its three Games conditions. I also used Exa to search two research themes: presenting collaborative evidence to LLMs, and combining collaborative and semantic ranking. The two searches returned ten results; I fetched three relevant source pages. No new model inference, Kaggle submission, production code change or Git push was performed. The replay and this review are in `reviews/`.

**What the current rule actually means**

For candidate i, the documented rule is:

E_i = 2 L_i + F_i,

where L is 3 for strong, 2 for medium, 1 for weak and 0 for none; F is 1 if `follows` names a history item, otherwise 0. Its possible scores are the integers 0 through 7. A candidate with a stronger link tier always outranks one in a weaker tier; the follows flag breaks ties within a tier. It is an ordinal heuristic, not a probability or a confidence estimate.

The current `context_collab_v2` prompt already supplies the relevant fields: `co_chosen_with`, `link`, and `follows`. Thus putting `evidence_score=7` next to a candidate performs the arithmetic for the model. That can make the signal easier to use, but the sum adds no new observations. Replacing all three fields with the number would also remove the identity of the linked history items. Prefer adding the computed score while retaining concise provenance.

If “replace KNN” means removing collaborative statistics entirely, the present rule cannot do that: its link tier depends on the same item co-interaction matrix used by item-KNN. A genuinely independent content rule would need verified metadata, such as subgenre, series and platform, plus known history preferences. That would be a different method requiring its own evaluation.

The implementation has several distinctions that matter:

- Item-KNN sums cosine similarities over up to the last 20 history items. The grounding uses the maximum cosine over up to 50 history items. It does not expose the full item-KNN score.
- `strong` means the top five positively linked candidates in this particular pool; `medium` means the next five. It does not mean a large absolute similarity or strong statistical support. Two equally similar candidates can receive different tiers at a boundary because item IDs break the tie.
- `follows` names the history item with the largest positive transition count among the last five history items. The prompt does not show that count, its denominator, or the time gap. A single observed transition can activate the same one-point bonus as a well-supported transition.
- These are review/co-interaction associations. The data and implementation do not establish that the items were purchased together, or that one caused the other.
- The grounding omits the user's own history ratings, although a reviewed item may have been disliked. History titles are shortened to 40 characters in the evidence fields, so stable IDs should accompany them.

Relevant code: [feature construction](../src/llm_session_reco/context_features.py), [item-KNN](../src/llm_session_reco/benchmark.py), [prompt construction](../src/llm_session_reco/prompts.py), and [runner](../scripts/run_ensemble.py). The rule is documented in Addendum v26 of [EXPERIMENT_SPEC.md](../EXPERIMENT_SPEC.md). I did not find an existing reusable rule scorer in `src/`, `scripts/` or `tests/`; this review's replay reconstructs it directly from the existing fields.

**What the saved results support**

The following replay uses the same successfully parsed Gemma Games test cohorts in each column, with 20 candidates. Values are tie-aware MRR, not percentages of correct recommendations. The LLM combines eight prompts using validation-calibrated debiasing. Here calibration uses complete eight-member validation sessions, matching the saved evidence-rule comparison.

| Method | L1 random, n=187 | L2 popularity, n=322 | L3 attribute, n=186 |
|---|---:|---:|---:|
| Grounded LLM ensemble | 0.4772 | 0.3574 | 0.3190 |
| Evidence rule alone | 0.5571 | 0.4048 | 0.3200 |
| Rule first, grounded LLM breaks exact rule ties | 0.5722 | 0.4175 | 0.3350 |
| Rule first, title-only LLM breaks exact rule ties | 0.5877 | 0.4608 | 0.3333 |
| Rule first, item-KNN breaks exact rule ties | 0.5872 | 0.4582 | 0.3811 |
| Item-KNN alone | 0.5729 | 0.4608 | 0.3847 |
| Item-KNN first, title-only LLM breaks exact KNN ties | 0.5842 | 0.4736 | 0.3872 |
| Rule first, then KNN, then title-only LLM for remaining ties | 0.5980 | 0.4712 | 0.3830 |

All three reconstructed evidence-rule means and complete-validation grounded LLM means match `gemma_vs_evidence_rule.json` exactly. Candidate lists, targets, histories and matched per-prompt presentation orders were asserted equal during replay. The result file contains input SHA-256 hashes and per-session output is saved separately.

This is evidence that a restricted combination is worth investigating. It is not evidence that any new evidence-card prompt will work: no model was asked a new question in this replay. The title-only branch may contribute a complementary signal, but the experiment does not identify a causal reasoning mechanism.

For rule plus title-only tie breaking versus rule alone, exploratory paired bootstrap 95% intervals are:

| Level | MRR difference | 95% interval |
|---|---:|---:|
| L1 | +0.0307 | [+0.0066, +0.0553] |
| L2 | +0.0559 | [+0.0336, +0.0799] |
| L3 | +0.0133 | [-0.0111, +0.0374] |

These intervals are unadjusted and obtained after examining existing test results. They are not new confirmatory hypothesis tests. The grounded-LLM tie-breaker's intervals include zero at all three levels. The strong non-LLM control matters: rule plus KNN is almost identical to rule plus title-only LLM at L1/L2 and clearly higher descriptively at L3. There is no demonstrated general LLM advantage over the collaborative baseline here.

After seeing that non-LLM control, I also checked two explicitly exploratory stronger combinations: `(KNN, title-only LLM)` and `(E, KNN, title-only LLM)`. The former improves on KNN descriptively by 0.0113, 0.0127 and 0.0025 MRR. Its unadjusted bootstrap intervals exclude zero at L1/L2, but include zero at L3. The latter improves on `(E, KNN)` by 0.0108, 0.0130 and 0.0019, with the same interval pattern. This narrows the promising LLM role further: resolving exact ties after the collaborative scorer has exhausted its information. These controls were added adaptively, not preregistered. They do not justify selecting a different winning method per test level or claiming a universal improvement.

The rule leaves substantial ambiguity. The target shares its rule score with an average of 6.29, 6.86 and 7.28 candidates at L1/L2/L3. Only 23.4%, 53.3% and 58.5% of candidates have a positive collaborative link, respectively. This makes tie resolution, particularly among unlinked candidates, a plausible role for semantic information. Missing evidence must mean unknown, not a verified dislike.

I also resolved a small reporting inconsistency. `compare_grounding.py` fits slot priors from every valid validation answer, even when another prompt failed in that session. The saved evidence-rule results match the complete-session policy used by `evaluate_hybrid.py`. Four incomplete grounded validation sessions at L2 and one at L3 explain differences of 0.00221 and 0.00223 MRR. Choose and document one calibration policy for future reports. The difference does not reverse the main conclusions.

The pasted chat overstates three points. Nonsignificant model differences do not prove that model families are equivalent. A nonsignificant rule comparison at L3 is not an established tie. Nonconstant Gemma answers are differentiated outputs, but differentiation alone does not establish useful information. Finally, similar outcome patterns do not prove that all models lose information through the same mechanism.

**A concrete way to integrate the rule**

Use two separate channels: a deterministic collaborative score and an LLM semantic score. Keep evidence generation independent of the hidden target and candidate presentation position.

```mermaid
flowchart TD
    A[Permitted historical interactions] --> B[Collaborative statistics]
    B --> C[Compute evidence rule E]
    B --> D[Optional evidence card with counts and similarities]
    H[User history and verified item metadata] --> M[LLM semantic scoring]
    D -. Separate prompt experiment .-> M
    M --> N[Debiased mean across prompts]
    C --> F[Combine in code: rule first, semantic score within ties]
    N --> F
    F --> R[Rank candidates and evaluate]
```

For the first version, rank by the pair `(E_i, S_i)`, comparing E first and S only when E is identical. S is the debiased semantic score. This lexicographic comparison is preferable to relying on a prompt instruction such as “do not overturn strong evidence,” because the code enforces it.

An equivalent illustrative bounded score is F_i = E_i + 0.5 q_i, where 0 <= q_i <= 1. For nonconstant S, q can be its min-max normalization within the pool; if S is constant, set every q to zero. Since E is integer-valued, the semantic contribution cannot overturn a one-point difference. Direct tuple comparison avoids floating-point boundary concerns and unnecessary normalization.

Example with invented values: candidates A and B both have E=7, while C has E=6. Suppose semantic scores q are 0.2, 0.8 and 0.9. Combined scores are 7.1, 7.4 and 6.45, giving B, A, C. The LLM distinguishes A from B but cannot promote C above their stronger collaborative tier. This guarantees preservation of strict rule ordering, not an accuracy improvement: the target can still be the candidate the rule placed too low, or the LLM can break a tie incorrectly.

Apply slot debiasing only to the LLM component, which was exposed to candidate slots. Do not subtract slot priors from E or repeatedly count E as if it were eight independent prompt opinions. All-flat semantic answers remain flat. If inference or parsing fails, use E as the fallback rather than dropping that test session in the proposed deployment evaluation.

The clean first experiment can use the title/history branch without showing E to the LLM. That directly tests whether semantic scores add to collaborative evidence rather than asking the model to restate the rule. The current saved-output replay already estimates this particular combination. Showing the rule inside the prompt is a separate intervention and should be tested separately.

For an accuracy-focused implementation, also retain the stronger `(KNN, S)` comparator and `(E, KNN, S)` variant. Strict ordering in every earlier tuple component is preserved. A rule-only anchor is useful for isolating the information explicitly shown in the old prompt; it should not be assumed to be the best production anchor. On fresh evaluation, use one previously selected policy across conditions rather than choosing whichever looked best in this table.

**What extra evidence would actually add information to the prompt**

Start with a compact evidence card and distinguish two versions:

1. Same-information version: current fields plus the computed E value and an explicit definition. Keep the linked history item IDs and titles. This tests whether performing the arithmetic and clarifying the instruction help.
2. Richer version: add the raw cosine maximum, the summed similarity over a stated history window, the top two or three contributing history item IDs, co-interaction support counts, transition counts with their denominators, and the user's known rating of those history items. Add verified item metadata only if its availability and extraction are documented. This supplies information currently discarded by the three-field prompt, although it remains derived from existing historical data.

An illustrative card is:

```text
candidate_id: C12
title: [verified title]
rule_score: 7
link_tier: strong (top-five positive links within this candidate pool)
best_history_item: H4 [verified title]
max_item_cosine: 0.18
sum_item_cosine_last20: 0.41
co_interaction_support_with_H4: 31 users
user_rating_of_H4: 5/5
transition_from_H2: 4 of 120 observed outgoing transitions
metadata: [verified fields, or unknown]
```

The numbers above are fictional. A real card must be generated by code. The transition ratio describes the observed training sequences; it is not automatically the probability that this particular user will choose the item. Counts and denominators help interpret evidence, but they are not calibrated uncertainty estimates by themselves.

A suitable instruction is: “Use only the supplied history, item metadata and evidence. Missing fields are unknown. Judge semantic fit between candidates sharing an evidence score. Return one numeric semantic score for each candidate in the presented order.” Explain the same rule across all eight prompt variants and let code enforce the final order. Retain the randomized candidate order; sorting the prompt by rule score would entangle evidence with position.

Do not add every available field at once. For these small models, more tokens may obscure useful evidence. Test the same-information version first, then the compact richer card. If the current rule is too rigid, a validation-selected residual weight or uncertainty gate can later permit larger changes. That relaxation needs a separate comparison; it removes the order-preservation guarantee.

**How to test the idea cleanly**

Begin on Games with a frozen candidate-pool size, fixed histories and targets, the same model, the same eight prompt strategies and matched presentation orders. Do not simultaneously change pool size, model family and evidence format. Use validation to choose the card, gate and any weights, then freeze them before evaluating fresh held-out sessions. The already inspected tests are development evidence for this proposal.

Compare rule alone, item-KNN alone, rule plus KNN tie breaking, the current grounded ensemble, rule plus title-only semantic tie breaking, and the proposed explicit-card method. Use these controls to ask two different questions: whether evidence presentation helps the LLM, and whether the LLM adds useful ranking information beyond a strong non-LLM combination. An improvement over the weaker rule alone does not answer the second question.

Predeclare a primary comparison, for example the proposed method against rule plus KNN tie breaking, with item-KNN as a required secondary reference. Report paired MRR differences and confidence intervals, HR@1/5, NDCG@10, failure/fallback coverage, latency and prompt disagreement. Correct for the declared family of tests. For a semantic claim, explicitly compare the same deterministic base with and without the LLM.

Report agreement on the semantic scores as well as on the constrained final ranking. A fixed rule can mechanically increase final agreement across prompts, even when the semantic scores still disagree. That is useful operational stability but not proof that the model's reasoning became more faithful.

Three implementation issues need explicit treatment before a new confirmatory experiment:

- Use one documented history window when comparing the information given to the model against the KNN baseline, or make the current 50-versus-20 difference an explicit ablation.
- Preserve the original rule for historical reproduction, but introduce any tie-preserving tier thresholds or pool-independent numeric evidence as a separately versioned method. Changing the pool from 20 to 13 also changes the meaning of top-five/top-ten tiers.
- Use time-valid collaborative evidence. The current training helper removes the final interaction per user but can retain other users' events occurring after a particular evaluation timestamp. For a prospective claim, use a training snapshot predating evaluation, or as-of-time statistics. Recompute all competing baselines under that same restriction.

Persist the evidence card, rule version, history window, training snapshot hash, data cutoff and presented candidate IDs with each run. The current trial files preserve scores and candidate orders but not the complete evidence card. That makes reconstruction depend on local data and code remaining unchanged.

Implementation would touch `context_features.py` for structured evidence, `prompts.py` for new context variants, `run_ensemble.py` for routing and evidence snapshots, and a dedicated rule/constraint scorer shared by evaluation scripts. Keep old variants and saved results intact. Checks should cover: rule arithmetic, candidate-order invariance, genuinely tied links receiving equal treatment in a revised tier rule, absence of targets from evidence inputs, time cutoffs, flat scores, invalid output fallback and preservation of strict rule order.

**Related work and the research claim**

[Do LLMs Understand Collaborative Signals? Diagnosis and Repair](https://dl.acm.org/doi/full/10.1145/3786304.3787876), CHIIR 2026, is particularly relevant. It retrieves ratings from similar users and compares ways of organizing the evidence, including sentiment categories and filtering. It reports gains over matrix factorization in its own setup. This supports testing evidence representation; it does not establish that your smaller models or sampled ranking task will achieve the same outcome.

[Large Language Models meet Collaborative Filtering: An Efficient All-round LLM-based Recommender System](https://arxiv.org/abs/2404.11343), KDD 2024, combines collaborative embeddings with an LLM through an alignment network. Although the CF model and LLM are frozen, that network is trained. It is relevant background for combining signals, but it is not a training-free drop-in replacement for your current pipeline.

A defensible question for your next experiment is: “Does exposing and enforcing a simple collaborative evidence rule reduce ranking sensitivity while retaining useful semantic tie-breaking from a small LLM?” The comparison against rule plus KNN will decide whether the LLM contributes enough to justify its cost. Calling this a new algorithm, a general solution to drift, or a guaranteed accuracy improvement would go beyond the current evidence.

Reproducibility files: [replay script](replay_evidence_rule_2026_10_10.py), [full results](evidence_rule_replay_2026-10-10.json), and [per-session results](evidence_rule_replay_2026-10-10.jsonl). Run `python reviews/replay_evidence_rule_2026_10_10.py` from the repository root to reproduce the CPU analysis.
