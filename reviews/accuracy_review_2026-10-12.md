**Zero-shot accuracy review — 12 October 2026**

The best next experiments are to preserve complete candidate probabilities, reduce letter/order sensitivity, and show the LLM which history items the user actually liked. Keep the LLM as the only ranker. The saved evidence does not support spending another run on a stronger instruction to obey the evidence rule.

I inspected the data preparation, prompts, collaborative feature builder, inference client, score conversion, calibration and evaluation code, the experiment contract, previous reviews and recent results. I audited 61,600 saved prompt answers across 21 completed model/domain/difficulty conditions, representing 7,700 session-condition records: 2,306 validation and 5,394 test records. These are not independent users: users recur across levels and models. The history audit covers 500 distinct users within each of five domains. These counts describe the files selected by the audit script, not every experiment in the repository or subsequently arriving runs.

All 211 repository tests passed. Pytest reported a cache-write permission warning; no test failed. The audit reproduced all six reported metrics in all 12 Qwen 7B Experiment 6 comparison cells to numerical precision. It also checked every audited stored choice score against its recorded letter probability and checked candidate/target alignment against the saved pools. No new model inference was run. New aggregation candidates were evaluated on validation only, using three-fold calibration so that each session's slot priors came from other validation sessions. Existing test metrics were recomputed only for the current method.

**What “accuracy” means here**

Use MRR as the existing primary metric, and HR@1 to measure whether the first recommendation is correct. An MRR of 0.50 does not mean 50% top-one accuracy. Your task ranks one held-out positive item among 20 supplied candidates; it does not measure full-catalog recommendation accuracy.

The Qwen 7B choice ensemble has a useful shortlist but weaker first-place decisions. Examples from the existing, matched test comparisons:

| Condition | LLM MRR | LLM HR@1 | LLM HR@5 | Item-KNN HR@1 |
|---|---:|---:|---:|---:|
| Film L1 | 0.3553 | 17.1% | 59.9% | 30.6% |
| TV L2 | 0.5001 | 32.4% | 72.9% | 46.8% |
| Books L1 | 0.5318 | 36.3% | 75.2% | 45.6% |

These figures come from the [saved comparison](../results/v30_analysis/qwen7b_exp6_vs_exp3_all.json). The actionable distinction is between finding the target in five choices and selecting it first. Item-KNN remains a comparison baseline, not a component of the proposed ranking pipeline.

**1. Preserve the LLM's probabilities for every candidate**

[llm_client.py](../src/llm_session_reco/llm_client.py) requests `top_logprobs=20`. This returns the top 20 vocabulary tokens, which need not cover all 20 candidate letters. Whitespace variants and unrelated tokens can occupy entries. [run_ensemble.py](../scripts/run_ensemble.py) maps a missing letter to score zero, equivalent to the floor used for probabilities at or below exp(-30), then z-scores the entire answer. A missing token's actual probability is unknown, rather than proven to be zero. Consequently, missing values affect the normalization of the other 19 candidates too.

| Model / audited domains | Answers missing at least one letter, range across conditions | Answers missing the target letter |
|---|---:|---:|
| Qwen 3B / Games | 56.5–69.7% | 2.9–3.3% |
| Qwen 7B / Film, TV, Books, Music | 86.2–92.3% | 2.8–4.5% |
| Llama 1B / Film, TV | 0.1–2.9% | 0.0–0.2% |

Those are percentages of individual prompt answers, not failed sessions. The missing target rate is much smaller than the missing-any-letter rate; this issue alone cannot explain the whole accuracy gap.

For a new inference variant, obtain the raw next-token logits for every allowed label, validate that labels are single tokens under the exact tokenizer/chat template, and retain all candidate log probabilities. Fix any assistant prefix needed to make the first scored token the answer token. Preserve model weights, quantization and serving settings when comparing backends; if one must change, make that an explicit additional factor. The [Transformers model-output documentation](https://huggingface.co/docs/transformers/main_classes/output#transformers.modeling_outputs.CausalLMOutput) documents full vocabulary logits; it illustrates an implementation route, not a guarantee that a replacement backend matches your current Ollama run.

Keep the existing version for reproduction. Log candidate coverage and total letter probability mass. Requests with no usable candidate probabilities should be recorded as invalid, rather than silently becoming a successful flat ranking. No such zero-mass answer occurred in these audited runs.

The no-inference replay provides a small reason to prioritize this work:

| Aggregation, selected and assessed on cross-fitted validation | Mean of 21 cell MRRs |
|---|---:|
| Current clipped log scores + z-score + slot correction | 0.3936 |
| Conditional probabilities + z-score + slot correction | 0.3740 |
| Plain mean of conditional probabilities | 0.3579 |
| Tie-preserving ranks + z-score + slot correction | 0.3847 |
| Unclipped known log probabilities; missing values assigned a returned-tail-based floor; same calibration | 0.3988 |

The last diagnostic sets a missing value to the smallest returned token log probability minus one. This is an arbitrary, fixed heuristic, not recovery of its true probability. It also removes clipping for observed probabilities, so the replay does not isolate missingness from clipping. Its mean gain is +0.0052 MRR, with improvement in 16 of 21 cells, declines in four and no change in one. These are exploratory validation results, without a new test evaluation or significance claim. Use complete candidate logits for the principled experiment; do not present this floor as a proven new scoring formula. Simply changing the linear 0–100 scale has no effect after z-scoring when no clipping or missing-value behavior changes.

**2. Spend some of the existing eight calls on label/order robustness**

The current prompt assigns A–T to positions 1–20. Item order is shuffled across strategy prompts, but letter and list position remain perfectly linked in ordinary runs. Therefore the existing slot correction cannot separately estimate their effects. Raw answers remain highly sensitive when only the letters are reversed:

| Model / domain | Top candidate changes after letter reversal |
|---|---:|
| Qwen 3B / Games | 59.5% |
| Qwen 7B / Film | 42.6% |
| Qwen 7B / TV | 32.9% |
| Qwen 7B / Books | 38.3% |
| Qwen 7B / Music | 39.3% |
| Llama 1B / Film | 70.1% |
| Llama 1B / TV | 73.0% |

Each figure uses 100 diagnostic sessions and 800 paired prompt answers. It measures answer instability, not the accuracy gain obtainable by fixing it.

Compare the existing eight-strategy design against two fixed, complementary strategies times four presentation variants, keeping eight calls per session. For each strategy use two item orders, each with forward and reversed labels; later test independent label permutations if useful. Remap all outputs to item IDs before aggregation. Collect matched validation data for the new label scheme and estimate calibration there. Do not reuse ordinary-order priors blindly for reversed labels. Four presentations cannot fully balance 20 positions, so describe the design accurately.

Existing local exploration already tried a Games reversal ensemble on a mixed validation/test diagnostic cohort. It does not establish a clean improvement over the current calibrated method at equal cost. The next experiment must compare the same inference budget, fit the new calibration only on validation and evaluate on untouched users. Label bias and inference-time correction are supported as research directions by [Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882); its MCQA results do not predict your recommendation gains.

**3. Add known history ratings to the grounded prompt**

In [context_features.py](../src/llm_session_reco/context_features.py), `context_collab_v2` returns an empty dictionary for history fields. Thus the current grounded variant displays history titles without the user's ratings, even though the ratings are available and `context_personal_v2` already has rendering logic. Several strategy prompts ask what the user “likes” based on that undifferentiated history.

In the sampled users, the share with at least one history item rated 1–2 stars is 29.2% in Games, 20.4% in Film, 7.2% in TV, 23.4% in Books and 22.8% in Music. This is a concrete source of ambiguity. It does not prove that the LLM currently recommends the disliked item's neighbors or that adding ratings will improve every domain.

Introduce a separate grounded-plus-ratings context. Show stable history IDs, title, the user's known rating and chronological order. Keep low ratings visible as negative evidence. Never add the hidden candidate target rating. Initially keep candidates, collaborative fields, model and eight prompts unchanged so this one addition can be evaluated. The earlier multi-context experiment is not a controlled test of this addition to the final choice architecture.

Also align the prompt with the data: these are review histories, not necessarily immediate browsing sessions. In the sampled histories, 33–53% of adjacent interaction gaps exceed 30 days, depending on domain. Show available intervals between observed history items; do not use the hidden target's future timestamp as a prompt feature. Avoid assuming that chronological neighbors were consumed together or immediately one after the other.

**4. Give the LLM less compressed collaborative evidence**

Current `link=strong` means a candidate is among the five largest positive maximum-cosine links in this candidate pool. It is not an absolute strength or reliability threshold. The code keeps one best history association, bins it, and renders a binary-style `follows` field. Equal similarities can be split across tiers by the item-ID tie-break. A transition observed once and a transition observed many times can receive the same textual treatment.

Test a small evidence card that retains the linked history ID and adds co-interaction support count and cosine value. A separate ablation can add summed evidence over a stated history window and a transition count/denominator. Explain missing observations as unknown. Keep these as input features only: the LLM's outputs still determine the ranking, with no KNN blend, evidence-first ordering or external tie-breaker.

Add fields incrementally. The observed maximum prompt sizes were 2,716 tokens for Qwen 3B, 4,725 for Qwen 7B and 2,429 for Llama 1B in these runs. A larger context window is not the evident bottleneck. Richer evidence needs testing because previous added-score and stronger-instruction experiments did not improve accuracy reliably.

**5. Test an LLM-only second pass over its own shortlist**

The HR@1/HR@5 gap motivates a separate refinement experiment: run the current 20-candidate LLM ranker, select its top five, then ask the LLM to distinguish those five using the same permitted history and evidence. Never force the hidden target into this shortlist. Initially use two opposite presentation orders, which adds two one-token selections to the current eight-call budget. Define how those two score vectors determine the order within the five, while preserving the remaining 15 candidates' order.

This retains the full 20-candidate evaluation. It can improve which shortlisted item comes first, but cannot rescue a target that the first pass placed outside the shortlist. If promising, pairwise comparisons can be a stronger, more expensive control: all ten pairs among five candidates in both orientations add 20 calls, for 28 total. [Pairwise ranking prompting](https://aclanthology.org/2024.findings-naacl.97/) and [setwise ranking](https://arxiv.org/abs/2310.09497) provide primary research precedents in document ranking. Their transfer to this recommendation task remains a hypothesis.

**Experiment order and evidence needed**

| Step | Experiment | Inference budget | Decision basis |
|---|---|---|---|
| 1 | Complete candidate logits versus existing truncated output | Eight calls per session | MRR, HR@1, label coverage; same model/serving configuration where possible |
| 2 | Two strategies × four label/order variants | Eight calls per session | Accuracy and stability versus the existing eight strategies |
| 3 | Grounding plus known history ratings | Eight calls per session | Overall accuracy and the users with disliked history items |
| 4 | Compact numeric evidence | Eight calls per session | Incremental gain beyond the same history/rating context |
| 5 | LLM shortlist refinement | Ten calls initially | HR@1/MRR gain per added latency and token cost |

Start with Games L2/L3 and one contrasting domain such as Film, using their validation users. A 50–100-user smoke run can verify feasibility and output coverage, but is not enough to establish a small accuracy gain. Choose one version and freeze it before a larger fresh evaluation. Keep the 20-candidate pools, model digest, temperature, quantization, batch configuration, calibration policy and paired cohorts fixed for each comparison. Report MRR, HR@1/5, NDCG@10, coverage, latency and paired confidence intervals. Correct the declared comparison family; do not count repeated models/levels for the same users as independent observations.

Repeated inspection of the existing tests makes them development evidence for future design decisions. Use untouched users or a newly frozen chronological holdout for confirmation. The current `build_leave_one_out_training_ratings` removes the final interaction of each user, and validation/test assignment is a hash of user/session ID. It is not a global time cutoff: other users' later events can enter a particular user's collaborative evidence. If claiming prospective next-item performance, construct evidence from a training snapshot available before evaluation and apply the same restriction to every baseline. A corrected split may lower the displayed score; it makes any claimed improvement meaningful.

The highest priority is the probability/label interface, followed by rating-aware grounded context. Retain the current debiased log-score ensemble as the control: the probability and rank alternatives in this audit did not improve average validation MRR. Keep the failed evidence-instruction variants as documented negative results. None of the new inference proposals has a verified accuracy gain yet.

Reproducibility: [audit script](accuracy_audit_2026_10_12.py), [full diagnostics and validation results](accuracy_audit_2026-10-12.json). Run from the repository root with `& .\.venv\Scripts\python.exe .\reviews\accuracy_audit_2026_10_12.py`. Each audited trials file and pool file has a saved SHA-256 hash. Production source, experiment configurations and original result files were not changed by this review.
