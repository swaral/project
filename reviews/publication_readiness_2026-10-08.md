# Publication readiness review: swaral/project

Audit date: 8 October 2026. Repository: [swaral/project](https://github.com/swaral/project). Architecture reviewed: `llm_session_reco_pipeline_with_bge.png`, supplied by the author.

**Verdict: promising empirical research, but revise before submitting to a peer-reviewed conference or journal.** The strongest potential contribution is a careful study of when collaborative grounding increases ranking agreement without delivering corresponding recommendation gains. The current evidence does not establish a novel, superior RWRA algorithm or a solution to semantic drift.

This is a technical review of the accessible implementation, data construction, saved experimental outputs, statistical code, documentation, architecture and relevant literature. It is not a guarantee of acceptance or an exhaustive proof that no similar work exists.

## 1. What was actually verified

- Fetched GitHub `main`: `65a8afa233c4aeb83a9cf47bce75d0f120ffc463`. The initial local implementation was `4bcc600`; a concurrent operation created merge commit `4b2b7e75ae427a360884aff755516dbd69f55b14` during this review. There were no changes between those local commits in the reviewed source, scripts, tests, Kaggle runner or experiment specification. The remote still pointed to `65a8afa` at the final remote check.
- Ran the local suite: **183 tests passed**. Extracted the safe code paths from the remote commit and ran its suite separately: **175 tests passed**. These are software checks, not validation of scientific claims.
- Recomputed the principal title-only/grounded RWRA MRR, debiased MRR and raw-score agreement means in all **18 Experiment 3 cells** from saved scores. They matched their comparison reports exactly. Separately rebuilt the item-KNN ranker from the local training data and reproduced all 18 corresponding item-KNN MRR values exactly.
- Checked paired histories, target IDs, candidate pools and per-prompt presentation orders: **zero mismatches** in the checks performed. Experiment 3's matched comparison is substantially better controlled than the earlier context experiment.
- Inspected **8,000 grounded trial rows**, containing eight requested members per row: 4,700 rows for 3B and 3,300 for 7B. Rows across levels and models reuse users; this is not 8,000 independent participants.
- Measured history durations and future-training-event exposure on all eligible cleaned examples in the five local domains. This is a local-data diagnostic, not an estimate from a tiny sample.
- Read the paired test, bootstrap, Holm adjustment and aggregation implementations, and checked the saved significance families. I did not rerun LLM inference or every historical experiment. Recomputed means use the project's tested metric utilities; this is not an independently reimplemented metric library. The saved RWRA vectors were evaluated, rather than rebuilding every weight for all trials.

Machine-readable audit results are alongside this report. Diagnostic scripts use the existing local data and result files and require the project's Python environment.

## 2. What the project does, in simple English

For each eligible Amazon user, you hide their final positively rated item. Their earlier reviews become the history. You put the hidden item into a list with 19 other items and ask Qwen to score that list.

You change the instructions, the information shown about each item, or both. Then you compare the resulting rankings and combine the scores in several ways. Grounding supplies collaborative evidence calculated from other users' review histories, such as which earlier item is associated with a candidate.

Example: a user reviewed three adventure games. The candidate list contains the game they reviewed next and 19 alternatives. One prompt asks for the closest match; another asks what they would enjoy; another asks for the most natural next choice. The grounded version also says that a candidate has a strong association with a game in their history. The experiment asks whether those extra hints make the prompts agree more and whether the hidden next item moves upward.

**Agreement and correctness are separate.** All eight prompts could consistently put the wrong game first. Conversely, a useful ensemble can benefit from members that disagree.

The current task is best described as **offline next-item ranking from user review histories, with a positive held-out target and sampled candidate sets**. It is not demonstrated online recommendation, full-catalog retrieval, or short-session purchase prediction.

## 3. Architecture review

Your figure captures the broad flow and usefully marks BGE as planned. It needs the following corrections before it becomes a publication figure.

| Figure element | Assessment and required correction |
|---|---|
| Amazon data: Games, Film, TV, Books, Music | Correct as the overall project inventory. Add an experiment coverage table: these domains were not all run in every experiment/model/level. Film and TV are heuristic subsets of one source category, not wholly independent data collections. |
| Sort by time, clean targets | Correct locally within each user. Say: final review, rating at least 4, strictly later timestamp, unseen in that user's prefix, minimum prefix length. Do not imply a global chronological train/test split. |
| History and hidden target; 30/70 split | Validation/test assignment is a deterministic hash of the user-history ID. Explicitly distinguish this from the interaction data used to fit collaborative statistics. |
| Build 20 candidates | Correct for L1–L4: the evaluation target is inserted with 19 sampled negatives. Label this **target-containing sampled ranking**. It does not measure whether a production retriever finds the target. |
| L1 random | Uniform negatives are a useful condition, but “easy” is an expectation to measure, not a theorem. |
| L2 popularity | Matching uses a neighborhood in popularity order with tie handling. “Similar training popularity” is more accurate than “same popularity.” Report shortcut-baseline performance. |
| L3 attribute | Games use platform; other domains use genre/attribute overlap. It is not uniformly “same genre.” Report fallback to the popularity pool. |
| L4 recency | It matches popularity and first observed **training-interaction time**, with attribute constraints. This is not release-date matching. It excludes some unmatched cases, so report coverage and do not imply all four levels use identical users. |
| Shuffle per session and prompt | Implemented. Also a source of confounding: changing prompt IDs changes candidate order. Exp2b changes order with context ID too. |
| Qwen above the experiment branches | Move the experiment configuration boxes before inference: prompts/context are inputs to the model. Specify Qwen2.5-Instruct, actual model digest/quantization and decoding settings in the caption or methods. |
| Exp1: 8 prompts | Correct for the recent experiment. These are eight **strategy** prompts, not eight equivalent wording variants. Older four-prompt runs are a different protocol. |
| Exp2b: 5 contexts | Correct: content, crowd, personal, subgenre, format/price. Multiple fields and context instructions change together. “Only one field changes” would be inaccurate. |
| Exp3: grounding/co-purchase | Change “co-purchase” to **co-interaction/co-review and transition evidence**. Show a separate training-statistics branch feeding this experiment. Hold presentation order matched between its title and grounded versions. |
| RWRA: tau-b weights | Misleading for the current implementation. Weights use agreement after score ties have been broken by pool position. The separately reported agreement metric uses tie-aware tau-b on raw scores. Also, the final combination is a weighted average of raw scores, rather than a rank-fusion formula. |
| Best single; debiased mean | Show validation selection/calibration before test evaluation. “Remove slot bias” should become “estimate and subtract average slot effects”; complete bias removal is not established. |
| Baselines | Include the actual broader family: random, popularity and inverse popularity, recency, genre/title overlap, transitions, item-KNN, and validation-tuned non-LLM/hybrid combinations where applicable. |
| BGE | Keep explicitly planned. I found no implemented BGE ranker or completed BGE results in the reviewed code. A dashed box is not an evaluated contribution. |
| Statistics and drift | Name the measured quantity **ranking agreement/sensitivity**. Separate it from accuracy. Kendall agreement does not establish semantic fidelity or temporal concept drift. |
| Results: addenda v18–21, v22 next | Replace development notes with “effect sizes, confidence intervals, coverage and reproducibility artifacts.” Publication figures should describe the scientific procedure. |

A conceptual diagram for the current implementation, with its limitations made explicit:

```mermaid
flowchart TD
    A[Amazon reviews and item metadata] --> B[Clean and order each user's review history]
    B --> C[Remove final review per user to form interaction training data]
    B --> D[Eligible histories and positive held-out targets]
    C --> E[Fit popularity, item co-occurrence and transitions]
    D --> F[Hash split: validation and test histories]
    F --> G[Target plus 19 negatives: L1-L4 conditions]
    E --> G
    G --> H[Configure strategy, item context and presentation order]
    E --> I[Collaborative evidence for grounded prompts]
    I --> H
    H --> J[Qwen2.5-Instruct 3B or 7B inference]
    J --> K[Strict JSON parsing and map scores to item IDs]
    K --> L[Validation: choose single prompt and fit slot effects]
    L --> M[Fixed test evaluation of single and ensemble methods]
    K --> M
    E --> N[Non-LLM reference rankers]
    N --> M
    G -. planned .-> O[BGE text baseline]
    O -.-> M
    M --> P[Accuracy, raw-score agreement, coverage and paired statistics]
```

This diagram documents the current leave-one-out protocol. A revised temporal experiment must replace its training branch with data available before the evaluation cutoff and constrain candidate availability accordingly.

The recent completed experimental coverage is narrower than the overall diagram:

| Experiment | Models | Domains | Candidate conditions |
|---|---|---|---|
| Exp1, recent strategy runs | 3B and 7B | Games, Film, TV | L1–L3 |
| Exp2b, five semantic contexts | 3B | Games, Film, TV, Books, Music | L1–L4 |
| Exp3, matched collaborative grounding | 3B and 7B | Games, Film, TV | L1–L3 |
| BGE comparison | Planned | Not yet established | Not yet evaluated |

This table summarizes the current paper-relevant experiments, not every older pilot. Exp2b's exploratory title-only comparisons have a smaller common coverage than its full five-domain context results. Do not present the complete figure as a fully crossed five-domain × two-model × four-level experiment.

Metadata availability also affects the interpretation of Exp2b. In the current catalog, subgenre is nonempty for about 33.5% of Games, 6.2% of Film, 2.1% of TV, 99.3% of Books and 81.4% of Music items. A weak Film/TV subgenre result cannot distinguish unhelpful semantics from mostly missing information. These are catalog coverage rates; report the corresponding evaluated-candidate rates as well. Format can be nearly constant within a domain, and price/metadata snapshots are not necessarily historical values at the target time.

## 4. What the results support

Each cell below is one model × domain × candidate condition. The paired n includes only test histories with complete title and grounded member sets. MRR is mean reciprocal rank; larger is better. It is not a percentage accuracy. L1=random, L2=popularity-matched, L3=attribute-matched.

| Model | Domain | Pool | Paired n | Agreement title → grounded | RWRA title | RWRA grounded | Naive grounded | Debiased grounded | Item-KNN |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3B | Games | L1 | 191 | 0.010 → 0.115 | 0.315 | 0.441 | 0.441 | 0.461 | 0.582 |
| 3B | Games | L2 | 323 | 0.007 → 0.088 | 0.244 | 0.347 | 0.341 | 0.368 | 0.463 |
| 3B | Games | L3 | 190 | 0.007 → 0.082 | 0.257 | 0.296 | 0.288 | 0.292 | 0.380 |
| 3B | Film | L1 | 423 | 0.004 → 0.098 | 0.220 | 0.321 | 0.315 | 0.317 | 0.406 |
| 3B | Film | L2 | 423 | 0.006 → 0.088 | 0.231 | 0.301 | 0.300 | 0.303 | 0.394 |
| 3B | Film | L3 | 420 | 0.003 → 0.089 | 0.228 | 0.299 | 0.296 | 0.302 | 0.365 |
| 3B | TV | L1 | 411 | 0.011 → 0.107 | 0.288 | 0.429 | 0.428 | 0.451 | 0.604 |
| 3B | TV | L2 | 411 | 0.011 → 0.100 | 0.308 | 0.422 | 0.418 | 0.428 | 0.592 |
| 3B | TV | L3 | 410 | 0.010 → 0.100 | 0.288 | 0.400 | 0.399 | 0.409 | 0.571 |
| 7B | Games | L1 | 191 | 0.085 → 0.201 | 0.402 | 0.508 | 0.500 | 0.500 | 0.582 |
| 7B | Games | L2 | 326 | 0.095 → 0.217 | 0.335 | 0.366 | 0.366 | 0.393 | 0.462 |
| 7B | Games | L3 | 191 | 0.109 → 0.231 | 0.261 | 0.273 | 0.275 | 0.306 | 0.384 |
| 7B | Film | L1 | 217 | 0.104 → 0.234 | 0.351 | 0.384 | 0.384 | 0.395 | 0.444 |
| 7B | Film | L2 | 358 | 0.097 → 0.230 | 0.313 | 0.355 | 0.351 | 0.354 | 0.407 |
| 7B | Film | L3 | 217 | 0.101 → 0.232 | 0.347 | 0.346 | 0.348 | 0.337 | 0.390 |
| 7B | TV | L1 | 214 | 0.101 → 0.208 | 0.472 | 0.450 | 0.449 | 0.454 | 0.589 |
| 7B | TV | L2 | 343 | 0.106 → 0.214 | 0.466 | 0.446 | 0.445 | 0.462 | 0.573 |
| 7B | TV | L3 | 214 | 0.117 → 0.211 | 0.413 | 0.432 | 0.433 | 0.436 | 0.549 |

Under the saved within-cell statistical families:

| Finding | 3B | 7B |
|---|---:|---:|
| Grounding increases raw-score ranking agreement significantly | 9/9 | 9/9 |
| Grounded RWRA beats title-only RWRA significantly | 8/9 | 2/9 |
| Item-KNN has higher MRR than grounded RWRA | 9/9 | 9/9 |
| Item-KNN advantage over grounded RWRA is significant | 9/9 | 8/9 |
| Grounded RWRA beats grounded naive mean significantly in its saved RWRA family | 0/9 | 0/9 |

These counts describe the existing protocol. They are not independent replications across 18 datasets, and they do not establish study-wide familywise error control.

The strongest defensible statement is:

> In these sampled-ranking experiments, collaborative context increased agreement among Qwen strategy/order variants, but accuracy gains were much less consistent for 7B than for 3B. The grounded ensemble remained below item-KNN, and agreement weighting did not demonstrate a significant advantage over equal weighting in the grounded runs.

This can motivate a useful diagnostic paper. It does not support “grounding solves semantic drift,” “RWRA is better than averaging,” or “our system outperforms traditional recommenders.” Lack of statistical significance is not proof that two methods are equivalent.

Some 7B grounded comparisons illustrate the distinction:

- Games L1: agreement 0.085→0.201; RWRA MRR 0.402→0.508; item-KNN 0.582. A clear gain over the ungrounded LLM, but still below this conventional baseline.
- Film L3: agreement 0.101→0.232; RWRA MRR 0.347→0.346. Greater consistency without an accuracy gain.
- TV L1: agreement 0.101→0.208; RWRA MRR 0.472→0.450. The numerical accuracy decrease is not, by itself, evidence of a significant harmful effect.

The saved hybrid tests contain positive 7B Film L1 and L3 results. As an **additional exploratory sensitivity analysis**, applying Holm correction across the nine 7B hybrid cells yields adjusted p≈0.054 and p≈0.106 respectively; neither is below 0.05. This does not retroactively replace the stated within-cell family, but it prevents describing those isolated findings as a broad established hybrid advantage.

Do not directly infer a causal model-size effect from the full 3B/7B tables: Film/TV cohort sizes differ. Use identical common test histories, then estimate the paired difference in grounding effects, with uncertainty.

## 5. Submission-blocking scientific issues

### A. Prompt and candidate-order effects are mixed

`scripts/run_ensemble.py:134` seeds presentation order with session ID, prompt ID and context ID. Thus a different prompt generally receives a different permutation. Two rankings can disagree because of strategy, position bias, or their interaction.

Example: one prompt gets `[A,B,C]`, another gets `[C,A,B]`. A model that simply likes the first position will disagree even if it completely ignores the changed wording.

Exp2b has the analogous context/order confound. Furthermore, “enjoy,” “closest match,” and “next in a series” are different objectives. Differences among them cannot automatically be called semantic drift under meaning-preserving rephrasing.

**Required control:** on the same histories and candidates, compare eight strategies with the same order, one fixed prompt across eight orders, and the combined design. Use matched orders for context ablations. Report an equal-inference-budget one-prompt/eight-shuffles ensemble. Exp3 already successfully matches each prompt's order between its two context conditions; preserve that design.

### B. Removing each user's target does not prevent future information

`src/llm_session_reco/session_dataset.py:48` removes each user's final event. It does not restrict the remaining events from other users to times before an evaluated user's target. Those later events can affect popularity, cosine links, transitions, crowd features and candidate construction.

Measurements on **all eligible local examples**, not only the LLM sample:

| Domain | Eligible histories | Median history duration, days | Median future training share | L2 later-observed negatives |
|---|---:|---:|---:|---:|
| Games | 74,017 | 967 | 23.1% | 20.3% |
| Film | 11,410 | 824 | 23.9% | 14.5% |
| TV | 2,879 | 721 | 27.0% | 15.3% |
| Books | 20,471 | 1,492 | 21.0% | 20.6% |
| Music | 19,744 | 945 | 22.7% | 17.4% |

“Future training share” is the median, across target histories, of the fraction of retained training reviews timestamped after that target. “Later-observed negatives” counts L2 negatives whose first retained training observation occurs after the target. This is evidence of non-chronological exposure; it does not prove that those products did not exist earlier.

The current results may be reported as a static, temporally transductive leave-one-out benchmark. They cannot establish performance using only information available at recommendation time. The issue is especially consequential when interpreting collaborative grounding.

**Required for temporal/deployment claims:** establish a global cutoff, or rolling cutoffs; fit all interaction-derived statistics from the past; make candidate eligibility time-aware; and evaluate later targets. Rebuild the affected pools and collaborative context. Fixing only the final evaluation script cannot repair already generated context.

This concern is established in [A Critical Study on Data Leakage in Recommender System Offline Evaluation](https://dl.acm.org/doi/10.1145/3569930) and [Time to Split](https://dl.acm.org/doi/10.1145/3705328.3748164).

### C. RWRA's tie handling is inconsistent with its description

`ensemble.py:212` breaks score ties by the common pool order before `compute_reliability_weights` measures agreement. `stability.py:15` calls Kendall correlation on strict permutations. Calling SciPy's tau-b routine does not restore the score ties already discarded. In contrast, `compare_grounding.py:67` calculates agreement on raw, aligned scores and preserves ties.

This is practically relevant: approximately **99.3–99.9% of 3B** and **92.7–95.7% of 7B** grounded valid member responses contain at least one score tie in the audited cells.

A concrete reproduction using the current code:

| Member | Scores for A, B, C |
|---|---|
| 1 | 50, 50, 50 |
| 2 | 90, 80, 70 |
| 3 | 70, 80, 90 |

With pool storage order `[A,B,C]`, weights are `(0.5,0.5,0)`. Merely storing the same scored items as `[A,C,B]` changes them to `(0.5,0.333,0.167)`. No model answer or item relevance changed. The all-tied member even receives the largest weight. This demonstrates dependence on an arbitrary representation choice; it does not quantify its effect on the main results.

**Required:** compute reliability on aligned raw score vectors with an explicit policy for undefined/all-constant agreement, or justify a different tie-preserving rank method. Recompute fusion and compare it with naive averaging. Rename the current operation accurately as agreement-weighted score aggregation. Keep the original results for auditability.

### D. A fair grounding baseline is missing

The collaborative fields in `context_features.py:238` use maximum cosine similarity over up to 50 history items, convert candidate-relative ranks into strong/medium/weak buckets, identify an associated history title, and add a transition hint from the last five items.

The item-KNN baseline in `benchmark.py:544` sums cosine similarities over the last 20 history items. It is a strong relevant comparator, but it is not the exact ranking rule that generated the context.

Add an **exact evidence-only baseline**: the same maximum cosine, same history window, same candidate buckets, and separately the same transition evidence. Add a validation-tuned combination. Then compare the LLM against the information it actually receives. Randomized/placebo evidence, titles removed, and numeric versus verbal evidence are useful controls.

Without these controls, “the LLM copies the source,” “it cannot reason,” or “capacity is not the bottleneck” are hypotheses rather than demonstrated mechanisms. Frozen LLM inference also does not mean the entire system is free of data fitting: its collaborative features are learned from interaction counts.

### E. The problem and novelty claims need narrowing

Your histories span hundreds or thousands of days. The timestamps describe reviews. Calling them verified purchases or short browsing sessions overstates the data.

Twenty candidates including the target constitute a sampled-ranking task. Candidate-aware matching uses the hidden target offline and is not a production retrieval algorithm. Report this clearly; include a separate full-catalog/retrieval experiment if making end-to-end claims. Sampled metrics can change model comparisons; see [Widespread Flaws in Offline Evaluation of Recommender Systems](https://dl.acm.org/doi/10.1145/3604915.3608839).

Only two sizes from one model family are included. Broader “LLMs” claims need another model family or explicit restriction to Qwen2.5. Active 5-core users and positive final ratings also limit cold-start and general-population claims.

## 6. Statistical interpretation and documentation

The project has good foundations: paired history-level comparisons, bootstrap effect intervals, sign-flip tests, within-family Holm correction, validation-selected prompts and validation-fitted calibration. The strict parser and tie-aware ranking metrics are valuable safeguards.

Before submission:

1. State each hypothesis, primary metric and correction family before the new confirmatory run. The current per-cell families do not automatically correct a headline selected across models, domains, levels, metrics and methods.
2. Treat the evolving addenda as a transparent development history. A git design note added after earlier related results is not evidence that the whole study was blindly preregistered. Describe 7B as a planned follow-up informed by earlier work where applicable.
3. Retain all outcomes, including failures and negative results. Complete paired subsets are appropriate for comparisons, but report denominators and an operational failure policy too.
4. Treat resampling uncertainty as conditional on the fixed sample, negative pools, prompts and model. It does not account for all candidate-sampling or run-to-run variability. Repeat candidate seeds or justify the remaining limitation.
5. Do not concatenate repeated histories across L1–L3 or model sizes as independent users. Any pooled analysis needs appropriate clustering or a hierarchical model. Film/TV may also share original users.
6. Run the new central claim on untouched future data/users/time windows after freezing the protocol. Repeated test-informed redesign makes the historical results exploratory evidence.
7. Compare 3B and 7B on their common paired subset before saying their differences result from scale.
8. Report effect sizes, confidence intervals, latency and inference count. Eight prompts beating one prompt is not sufficient evidence of a better use of compute.

The v21 statement that the item-KNN gap is smaller for 7B in all Games/Film cells is not supported by its own full-cohort table: Games L3 has a larger gap (about 0.111 versus 0.084). These cohorts also differ slightly. The “ten times more agreement” phrase divides values near zero and should be replaced with absolute tau differences. The explanation that greater agreement *causes* reduced ensemble benefit needs an explicit diversity/accuracy analysis.

## 7. Implementation and reproducibility review

| Component | Assessment |
|---|---|
| Dataset preparation | Good target filtering, deterministic construction and reported domain subsets. Needs temporal protocol and careful language about reviews, sessions and Film/TV classification. |
| Candidate construction | Useful ladder and shortcut diagnostics. Requires fallback/coverage reporting, availability controls and separation from retrieval claims. |
| Prompt rendering | Explicit strategy/context sets and structured output contract. Different strategy goals must be acknowledged; full rendered messages should be logged. |
| Parser and evaluation | Strict finite 0–100 scores and candidate mapping are good. Main evaluation respects ties. Do not substitute older deterministic target-rank summaries for the current tie-aware metrics. |
| Fusion | Clear naive and weighted comparators; label-free agreement weights are easy to reproduce. Tie handling and lack of demonstrated grounded RWRA advantage need correction. |
| Slot calibration | Fits validation-only slot priors; avoids fitting from test labels. “Debiased” is a method name, not proof that every position effect is removed. Keep z-score-only ablation. |
| Grounded pairing | Actual title/grounded rows passed history, target, candidate and order checks. The comparison script itself checks fewer invariants; make it reject mismatched prefix/model/config/order rather than only count some mismatches. |
| Resume handling | Repairs partial JSONL tails and checks model names. It should also verify model digest, prompt/context configuration, candidate IDs and data/code fingerprints to prevent mixed-condition resumes. |
| Runtime reproducibility | Manifests include useful model/code digests, time, hardware and context settings. Pinned Ollama installation can fall back to latest, and digest mismatch can merely warn. Use a fail-closed experiment configuration or explicitly record a changed protocol. |
| 7B manifest | It records the actual 7B digest, but `expected_digest` remains the 3B value. This is a manifest-validation problem, not proof that a wrong model ran. |
| Truncation | Post-inference prompt-token counts are useful but do not prove the server never truncated input. Check tokenized full prompt plus reserved output budget before inference and record the full messages. |
| Test suite | 183 local/175 remote tests passed. Add focused regression tests for scientific invariants when fixing those issues. Passing tests cannot detect an invalid causal design unless the design is explicitly tested. |
| Distribution | No publication-quality README, complete environment lock or license was present in the reviewed snapshot. Add exact commands, data URLs/checksums, versions, model quantization, result provenance and an appropriate code license. |
| Manuscript | `project_report.tex` is an older institutional report, with MovieLens/Games, four wording variants, expected outcomes and early pilot status. It does not describe the current Amazon multi-domain experiments. It needs a new paper structure and current evidence. |

The repository changed while this review was running. Another operation merged the remote and staged several previously untracked result files and a credential-file deletion; those changes were not made by this audit. At the remote check, GitHub still lacked the latest local Experiment 3 implementation/results. A reviewer cloning that remote commit cannot reproduce the local v21 story.

**Credential issue:** the remote/history includes a tracked Kaggle credential file. A staged deletion and ignore rule do not remove historical exposure. Revoke/rotate the credential and clean the public artifact/history before release. No credential contents are reproduced in this review, and no credentials were used to run Kaggle jobs.

## 8. Relationship to earlier papers

The literature search covered prompt/order robustness, collaborative grounding, aggregation, evaluation validity and venue criteria. The sources below are primary manuscripts, publisher pages or official venue pages. This is a focused novelty assessment rather than a systematic literature review.

| Prior work | Overlap | What your paper must distinguish |
|---|---|---|
| [A Reproducibility Analysis of PO4ISR / PO4ISR++](https://arxiv.org/abs/2605.18780) | Reproducibility, structured item/index output, context/domain fragility, prompt fusion. | Your implementation does not reproduce its whole optimization/fusion algorithm. Cite it as motivation and distinguish ranking disagreement from its semantic-drift framing. |
| [Llama4Rec](https://arxiv.org/abs/2401.13870) | Collaborative prompt augmentation and aggregation of conventional/LLM predictions. | Your history-length blend is an adaptation. Your Kendall-consensus RWRA is not simply the algorithm from this paper. Do not label it an exact reproduction. |
| [Large Language Models are Zero-Shot Rankers for Recommender Systems](https://arxiv.org/abs/2305.08845) | Candidate ranking, prompt design, position/popularity issues and repeated shuffled inference. | Prompt sensitivity and multi-call ranking are established ideas. Include a competitive order-ensemble control. |
| [Revisiting Prompt Engineering: A Comprehensive Evaluation for LLM-based Personalized Recommendation](https://dl.acm.org/doi/10.1145/3705328.3748159) | Broad study of prompt strategies, models and datasets. | “We compare different prompts” alone is insufficient novelty. Your question must be narrower and more diagnostic. |
| [Evaluating Position Bias in Large Language Model Recommendations](https://arxiv.org/abs/2508.02020) | Recommendation order sensitivity and ranking-agreement measurement. | Separate instruction/context effects from order effects and compare appropriate mitigations. |
| [Adaptive Repetition for Mitigating Position Bias in LLM-Based Ranking](https://arxiv.org/abs/2507.17788) | Repeated ranking, stability and inference cost. | Explain the incremental value of agreement weighting at a fixed compute budget. |
| [Do LLMs Understand Collaborative Signals? Diagnosis and Repair](https://arxiv.org/abs/2505.20730) | Collaborative evidence in prompts and diagnosis of its use. | A direct close comparison for grounding; investigate when evidence improves correctness versus only consistency. |
| [CoLLM](https://arxiv.org/abs/2310.19488) | Integrates collaborative information with language models. | Distinguish your frozen textual hints from learned collaborative embedding integration. |
| [BIGRec](https://arxiv.org/abs/2308.08434) | Grounding in recommendation. | Define grounding precisely: catalog/item-space grounding and your co-interaction evidence are different mechanisms. |

Combining existing techniques can support a paper when the design and findings answer a worthwhile new question. It does not automatically establish algorithmic novelty.

## 9. A realistic paper and submission path

A defensible working title is:

**Does Collaborative Grounding Improve Accuracy or Only Agreement? A Controlled Study of Small LLM Recommenders**

Use this as a research question, not a promised conclusion. A narrower alternative for the current data is **Ranking Stability under Strategy, Context and Candidate-Order Changes in Qwen Recommenders**.

Potential contributions after the necessary fixes:

- A reproducible decomposition of strategy, context and order sensitivity.
- A controlled test of collaborative grounding against its exact evidence source.
- Evidence about when agreement predicts accuracy, and when it does not, across model sizes and candidate conditions.
- Transparent negative results on agreement weighting and hybrid gains, with cost-aware baselines.

**Venue judgment:** a focused recommender/LLM evaluation workshop or short empirical paper is the most realistic initial target after correcting the design and reporting. A full RecSys/SIGIR-style research paper would need a much stronger controlled contribution than the current implementation demonstrates. This is an assessment of the artifact, not an acceptance probability.

The [official RecSys 2026 call](https://recsys.acm.org/recsys26/call/) explicitly recognizes experimental, methodological and reproducibility contributions. That supports the kind of paper proposed here; it does not mean the current work meets the bar. The 2026 meeting has already passed as of this review, so choose an actually open future call.

For journals, [ACM Transactions on Recommender Systems](https://dl.acm.org/journal/tors) is topically relevant; its [inaugural editorial](https://dl.acm.org/doi/10.1145/3569454) explicitly includes reproducibility studies. [IEEE Access's author criteria](https://ieeeaccess.ieee.org/authors/preparing-your-article/) require technical soundness, adequate experimentation and supported conclusions. Neither is an automatic or easier route around the issues above. A journal version should have a coherent, sufficiently complete contribution, not merely more pages or domains.

Recommended sequence:

1. **Freeze and describe the evidence already collected.** Preserve all original outputs, correct terminology and the architecture, distinguish exploratory history from confirmatory tests, and complete the artifact/security cleanup.
2. **Fix the parts that can be addressed without GPU inference.** Tie-preserving RWRA, exact grounding-source baselines, same-cohort model comparisons, statistical-family sensitivity, coverage/failure/cost summaries and a reproducible release.
3. **Run a small, genuinely controlled pilot.** Temporal data cutoff; prompt/order factorial controls; matched context comparisons; same 3B/7B users; naive and equal-budget shuffle ensembles. Check whether the central claim survives before scaling.
4. **Freeze the confirmatory protocol and run it once on untouched data.** Choose a practical primary question and metric rather than adding every possible condition.
5. **Write the paper around the supported finding.** Include a results table, accuracy-versus-agreement analysis, cost comparison, ablations, limitations and artifact instructions. Add another model family if making family-independent claims.

BGE would improve the text-baseline coverage, but it is not the first priority: it does not resolve temporal exposure, prompt/order confounding, RWRA tie handling or the exact collaborative-source comparison.

**Recommendation:** keep pursuing publication, but do not submit the current diagram and historical report as a finished research paper. The work has real experimental substance; its best opportunity is a careful, transparent empirical contribution with narrower claims and stronger controls.
