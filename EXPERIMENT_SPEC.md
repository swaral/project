# LLM-Based Session Recommendation — Experiment Contract

This document is the contract for the first experiment. No implementation or
dataset preprocessing should begin until the decisions below are confirmed.

## Research question

How sensitive is an LLM-based session recommender to changes in prompt wording
and semantic context when the session, candidate set, model, and decoding
configuration are held constant?

## Unit of evaluation

One trial consists of:

1. A chronological session prefix.
2. One held-out next item as the target.
3. A fixed candidate pool containing the target.
4. One prompt condition.
5. One LLM response parsed into a ranked list.

## Initial scope

| Decision | Initial value | Status |
|---|---|---|
| Dataset | MovieLens-1M | Confirmed |
| Task | Next-item session recommendation | Confirmed |
| Candidate-pool size | 20 items | Confirmed and generated |
| Baseline prompt | Minimal, neutral candidate-scoring recommendation prompt (`baseline_scores_v1`) | Defined |
| Sensitivity factors | Wording and semantic-context perturbations | Wording variants defined; semantic context next |
| Metrics | HR@1, HR@5, HR@10, NDCG@5, NDCG@10 | Defined and implemented |
| Evaluation split | Chronological train/validation/test split | To confirm |

## Frozen baseline configuration

The first local baseline is frozen as follows:

- Ollama version: `0.32.15`.
- Model tag: `qwen2.5:3b-instruct`.
- Ollama model ID observed on 2026-08-21: `357c53fb659c`.
- Endpoint: `http://localhost:11434/v1`.
- Temperature: `0`.
- Top-p: `1`.
- Maximum output tokens: `256`.
- JSON mode: enabled.
- Request timeout: `600` seconds.
- Prompt variant: `baseline_scores_v1`.
- Trial schema: `step4_scores_v1`.

The model sees movie titles and numbered candidate positions. It does not need
to reproduce MovieLens item IDs. The model returns exactly one numeric relevance
score for each candidate position. The parser sorts scores in descending order,
breaks ties by ascending candidate position, maps positions back to the recorded
candidate item IDs, and never silently repairs failures.

## Candidate-pool policy

- Candidate popularity is calculated from training interactions only.
- Each pool contains exactly 20 unique items: the target plus 19 negatives.
- Negative items cannot already occur in the session prefix.
- Popularity ties are broken by ascending item ID.
- Target positions are balanced deterministically across positions 0 through 19.

## Variables

### Held constant in every comparison

- User/session examples.
- Target item and candidate pool.
- Item identifiers and item metadata.
- LLM name and exact version.
- System and user message structure, except for the tested factor.
- Temperature, top-p, maximum output tokens, and response format.
- Candidate-score output encoding and strict parser rules.
- Prompt order and evaluation code.

### Changed one factor at a time

- Prompt wording, or
- Semantic context supplied to the model.

Each variant must have a stable identifier, such as `baseline_v1` or
`wording_v2`, and its full prompt must be saved with the trial output.

### Step 6 wording conditions

The first sensitivity comparison changes only the three-line scoring
instruction in the user message. The history, candidate titles and order,
JSON rules, model, decoding settings, parser, and trial data remain fixed.

- `baseline_scores_v1`: neutral next-interaction scoring instruction.
- `wording_direct_v1`: direct next-item scoring instruction.
- `wording_preference_v1`: candidate-to-preference matching instruction.
- `wording_detailed_v1`: careful history-to-candidate comparison instruction.

The implementation rejects unknown variant IDs so an accidental prompt change
cannot be recorded as a controlled condition.

### Step 8 semantic-context conditions

The second sensitivity comparison keeps the baseline scoring instruction fixed
and changes only how movie information is presented to the model. The same
session prefixes, candidate pools, model, decoding settings, output schema,
parser, and evaluator are reused for every condition.

- `context_title_v1`: movie titles only.
- `context_genre_v1`: movie titles plus MovieLens genres.
- `context_rich_v1`: movie titles, MovieLens genres, and release year extracted
  from the title metadata.

The context condition is stored separately from the wording condition in every
trial record. This makes it possible to compare wording effects and context
effects without treating them as the same experimental factor.

## Required record for every trial

- Dataset and split identifiers.
- Session prefix and target item.
- Candidate list in presented order.
- Candidate-position scores, ranked candidate positions, and the corresponding
  mapped item IDs.
- Prompt-variant identifier and complete rendered prompt.
- Model identifier and decoding parameters.
- Raw model response.
- Parsed ranked list.
- Parsing success/error.
- HR/NDCG results and timestamp.

## First acceptance checks

- [ ] The target item is present in every candidate pool.
- [ ] The target item is not exposed as the labeled target or in the session
      prefix; it appears only as an unlabeled member of the candidate pool.
- [ ] Candidate order is recorded and can be reproduced.
- [ ] Valid model output contains exactly one finite score in the range 0..100
      for every candidate position.
- [ ] Every prompt variant changes only its intended factor.
- [ ] A malformed or incomplete model response is retained and marked as a
      parsing failure rather than silently discarded.

## Decisions to confirm before Step 2

1. Use MovieLens-1M as the first dataset. **Confirmed.**
2. Use a 20-item candidate pool. **Confirmed; construction is next.**
3. Evaluate next-item recommendation with chronological splitting. **Initial working choice.**
4. Start with one fixed LLM and deterministic decoding where available. **Confirmed: Ollama `0.32.15`, `qwen2.5:3b-instruct`, temperature `0`, top-p `1`, maximum output tokens `256`.**

## Addendum v2: Reliability-Weighted Ensembling and Cross-Domain Extension

The wording/context sensitivity pilot above (Steps 1-8) diagnosed the problem
but did not propose or validate a fix, and stayed within a single domain.
This addendum extends the contract to a mitigation method, a second domain,
and a statistical evaluation protocol, directly addressing that gap.

### Research question

Does reliability-weighted self-consistency ensembling recover PO4ISR++-style
robustness on a small local LLM (Qwen2.5-3B), across two domains, without an
expensive frontier-model-driven fusion step?

### Related work and honest positioning

Self-consistency prompting (sampling multiple reasoning traces and
aggregating by vote), prompt ensembling (e.g. PREFER: Prompt Ensemble
Learning via Feedback-Reflect-Refine), and confidence/accuracy-weighted
ensemble combination for recommenders are established techniques. This
project does not claim to invent ensembling or weighted aggregation. The
contribution is applying and evaluating these techniques in a combination
that has not been tested elsewhere: (a) on a resource-constrained local
open-weight model rather than a frontier API model, (b) against PO4ISR-style
semantic-drift diagnosis specifically, (c) with a per-session (not only
aggregate) drift score, and (d) across two domains with no domain-specific
tuning or fusion step. The write-up must cite the self-consistency and
prompt-ensemble literature explicitly rather than presenting Reliability-
Weighted Rank Aggregation (RWRA) as a wholly new algorithm.

### Mitigation method: Reliability-Weighted Rank Aggregation (RWRA)

Implemented in `src/llm_session_reco/ensemble.py`.

1. **Ensemble members**: for each session, render and score candidates under
   `k` prompt/context variant combinations (the "ensemble"). Default
   configuration (`scripts/run_ensemble.py`'s `DEFAULT_MEMBERS`): the 4
   existing wording variants at `context_title_v1` (`k=4`). A `k=12`
   wording x context ensemble is a planned follow-up ablation, not the
   default, to keep the first full run tractable on local CPU inference.
2. **Naive-mean aggregation** (self-consistency baseline): the elementwise
   mean of each member's per-candidate-position score
   (`aggregate_naive_mean`).
3. **Reliability weights**: for each member, the mean Kendall's tau between
   its ranking and every other member's ranking for that session, shifted
   from `[-1, 1]` to `[0, 2]` and normalized to sum to 1
   (`compute_reliability_weights`). A member whose ranking disagrees with
   the rest of the ensemble for this specific session is downweighted,
   without requiring any labeled calibration data.
4. **RWRA aggregation**: the weighted combination of member scores using
   the reliability weights (`aggregate_reliability_weighted`).
5. **Failure handling**: members that fail to parse are excluded, never
   silently repaired (same principle as the Step 4 parser). If fewer than
   `min_valid_members` (default 2) members parse successfully, both
   aggregations are recorded as a structured failure for that session.

### Drift score

Per-session ensemble disagreement, computed once per trial
(`stability.pairwise_agreement`): mean pairwise Kendall's tau and mean
pairwise Jaccard@5/@10 across all valid ensemble members' rankings. This
operationalizes "semantic drift" as a per-instance, inspectable value, rather
than only inferring it from an aggregate performance drop as the reference
paper does.

### Second domain: Amazon Video Games (2023)

Source: McAuley-Lab `Amazon-Reviews-2023` on Hugging Face
(`benchmark/5core/rating_only/Video_Games.csv`, ~47 MB ratings; `raw/
meta_categories/meta_Video_Games.jsonl`, ~417 MB metadata -- no smaller
metadata-only file is published for this category). 5-core filtered (users
and items with >= 5 interactions), matching the "eligible users have enough
history" spirit of `min_history_length`. Loader: `src/llm_session_reco/
amazon_games.py`; preparation script: `scripts/prepare_amazon_games.py`.

String reviewer IDs / ASINs are remapped to deterministic dense integer IDs
(sorted-string -> index) so the existing integer-ID pipeline
(`session_dataset.py`, `parser.py`, `prompts.py`) works unchanged. The
mapping is persisted to `data/processed/amazon_games_id_map.json` for
traceability. Product `categories` stand in for MovieLens `genres` in the
`context_genre_v1`/`context_rich_v1` conditions. `prompts.py`'s
`domain_noun` parameter is set to `"game"` for this domain (default
`"movie"` for MovieLens is unchanged, so existing wording/context variant
text and tests are unaffected).

### Sample size

- Single-prompt conditions (1 LLM call/session): full dataset, as already
  planned for Steps 6-8.
- Ensemble conditions (`k` LLM calls/session): a ~200-session validation run
  per dataset first, to sanity-check timing and results; then a stratified
  sample of ~1,000-1,200 sessions per dataset for the numbers reported in
  the paper. Full-dataset ensemble runs are optional if time/compute allow.

### Statistical testing protocol

Implemented in `src/llm_session_reco/statistics.py`, run via
`scripts/evaluate_ensemble.py`:

- Three conditions compared per dataset: `single_prompt_baseline` (the
  first ensemble member alone), `naive_mean_ensemble`, `reliability_weighted`.
- Comparisons restricted to sessions valid (successfully parsed/aggregated)
  under both compared conditions.
- Metric: reciprocal rank (`1/target_rank`, 0 on failure).
- Paired bootstrap confidence interval (`paired_bootstrap_ci`, default 2000
  resamples) and paired Wilcoxon signed-rank test (`wilcoxon_signed_rank`)
  for each pairwise comparison.
- HR@{1,5,10} and NDCG@{5,10} per condition via the shared
  `src/llm_session_reco/metrics.py` (also used by the existing
  `evaluate_baseline.py`, so single-prompt and ensemble metrics are always
  computed identically).

### Decisions confirmed for this addendum

1. Ensemble scope: wording-only (`k=4`), context ensembling deferred.
   **Confirmed.**
2. Second domain: Amazon Video Games (2023), 5-core rating-only.
   **Confirmed.**
3. Ensemble-run sample size: ~200-session validation, then ~1,000-1,200
   stratified sample per dataset. **Confirmed as the default; full-dataset
   run optional.**
4. Model-scaling ablation (Qwen2.5-7B): optional stretch, not required for
   the core contribution. **Deferred.**

## Addendum v3: Long-Tail-Aware Weighting (adapted from Llama4Rec)

Implemented in `src/llm_session_reco/ensemble.py`, wired through
`scripts/run_ensemble.py` and `scripts/evaluate_ensemble.py`.

### Source and honest positioning

Adapted from Luo et al., "Integrating Large Language Models Into
Recommendation via Mutual Augmentation and Adaptive Aggregation"
(Llama4Rec), IEEE JSTSP, 2026. Llama4Rec blends a fine-tuned LLM's score
with a *separately trained conventional recommender's* score, weighted by
how sparse a *user's* interaction history is (their long-tail coefficient
ℓ_u = log(N(u)+1) and adaptive weight α_u, Eq. 4/6). This project has no
second trained model, so the same mechanism is repurposed: it blends the
**RWRA ensemble** with the **single baseline prompt** (`members[0]`),
weighted by how short *this session's prefix* is. The write-up must state
this substitution explicitly (conventional-model-vs-LLM blend -> single-
prompt-vs-ensemble blend) rather than presenting it as an unmodified reuse
of Llama4Rec.

### Mechanism

- `long_tail_coefficient(prefix_length) = log(prefix_length + 1)` (Eq. 4
  analogue).
- `long_tail_weight(prefix_length, min_prefix_length, max_prefix_length,
  beta1=0.7, beta2=0.3)`: session-level trust in the ensemble, computed the
  same way as Llama4Rec's α_u (Eq. 6) but over session prefix length instead
  of per-user total interaction count. `min_prefix_length`/
  `max_prefix_length` are computed once over the full prepared dataset (not
  a `--limit`-ed subsample), so a session's weight is stable across runs.
- `aggregate_long_tail_weighted(rwra_scores, baseline_scores, weight)`:
  `weight * rwra + (1 - weight) * baseline`, the same linear-interpolation
  structure as Llama4Rec's Eq. 5.
- Computed as a 4th condition (`long_tail_weighted`) in every
  `combine_ensemble` call where `members[0]` parsed successfully and dataset
  prefix-length bounds are available; `None` otherwise (never guessed at).
- `beta1`/`beta2` are fixed hyperparameters (CLI flags `--beta1`/`--beta2`
  on `run_ensemble.py`, default 0.7/0.3) -- not swept as a full grid, to
  keep this an ablation rather than a new hyperparameter study.

### Research question this adds

Does ensembling's benefit concentrate in long-tail (short-prefix) sessions,
the same population Llama4Rec targets -- and can a cheap history-length
heuristic capture that, without training a second model at all?

### Evaluation

`scripts/evaluate_ensemble.py` reports:

- `long_tail_weighted` as a 4th condition alongside the existing three, with
  `long_tail_weighted_vs_single_prompt_baseline` and
  `long_tail_weighted_vs_reliability_weighted` paired comparisons (bootstrap
  CI + Wilcoxon, same protocol as the existing comparisons).
- `stratified_by_history_length`: all four conditions' HR/NDCG recomputed
  separately for short/medium/long prefix-length tertiles (split by the
  actual distribution of prefix lengths in the evaluated records), so the
  research question above can be answered directly rather than inferred
  from an aggregate number.

### Decision confirmed for this addendum

Long-tail-aware weighting is implemented as **Option A** from the three
options considered (long-tail weighting / similar-session context prompt
augmentation / full two-model fusion with a trained conventional
recommender). Option A was chosen because it requires no new model, no new
LLM calls beyond what RWRA already makes, and no new data -- it reuses the
session prefix length already present in every trial record. Options B
(similar-session prompt context) and C (full two-model fusion) remain
possible follow-ups, not implemented here.

## Addendum v4: Non-LLM Reference Baselines (popularity and random)

### Motivation

Addenda v2 and v3 compare LLM conditions only (single prompt vs. naive
ensemble vs. RWRA vs. long-tail-weighted RWRA). That leaves the prior
question unanswered: *is this candidate-ranking task hard at all, or would a
trivial ranker match the model?* Two non-LLM reference rows answer it at zero
inference cost. They are **reference floors, not competitors**: neither ever
becomes a component of the proposed method, so the "no second trained model"
property of RWRA is unchanged.

### Definitions

- **Popularity baseline.** Rank the pool by descending training interaction
  count, ties broken by ascending item ID -- the same ordering used by
  `_item_popularity` in `session_dataset.py`. Counts come from the
  leave-one-out *training* frame, so the baseline never observes a held-out
  target. Items absent from training are assigned count 0 and rank last.
- **Random baseline (shuffled).** A per-session uniform shuffle seeded from
  `(random_seed, session_id)`, so a session's ordering is reproducible and
  independent of how many sessions precede it.
- **Random baseline (analytic).** The closed-form expectation for pool size
  `N`: `E[HR@k] = min(k, N) / N` and `E[NDCG@k] = (1/N) * sum_{r=1..min(k,N)}
  1/log2(r+1)`. For `N = 20` this is HR@1 = 0.050, HR@5 = 0.250,
  HR@10 = 0.500, NDCG@5 = 0.147423, NDCG@10 = 0.227178.

The analytic values are reported alongside the shuffled ones because the
shuffle is a Monte Carlo estimate: on 6,040 MovieLens sessions, seed 0 draws
HR@1 = 0.0419, roughly three standard errors below 0.05, while seeds 1-5 land
on 0.049-0.054. The analytic row fixes the floor exactly without selecting a
flattering seed.

### Measured values (computed on the existing candidate pools, no LLM calls)

| Condition | HR@1 | HR@5 | HR@10 | NDCG@10 | Mean rank of 20 |
|---|---|---|---|---|---|
| Random (analytic) | 0.0500 | 0.2500 | 0.5000 | 0.2272 | 10.50 |
| Popularity — MovieLens-1M (n=6,040) | 0.0061 | 0.0180 | 0.0353 | 0.0174 | 19.35 |
| Popularity — Amazon Video Games (n=94,762) | 0.0046 | 0.0140 | 0.0249 | 0.0127 | 19.56 |

### Interpretation, and the caveat that must be reported with it

Popularity lands roughly **14x below the random floor**: 5,667 of 6,040
MovieLens targets (93.8%) and 91,254 of 94,762 Amazon targets (96.3%) rank
last in their pool. This is a direct and intended consequence of the
candidate-pool policy above -- the 19 negatives in every pool *are* the
most popular eligible training items, which makes the pools
**popularity-adversarial by construction**, i.e. popularity-based hard
negatives.

Two conclusions follow, and both must be stated together:

1. The task cannot be solved by memorising item frequency, so any gain a
   model shows over the floor reflects session modelling rather than
   popularity priors.
2. **Random, not popularity, is the honest floor for this setup.** Quoting
   the popularity row alone would make any method look like it beats a
   classical recommender, when in fact the evaluation protocol was designed
   so popularity cannot win. Both rows are therefore always reported.

### Implementation

- `src/llm_session_reco/baselines.py`: `build_item_popularity`,
  `write_item_popularity`, `load_item_popularity`, `popularity_ranking`,
  `random_ranking`, `rank_of_target`, `expected_random_metrics`.
- `scripts/build_item_popularity.py`: writes the training-only popularity
  table per domain (`--domain movielens|amazon-games`). Standalone by design,
  so an existing `data/processed/` directory need not be regenerated.
- `scripts/evaluate_ensemble.py`: adds `--popularity-file` and `--random-seed`.
  The `random_baseline` row appears whenever trial records carry their
  candidate pool; `popularity_baseline` additionally requires the popularity
  table. Missing inputs omit the row rather than emitting a silently empty
  one. Two paired comparisons are added
  (`reliability_weighted_vs_random_baseline`,
  `reliability_weighted_vs_popularity_baseline`), and the summary schema
  becomes `ensemble_evaluation_v3` with a new `reference_baselines` block.

## Addendum v5: Hosted-GPU Execution Protocol (Kaggle)

### Context window (new frozen parameter)

The prepared sessions have **no history cap** (`max_history_length = None`), so
MovieLens prompts grow with a user's full rating history. Measured on the
3,000-session MovieLens sample that is actually run (estimated at ~3.5
characters per token; the notebook measures the real longest prompt with the
model's own tokenizer before the main run):

| Statistic | MovieLens-1M | Amazon Video Games |
|---|---|---|
| Prefix length, median / p90 / max | 96 / 395 / 1,849 | 6 / 13 / 427 |
| Est. prompt tokens, median / p90 / max | 1,462 / 4,497 / 19,571 | 781 / 948 / 8,320 |
| Sessions over a 2,048-token window | 39.6% | 0.4% |
| Sessions over a 4,096-token window | 13.2% | 0.1% |
| Sessions over a 32,768-token window | 0% | 0% |

Ollama does not reject an over-long prompt; it truncates it silently, so the
model loses instructions or candidates and the trial degrades without any
error. The context window is therefore frozen at **`OLLAMA_CONTEXT_LENGTH =
32768`**, within Qwen2.5-3B's native 32k window. Its KV cache at 32k is about
1.2 GB, negligible on a 15-16 GB GPU.

Keeping the full, uncapped history is a deliberate design choice, not an
oversight: capping it would change the prepared data and the long-tail weights.
It does mean long-history sessions test the 3B model at long context, so the
`stratified_by_history_length` analysis doubles as a check on whether long
context itself drives drift.

### Evidence recorded per model call

Every member trial now stores the server-reported `usage` (including
`prompt_tokens`) and `latency_ms`. This provides (1) per-call evidence that no
prompt reached the context limit, audited after the run alongside a scan of
the Ollama server logs, and (2) the inputs to the cost-versus-gain analysis.

### Crash-safe, resumable runs

- Each record is flushed as soon as it is written, so a killed process loses
  at most the session in flight.
- `--resume` first truncates any partial final line left by a kill, then skips
  completed trial IDs. The partial session is re-run.
- `--max-runtime-minutes` stops cleanly between sessions, so a run ends before
  a hosted notebook's hard time limit instead of being killed.

### Serving configuration

- Ollama is installed at the pinned version (`0.32.15`), and the model digest
  is checked against `357c53fb659c`. Any mismatch is warned about and
  recorded rather than hidden.
- One Ollama server runs per GPU with `OLLAMA_NUM_PARALLEL = 1`, so requests
  are processed one at a time exactly as in the local configuration; the two
  domains run in parallel on separate GPUs. `OLLAMA_KEEP_ALIVE = -1` keeps the
  model loaded for the whole run.
- Each run writes a timestamped `run_manifest_*.json` recording versions,
  digest, GPUs, settings, a SHA-256 fingerprint of the code, and progress. A
  continued run refuses to proceed if sample size, seed, model, or context
  length differ from the run it continues, and warns if the code changed.

## Addendum v6: Second Model Size

### Research question

Does Reliability-Weighted Rank Aggregation (RWRA) help Qwen2.5-3B and
Qwen2.5-7B equally, or does its effect change with model size? Both models
receive identical treatment so model size is the only experimental change.

### Frozen comparison setup

- First model: `qwen2.5:3b-instruct` (existing baseline; previously observed
  Ollama model ID `357c53fb659c`).
- Second model: `qwen2.5:7b-instruct`; record its digest/fingerprint after its
  first experimental run.
- Run order: finish the 3B experiment first, then run 7B.
- Both runs cover **both domains**: the same 3,000 MovieLens-1M sessions and
  the same 3,000 Amazon Video Games sessions, each sampled with seed `0`, so
  the model-size comparison keeps the study's cross-domain design. Both use
  the same candidate pools and item metadata, and the same four prompt members
  (`baseline_scores_v1`, `wording_direct_v1`, `wording_preference_v1`, and
  `wording_detailed_v1`).
- Both sizes must be served the same way: same provider, same quantization,
  same serving software. Do not run 3B on one backend (e.g. local Ollama) and
  7B on another (e.g. a hosted API), because model size would then be
  confounded with the serving stack. Record each model's name as its provider
  reports it and pass the names to `compare_models.py` with `--model-3b` /
  `--model-7b` if they differ from the Ollama tags.
- Both use a 32,768-token context window, temperature `0`, top-p `1`, and the
  same output schema and parser.
- Popularity and random reference baselines are model-independent. Compute
  them with the 3B evaluation and pass `--skip-reference-baselines` when
  evaluating 7B; use the same reference values in the combined report.

### Separate files and model safety

`scripts/run_ensemble.py` uses the model tag in the default output name, such
as `data/processed/ml1m_3b_ensemble_trials.jsonl` and
`data/processed/ml1m_7b_ensemble_trials.jsonl`. Pass `--model` explicitly for
each run. `scripts/evaluate_ensemble.py` rejects files containing multiple
model tags and records the model in each metrics JSON. By default each
metrics file is named from its input trial file, so the two runs remain
separate.

### Paired model comparison

Run `scripts/compare_models.py` once per domain after both trial files exist.
It matches rows by `session_id` and verifies that matched sessions have
identical histories, candidate lists, targets, and prompt members.

The **analysis sample** is every matched session where both models produced
the single-prompt and RWRA ranks being compared, the same availability rule
`evaluate_ensemble.py` uses. A session where RWRA succeeded despite one broken
prompt answer stays in. Requiring all four answers to parse would remove
exactly the sessions that are hardest for the weaker model, which biases the
comparison in 3B's favour and hides RWRA's tolerance of broken answers. The
stricter all-four-answers cohort is reported separately as
`complete_case_sensitivity`. If the two disagree, the difference is driven by
sessions with broken answers. Failure-rate comparisons use all matched
sessions with recorded member trials, so failed answers remain measurable.

The comparison reports:

- The per-session reciprocal-rank gain from single prompt to RWRA for each
  model, and a paired test of the difference in those gains.
- Kendall's tau drift and broken-answer rate compared between model sizes.
- Model metrics and paired RWRA comparisons within short, medium, and long
  history groups, using the same analysis sample.
- `3B + RWRA` against `7B single prompt`, using the four answers already
  collected for each model; this requires no extra model calls.

Each paired comparison uses the existing paired bootstrap confidence interval
and Wilcoxon signed-rank test from `src/llm_session_reco/statistics.py`.
Results are saved per domain beside the 3B input, as
`data/processed/ml1m_model_comparison.json` and
`data/processed/amazon_games_model_comparison.json`, so the two domains never
overwrite each other. The generated comparisons are the source for the report
and presentation updates; do not rewrite those documents until 7B results are
available.

## Addendum v7: Repaired Benchmark and Debiased Ensemble

### Why the benchmark changed

The 300-session pilots (results/pilot_*) showed that the original pools cannot
measure personalization:

- The 19 negatives are the most popular non-history items, so the target is
  the least popular candidate in ~95% of pools. A "pick the least popular
  item" rule reaches HR@1 = 0.94 (MovieLens) and 0.95 (Amazon). Qwen2.5-7B
  scores below random there because it prefers well-known items.
- On MovieLens, 42% of final ratings share a timestamp with the previous
  rating, so the target was chosen by item ID within that second; 18% of
  targets were rated 2 stars or lower.

The original pool is kept only as a shortcut diagnostic (`top_popular`).

### Clean targets (`scripts/build_benchmark.py`)

- Target: each user's final interaction, kept only if rated >= 4 stars and
  strictly later than the previous interaction. Tied final timestamps are
  excluded, because their order is unknown.
- Prefix: every earlier interaction, unchanged.
- Training frame: every user's final interaction is removed, so no evaluated
  target is ever seen by popularity counts, retrievers or baselines.
- Split: 30% validation / 70% test by a seeded hash of the session ID.
- Result: MovieLens 2,053 sessions (619 / 1,434); Amazon 74,017 sessions
  (22,337 / 51,680).

### Pools (identical candidate lists for every method)

- `popularity_matched` (controlled comparison): 19 negatives from the target's
  popularity neighbourhood; the number less popular than the target is drawn
  uniformly from 0..19, so the target's popularity rank carries no signal.
  Candidates are stored in a seeded random order.
- `retrieval` (practical system test): item-KNN cosine over the last 20
  history items, fitted on training data only; top 20 non-history items.
  Reported three ways: retriever recall@20; reranking quality on sessions
  where the retriever found the target; and end to end, where an unretrieved
  target is a miss (= recall x reranking quality). Inserting a missed target
  is kept only as a flagged diagnostic: the retriever favours popular items,
  so an inserted target is usually the least popular candidate and inverse
  popularity finds it (MovieLens MRR 0.686).
- `top_popular` (diagnostic only): the original construction on the clean
  examples.

### Shortcut checks before any GPU run (`scripts/check_benchmark.py`)

On every pool, test split: the target's popularity mid-rank distribution,
popularity and inverse-popularity rankers against random (flag when the whole
MRR interval is more than 0.02 from random), and the non-LLM baselines
(genre/platform overlap, title-word overlap, item-KNN, sequential transitions,
retrieval order). Results: results/benchmark_checks/.

### Debiased ensemble (`scripts/evaluate_debiased.py`)

Benchmark pools are always run with `--shuffle-candidates`. Aggregation:
z-score each member's scores within the session, subtract that member's slot
prior (its mean z-score per presented slot), then average.

Everything data-driven is fitted on validation sessions only:

- the slot priors;
- the preselected single prompt (the member with the best validation MRR).

Metrics are tie-aware (expected values under random tie-breaking): MRR, HR@1,
HR@5, NDCG@10. HR@10 is dropped: with 20 candidates random already scores 0.5.

### Pre-registered primary comparisons (per domain and pool, test split)

1. Debiased ensemble vs preselected single prompt.
2. Debiased ensemble vs naive mean of raw scores.

Test: paired sign-flip permutation test on the mean reciprocal-rank
difference, Holm-corrected across the two, with a paired bootstrap 95% CI.
The Wilcoxon signed-rank test is no longer primary: it tests a median shift
and disagreed with the mean in the pilots. Secondary comparisons (z-score mean
vs naive mean, naive mean vs single prompt, RWRA vs naive mean) are
Holm-corrected as a separate family. Every LLM result is reported next to the
non-LLM baselines on the same candidates.

## Addendum v8: Strategy Prompts, Four-Field Contexts, Difficulty Ladder

Recorded before any run. Model `qwen2.5:3b-instruct`, shuffled candidate
order, clean examples and validation/test split from Addendum v7.

### Difficulty ladder (same examples at every level)

- L1 easy, `random`: 19 negatives uniform over the catalog.
- L2 medium, `popularity_matched`: unchanged from Addendum v7 (pools are
  byte-identical, so earlier L2 results stay comparable).
- L3 hard, `attribute_matched`: popularity-matched negatives that also share
  a genre (MovieLens) or the platform (Amazon, read from the existing genre
  path) with the target. Targets without a usable attribute fall back to L2
  sampling and are flagged `attribute_matched: false`.

Sessions: L2 uses the same 500 per domain as the earlier benchmark pilots
(seed 0); L1 and L3 use a seeded 300-session subset of those, so every level
scores the same users.

### Experiment 1: strategy prompts (8 members, title context)

`baseline_scores_v1` plus `next_step_v2`, `long_term_taste_v2`,
`closest_match_v2`, `rule_out_rank_v2`, `preference_enjoy_v2`,
`preference_pick_now_v2`, `skip_risk_v2` (texts in `prompts.py`).

### Experiment 2: four-field contexts (4 members, baseline wording)

Built only from the datasets (no external metadata); statistics from the
leave-one-out training frame; candidates never show a rating by the user;
fields shown for the last 50 history items.

- `context_content_v2`: title, genres, series (from titles), year (MovieLens
  title; Amazon first year seen in training ratings).
- `context_crowd_v2`: title, average rating, audience tertile, rating trend.
- `context_personal_v2`: title, user's own rating, recency, overlap with the
  user's top-3 genres.
- `context_collab_v2`: title, history item most often co-chosen (cosine),
  link strength relative to the other candidates, recent history item it
  most often follows.

### Pre-registered comparisons (per experiment, domain and ladder level; test split)

Primary (Holm across the two): RWRA vs the validation-preselected single
prompt, and RWRA vs the naive mean. Also reported, Holm-corrected as their
own families: the Addendum v7 debiased-ensemble comparisons and the
secondary comparisons. Paired sign-flip test on mean reciprocal rank with a
bootstrap 95% CI; tie-aware metrics.

Descriptive: each member's test MRR, mean pairwise tau-b between members on
raw scores, and all methods split by target rarity (training-popularity
tertiles of the test targets: rare / moderate / popular).

## Addendum v9: Amazon Movies & TV as the Movie Domain

Recorded 2026-09-29, before any Movies & TV run.

### Why

MovieLens-1M has no usable consumption order: 53% of consecutive ratings by
a user share the same second, 89% fall within a minute, and 63% of users
rated their whole history within one day (bulk rating on sign-up). The
held-out "next" item is therefore the last one clicked on a rating page, not
the next one watched. Amazon Movies & TV 2023 (5-core, rating-only) has 0%
same-second gaps, 61% gaps over a day and a 12-day median gap, like the games
domain. MovieLens results are kept as a contrast domain without sequential
signal; nothing about them changes.

### Data (`scripts/prepare_amazon_movies.py`, `amazon_movies.py`)

- Source: McAuley-Lab Amazon-Reviews-2023, `benchmark/5core/rating_only/
  Movies_and_TV.csv` and `raw/meta_categories/meta_Movies_and_TV.jsonl`.
  Only dataset fields are used: title and `categories`.
- Items without a title in the metadata are dropped.
- Users: kept when `sha256("0:<user_id>")[:8] < 0.15 * 2^32` (about 15%,
  independent of library versions and row order), then the 5-core filter is
  re-applied until stable. The subset's SHA-256 is recorded locally and by
  the Kaggle job, and the two must match.
- Genres: `categories` mapped to a fixed canonical set (`GENRE_MAP`:
  Drama, Comedy, Documentary, Thriller, Horror, Action & Adventure, Sci-Fi &
  Fantasy, Romance, Animation, Kids & Family, Special Interest, Fitness,
  Music & Performing Arts, Sports, Western, War, Historical, International,
  Arthouse, Unscripted, LGBTQ, Faith & Spirituality). Formats, studios, store
  sections and mood tags are dropped.
- Everything downstream is unchanged from v7/v8: clean targets (final rating
  >= 4, strictly later than the previous interaction), 30/70
  validation/test hash split, training-only statistics, the three ladder
  levels (L3 matches on a shared canonical genre, as for MovieLens), the
  shortcut checks and the non-LLM reference rankers. Context `year` uses the
  first year seen in training ratings, as for games.

### Runs

Experiment 1 (8 strategy prompts) and Experiment 2 (4 four-field contexts)
exactly as in Addendum v8: same model, Ollama version, shuffled candidates,
L2 500 sessions and L1/L3 a seeded 300-session subset. With a single domain,
the Kaggle job splits each level's sessions over the two GPUs (alternate
sessions) and merges the trial files; sessions are independent, so this does
not change any result.

### Comparisons

The same pre-registered comparisons as Addendum v8, per experiment and
ladder level. The Movies & TV runs are an additional family: Holm correction
stays within each (experiment, domain, level) pair of primary comparisons.

## Addendum v10: Movies and TV as Separate Domains

Recorded 2026-09-29, before any Movies & TV run. Supersedes Addendum v9's
single combined domain for the runs; the combined `amazon_movies` files are
kept unchanged.

### Why

Films and TV series are different recommendation problems (a user who buys
season 2 of a show usually wants season 3), and mixing them in one pool lets
the item type itself act as a signal. The category is therefore split into
`amazon_film` (movies) and `amazon_tv` (TV).

### Labelling (`amazon_movies.media_type`)

Amazon has no movie/TV field, so each raw metadata record is labelled by
rules on dataset fields only, in order:

1. An explicit `TV`/`Television` category, or TV words in the title (season,
   complete series, series + number, episodes, miniseries, TV series/show),
   means TV; an explicit `Movies` category means movie. Both at once: unknown.
2. Otherwise run time from `details`: under 40 minutes is unknown (mostly
   single episodes and clips), 40 minutes to 4 hours is a movie, over 4 hours
   is TV unless the title marks a multi-film collection (unknown).
3. No run time: unknown.

Unknown items are dropped from both domains. Over the 115,101 titled raw
items: 70,550 movie, 19,830 TV, 24,721 unknown. The rules were tuned on a
hand-read random sample; remaining known errors are kids' TV discs between
40 minutes and 4 hours with no TV words in the title (labelled movie). A
hand-check of a fresh random sample of each label must be reported with the
results.

### Data (`scripts/prepare_amazon_movies.py --media movie|tv`)

Each domain keeps only its own items, then applies Addendum v9's subset rule
unchanged (the same hashed 15% of users, seed 0) and re-applies the 5-core
filter on its own interactions. The same user can appear in both domains.
Everything downstream is unchanged from v7-v9 (clean targets, 30/70 split,
training-only statistics, ladder levels with L3 matched on a shared
canonical genre, shortcut checks, reference rankers).

| | `amazon_film` | `amazon_tv` |
|---|---|---|
| Ratings / users / items | 162,705 / 13,187 / 13,211 | 30,307 / 3,177 / 3,104 |
| Items with a canonical genre | 6,182 | 1,543 |
| Gaps over one day | 48.6% | 46.5% |
| Clean sessions (validation / test) | 11,410 (3,437 / 7,973) | 2,879 (843 / 2,036) |
| L3 pools genre-matched | 45.1% | 48.5% |
| Retriever recall@20 | 6.4% | 36.6% |
| Subset ratings SHA-256 (prefix) | `6c8306d9` | `829a86b6` |

### Shortcut checks (test split, MRR; random = 0.180)

- TV targets are strongly predictable from the history: title-word overlap
  reaches 0.54-0.57 and item-KNN 0.56-0.60 at every ladder level (film:
  0.29 and 0.37-0.41), mostly because the next item is often another season
  of a show already in the history. TV results must be read against these
  non-LLM baselines, not against random.
- Both domains carry the recency shortcut found on the combined set: ranking
  by first year seen in training ("newest first") scores 0.25-0.26 on film
  and 0.24-0.25 on TV at L2 and L3. `context_content_v2` (first seen year)
  and `context_crowd_v2` (trend) expose this signal, so any gain from those
  two contexts must be compared with the newest-first ranker.

### Runs

Experiment 1 and Experiment 2 as in Addendum v8, on both domains in one
Kaggle kernel (`build_kernel.py --domains amazon_film,amazon_tv`), one domain
per GPU. Session counts per level are as in v8.

### Comparisons

The Addendum v8 pre-registered comparisons, per experiment, domain and
ladder level; Holm correction stays within each (experiment, domain, level)
pair of primary comparisons.

## Addendum v11: Recency Baseline

Recorded 2026-09-29, before any Film or TV run.

### Why

Targets are each user's latest interaction, and the ladder pools match
popularity (and at L3 genre) but not time, so "the newest item wins" beats
random on every Amazon ladder level (Addendum v10 shortcut checks).

### Change

- `reference_rankers.newest_first`: scores each candidate by the first
  timestamp at which it appears in the training frame; items never seen in
  training count as newest (an upper bound; under 0.25% of Film/TV targets).
- `check_benchmark.py` flags it as a shortcut alongside popularity and
  inverse popularity.
- `evaluate_hybrid.py` adds it to the non-LLM blend, so the primary hybrid
  comparison (hybrid vs `nonllm_blend`) must beat the recency signal too.
  Hybrid results in `results/` from earlier runs were computed without it
  and are not re-run.

### Null calibration

With the no-information stub client on shuffled TV pools (8 strategy
members, 400 sessions, 40 shuffle seeds), the sign-flip tests rejected at
p < 0.05 in 4, 3, 1, 0 and 1 of 40 runs for the five debiased-evaluation
comparisons, within the 0-5 expected by chance.

## Addendum v12: Books and Music Domains

Recorded 2026-09-30, before any Books or Music run.

### Why

Two more taste-driven media domains from the same Amazon-Reviews-2023
release, so that cross-domain differences come from the domain and not from
how a dataset was collected: reading (`amazon_books`, category `Books`) and
music (`amazon_music`, category `CDs_and_Vinyl`). Together with film, TV and
games this covers five kinds of media with real purchase order.

### Data (`scripts/prepare_amazon_media.py`, `amazon_media.py`)

- Source: `benchmark/5core/rating_only/{Books,CDs_and_Vinyl}.csv` and
  `raw/meta_categories/meta_{Books,CDs_and_Vinyl}.jsonl`.
- The Books metadata is 14.7 GB and is never stored: it is streamed once and
  only title, creator and category path are cached for rated items. The
  stream checks received bytes against Content-Length and resumes with HTTP
  Range requests, because a dropped connection can otherwise end the stream
  silently (a first local run did, caching only 60% of items).
- Items are shown as `<title> by <creator>` (Books: the `author` name, else
  the first contributor in `store`; Music: the first artist in `store`).
  Album titles alone rarely identify an album. Placeholders ("Various
  Artists", "Rated: ...") give no creator. Reference rankers read the same
  string.
- Genre: the first label on the category path found in a fixed list
  (`BOOK_GENRES`, 31 Amazon top-level genres; `MUSIC_GENRES`, 24 genres plus
  three aliases used under deals sections). Store sections (deals, record
  labels, box sets, calendars) are skipped, so an item filed under one takes
  the genre one level down when present.
- Users: the v9 rule (`sha256("0:<user_id>")[:8] < fraction * 2^32`, then
  5-core until stable) with the fraction frozen per domain so each subset is
  about the size of Movies & TV: Books 0.10, Music 0.30.
- Everything downstream is unchanged from v7-v11.

| | `amazon_books` | `amazon_music` |
|---|---|---|
| Raw ratings / users / items | 9,488,297 / 776,370 / 495,063 | 1,552,764 / 123,876 / 89,370 |
| Subset ratings / users / items | 263,357 / 24,426 / 22,281 | 269,882 / 22,653 / 22,132 |
| Items with a genre / a creator | 99.6% / 99.7% | 98.5% / 96.1% (of titled raw items) |
| Gaps over one day | 81.1% | 54.6% |
| Clean sessions (validation / test) | 20,471 (6,122 / 14,349) | 19,744 (5,976 / 13,768) |
| L3 pools genre-matched | 99.6% | 97.9% |
| Retriever recall@20 | 13.6% | 10.0% |
| Subset ratings SHA-256 (prefix) | `799cb04f` | `f1e1393c` |

### Shortcut checks (test split, 3,000 sessions, MRR; random = 0.180)

| Ranker | Books L1 / L2 / L3 | Music L1 / L2 / L3 |
|---|---|---|
| popularity | 0.372 / 0.178 / 0.183 | 0.330 / 0.180 / 0.183 |
| genre_overlap | 0.318 / 0.308 / 0.180 | 0.329 / 0.321 / 0.178 |
| newest_first | 0.275 / 0.274 / 0.279 | 0.254 / 0.262 / 0.252 |
| title_overlap | 0.444 / 0.426 / 0.393 | 0.415 / 0.401 / 0.373 |
| item_knn | 0.554 / 0.495 / 0.441 | 0.491 / 0.468 / 0.417 |

The ladder behaves as designed: popularity is at random from L2 and genre
overlap at random at L3. The recency shortcut is present at every level,
strongest on Books. Title overlap is high because titles carry the author
or artist and users return to the same creator; the LLM is judged against
these baselines (hybrid test), not against random.

### Runs and comparisons

As in Addenda v8-v10: Experiment 1 and Experiment 2 on both domains in one
Kaggle kernel (`build_kernel.py --domains amazon_books,amazon_music`), one
domain per GPU, with the pre-registered comparisons per experiment, domain
and ladder level.

## Addendum v13: Ladder Level L4 (Recency-Matched)

Recorded 2026-09-30, before any run on L4.

### Why

Every Amazon ladder level so far lets "the newest item wins" beat random
(newest-first MRR 0.25-0.28 at L1-L3, Addendum v11), because targets are
each user's latest interaction and the pools do not match on time. L4
removes that construction artifact while keeping every real taste signal.

### Definition (`benchmark.build_recency_matched_pools`, pool `recency_matched`)

- L3 plus release time: negatives share the target's attribute (genre or
  platform) and are matched on two keys at once, training popularity and
  first training timestamp (never seen counts as newest).
- For each key a count `k` in 0..19 is drawn once, independently, and
  exactly `k` negatives rank below the target on that key, so the target's
  rank on each key is uniform and popularity and newest-first both score at
  random. How the two counts combine (e.g. less popular and newer) adapts
  to the available items; the counts are never redrawn, since redrawing
  until a draw fits skews the target's rank.
- Items with exactly the target's popularity count are not used as
  negatives: counts are small integers, and partial ties pull the target's
  tie-averaged rank toward the middle of the pool (both popularity rankers
  then score below random).
- A session gets an L4 pool only when it is matchable: at least 19 eligible
  items on each side of the target on both keys, and an arrangement of the
  drawn counts exists. Other sessions have no L4 pool (no fallback, which
  would reintroduce the shortcuts). L1-L3 pools are unchanged byte for byte.

Coverage of clean sessions: Books 76.4%, Music 74.7%, TV 66.6%, Film 82.1%,
MovieLens 69.5%, Games 75.4%. Rebuilding the MovieLens and Games benchmarks
locally reproduced every candidate list used in the Kaggle ladder pilots
(4,400 of 4,400 sessions), so L1-L3 are unchanged for them too.
On Kaggle, L4 runs on the matchable part of the ladder sessions, so it has
proportionally fewer sessions than L1 and L3.

### Shortcut checks (test split, MRR; random = 0.180)

| Domain | popularity | inverse pop. | newest-first | genre overlap | title overlap | item-KNN |
|---|---|---|---|---|---|---|
| Books L4 | 0.184 | 0.177 | 0.179 | 0.179 | 0.408 | 0.445 |
| Music L4 | 0.177 | 0.179 | 0.178 | 0.177 | 0.387 | 0.409 |
| TV L4 (n = 1,355) | 0.171 | 0.172 | 0.180 | 0.135 | 0.548 | 0.563 |
| Film L4 | 0.182 | 0.171 | 0.178 | 0.139 | 0.264 | 0.349 |
| MovieLens L4 (n = 1,006) | 0.188 | 0.168 | 0.192 | 0.188 | 0.189 | 0.273 |
| Games L4 | 0.191 | 0.163 | 0.185 | 0.213 | 0.298 | 0.342 |

L4 is the only level with no shortcut flag in any domain. Item-KNN, title
overlap and sequential transitions keep their L3 values: they are real
taste and co-purchase signals and remain the baselines the LLM must beat.
Genre overlap is below random on TV and Film from L3 on (0.135-0.143),
because many targets have several genres and negatives need share only one.

### L5 considered and rejected

A fifth level matched on each session's item-KNN score as well was built
and checked (KNN at 0.178), then dropped before any run. Co-purchase
similarity is genuine personalization, not a construction artifact, so
removing it answers a different question. It could also cover only 33-53%
of sessions, dropping exactly those where the target is clear from
co-purchases, so its population would no longer match the other levels.

## Addendum v14: Context Ensemble Without the Co-Purchase Context

Recorded 2026-09-30. Pre-registered secondary analysis for Film, TV, Books
and Music (before any run); exploratory for Games and MovieLens, whose
context trials were already seen.

### Why

In Experiment 2, `context_collab_v2` shows each candidate's co-purchase
link to the history, the signal item-KNN uses. It was the best member and
the validation-preselected single prompt at every Games level. Two
questions follow: how much of the context ensemble's accuracy is that one
co-purchase context, and does ensembling the three semantic contexts
(`content`, `crowd`, `personal`) help on its own?

### Method (`evaluate_debiased.py --exclude-member context_collab_v2`)

The same trials, with no new model calls. Everything data-driven (slot
priors, preselected single prompt) is refitted on the remaining three
members, and RWRA is recomputed from them (`rwra_recomputed`); recomputing
it from all four members reproduces the recorded RWRA exactly (1,099 Games
sessions, maximum score difference 0). The two primary comparisons are
tested and Holm-corrected as in Addendum v7, as their own family. The
Kaggle job writes `*_debiased_without_context_collab_v2.json` for every
context run.

### Exploratory results (test split, MRR; random = 0.180)

| Games | Single | Naive | Debiased | RWRA | Debiased vs single (Holm p) |
|---|---|---|---|---|---|
| L1, all four | 0.303 | 0.331 | 0.327 | 0.332 | +0.024 (0.44) |
| L1, without collab | 0.217 | 0.237 | 0.243 | 0.238 | +0.026 (0.20) |
| L2, all four | 0.263 | 0.249 | 0.259 | 0.250 | -0.003 (0.81) |
| L2, without collab | 0.192 | 0.193 | 0.204 | 0.197 | +0.012 (0.40) |
| L3, all four | 0.229 | 0.229 | 0.218 | 0.230 | -0.011 (0.83) |
| L3, without collab | 0.183 | 0.194 | 0.186 | 0.193 | +0.002 (0.98) |

On Games most of the context ensemble's accuracy comes from the
co-purchase context: without it the ensemble drops to 0.243 / 0.204 / 0.186
and is at random by L3. Ensembling the three semantic contexts gives small
gains over the best of them that are not significant at any level.
MovieLens is near random with or without it (0.169-0.254).

Agreement weighting also works against the strongest member here: RWRA
weights each member by its agreement with the others, and the co-purchase
context is the one that disagrees, so RWRA cannot favour it.

## Addendum v15: Five Amazon Domains, Experiment 2b, Full L1-L4 Plan

Recorded 2026-09-30, before any Experiment 2b run and before any L4 run.

### Domains

The study runs on five Amazon-Reviews-2023 domains with real purchase
order: `amazon_games`, `amazon_film`, `amazon_tv`, `amazon_books`,
`amazon_music`, each on all four ladder levels (L1 random, L2
popularity-matched, L3 attribute-matched, L4 recency-matched).

Retired from runs (code kept so earlier results in `results/` can be
reproduced; `build_kernel.py` prints a note when one is built):

- `movielens`: ratings were entered in bulk (Addendum v9), so it has no
  next-item signal; its pilots showed no significant ensemble gain at any
  level. It remains a reported contrast from the earlier runs.
- `amazon_movies`: the combined Movies & TV domain, replaced by Film and TV.
- Experiment `context` (the four v8 contexts including `context_collab_v2`).

`run_ensemble.py` no longer defaults to MovieLens: `--domain`, `--examples`
and `--candidates` are required.

### Experiment 2b: semantic contexts (`build_kernel.py --experiment context2b`)

Why: Experiment 2 asks how the LLM responds to semantic item context.
`context_collab_v2` passes co-purchase statistics (the item-KNN signal), not
a description of the item. On Games, Film and TV it was the only context
above random and carried almost all of the context ensemble's accuracy
(Addendum v14), hiding the effect of the semantic contexts. This is a
design reason about what the experiment measures; the Experiment 2 results
with it stay reported as they are.

Members (baseline wording, `prompts.SEMANTIC_CONTEXT_SET`):
`context_content_v2`, `context_crowd_v2`, `context_personal_v2` (unchanged
from v8) and two new ones, each the title plus three fields:

- `context_subgenre_v2`: `subgenre` (deepest category label below the
  item's genre, or product type for games), `family` (labels between the
  genre and the sub-genre), `in_your_history` (how many of the user's last
  50 items share that sub-genre; a history item does not count itself).
- `context_format_v2`: `format` (how the item is sold), `price` (listed
  price), `price_level` (low/mid/high: tertiles of all priced catalog items).

Fields come from the dataset only (`item_metadata.py` and the domain
modules) and are stored with every item in `<domain>_items.jsonl`:
sub-genre from the category path below the genre (store sections such as
"CDs $7 - $10", deals and "General" are skipped); format from the store's
"Format:" label, else the book binding in `details`, the Kindle or Audible
storefront, a DVD/Blu-ray tag in the title, or Prime Video; for games the
product type (game, accessory, console, VR hardware) or "digital code".
Prices are those in the 2023 metadata snapshot, not at rating time. The
Books and Music metadata caches are now `*_meta_compact_v2.jsonl`, which
add the raw inputs of format and price.

Coverage over each domain's items:

| Domain | Sub-genre | Format | Price |
|---|---|---|---|
| Games | 34% (accessory types; games carry no genre labels) | 90% | 67% |
| Film | 6% | 100% (DVD 76%, Blu-ray 23%) | 90% |
| TV | 2% | 100% (DVD 96%) | 94% |
| Books | 99% | 97% (Kindle 37%, Hardcover 27%, Paperback 25%) | 75% |
| Music | 81% | 99% (Audio CD 96%) | 94% |

Expected limits, stated before any run: the sub-genre context is close to
title-only on Film and TV, and format carries little variation on Film, TV
and Music; Books is the domain where both new contexts are informative.

Comparisons: as in Addendum v8, per domain and ladder level on the test
split. Primary (Holm across the two): RWRA vs the validation-preselected
single context, and RWRA vs the naive mean. The debiased-ensemble
comparisons (Addendum v7) are reported as their own Holm family; each
member's test MRR and member agreement are descriptive. Comparing the
ensemble with each single context is not pre-registered and, if reported,
is labelled exploratory.

### Adding the fields changed no pool

Rebuilding every domain with the new item fields left all 35 pool and
example files byte-identical (five domains x L1-L4, retrieval, top-popular,
clean examples), so L1-L4 are the pools already checked in Addenda
v10-v13.

### Line endings and subset fingerprints

`write_subset` now writes Unix line endings on every platform. On Windows,
pandas had written "\r\n", so the laptop fingerprints recorded in Addenda
v10 and v12 (`6c8306d9`, `829a86b6`, `799cb04f`, `f1e1393c`) differed from
Kaggle's although the data were identical (confirmed for Film and TV:
removing the "\r" reproduces Kaggle's `b8f7dd5b` and `5829ac25`). The
fingerprints to check from now on, identical on both machines:

| Domain | Film | TV | Books | Music |
|---|---|---|---|---|
| Subset ratings SHA-256 (prefix) | `b8f7dd5b` | `5829ac25` | `2e41eaa4` | `ef5cee23` |

### Run plan

Two experiments x five domains x L1-L4, shuffled candidates, model
`qwen2.5:3b-instruct`, the session sizes of Addendum v8 (500 L2 sessions;
300 for L1 and L3; L4 on the matchable part of those 300). Six kernels:

    python kaggle/build_kernel.py --username <you> --experiment <strategy|context2b> --domains <pair> --pools random,popularity_matched,attribute_matched,recency_matched --conditions shuffled

with `<pair>` one of `amazon_film,amazon_tv`, `amazon_books,amazon_music`
and `amazon_games` (a single domain is split over both GPUs). Estimated from
the earlier runs (about 12.5 s per session per GPU with 8 members): about
5-6 h per paired strategy kernel, 6-7 h per paired context2b kernel (five
members), about half that for Games alone; roughly 30 GPU hours in total.

## Addendum v16: Shared GPU Work Queue on Kaggle

Recorded 2026-09-30, before any Experiment 2b run completed. An execution
change only: no model call, prompt, pool, session or analysis changes.

### Why

Up to v15 a two-domain kernel gave each domain one GPU and waited at every
ladder level for the slower domain before starting the next, so one GPU sat
idle whenever the two domains differed in run time (e.g. at L4, where Film
has 82% and TV 67% of sessions matchable). A single-domain kernel split each
level evenly and had the same wait at every level.

### Method (`kaggle/pilot_job.py`)

- Each (domain, level) run of the pre-sampled pools is cut into work units
  of 25 sessions. All units of the kernel, in plan order (L1, L2, L3, L4,
  domains alternating within a level), go into one queue.
- One Ollama server per GPU; one worker per server takes the next unit as
  soon as its GPU is free, across domains and levels. A GPU is idle only
  during the last unit of the whole kernel.
- A level is merged and analysed as soon as its units are done, while the
  GPUs continue with the next level.
- Results are exactly those of one unsplit run: sessions are independent,
  each (session, member) pair has its own shuffle seed, and the merged
  trials file is written in session order, as `run_ensemble.py` writes it.
- The runtime budget (660 minutes) is now shared: each unit may use what
  is left of it, instead of a fixed share per level.
- Kaggle limits kernel titles to 50 characters; longer names now become
  `llm-reco-<setup>` (e.g. `llm-reco-3b-context2b-ladder-l4-film-tv`).

## Addendum v17: RWRA Against Each Context (Exploratory)

Recorded 2026-09-30, after the Experiment 2b Film/TV results were seen
and before the Books, Music and Games results were available.

### Why

The pre-registered comparisons test RWRA against one single context, the
one preselected on validation. With five members that are each close to
random, the preselected member is often not the best one on test, so the
question "is the ensemble better than each context on its own?" is not
answered by them.

### Method (`evaluate_debiased.py`, `rwra_vs_member_comparisons`)

On the same test sessions (all members parsed) and with no new model
calls: RWRA against each member alone, one paired comparison per member
(sign-flip permutation test on reciprocal rank, bootstrap 95% CI), Holm
across the members of one domain and ladder level. With
`--exclude-member`, RWRA is the recomputed one and only the remaining
members are compared.

This is exploratory, as Addendum v15 says of any ensemble-versus-each-
context comparison: it is not part of either pre-registered family, it is
reported with that label, and it does not change the primary conclusions.
For Film and TV it is computed after their results were seen.

## Addendum v18: Experiment 2b Results (Five Domains, L1-L4)

Recorded 2026-09-30, after the runs. Results only; no design change.

### Runs (`results/pilot_3b_context2b_ladder_l4_2026-09-30/`)

Three Kaggle kernels (T4 x2, `qwen2.5:3b-instruct`, model digest as
frozen, shuffled candidates, the v15 sizes): Film/TV (203 min, old static
GPU split), Books/Music (245 min) and Games (111 min), both with the v16
work queue. Subset fingerprints match v15 (`b8f7dd5b`, `5829ac25`,
`2e41eaa4`, `ef5cee23`). Every planned session was scored, none failed;
4 sessions have one member unparsed and are left out of the test
comparisons as usual. Prompts stayed within the context window.
`*_debiased.json` is written by the kernel; `*_debiased_v17.json` is the
same evaluation rerun locally with the Addendum v17 comparisons added. It
reproduces every kernel number exactly. Ollama server logs (1.1 GB) are
not kept.

### Pre-registered comparisons (test split, MRR; random = 0.180; * Holm p < 0.05)

| Domain | L | n | Single (pick) | RWRA | Debiased | RWRA - single | Debiased - single | item-KNN |
|---|---|---|---|---|---|---|---|---|
| Games | L1 | 191 | 0.217 (personal) | 0.231 | 0.231 | +0.014 | +0.014 | 0.582 |
| Games | L2 | 326 | 0.192 (personal) | 0.188 | 0.208 | -0.004 | +0.016 | 0.462 |
| Games | L3 | 190 | 0.183 (content) | 0.208 | 0.180 | +0.025 | -0.003 | 0.384 |
| Games | L4 | 133 | 0.200 (personal) | 0.212 | 0.224 | +0.013 | +0.024 | 0.354 |
| Film | L1 | 217 | 0.191 (content) | 0.187 | 0.217 | -0.005 | +0.026 | 0.444 |
| Film | L2 | 358 | 0.180 (format) | 0.210 | 0.213 | +0.031* | +0.033* | 0.407 |
| Film | L3 | 217 | 0.183 (content) | 0.194 | 0.190 | +0.011 | +0.007 | 0.390 |
| Film | L4 | 178 | 0.183 (format) | 0.174 | 0.195 | -0.010 | +0.011 | 0.389 |
| TV | L1 | 214 | 0.182 (personal) | 0.228 | 0.238 | +0.047* | +0.056* | 0.589 |
| TV | L2 | 343 | 0.190 (content) | 0.224 | 0.232 | +0.035* | +0.043* | 0.573 |
| TV | L3 | 214 | 0.184 (format) | 0.217 | 0.224 | +0.033 | +0.040 | 0.549 |
| TV | L4 | 135 | 0.163 (subgenre) | 0.171 | 0.185 | +0.007 | +0.022 | 0.563 |
| Books | L1 | 226 | 0.226 (personal) | 0.231 | 0.236 | +0.005 | +0.009 | 0.568 |
| Books | L2 | 370 | 0.188 (format) | 0.208 | 0.220 | +0.020 | +0.032* | 0.508 |
| Books | L3 | 226 | 0.187 (content) | 0.195 | 0.191 | +0.007 | +0.004 | 0.458 |
| Books | L4 | 166 | 0.189 (crowd) | 0.182 | 0.204 | -0.007 | +0.015 | 0.426 |
| Music | L1 | 199 | 0.252 (subgenre) | 0.278 | 0.286 | +0.026 | +0.034 | 0.553 |
| Music | L2 | 339 | 0.236 (personal) | 0.243 | 0.261 | +0.007 | +0.025 | 0.510 |
| Music | L3 | 198 | 0.179 (crowd) | 0.194 | 0.196 | +0.015 | +0.016 | 0.477 |
| Music | L4 | 158 | 0.183 (subgenre) | 0.194 | 0.184 | +0.010 | +0.001 | 0.462 |

- Each context alone is close to random (0.15-0.25). RWRA beats the
  preselected context in 3 of 20 cells (Film L2, TV L1, TV L2), the
  debiased ensemble in 4 (the same and Books L2); nothing is significant
  at L3 or L4.
- Against the naive mean: the debiased ensemble is higher in Games L2,
  Film L1, Books L2 and Music L2 and lower in Games L3 (-0.028); RWRA is
  higher in Film L2 (+0.009) and lower in Film L4 (-0.008).
- The debiased ensemble has the higher MRR of the two ensembles in 15 of
  20 cells.
- Hybrid test: the LLM adds nothing to the non-LLM blend in any cell.
- Member agreement (tau-b) is -0.004 to +0.013 everywhere. This is also
  true of the Experiment 1 strategy prompts (0.003-0.013), whose ensemble
  does give large gains, so low agreement alone does not show that the
  context is ignored.
- Addendum v15's expectation that sub-genre and format would be
  informative on Books is not borne out (format 0.169 at Books L1).

### RWRA against each context (exploratory, Addendum v17)

RWRA is above the preselected context mostly at L1-L2, but after Holm
across the five contexts it is significantly better than a single context
in 8 of 100 comparisons: Music L1 and L2 (content, crowd, format), Games
L1 (format) and Books L1 (format). These are the weaker contexts of each
cell (in Games L1 and Books L1 the weakest); RWRA is never significantly
better than the best context of a cell, and not better than any context
in Film, TV, or at L3-L4.

## Addendum v19: Semantic Context Against Title Only (Exploratory)

Recorded 2026-09-30, after the Experiment 1 and 2b results were seen and
before this comparison was computed.

### Why

Experiment 2b shows each semantic context close to random, but not whether
adding the context changes anything compared with showing the title only.
Experiment 1 includes that reference: member
`baseline_scores_v1:context_title_v1`, the same scoring prompt as the five
Experiment 2b members, with the title as the only item context.

### Data

Games, Film and TV at L1-L3, the cells where both experiments ran. In each
of them Experiment 1 scored every Experiment 2b session with identical
candidates and target (checked: 3,600 of 3,600 sessions), with the same
model digest (`357c53fb659c`), Ollama client and context length. Each
(session, member) pair has its own shuffle seed, so the title member's
candidate order does not depend on which run it was in. L4, Books and Music
have no Experiment 1 run and are not covered.

### Method (`scripts/compare_context_title.py`)

Test-split sessions where the title member and all five contexts parsed.
Two families, each Holm-corrected within a domain and level, with the
paired sign-flip test on reciprocal rank and a bootstrap 95% CI:

1. Each context alone against title only (five comparisons).
2. The two Experiment 2b ensembles (RWRA as recorded, and the debiased
   ensemble fitted on the validation sessions) against title only.

Both are exploratory. They are reported with that label and do not change
the pre-registered conclusions.

### Results (`results/pilot_3b_context2b_ladder_l4_2026-09-30/context_vs_title/`)

Test split, MRR (difference to title only); **bold**: Holm p < 0.05
within its family; random = 0.180.

| Domain | L | n | Title only | content | crowd | personal | subgenre | format | RWRA | Debiased |
|---|---|---|---|---|---|---|---|---|---|---|
| Games | L1 | 191 | 0.219 | 0.201 (-0.018) | 0.200 (-0.019) | 0.217 (-0.002) | 0.181 (-0.039) | 0.177 (-0.042) | 0.231 (+0.012) | 0.231 (+0.011) |
| Games | L2 | 326 | 0.205 | 0.197 (-0.008) | **0.172 (-0.034)** | 0.192 (-0.014) | 0.190 (-0.015) | **0.167 (-0.038)** | 0.188 (-0.017) | 0.208 (+0.002) |
| Games | L3 | 190 | 0.208 | 0.183 (-0.025) | 0.195 (-0.013) | 0.173 (-0.035) | 0.176 (-0.032) | 0.180 (-0.028) | 0.208 (-0.000) | 0.180 (-0.028) |
| Film | L1 | 217 | 0.197 | 0.191 (-0.005) | 0.177 (-0.020) | 0.190 (-0.007) | 0.190 (-0.007) | 0.181 (-0.016) | 0.187 (-0.010) | 0.217 (+0.021) |
| Film | L2 | 358 | 0.187 | 0.183 (-0.004) | 0.186 (-0.001) | 0.197 (+0.010) | 0.188 (+0.001) | 0.180 (-0.008) | 0.210 (+0.023) | 0.213 (+0.026) |
| Film | L3 | 217 | 0.184 | 0.183 (-0.001) | 0.180 (-0.003) | 0.185 (+0.001) | 0.181 (-0.003) | 0.183 (-0.000) | 0.194 (+0.011) | 0.190 (+0.007) |
| TV | L1 | 214 | 0.208 | 0.196 (-0.012) | 0.201 (-0.008) | 0.182 (-0.027) | 0.229 (+0.021) | 0.196 (-0.013) | 0.228 (+0.020) | 0.238 (+0.030) |
| TV | L2 | 342 | 0.218 | 0.189 (-0.029) | 0.203 (-0.015) | 0.206 (-0.013) | 0.196 (-0.023) | 0.195 (-0.023) | 0.224 (+0.006) | 0.232 (+0.014) |
| TV | L3 | 214 | 0.180 | 0.208 (+0.029) | 0.205 (+0.026) | 0.186 (+0.007) | 0.199 (+0.019) | 0.184 (+0.004) | **0.217 (+0.037)** | **0.224 (+0.044)** |

- No context alone is significantly better than title only (0 of 45).
  36 of 45 differences are negative, all 15 on Games, where two are
  significantly worse (L2 crowd -0.034, format -0.038).
- The context ensembles beat title only significantly in one of 9 cells
  (TV L3: RWRA +0.037, debiased +0.044); elsewhere -0.028 to +0.030.
- Title only is itself close to random (0.180-0.219). Adding semantic
  fields does not give the 3B model usable signal; on Games it lowers
  accuracy.
- The context-ensemble cells in v18 with significant gains over the
  preselected context (Film L2, TV L1, TV L2) are not significant against
  title only: those gains come from the preselected context being below
  title only, not from the ensemble exceeding what the title alone gives.
- The TV test sessions differ from the v18 set by one (342 vs 343): the
  title member did not parse on that session.

## Addendum v20: Experiment 3, Grounded Strategy Prompts

Recorded 2026-10-05, before any Experiment 3 run.

### Why

Experiment 1 shows that the eight strategy prompts barely agree (tau-b
0.003-0.013): which candidate ranks first depends on the wording, i.e. the
model drifts with the prompt. Experiment 2b shows that semantic item fields
do not reduce this or add accuracy on the 3B model (Addendum v19). The one
context that carried signal was the co-purchase context
(`context_collab_v2`, Addendum v14). Experiment 3 asks whether grounding
every prompt in that collaborative evidence reduces prompt-induced drift,
and whether the grounded LLM then adds anything over the evidence itself.

`context_collab_v2` stays retired from Experiment 2b, which measures
semantic context. Here it is used on purpose as grounding evidence, not as
a description of the item, and is reported as a separate experiment.

### Design (`build_kernel.py --experiment grounded`)

- Members: the eight Experiment 1 prompts (`STRATEGY_PROMPT_SET`), each
  with `context_collab_v2` in place of `context_title_v1`. Wording, model
  digest, decoding, output schema and parser are unchanged.
- Same sessions and candidates as Experiment 1, L1-L3 (`random`,
  `popularity_matched`, `attribute_matched`), with that run's sizes:
  Film and TV 600 sessions per level (`--sessions 600 --ladder-sessions
  600`, `results/pilot_3b_strategy_film_tv_2026-09-29/`); Games 500 at L2
  and 300 at L1 and L3 (`--sessions 500 --ladder-sessions 300`,
  `results/pilot_3b_strategy_ladder_2026-09-29/`).
- Same candidate order: `run_ensemble.py --shuffle-key-context
  context_title_v1` seeds each (session, prompt) shuffle with the title
  context, so every grounded prompt sees exactly the order it saw in
  Experiment 1. The only change per prompt is the item context. The
  comparison script counts any session where the order differs.
- Commands (two kernels; a kernel takes at most two domains):

      python kaggle/build_kernel.py --username <you> --experiment grounded --domains amazon_film,amazon_tv --pools random,popularity_matched,attribute_matched --conditions shuffled --sessions 600 --ladder-sessions 600
      python kaggle/build_kernel.py --username <you> --experiment grounded --domains amazon_games --pools random,popularity_matched,attribute_matched --conditions shuffled --sessions 500 --ladder-sessions 300

  Estimated from the co-purchase member's latency in Experiment 2 (1.68 s
  per call on Film/TV against 1.36 s for title only): about 7-7.5 h for
  Film/TV and 2.5-3 h for Games.

- Second model (added 2026-10-05, after the 3B Games results and before any
  7B grounded run): the same design with `--model qwen2.5:7b-instruct`,
  paired with the 7B Experiment 1 runs
  (`results/pilot_7b_strategy_film_tv_2026-10-01/`,
  `results/pilot_7b_strategy_ladder_2026-10-01/`, model digest
  `845dbda0ea48`). Those ran 500 sessions at L2 and 300 at L1 and L3 in all
  three domains, so both 7B kernels use `--sessions 500 --ladder-sessions
  300`. Same comparisons and Holm families as for 3B. Estimated from the
  7B Experiment 1 run times (7.9 h Film/TV, 5.1 h Games) plus the longer
  grounded prompts: about 9.5-10 h and 6-6.5 h.

### Pre-registered comparisons (`scripts/compare_grounding.py`, per domain and level, test split)

Sessions where all sixteen members (8 title, 8 grounded) parsed. Paired
sign-flip test with a paired bootstrap 95% CI.

Primary (Holm across the three):

1. Drift: each session's mean pairwise tau-b between the eight members on
   raw scores, grounded vs title only.
2. RWRA grounded vs RWRA title only (reciprocal rank).
3. RWRA grounded vs item-KNN alone (reciprocal rank). The grounding context
   is built from the same co-purchase cosine, so this asks whether the LLM
   adds anything over its evidence.

Secondary (Holm across the two): debiased ensemble grounded vs title only,
and debiased ensemble grounded vs item-KNN. Per prompt (Holm across the
eight): each prompt grounded vs the same prompt with title only.

The kernel also writes the usual `evaluate_debiased.py` and
`evaluate_hybrid.py` reports for the grounded run alone.

### How the results will be read

- Agreement up and RWRA above title only, but not above item-KNN: grounding
  reduces drift, and the gain comes from the evidence, not from the LLM.
- Agreement up and RWRA above item-KNN: the grounded LLM adds value.
- Agreement unchanged: the 3B model does not use the evidence consistently
  across prompts.

## Addendum v21: Experiment 3 Results, 3B (Games, Film, TV, L1-L3)

Recorded 2026-10-05, after the 3B runs; the 7B section was added
2026-10-06, after the 7B runs. Results only; no design change.

### Runs

Two Kaggle kernels (T4 x2, `qwen2.5:3b-instruct`, digest `357c53fb659c`,
shuffled candidates, v16 work queue), both started 2026-10-05 05:59 UTC:
Games 134 min (`results/pilot_3b_grounded_ladder_games_2026-10-05/`), Film/TV
360 min (`results/pilot_3b_grounded_film_tv_2026-10-05/`). Every planned
session was scored; prompts stayed within the context window. In every
compared session each grounded prompt saw exactly the candidate order it saw
in Experiment 1 (0 mismatches in all nine cells). Ollama server logs are not
kept. Comparisons: `grounded_vs_title/` in each directory.

### Pre-registered comparisons (test split; * Holm p < 0.05; random MRR = 0.180)

Agreement is the mean pairwise tau-b between the eight prompts (higher means
less drift); the other columns are MRR. "Prompts up" counts prompts
significantly better grounded than with title only (Holm across the eight).
LLM weight is the validation-fitted weight of the debiased grounded ensemble
in the hybrid (0 = the LLM adds nothing to the non-LLM blend).

| Domain | L | n | Agreement | RWRA | Debiased | item-KNN | RWRA - item-KNN | Prompts up | LLM weight |
|---|---|---|---|---|---|---|---|---|---|
| Games | L1 | 191 | 0.010 -> 0.115* | 0.315 -> 0.441* | 0.304 -> 0.461* | 0.582 | -0.140* | 7/8 | 0.0 |
| Games | L2 | 323 | 0.007 -> 0.088* | 0.244 -> 0.347* | 0.265 -> 0.368* | 0.463 | -0.116* | 8/8 | 0.0 |
| Games | L3 | 190 | 0.007 -> 0.082* | 0.257 -> 0.296 | 0.250 -> 0.292 | 0.380 | -0.084* | 1/8 | 0.0 |
| Film | L1 | 423 | 0.004 -> 0.098* | 0.220 -> 0.321* | 0.219 -> 0.317* | 0.406 | -0.084* | 7/8 | 0.0 |
| Film | L2 | 423 | 0.006 -> 0.088* | 0.231 -> 0.301* | 0.232 -> 0.303* | 0.394 | -0.094* | 4/8 | 0.2 |
| Film | L3 | 420 | 0.003 -> 0.089* | 0.228 -> 0.299* | 0.216 -> 0.302* | 0.365 | -0.067* | 6/8 | 0.2 |
| TV | L1 | 411 | 0.011 -> 0.107* | 0.288 -> 0.429* | 0.312 -> 0.451* | 0.604 | -0.175* | 7/8 | 0.2 |
| TV | L2 | 411 | 0.011 -> 0.100* | 0.308 -> 0.422* | 0.348 -> 0.428* | 0.592 | -0.170* | 7/8 | 0.2 |
| TV | L3 | 410 | 0.010 -> 0.100* | 0.288 -> 0.400* | 0.313 -> 0.409* | 0.571 | -0.171* | 8/8 | 0.0 |

- Drift: grounding raises agreement in all nine cells (from 0.003-0.011
  to 0.082-0.115, roughly tenfold), each significant.
- Accuracy: grounded RWRA beats title-only RWRA in 8 of 9 cells (+0.07 to
  +0.14 MRR); Games L3 is +0.039, not significant. The debiased ensemble
  shows the same pattern. Most single prompts improve too (55 of 72).
- Against the evidence: grounded RWRA is significantly below item-KNN alone
  in all nine cells (-0.067 to -0.175). In the hybrid the LLM gets weight 0
  or 0.2, and hybrid vs the non-LLM blend is never significant (largest
  difference +0.006, Film L2, p = 0.22).
- Reading (as set out in Addendum v20): grounding in collaborative evidence
  reduces prompt-induced drift and improves the LLM, but the gain comes from
  the evidence: the 3B model does not reach the ranker that supplies it.

### 7B (Games, Film, TV, L1-L3)

Two kernels (`qwen2.5:7b-instruct`, digest `845dbda0ea48`, the same as the
7B Experiment 1 runs), 500 sessions at L2 and 300 at L1 and L3: Games 12:01-
17:25 UTC (`results/pilot_7b_grounded_ladder_games_2026-10-05/`), Film/TV
09:50-18:20 UTC (`results/pilot_7b_grounded_film_tv_2026-10-05/`). Every
planned session was scored; 0 candidate-order mismatches in all nine cells.
Paired with `results/pilot_7b_strategy_ladder_2026-10-01/` and
`results/pilot_7b_strategy_film_tv_2026-10-01/`. "Hybrid" is the hybrid
minus the non-LLM blend (the pre-registered `evaluate_hybrid.py` test, its
own family).

| Domain | L | n | Agreement | RWRA | Debiased | item-KNN | RWRA - item-KNN | Prompts up | LLM weight | Hybrid |
|---|---|---|---|---|---|---|---|---|---|---|
| Games | L1 | 191 | 0.085 -> 0.201* | 0.402 -> 0.508* | 0.408 -> 0.500* | 0.582 | -0.074* | 2/8 | 0.0 | +0.000 |
| Games | L2 | 326 | 0.095 -> 0.217* | 0.335 -> 0.366 | 0.338 -> 0.393* | 0.462 | -0.096* | 7/8 | 0.0 | +0.000 |
| Games | L3 | 191 | 0.109 -> 0.231* | 0.261 -> 0.273 | 0.253 -> 0.306* | 0.384 | -0.111* | 2/8 | 0.0 | +0.000 |
| Film | L1 | 217 | 0.104 -> 0.234* | 0.351 -> 0.384 | 0.361 -> 0.395 | 0.444 | -0.061* | 0/8 | 0.1 | +0.010* |
| Film | L2 | 358 | 0.097 -> 0.230* | 0.313 -> 0.355* | 0.306 -> 0.354* | 0.407 | -0.052* | 4/8 | 0.1 | +0.005 |
| Film | L3 | 217 | 0.101 -> 0.232* | 0.347 -> 0.346 | 0.360 -> 0.337 | 0.390 | -0.044 | 0/8 | 0.3 | +0.016* |
| TV | L1 | 214 | 0.101 -> 0.208* | 0.472 -> 0.450 | 0.483 -> 0.454 | 0.589 | -0.139* | 0/8 | 0.9 | +0.021 |
| TV | L2 | 343 | 0.106 -> 0.214* | 0.466 -> 0.446 | 0.466 -> 0.462 | 0.573 | -0.127* | 2/8 | 0.2 | -0.005* |
| TV | L3 | 214 | 0.117 -> 0.211* | 0.413 -> 0.432 | 0.426 -> 0.436 | 0.549 | -0.116* | 0/8 | 0.1 | -0.001 |

- Drift: 7B prompts already agree about ten times more than 3B with title
  only (0.085-0.117 vs 0.003-0.011); grounding roughly doubles agreement
  again, significant in all nine cells.
- Accuracy: grounded RWRA beats title-only RWRA in 2 of 9 cells (Games L1,
  Film L2); the debiased ensemble in 4 (Games L1-L3, Film L2). On TV the
  ensembles do not change significantly (-0.02 to +0.02). No single prompt
  is significantly worse grounded in any cell; on Film and TV the eight
  prompts gain +0.02 to +0.05 on average but mostly not significantly.
  Grounding makes the 7B prompts more alike, which leaves the ensemble less
  to gain from combining them.
- Against the evidence: grounded RWRA stays below item-KNN in all nine
  cells, significantly in eight (-0.044 to -0.139; Film L3 not
  significant). The gap is smaller than for 3B in six of nine cells (all
  of Games and Film).
- Hybrid: the 7B grounded LLM adds a small significant gain to the non-LLM
  blend in Film L1 (+0.010) and Film L3 (+0.016) and a small significant
  loss in TV L2 (-0.005, the validation-fitted weight not carrying to
  test); elsewhere no difference. For 3B no cell was significant.
- Reading: for 3B, grounding is the larger effect (drift and accuracy);
  for 7B it still reduces drift, but the accuracy gain shrinks because 7B
  already uses the titles better. Neither model reaches item-KNN; only the
  7B model adds anything measurable on top of the non-LLM rankers, and only
  in two Film cells.

## Addendum v22: Tie-preserving aggregation and flat-answer calibration

Recorded 2026-10-08 after inspection of the existing results. This is an
exploratory correctness and sensitivity analysis, not a preregistration or an
untouched confirmatory evaluation. The original trial and result files are
retained unchanged.

Two implementation corrections apply to future runs and reevaluations:

1. RWRA calculates Kendall tau-b on candidate-aligned score vectors, preserving
   ties. Constant vectors contribute zero pairwise agreement; a zero total of
   shifted weights falls back to uniform weights. New trials record
   `rwra_protocol=aligned_score_tau_b_v2`. The old strict-permutation weighting
   helper remains explicitly marked legacy for historical reproduction.
2. Slot calibration leaves constant answers at zero, preventing unequal slot
   corrections from manufacturing an item preference. Nonconstant answers and
   validation fitting retain their previous behavior. New evaluation summaries
   record `calibration_protocol=flat_safe_slot_v2`. Recorded RWRA vectors remain
   historical unless explicitly recomputed.

The CPU-only script `scripts/explore_aggregation.py` compares nine combiners
and a rebuilt item-KNN reference on 36 saved model/domain/level/context cells:
Qwen2.5 3B and 7B, Games/Film/TV, L1-L3, title-only and grounded. Complete test
histories are identical across methods within each cell. Slot priors and
partial-correction selection use validation only. RRF uses k=60 and midranks
for ties; partial correction uses the flat safeguard and a fixed five-point
lambda grid. No new inference is performed.

Equal-cell macro MRR: historical debiased 0.356521, flat-safe debiased 0.356247,
validation-selected partial correction 0.355485, historical RWRA 0.348851,
corrected RWRA 0.347639, naive mean 0.346675, raw RRF 0.342225,
historical-corrected-score RRF 0.334432, and item-KNN 0.485486.

No tested alternative combiner improves over historical debiasing
significantly in any cell at unadjusted p<0.05. This is evidence about these
methods on these saved outputs, not proof that aggregation cannot improve
accuracy. The flat safeguard has one negative raw-p comparison (3B TV L2,
title), which is not significant after the within-cell Holm correction.
Correctness takes priority over retaining the historical macro advantage.

Results, confidence intervals, input fingerprints and raw/within-cell/study
Holm p-values are in `results/exploratory_aggregation_2026-10-08/`.
The macro means are descriptive: users and conditions overlap. Original
temporal-exposure, sampled-pool and strategy/order limitations remain, and no
claim of publication readiness is made by this addendum.

## Addendum v23: Experiment 3 on Llama 3.2 3B (second model family)

Recorded 2026-10-08, before any Llama run. A replication of the Addendum v20
design on a second model family, to test whether the Qwen findings are
specific to Qwen. The protocol is unchanged (static leave-one-out pools,
same sessions and candidates as the Qwen 3B runs); the design issues noted in
the 2026-10-08 review (temporal exposure, prompt/order confounding in Exp1
and Exp2b) are not addressed here and remain for a later redesigned protocol.

### Runs

- Model `llama3.2:3b` via Ollama, digest `a80c4f17acd5` (pinned in
  `kaggle/pilot_job.py`); temperature 0, top-p 1, same JSON score schema and
  parser. RWRA uses the Addendum v22 tie-preserving weights
  (`rwra_protocol=aligned_score_tau_b_v2`).
- Experiment 3 only (`--experiment grounded`): Film and TV at 600 sessions
  per level, Games at 500 (L2) and 300 (L1, L3) -- the Qwen 3B sizes, so
  every session matches a Qwen 3B session. Candidate order per (session,
  prompt) is keyed to the title context, as in v20.
- Kernels have their own names (`llm-reco-llama32-3b-...`), never a Qwen
  kernel's.

### Analysis

Without a Llama title-only (Experiment 1) run, the v20 grounded-vs-title
comparisons cannot be computed for Llama. Reported from these runs alone:
grounded RWRA, debiased and naive MRR; prompt agreement (tau-b); each
prompt's MRR; grounded ensembles against item-KNN (paired sign-flip, as in
v20); the hybrid test; the all-tied answer rate; and, descriptively, the same
quantities next to Qwen 3B grounded on the same sessions. A Llama
Experiment 1 run would complete the v20 primary comparisons.

### Added the same day, before any Llama result: Experiment 1 on Llama

The Llama title-only runs (`--experiment strategy`, the eight Experiment 1
prompts with `context_title_v1`) are added so the v20 primary comparisons can
be computed for Llama with `scripts/compare_grounding.py`, unchanged: Film
and TV at 600 sessions per level, Games at 500/300, as for Qwen 3B. Each
prompt's candidate order equals its order in the grounded run (the grounded
run keys its shuffle to `context_title_v1`). Pushed as GPU slots free up:
Film/TV first, then Games.

### Results (recorded 2026-10-09, after the four Llama runs)

Kernels on `swaralgaur09` (T4 x2, digest `a80c4f17acd5` as pinned):
grounded Games 02:36-04:56 and Film/TV 02:36-09:03 UTC on 2026-10-08; title
Games 16:46-18:41 and Film/TV 16:46-23:07 UTC. Every planned session was
scored; 0 candidate-order mismatches in all nine cells. Comparisons:
`grounded_vs_title/` in the two `pilot_llama32_3b_grounded_*` directories;
Llama vs Qwen 3B grounded on common sessions in
`pilot_llama32_3b_grounded_film_tv_2026-10-08/llama_vs_qwen3b_vs_itemknn.json`.

| Domain | L | n | Agreement | RWRA | Debiased | item-KNN | RWRA - item-KNN | Prompts up |
|---|---|---|---|---|---|---|---|---|
| Games | L1 | 191 | 0.002 -> 0.103* | 0.250 -> 0.441* | 0.236 -> 0.440* | 0.582 | -0.141* | 8/8 |
| Games | L2 | 325 | 0.010 -> 0.101* | 0.212 -> 0.362* | 0.217 -> 0.368* | 0.463 | -0.100* | 8/8 |
| Games | L3 | 190 | 0.009 -> 0.093* | 0.176 -> 0.319* | 0.190 -> 0.321* | 0.385 | -0.066* | 6/8 |
| Film | L1 | 427 | 0.014 -> 0.101* | 0.218 -> 0.321* | 0.213 -> 0.330* | 0.405 | -0.084* | 8/8 |
| Film | L2 | 427 | 0.015 -> 0.099* | 0.227 -> 0.297* | 0.231 -> 0.311* | 0.393 | -0.096* | 8/8 |
| Film | L3 | 427 | 0.015 -> 0.107* | 0.203 -> 0.312* | 0.206 -> 0.320* | 0.366 | -0.054* | 7/8 |
| TV | L1 | 412 | 0.014 -> 0.091* | 0.243 -> 0.461* | 0.244 -> 0.480* | 0.605 | -0.144* | 8/8 |
| TV | L2 | 412 | 0.012 -> 0.091* | 0.218 -> 0.421* | 0.229 -> 0.433* | 0.592 | -0.171* | 8/8 |
| TV | L3 | 412 | 0.011 -> 0.091* | 0.212 -> 0.393* | 0.227 -> 0.406* | 0.571 | -0.179* | 8/8 |

`*` Holm p < 0.05 in its v20 family. Llama's RWRA uses the v22 tie-preserving
weights, Qwen's recorded RWRA the original ones.

- Same pattern as Qwen 3B, slightly stronger: grounding raises agreement and
  RWRA in all nine cells (Qwen 3B: 9/9 and 8/9), and 69 of 72 single prompts
  improve significantly, none worsens.
- Grounded Llama stays significantly below item-KNN in all nine cells, and
  the hybrid gives no significant gain over the non-LLM blend in any cell.
- Llama vs Qwen 3B, both grounded, same sessions: no significant accuracy
  difference in any cell (debiased MRR differences -0.021 to +0.030).
- Llama gives an all-equal score vector in 8-20% of grounded answers, as
  Qwen 3B does.

## Addendum v24: Grounded debiased ensemble vs item-KNN with 13 candidates

Recorded 2026-10-09, before any 13-candidate LLM run.

### Question

Can the grounded debiased ensemble of Qwen2.5-3B beat item-KNN when each pool
has 13 candidates (target plus 12 negatives) instead of 20? Item-KNN is the
benchmark to beat. No comparison with the 20-candidate results is made.

### Design

- Model `qwen2.5:3b-instruct` (digest `357c53fb659c`), Experiment 3 members
  only (`--experiment grounded`: the eight strategy prompts with
  `context_collab_v2`), shuffled candidates, temperature 0.
- Pools built by `scripts/build_benchmark.py --pool-size 13` (seed 0), the
  same builder and sessions as the 20-candidate benchmark; kernels pass
  `--pool-size 13` (`kaggle/pilot_job.py` POOL_SIZE) and are named `...-p13`.
- Domains Games and Books; L1 random, L2 popularity-matched, L3
  attribute-matched; 500 sessions at L2 and 300 at L1 and L3.
- Shortcut checks on the local 13-candidate pools (`data/processed/p13/`,
  `check_benchmark.py`): popularity and inverse popularity are at the random
  level (MRR 0.244) on L2 for both domains. Random MRR with 13 candidates is
  0.245. Item-KNN MRR over 3,000 seeded test sessions: Games L1 0.629,
  L2 0.503, L3 0.458; Books L1 0.609, L2 0.552, L3 0.507.

### Pre-registered comparisons (`scripts/compare_with_item_knn.py`)

Test split, sessions where all eight prompts parsed. Primary: debiased
ensemble (validation slot priors, Addendum v22 flat-answer handling) vs
item-KNN, paired sign-flip test on reciprocal rank with a paired bootstrap
95% CI, Holm across the six domain x level cells. Secondary, Holm as its own
family: RWRA vs item-KNN. Also reported: naive mean, the all-tied answer
rate and the kernel's hybrid test. "Beats item-KNN" means a positive
difference with Holm p < 0.05; a non-significant difference is not evidence
that the two are equal.

## Addendum v25: The debiased ensemble becomes the primary method

Recorded 2026-10-09 by the author's decision, after the Experiment 1-3
results (v18-v23) and the exploratory aggregation comparison (v22) were seen.
This is a change of the proposed method, not a pre-registered result.

### Decision

The project's primary aggregation method is the **grounded debiased ensemble**
(z-score each prompt's scores within the session, subtract that prompt's
validation-fitted slot prior, average the prompts with equal weights; v7,
with the v22 flat-answer handling). RWRA is kept as a secondary comparison.

### Why

- RWRA's agreement weights stay close to uniform (prompt agreement is low),
  so RWRA behaves like the naive mean in almost every cell (v7, v17, v22).
- Across the 36 exploratory cells of v22 the debiased ensemble had the
  highest mean MRR of the nine aggregation variants; no variant was
  significantly better than it in any cell.
- The largest systematic error in the data is list-position bias, which the
  debiased ensemble targets and RWRA does not.

### What changes

- `scripts/compare_grounding.py`: the primary family is now agreement,
  debiased grounded vs title only, and debiased grounded vs item-KNN; RWRA
  moves to the secondary family. `--primary-method rwra` reproduces the
  v20-v23 reports exactly; those reports stay as recorded.
- Existing Experiment 3 cells (Qwen 3B, Qwen 7B, Llama 3B) are re-analysed
  with the debiased primary into `grounded_vs_title_debiased/` beside the
  original `grounded_vs_title/`. Because the primary method was chosen after
  seeing these data, the re-analysis is labelled post hoc.
- Addendum v24 (13 candidates) already names the debiased ensemble as its
  primary comparison and is unaffected.

### Results (recorded 2026-10-09, after both runs)

Kernels on `swaralgaur09`: Games 11:42-13:32, Books 11:42-13:13 UTC; digest
`357c53fb659c`, pool size 13, every planned session scored. The kernels'
pools match the local `data/processed/p13/` pools exactly (candidates and
targets, all six cells). Comparison:
`results/pilot_3b_grounded_p13_books_2026-10-09/debiased_vs_item_knn_p13.json`.

| Domain | L | n | Debiased | RWRA | Naive | item-KNN | Debiased - item-KNN [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|---|
| Games | L1 | 191 | 0.552 | 0.544 | 0.547 | 0.643 | -0.092 [-0.139, -0.046] | 0.0006 |
| Games | L2 | 326 | 0.461 | 0.450 | 0.444 | 0.533 | -0.072 [-0.110, -0.034] | 0.0006 |
| Games | L3 | 191 | 0.412 | 0.413 | 0.408 | 0.484 | -0.072 [-0.123, -0.022] | 0.0058 |
| Books | L1 | 226 | 0.528 | 0.519 | 0.517 | 0.621 | -0.093 [-0.135, -0.052] | 0.0006 |
| Books | L2 | 371 | 0.478 | 0.468 | 0.465 | 0.572 | -0.094 [-0.130, -0.059] | 0.0006 |
| Books | L3 | 226 | 0.417 | 0.408 | 0.408 | 0.529 | -0.111 [-0.156, -0.068] | 0.0006 |

Random MRR with 13 candidates is 0.245.

- The grounded debiased ensemble does not beat item-KNN in any cell; item-KNN
  is significantly better in all six (by 0.07-0.11 MRR). RWRA vs item-KNN is
  the same (all six significant).
- The debiased ensemble is the best of the three LLM aggregations in five of
  six cells (Games L3: RWRA 0.413 vs 0.412).
- Hybrid with the non-LLM blend: no significant gain in any cell (largest
  +0.005, Games L2, p = 0.27).
- All-tied answers: 7-9% (Games) and 12-16% (Books) of member answers.

## Addendum v26: Experiments 1 and 3 on Gemma 3 4B (Games)

Recorded 2026-10-09, before any Gemma run. A third model family on one
domain, to test whether the Qwen and Llama findings hold for Gemma. The
protocol is unchanged from v20/v23 (static leave-one-out pools, same Games
sessions and candidates as the Qwen 3B and Llama 3B runs); the design issues
noted in v23 remain.

### Runs

- Model `gemma3:4b` via Ollama, digest `68ceab7e468a` (pinned in
  `kaggle/pilot_job.py`); temperature 0, top-p 1, same JSON score schema and
  parser; RWRA with the v22 tie-preserving weights.
- Experiment 1 (`--experiment strategy`, title only) and Experiment 3
  (`--experiment grounded`, `context_collab_v2`) on Games only: L1 random and
  L3 attribute-matched at 300 sessions, L2 popularity-matched at 500. The
  grounded run keys its candidate order to `context_title_v1`, so each
  prompt sees the same order in both runs.
- Kernels `llm-reco-gemma3-4b-strategy-ladder-games` and
  `llm-reco-gemma3-4b-grounded-ladder-games` on `swaralgaur09`.

### Pre-registered comparisons

`scripts/compare_grounding.py` with the v25 debiased primary, per level:
agreement (tau-b), debiased grounded vs title only, debiased grounded vs
item-KNN (Holm across the three); RWRA as the secondary family; each prompt
grounded vs title only (Holm across eight). Descriptively, next to Qwen 3B
and Llama 3B on the same sessions.

Also, prospectively for Gemma (the rule was defined on 2026-10-09 in an
exploratory analysis of the Qwen 3B and Llama 3B grounded runs): the
evidence-only rule, which ranks candidates by the `context_collab_v2` fields
alone (score = 2 x link level, strong 3 / medium 2 / weak 1 / none 0, plus 1
if `follows` is not none), against the grounded debiased ensemble, paired
sign-flip test, Holm across the three levels. On Qwen 3B and Llama 3B this
rule scored above the grounded debiased ensemble in 9 and 8 of 9 cells.

## Addendum v27: Experiment 4, grounding with the evidence-rule score (Qwen 3B, Games)

Recorded 2026-10-10, before any Experiment 4 run. The evidence rule (v26)
was defined in exploratory analyses of the Experiment 3 runs, where a
simple sort of the grounding evidence ranked better than the grounded LLM
ensembles. Experiment 4 asks whether showing that score to the LLM helps it
use the evidence, while the LLM stays the only ranker: the score is prompt
content, never used to rank in code.

### Design

- Context `context_evidence_v1`: the `context_collab_v2` fields unchanged
  (`co_chosen_with`, `link`, `follows`) plus `evidence_score` = 2 x link
  level (strong 3, medium 2, weak 1, none 0) + 1 if `follows` names a
  history item, so 0 to 7 (`ContextFeatureBuilder.evidence_scores`). The
  context description in the prompt states this rule. History items show
  the title only, as in Experiment 3.
- Model `qwen2.5:3b-instruct` (digest `357c53fb659c`), the eight Experiment 1
  strategy prompts, temperature 0, `OLLAMA_NUM_PARALLEL=1` on each of the two
  T4 GPUs, as in Experiments 1 and 3.
- Games only, the Qwen 3B Experiment 1 and 3 sessions and candidates: L1
  random and L3 attribute-matched at 300 sessions, L2 popularity-matched at
  500. Candidate order per (session, prompt) is keyed to `context_title_v1`,
  so each prompt sees the same order in Experiments 1, 3 and 4.
- Kernel built with `--experiment evidence` (its own kernel name).

### Pre-registered comparisons (`scripts/compare_evidence_grounding.py`)

Test sessions where all eight prompts parsed in Experiments 4, 3 and 1.
Each run's debiased ensemble uses slot priors fitted on its own validation
sessions where all eight prompts parsed (complete-session policy).

- Primary, one Holm family over the six tests (two comparisons x three
  levels): (P1) Experiment 4 debiased vs Experiment 3 debiased; (P2)
  Experiment 4 debiased vs the evidence rule alone. Paired sign-flip test on
  reciprocal rank with a paired bootstrap 95% CI.
- Secondary, Holm across the three levels per comparison: Experiment 4 vs
  item-KNN; Experiment 4 vs Experiment 1 (title only).
- Descriptive: prompt agreement (tau-b) in Experiments 3 and 4, the all-tied
  answer share, and the share of sessions whose top candidate has the
  session's highest evidence score.

Reading: a significant positive P1 means the explicit score helps the LLM
use the evidence; a significant positive P2 means the LLM adds ranking
information beyond the score it is shown. A non-significant difference is
not evidence that two methods are equal.

## Addendum v28: Experiments 5 and 6 (Qwen 3B, Games)

Recorded 2026-10-10, before any Experiment 5 or 6 run and after the
Experiment 4 results (v27: the evidence score in the prompt did not change
accuracy). Both keep the LLM as the only ranker and use the v27 setup:
`qwen2.5:3b-instruct` (digest `357c53fb659c`), the eight strategy prompts,
temperature 0, the Games sessions and candidates of Experiments 1, 3 and 4
(L1 and L3 at 300 sessions, L2 at 500), candidate order per (session,
prompt) keyed to `context_title_v1`, and `OLLAMA_NUM_PARALLEL=1` on each of
the two T4 GPUs. They run as two kernels at the same time.

### Experiment 5: a sentence suggesting the evidence score be weighted

- Context `context_evidence_v2`: the Experiment 4 fields unchanged, plus,
  after every prompt's own instruction, the sentence: "Each candidate has an
  evidence_score from 0 to 7 showing how strongly other users connect it to
  this user's games. It is usually a good idea to give this score a lot of
  weight, because it reflects what similar users actually chose. When
  candidates have similar scores, consider which title fits the user's
  history best." Kernel `--experiment evidence_guided`.
- Diagnostic (not part of the comparisons): the first 100 L2 sessions are
  scored a second time, unchanged (`..._repeat`), to measure how much
  answers vary when nothing changes.

### Experiment 6: one letter, scored by its token probabilities

- The Experiment 3 context (`context_collab_v2`); candidates labelled A to T
  in presented order; each strategy prompt asks which single candidate fits
  (its wording in `CHOICE_INSTRUCTION_TEMPLATES`), and the model answers one
  token. The server returns the 20 most likely first tokens with their log
  probabilities (`logprobs`, `top_logprobs=20`). A letter's probability p is
  the sum over tokens equal to it after stripping white space (lowercase does
  not count); its score is 100 + 100 ln(p) / 30, clipped to 0..100, and 0 when
  the letter is not among the returned tokens. The kernel stops before any
  scoring if the server returns no log probabilities. Kernel `--experiment
  choice`.
- Diagnostic (not part of the comparisons): the first 100 L2 sessions are
  also run with the letters reversed (T at the top, A at the bottom,
  `..._reversed`), to see whether a letter itself moves the probabilities
  apart from the list position.

### Pre-registered comparisons (`scripts/compare_evidence_grounding.py`)

As in v27: test sessions where all eight prompts parsed in both runs
compared and in Experiment 1; debiased ensembles with slot priors fitted on
each run's own complete validation sessions; paired sign-flip test on
reciprocal rank with a paired bootstrap 95% CI.

- Experiment 5, primary (one Holm family of six): Experiment 5 vs
  Experiment 4 (`--evidence-context context_evidence_v2 --baseline-context
  context_evidence_v1`), and Experiment 5 vs the evidence rule alone, per
  level.
- Experiment 6, primary (its own Holm family of three): Experiment 6 vs
  Experiment 3 (`--evidence-context context_collab_v2 --baseline-context
  context_collab_v2`), per level. Secondary: vs the evidence rule.
- Secondary for both, Holm across levels per comparison: vs item-KNN and vs
  Experiment 1. Afterwards, both are compared with Experiments 1 and 3 on
  the same sessions.
- Descriptive for both: prompt agreement (tau-b); all-tied answers; the
  correct-and-stable shares (target in the top five of all eight prompts,
  of some, of none); for Experiment 5 the share of answers copying the
  evidence scores; for Experiment 6 how often the answer letters' combined
  probability is below 0.5, and how many letters are missing from the
  returned tokens.

A non-significant difference is not evidence that two methods are equal.

## Addendum v29: Experiment 7, the evidence rule as a strict sentence with letter answers (Qwen 3B, Games L2-L3)

Recorded 2026-10-10, before any Experiment 7 run and after the Experiment 4,
5 and 6 results were seen (v27, v28). The author's request: keep the
Experiment 3 grounding fields with no evidence score, state the evidence rule
in words as a strict instruction, and answer with the letter probabilities of
Experiment 6. The LLM stays the only ranker: the code does not use the rule to
rank.

### Design

- Context `context_evidence_v3`: the `context_collab_v2` fields unchanged
  (`co_chosen_with`, `link`, `follows`; no score), and after every prompt's
  instruction: "Use the evidence about other users strictly. A candidate with
  link=strong that also follows one of the user's recent games has the
  strongest evidence; next comes link=strong without follows; then
  link=medium with follows; then link=medium; then link=weak with follows;
  then link=weak; candidates with link=none have no evidence. You must choose
  a candidate from the strongest evidence group that is present. If several
  candidates are in that group, choose the one whose title fits the user's
  history best." This order is the v26 evidence rule.
- Answers as in Experiment 6: candidates labelled A to T, one letter, scored
  by its token probabilities (`--answer-format choice`, v28 rule).
- `qwen2.5:3b-instruct` (digest `357c53fb659c`), the eight strategy prompts
  in their letter wording, temperature 0, the Experiment 6 sessions,
  candidates and per-prompt orders. Games L2 (popularity-matched, 500
  sessions) and L3 (attribute-matched, 300) only; no diagnostic units.
  Kernel `--experiment strict_choice`.

### Pre-registered comparisons (`scripts/compare_evidence_grounding.py`,
`--evidence-context context_evidence_v3 --baseline-context context_collab_v2`)

Test sessions where all eight prompts parsed in Experiments 7, 6 and 1;
debiased ensembles with slot priors fitted on each run's complete validation
sessions; paired sign-flip test on reciprocal rank, paired bootstrap 95% CI.

- Primary, one Holm family of four (two comparisons x L2, L3): Experiment 7
  vs Experiment 6 (does the strict rule in words help?), and Experiment 7 vs
  the evidence rule alone (does the LLM add to the rule?).
- Secondary, Holm across the two levels per comparison: vs item-KNN and vs
  Experiment 1.
- Descriptive: MRR, HR@1/5/10 and NDCG@5/10; how often the top letter is a
  candidate in the session's strongest evidence group; prompt agreement.

A non-significant difference is not evidence that two methods are equal.

## Addendum v30: Experiments 1, 3 and 6 on Film, TV, Books and Music (Qwen 7B, Llama 3.2 1B)

Recorded 2026-10-10, before any of these runs. The author's plan: replicate
the three designs that define the final architecture (title only,
grounding, grounding with letter-probability answers) on four more domains
and two more model sizes. The evidence rule is not used, in prompts or in
the analysis.

### Runs

- Models: `qwen2.5:7b-instruct` (digest `845dbda0ea48`) and `llama3.2:1b`
  (digest `baf6a787fdff`, pinned in `kaggle/pilot_job.py`); temperature 0,
  `OLLAMA_NUM_PARALLEL=1` on each of the two T4 GPUs.
- Experiments: 1 (`--experiment strategy`, `context_title_v1`, written
  scores), 3 (`--experiment grounded`, `context_collab_v2`, written scores)
  and 6 (`--experiment choice`, `context_collab_v2`, one letter scored by its
  token probabilities, v28 rule). Experiments 3 and 6 key each prompt's
  candidate order to `context_title_v1`, so all three see the same orders.
- Domains Film, TV, Books, Music; L1 random and L3 attribute-matched at 300
  sessions, L2 popularity-matched at 500 (`--sessions 500 --ladder-sessions
  300`), the sample seed and pools of the earlier runs. Two domains per
  kernel (Film+TV, Books+Music).
- Reused, not rerun: Qwen 7B Experiments 1 (2026-10-01) and 3 (2026-10-05)
  on Film and TV, which used the same sessions, sizes and digest.
- Schedule (GPU quota): this week Qwen 7B Exp6 Film+TV, Exp3 and Exp6
  Books+Music, and Llama 1B Exp1, Exp3, Exp6 Film+TV; after the weekly reset
  Llama 1B Books+Music (three runs) and Qwen 7B Exp1 Books+Music. Results are
  analysed once all three experiments of a model x domain pair exist.
- Experiment 6's diagnostic reversed-letter units run as in v28.

### Pre-registered comparisons (`scripts/compare_experiments.py`)

Per model, on test sessions where all eight prompts parsed in both runs
compared; debiased ensembles with slot priors fitted on each run's complete
validation sessions; paired sign-flip test on reciprocal rank with a paired
bootstrap 95% CI.

- Primary, per model, one Holm family per comparison across the 12 domain x
  level cells: (P1) Experiment 3 vs Experiment 1 (does grounding help?);
  (P2) Experiment 6 vs Experiment 3 (do letter probabilities help?).
- Secondary, Holm across the 12 cells per comparison: Experiment 6 vs
  item-KNN; Experiment 3 vs item-KNN.
- Descriptive: MRR, HR@1/5/10, NDCG@5/10 for each experiment and item-KNN;
  RWRA and naive mean next to the debiased ensemble; prompt agreement
  (tau-b); all-tied answers and parse failures; for Experiment 6 the
  reversed-letter top-choice change rate; and, across model sizes, the same
  quantities next to Qwen 3B where it exists.

A non-significant difference is not evidence that two methods are equal.

## Addendum v30: Experiments 1, 3 and 6 on Film, TV, Books and Music (Qwen 7B, Llama 3.2 1B)

Recorded 2026-10-10, before any of these runs. The author's plan: replicate
the three designs of the final architecture (title only, grounding,
grounding with letter-probability answers) on four more domains and two more
model sizes. The evidence rule is not used, in prompts or in the analysis.

### Runs

- Models: `qwen2.5:7b-instruct` (digest `845dbda0ea48`) and `llama3.2:1b`
  (digest `baf6a787fdff`, pinned in `kaggle/pilot_job.py`); temperature 0.
- Experiments: 1 (`--experiment strategy`, `context_title_v1`, written
  scores), 3 (`--experiment grounded`, `context_collab_v2`, written scores)
  and 6 (`--experiment choice`, `context_collab_v2`, one letter scored by its
  token probabilities, v28 rule, with its 100 reversed-letter diagnostic L2
  sessions per domain). Experiments 3 and 6 key each prompt's candidate order
  to `context_title_v1`, so all three see the same orders.
- Domains Film, TV, Books, Music; L1 random and L3 attribute-matched at 300
  sessions, L2 popularity-matched at 500 (`--sessions 500 --ladder-sessions
  300`, sample seed 0). Two domains per kernel (Film+TV, Books+Music).
- New runs (eight kernels, two at a time): Qwen 7B Exp6 Film+TV; Qwen 7B Exp3
  and Exp6 Books+Music; Llama 1B Exp1, Exp3 and Exp6 Film+TV; Llama 1B Exp3
  and Exp6 Books+Music. Reused: Qwen 7B Exp1 (2026-10-01) and Exp3
  (2026-10-05) on Film+TV (same sessions, sizes and digest). Not run:
  Experiment 1 on Books+Music, for either model, by the author's decision
  (GPU quota), so P1 below covers Film and TV only.
- Serving: Qwen 7B Exp6 Film+TV keeps `OLLAMA_NUM_PARALLEL=1` (one prompt at
  a time per T4, 32k context), like the reused runs it is compared with. All
  other new runs serve four prompts at once per T4 (`--num-parallel 4`, four
  workers per GPU, 16k context per slot; prompts stay under 5k tokens), to
  fit the weekly GPU quota. Within each comparison below, both runs use the
  same setting. Batching can change a few answers slightly compared with
  one-at-a-time serving; the v28 finding that identical requests give
  identical answers applies to the unbatched setting only.

### Pre-registered comparisons (`scripts/compare_experiments.py`)

Per model, on test sessions where all eight prompts parsed in both runs
compared; debiased ensembles with slot priors fitted on each run's complete
validation sessions; paired sign-flip test on reciprocal rank with a paired
bootstrap 95% CI.

- Primary, per model, one Holm family per comparison across its cells:
  (P1) Experiment 3 vs Experiment 1, Film and TV x L1-L3 (6 cells: does
  grounding help?); (P2) Experiment 6 vs Experiment 3, four domains x L1-L3
  (12 cells: do letter probabilities help?).
- Secondary, Holm across the 12 cells per comparison: Experiment 6 vs
  item-KNN; Experiment 3 vs item-KNN.
- Descriptive: MRR, HR@1/5/10 and NDCG@5/10 for each experiment and item-KNN;
  RWRA and naive mean next to the debiased ensemble; prompt agreement
  (tau-b); all-tied answers and parse failures; for Experiment 6 the
  reversed-letter top-choice change rate; across model sizes, the same
  quantities next to Qwen 3B where it exists.

A non-significant difference is not evidence that two methods are equal.

## Addendum v31: Results of Addenda v26-v30 (recorded 2026-10-12)

All runs on `swaralgaur09` (Kaggle T4 x2), pinned digests matched in every
manifest, every planned session scored, 0 candidate-order mismatches where
checked. MRR is tie-aware; `*` marks Holm p < 0.05 in the pre-registered
family. Comparison outputs are next to each run or in `results/v30_analysis/`.

### v26: Gemma 3 4B, Games (Experiments 1 and 3)

Runs 2026-10-09: Exp1 15:41-18:45, Exp3 15:43-19:36 UTC.
`results/pilot_gemma3_4b_*_ladder_games_2026-10-09/`.

| L | n | Exp1 | Exp3 | Exp3-Exp1 | item-KNN | Exp3-KNN | Evidence rule | Exp3-rule |
|---|---|---|---|---|---|---|---|---|
| L1 | 187 | 0.365 | 0.477 | +0.112* | 0.573 | -0.096* | 0.557 | -0.080* |
| L2 | 322 | 0.283 | 0.360 | +0.077* | 0.461 | -0.101* | 0.405 | -0.047* |
| L3 | 186 | 0.224 | 0.321 | +0.097* | 0.385 | -0.064* | 0.320 | -0.001 |

Agreement (tau-b) rose 0.057->0.129, 0.075->0.159, 0.091->0.175 (all *);
single prompts improved in 8, 7 and 4 of 8, none worse; no all-tied answers.
The prospective evidence-rule comparison confirmed the exploratory finding.

### v27: Experiment 4, evidence score in the prompt (Qwen 3B, Games)

Run 2026-10-09 22:51 - 2026-10-10 01:11 UTC. `scripts/compare_evidence_grounding.py`
output `results/pilot_3b_evidence_ladder_games_2026-10-10/evidence_vs_grounded.json`.

| L | n | Exp4 | Exp3 | Exp4-Exp3 | Rule | Exp4-rule | item-KNN | Exp4-KNN |
|---|---|---|---|---|---|---|---|---|
| L1 | 190 | 0.445 | 0.463 | -0.018 | 0.569 | -0.124* | 0.584 | -0.140* |
| L2 | 322 | 0.349 | 0.361 | -0.012 | 0.402 | -0.052* | 0.461 | -0.112* |
| L3 | 190 | 0.292 | 0.297 | -0.005 | 0.317 | -0.025 | 0.380 | -0.089* |

Agreement rose (0.116->0.160, 0.087->0.104, 0.082->0.106); all-tied answers
15-18%; exact copies of the evidence scores 1-2% of answers.

### v28: Experiments 5 (suggestion sentence) and 6 (letter probabilities), Qwen 3B, Games

Runs 2026-10-10: Exp5 02:19-04:57, Exp6 02:19-03:15 UTC (Kaggle's Ollama
returned 20 top log probabilities on both GPUs).

| L | n | Exp5 | Exp4 | Exp5-Exp4 | Exp5-rule | Exp5-KNN |
|---|---|---|---|---|---|---|
| L1 | 190 | 0.466 | 0.445 | +0.022 | -0.103* | -0.118* |
| L2 | 322 | 0.353 | 0.349 | +0.004 | -0.048* | -0.108* |
| L3 | 190 | 0.271 | 0.292 | -0.020 | -0.045* | -0.109* |

| L | n | Exp6 | Exp3 | Exp6-Exp3 | Exp6-rule | Exp6-KNN |
|---|---|---|---|---|---|---|
| L1 | 191 | 0.485 | 0.461 | +0.024 | -0.081* | -0.097* |
| L2 | 323 | 0.386 | 0.363 | +0.023 | -0.018 | -0.077* |
| L3 | 190 | 0.327 | 0.297 | +0.030 | +0.011 | -0.053* |

Exp5 vs Exp4 and Exp6 vs Exp3 are not significant at any level. Exp6: no
all-tied answers (Exp3 13-18%), 2.4x faster. Diagnostics: repeating 100 L2
sessions unchanged gave identical answer text in 800/800 answers
(unbatched serving); reversing only the letters changed the top candidate in
60% of 800 answers with no significant change in mean RR (0.290 vs 0.281).

Deviation: the correct-and-stable shares were pre-registered as "target in
the top five of all prompts" with tie-aware HR@5 equal to 1. With written
scores, ties make that never true, so they are reported with HR@5 >= 0.5 per
prompt instead (Exp6 vs Exp3, L1/L2/L3: all prompts 10/4/3% vs 0%; no prompt
4/7/10% vs 17/19/19%).

### v29: Experiment 7, strict evidence rule in words with letters (Qwen 3B, Games L2-L3)

Run 2026-10-10 13:38-14:21 UTC.

| L | n | Exp7 | Exp6 | Exp7-Exp6 | Rule | Exp7-rule | Exp7-KNN |
|---|---|---|---|---|---|---|---|
| L2 | 323 | 0.365 | 0.386 | -0.021 | 0.403 | -0.038 | -0.097* |
| L3 | 190 | 0.313 | 0.327 | -0.014 | 0.317 | -0.003 | -0.067* |

The top candidate was in the strongest evidence group in 78-81% of sessions.

### v30: Film, TV, Books, Music (Qwen 7B, Llama 3.2 1B)

Runs 2026-10-10/11. Qwen 7B Exp6 Film+TV unbatched (2.1 h); all other new
runs four prompts per GPU (Qwen 7B Exp3 Books+Music 6.4 h, Exp6 2.2 h; Llama
1B 0.6-1.2 h each). Llama 1B Exp6 Books+Music was still running when this was
recorded; its results and the final 12-cell Llama 1B tests follow.

Qwen 7B, P1 (Exp3 vs Exp1, Film/TV, Holm over 6): +0.033, +0.048, -0.023
(Film L1-L3); -0.028, -0.005, +0.010 (TV): none significant. Grounding raised
HR@5 but lowered HR@1 for this model.

Qwen 7B, P2 (Exp6 vs Exp3, Holm over 12), L1/L2/L3: Film -0.039, -0.024,
-0.017; TV +0.055, +0.038, +0.015; Books +0.009, +0.032, +0.011; Music
-0.057, -0.018, +0.008: none significant (smallest Holm p 0.071). Prompt
agreement was higher with letters in all 12 cells.

Qwen 7B Exp6 vs item-KNN (MRR, Holm over 12): KNN better in Film, TV and
Music (all *); Books -0.037, -0.021, -0.025, not significant. Exp6 HR@5 and
HR@10 were above item-KNN in all 12 cells (descriptive).

Llama 1B, P1 (Film/TV, Holm over 6): +0.002, +0.020, +0.055, +0.031, +0.028,
+0.004, none significant; both runs near random (MRR 0.15-0.21; random
0.180; agreement about 0). Llama 1B, P2 interim (Film/TV only, Holm over 6):
Exp6 - Exp3 = +0.122, +0.133, +0.087, +0.229, +0.192, +0.142 (all *); Exp6
MRR 0.296-0.433, still below item-KNN in every cell (*).

## Addendum v32: Experiment 8, history ratings and an LLM second pass (Qwen 7B and Qwen 3B; Film, TV, Books, Music)

Revised 2026-10-12, before any Experiment 8 run: the two runs first
recorded (8a, both changes; 8b, the second pass alone over the Exp6
orders) are merged into one Experiment 8 with both changes and one
primary test; the 8b run is dropped. Revised again the same day, before any
run: Experiment 8 is extended to Film and TV and to Qwen 3B, with a Qwen 3B
Experiment 6 run on the four domains as its baseline (24 cells in all).

Recorded 2026-10-12, before any Experiment 8 run, after the v30 Qwen 7B
results were seen: the right answer was in the top five more often than with
item-KNN (HR@5 above item-KNN in all 12 cells) but first less often (HR@1
below item-KNN everywhere). Both changes keep the system zero-shot with the
LLM as the only ranker; nothing is trained.

### Changes

- (A) History ratings, context `context_collab_rated_v1`: candidate fields
  exactly as `context_collab_v2`; each recent history item (last 50) also
  shows the user's own training rating, e.g. `your_rating=2/5 (disliked)`
  (4-5 liked, 3 neutral, 1-2 disliked; `unknown` if missing). The target's
  rating is never shown.
- (B) Second pass, `scripts/rerank_top5.py`: the first-pass order is the
  debiased ensemble of the eight prompts (slot priors fitted on the run's
  complete validation sessions; ties by pool position). Its top five are
  shown twice, in a seeded order (sha256 of seed 0, session id) and its
  reverse, labelled A-E, with the same history and item fields as the first
  pass (collaborative fields computed over all 20 candidates), using the
  `baseline_scores_v1` letter instruction. The model answers one letter; each
  candidate's score is the mean of its two letter probabilities (v28 rule).
  The top five are reordered by that score (ties by first-pass order); places
  6-20 keep the first-pass order. A failed call keeps the first-pass order.
  Cost: two short calls per session on top of the eight.

### Runs (not launched when recorded)

- Models `qwen2.5:7b-instruct` (digest `845dbda0ea48`) and
  `qwen2.5:3b-instruct` (digest `357c53fb659c`), temperature 0, four prompts
  per GPU (`--num-parallel 4`). Domains Film, TV, Books and Music, L1-L3,
  the v30 sessions (500 at L2, 300 at L1 and L3).
- Experiment 8, kernel `--experiment rated_choice`, one kernel per model and
  domain pair (Books+Music, Film+TV): first pass with change A, then change B
  on its own first pass. One run gives both the first-pass order (written to
  `*_first_pass.jsonl`) and the final order.
- Experiment 6 baselines, scored with the same first-pass rule
  (`rerank_top5.py --first-pass-only`): Qwen 7B Books+Music from
  `results/pilot_7b_choice_books_music_np4_2026-10-10/` (stored in
  `results/v30_analysis/exp6_first_pass/`; its test MRR reproduces the v30
  Exp6 values exactly), Qwen 7B Film+TV from
  `results/pilot_7b_choice_film_tv_2026-10-10/` (run with one prompt per GPU,
  so batching differs from Experiment 8; recorded as a known difference),
  and new Qwen 3B Experiment 6 runs (`--experiment choice`, four prompts per
  GPU) on Books+Music and Film+TV.
- Six kernels, at most two at a time: Qwen 7B Exp8 (both pairs), then Qwen 3B
  Exp8 (both pairs), then Qwen 3B Exp6 (both pairs); about 12 GPU hours.

### Pre-registered comparisons (`scripts/compare_rerank.py`)

Test sessions present in both rankings compared; orders scored as strict
rankings (tie-aware metrics on 20..1); paired sign-flip test on reciprocal
rank with a paired bootstrap 95% CI; one Holm family per comparison and
model across its twelve domain x level cells.

- Primary (one test per cell): Experiment 8 final order vs Experiment 6
  (does Experiment 8 improve on Experiment 6?).
- Secondary: Experiment 8 final order vs item-KNN.
- Descriptive, from the same run, not used for any claim: Experiment 8
  first pass vs Experiment 6 (ratings alone) and Experiment 8 final vs its
  own first pass (what the second pass changed).
- Descriptive: MRR, HR@1/5/10, NDCG@5/10; share of sessions whose top
  candidate changed in the second pass; failed second passes; HR@1 is the
  quantity change B targets.

No setting is tuned on these data; the combination rule above is fixed. A
non-significant difference is not evidence that two methods are equal.

### Deviation recorded after the Qwen 7B Experiment 8 runs (2026-10-12)

The six Experiment 8 and Qwen 3B Experiment 6 kernels were built without
`--sessions 500`, so L2 has 300 sessions (not 500) and the L1/L3 subsets are
drawn from those 300. The Qwen 3B Exp8 and Exp6 runs use the same sessions.
For Qwen 7B, the Exp6 runs used 500 at L2, so the paired comparisons use the
sessions present in both runs (test sessions: 121-139 at L1/L3, 191-225 at
L2), which lowers power; the subset is fixed by the sampling seed, not by
results. Qwen 7B Film+TV Exp6 first-pass orders were computed with
`rerank_top5.py --first-pass-only` and stored in
`results/v30_analysis/exp6_first_pass/`.

### Results (2026-10-13; `results/v32_analysis/`)

- Qwen 7B, primary (Exp8 final vs Exp6, MRR): higher in all 12 cells,
  +0.029 to +0.083; Holm-significant in Film L1 (+0.083), Film L2 (+0.051)
  and TV L1 (+0.071). HR@1 rose in every cell (e.g. Film L1 0.19 -> 0.30).
  Secondary vs item-KNN: no Holm-significant difference in any cell; Exp8
  is above item-KNN on Books MRR at all three levels (+0.006 to +0.014).
- Qwen 3B, primary: higher in all 12 cells, +0.004 to +0.077;
  Holm-significant in Music L2 (+0.077) and TV L2 (+0.056). Secondary: below
  item-KNN in all 12 cells (Holm-significant in 7).
- Descriptive: ratings alone (Exp8 first pass vs Exp6) change MRR by -0.022
  to +0.032 (no cell significant, either model); the gain comes from the
  second pass, which changed the top candidate in 34-51% of Qwen 7B sessions;
  no second-pass call failed. GPU use: about 9.5 hours for the six kernels.

## Addendum v33: Experiment 8 on Games for every model

Recorded 2026-10-17, before any run, after the v32 results were seen.

- Experiment 8 exactly as in Addendum v32 (change A, history ratings,
  `context_collab_rated_v1`; change B, the second pass over the debiased top
  five) on Amazon Games, L1-L3, 500 sessions at L2 and 300 at L1 and L3 (the
  sessions of the earlier Games runs), four prompts per GPU, temperature 0.
- Models: Qwen 2.5 7B, Qwen 2.5 3B, Llama 3.2 3B, Gemma 3 4B, Llama 3.2 1B
  (pinned digests as in `kaggle/pilot_job.py`).
- Experiment 6 baselines on Games: the existing Qwen 3B run
  (`results/pilot_3b_choice_ladder_games_2026-10-10/`, one prompt per GPU,
  recorded as a known batching difference) and new runs
  (`--experiment choice`, four prompts per GPU) for the other four models.
- Comparisons as in v32 (`scripts/compare_rerank.py`; Exp6 orders by
  `rerank_top5.py --first-pass-only`): primary Exp8 final vs Exp6 per model,
  one Holm family per model across the three levels; secondary Exp8 final vs
  item-KNN; descriptive Exp8 first pass vs Exp6 and Exp8 final vs its own
  first pass. If a model returns no letter probabilities, its run stops at
  the start check and is reported as not run.

### Results (2026-10-19; `results/v32_analysis/games_*`)

Games, MRR, Exp8 final vs Exp6 (Holm across the three levels per model):

| Model | L1 | L2 | L3 |
|---|---|---|---|
| Qwen 7B | 0.513 vs 0.478 (+0.035, p=0.27) | 0.393 vs 0.378 (+0.014, p=0.65) | 0.346 vs 0.342 (+0.005, p=0.79) |
| Gemma 4B | 0.526 vs 0.495 (+0.032, p=0.40) | 0.427 vs 0.408 (+0.019, p=0.46) | 0.343 vs 0.346 (-0.003, p=0.89) |
| Qwen 3B | 0.526 vs 0.485 (+0.041, p=0.11) | 0.392 vs 0.387 (+0.005, p=0.76) | 0.344 vs 0.327 (+0.017, p=0.76) |
| Llama 3B | 0.547 vs 0.508 (+0.039, p=0.23) | 0.401 vs 0.404 (-0.003, p=1.00) | 0.323 vs 0.315 (+0.008, p=1.00) |
| Llama 1B | 0.382 vs 0.408 (-0.026, p=0.40) | 0.336 vs 0.359 (-0.022, p=0.40) | 0.256 vs 0.297 (-0.041, p=0.21) |

Item-KNN: 0.582 / 0.462 / 0.384. No primary comparison is significant on
Games. Exp8 is higher than Exp6 in 10 of 12 cells for the 3B-7B models,
mostly at L1; for Llama 1B it is lower at every level. Ratings alone
(Exp8 first pass vs Exp6) change MRR by -0.019 to +0.018, never
significantly. Every model stays below item-KNN on Games MRR (significant
for Qwen 7B L1-L2, Qwen 3B L1-L2, Llama 3B L2-L3 and Llama 1B at all
levels). No second-pass call failed. GPU use: about 13 hours for the nine
kernels.


## Addendum v34: complete Experiment 8 (Llama 3B, Gemma 4B, Llama 1B on Film, TV, Books, Music)

Recorded 2026-10-20, before any run, after the v32 and v33 results were seen.

- Experiment 8 exactly as in Addendum v32 for Llama 3.2 3B, Gemma 3 4B and
  Llama 3.2 1B on Film, TV, Books and Music, L1-L3, 500 sessions at L2 and
  300 at L1 and L3, four prompts per GPU, temperature 0, one kernel per model
  and domain pair (Film+TV, Books+Music).
- Experiment 6 baselines: new runs (`--experiment choice`, same settings) for
  Llama 3B and Gemma 4B on both pairs; for Llama 1B the existing v30 runs
  (`results/pilot_llama32_1b_choice_{film_tv,books_music}_np4_2026-10-10/`,
  same sessions and batching).
- Comparisons as in v32/v33 (`scripts/compare_rerank.py`): primary Exp8 final
  vs Exp6 per model, one Holm family per model across its twelve
  domain x level cells; secondary Exp8 final vs item-KNN; descriptive Exp8
  first pass vs Exp6 and Exp8 final vs its own first pass.
- Order: Llama 3B (Exp8 and Exp6, both pairs), Llama 1B Exp8 (both pairs),
  then Gemma 4B (Exp8 and Exp6, both pairs). Runs that do not fit this week's
  GPU quota wait for the weekly reset; results are reported per model once its
  baseline is complete.

### Amendment to v34 (2026-10-20, before any of the affected runs)

All v34 runs keep the v34 session counts (500 at L2, 300 at L1 and L3), so
every pair matches exactly and the Llama 1B runs match its existing Exp6
runs. A reduced-size plan considered earlier the same day was withdrawn
before any reduced run started. The Addendum v28 diagnostic chunks (letters
reversed on 100 L2 sessions) are skipped (`--extra-chunks 0`); they are not
part of any v34 comparison. All ten runs are queued this week, two
kernels at a time, in the order Llama 3B Film+TV, Gemma 4B Film+TV, Llama 1B,
Gemma 4B Books+Music; a run stopped by the GPU quota is reported as not run.

### Results (2026-10-21; `results/v32_analysis/{l3,g4,l1}_exp8_*.json`)

All ten v34 kernels completed at full size; no second-pass call failed.
Primary, Exp8 final vs Exp6 on Film, TV, Books, Music (Holm over 12 cells per
model):

- Llama 3B: higher in 8 of 12 cells (-0.016 to +0.051); significant in
  Film L3 (+0.051). Below item-KNN in all 12 (significant in 9).
- Gemma 4B: higher in 12 of 12 cells (+0.004 to +0.048); none significant
  (smallest p_holm 0.10). Above item-KNN in Film L3 (0.399 vs 0.390); below
  in the other 11 (significant in 5).
- Llama 1B: lower in 10 of 12 cells (-0.068 to +0.017); significantly lower in
  TV L1-L2 and Books L1-L3. The second look alone lowers MRR significantly in
  six cells. Below item-KNN in all 12.

Ratings alone (Exp8 first pass vs Exp6) are not significant in any cell for
any model. Together with v32 and v33: the second look helps models of about
3B and above (largest and most consistent for Qwen 7B) and hurts Llama 1B.


## Addendum v35: Experiment 9, a balanced second look and grounding with counts

Recorded 2026-10-21, before any Experiment 9 run, after all Experiment 8
results and an external review (`reviews/exp8_complete_review_2026-10-21.md`)
were seen. Checks made on the saved Experiment 8 outputs before this addendum
(scripts and outputs in `results/exploratory_2026-10-21/`):

- The v32 second pass shows the top five twice, a seeded order and its
  reverse, so the middle item is letter C both times. The final #1 is that
  middle item in 71.3% of Llama 1B sessions (Gemma 4B 29.1%, Llama 3B 24.5%,
  Qwen 7B 21.3%, Qwen 3B 14.1%; chance 20%). For Llama 1B the second pass
  turned 712 correct #1s wrong and 375 wrong #1s correct.
- Removing each letter's average log-probability (estimated on validation
  sessions, leave-one-session-out) improved validation MRR for every model
  except a tie for Qwen 3B (Qwen 7B 0.445 -> 0.454; Llama 1B 0.314 -> 0.353).
- Candidate letters missing from the top-20 tokens: 91.1% of Qwen 7B
  first-pass answers miss at least one letter, 3.5% miss the target's.
  Scoring missing letters at the smallest returned probability instead of 0
  changed validation MRR by -0.001 to +0.007, so it is not adopted.

### Changes (zero-shot, LLM-only ranking; nothing trained or fitted)

- (C) Balanced second look (`rerank_top5.py --orders rotations --combine
  mean_logprob`): the top five are shown five times, the seeded order and its
  four cyclic rotations, so every candidate takes every letter A-E exactly
  once; each candidate's score is the mean of its five log-probabilities.
  A letter's bias then adds the same amount to every candidate and cancels,
  with no fitted calibration.
- (D) Grounding with counts, `context_collab_v3` (no ratings): for each
  candidate the two recent history items most often chosen by the same
  users, each with "N of M users" (users who chose both, out of users who
  chose the candidate), how many recent history items have any such users,
  the v2 link label, and the recent item it most often directly follows with
  how many times. All counts come from the leave-one-out training frame.
- Statistics: `compare_rerank.py` also tests HR@1 (paired sign-flip and
  bootstrap CI, a separate Holm family per comparison).

### Runs

- Experiment 9a (`--experiment rotation_rerank`, second pass only): change C
  over the saved Experiment 8 first-pass orders, unchanged prompts and item
  fields (`context_collab_rated_v1`), all five models on all five domains,
  the same sessions as their Experiment 8 runs; one kernel per model.
- Experiment 9b (`--experiment counts_choice`): eight-prompt first pass with
  change D, then change C; Qwen 7B and Gemma 4B on all five domains, 500
  sessions at L2 and 300 at L1 and L3, four prompts per GPU,
  `--extra-chunks 0`.

### Pre-registered comparisons (`scripts/compare_rerank.py`)

- Primary 9a: Exp9a final vs Exp8 final, per model (Holm over its 15 cells),
  on MRR; HR@1 the same, as a separate family.
- Primary 9b: Exp9b final vs Exp8 final, per model, MRR and HR@1.
- Secondary: Exp9a final and Exp9b final vs Exp6 and vs item-KNN; Exp9b first
  pass vs Exp6 (the effect of change D alone).
- A non-significant difference is not evidence of equality; "not
  significantly below item-KNN" is not reported as equal to or better than it.

### Results (2026-10-22; `results/v35_analysis/`)

Runs on a project teammate's Kaggle account (the author's weekly GPU quota was
used up); same code, models, sessions and settings. All Experiment 9a runs and
Qwen 7B Experiment 9b completed; Gemma 4B Experiment 9b Games was held by the
GPU budget and is not run, so Gemma's 9b results cover 12 cells. No
second-pass call failed in any run.

Experiment 9a (balanced second look) vs Experiment 8, mean over 15 cells, MRR
(HR@1): Llama 1B 0.377 vs 0.332 (0.218 vs 0.159), better in 15/15, 7 cells
Holm-significant; Gemma 4B +0.014 (+0.016); Qwen 7B +0.009 (+0.010); Qwen 3B
+0.005 (+0.002); Llama 3B +0.003 (+0.002); no model significantly worse in any
cell.

Experiment 9b (grounding with counts + balanced second look):

- Qwen 7B (15 cells): MRR 0.520 vs Exp8 0.478 (better in 14, 4 significant),
  HR@1 0.386 vs 0.323; first pass vs Exp6 +0.066 MRR, significant in 15/15.
  Against item-KNN (0.508 MRR, 0.381 HR@1): above in 10/15 cells on MRR,
  significantly above in 2 (Games L1, Books L2), significantly below in none.
- Gemma 4B (12 cells, no Games): MRR 0.505 vs Exp8 0.461 (better in 12, 5
  significant), HR@1 0.371 vs 0.306; against item-KNN (0.503, 0.376): above in
  6/12 cells on MRR, no cell significantly different.

Descriptive: Qwen 7B Exp9b's top candidate equals item-KNN's in 70.2% of test
sessions where item-KNN has a single top candidate; where they differ, the LLM
is right in 204 and item-KNN in 215 of 1,032 sessions.


## Addendum v36: Experiment 9b for every model

Recorded 2026-10-26, before any of these runs, after the v35 results were seen.

- Experiment 9b exactly as in Addendum v35 (`--experiment counts_choice`:
  `context_collab_v3` first pass, then the balanced second look) is run for
  the model/domain pairs v35 did not cover: Qwen 2.5 3B, Llama 3.2 3B and
  Llama 3.2 1B on all five domains, and Gemma 3 4B on Games (held by the GPU
  budget in v35). 500 sessions at L2 and 300 at L1 and L3, four prompts per
  GPU, temperature 0, `--extra-chunks 0`; ten kernels, two at a time.
- Comparisons as in v35 (`scripts/analyse_exp9b.py`): primary Exp9b final vs
  Exp8 final per model (Holm over its 15 cells), MRR and HR@1; secondary Exp9b
  first pass vs Exp6 and Exp9b final vs Exp6 and vs item-KNN. Gemma 4B's
  v35 analysis is rerun over all 15 cells once its Games run exists.

### Results (2026-10-26; `results/v35_analysis/`, full table `exp9b_vs_exp8_vs_knn_all.csv`)

All ten v36 kernels completed (one partial download of Llama 1B Books+Music
was fetched again whole); no second-pass call failed. Experiment 9b now covers
all five models on all five domains (75 cells). Mean over each model's 15
cells, final order, MRR / HR@1 (item-KNN on the same sessions in brackets):

| Model | Exp9b | Exp8 | item-KNN | Exp9b vs Exp8 (Holm) | Exp9b vs item-KNN (Holm) |
|---|---|---|---|---|---|
| Qwen 7B | 0.520 / 0.386 | 0.478 / 0.323 | 0.508 / 0.381 | better in 14/15, 4 significant | above in 10/15, 2 significantly above, 0 below |
| Qwen 3B | 0.506 / 0.377 | 0.438 / 0.297 | 0.508 / 0.381 | better in 15/15, 8 significant | above in 5/15, none significantly different |
| Gemma 4B | 0.503 / 0.368 | 0.455 / 0.298 | 0.497 / 0.368 | better in 15/15, 6 significant | above in 9/15, none significantly different |
| Llama 3B | 0.490 / 0.348 | 0.436 / 0.272 | 0.497 / 0.368 | better in 14/15, 11 significant | above in 4/15, none significantly different |
| Llama 1B | 0.404 / 0.248 | 0.332 / 0.159 | 0.497 / 0.368 | better in 15/15, 11 significant | below in 15/15, all significantly |

No model is significantly worse than its Experiment 8 in any cell. Models
from 3B to 7B are not significantly different from item-KNN in any cell
(Qwen 7B significantly above it in Games L1 and Books L2); Llama 1B stays
significantly below item-KNN everywhere.


## Addendum v37: Experiment 10, validation of the final system

Recorded 2026-11-14, before any Experiment 10 run or analysis, after all
Experiment 9 results were seen. Experiment 10 tests whether the Experiment 9b
result (zero-shot LLM ranking with grounding with counts) holds up: against a
rule that reads the same counts, against stronger benchmarks, on fresh
sessions, and without titles or without counts. Nothing in Experiments 1-9
changes.

### 10a. Count rule (no LLM)

Each candidate is scored only from the `context_collab_v3` fields the LLM sees,
compared in this fixed order: `follows` times, then the largest "N" of
"N of M users", then `supported_by`, then the link level (strong 3, medium 2,
weak 1, none 0). Candidates equal on all four are tied (tie-aware metrics).
No other rule is tried for the primary test. Primary: Exp9b final vs the count
rule per model on the Exp9b test sessions, MRR and HR@1, paired sign-flip test,
Holm over the model's 15 cells. Descriptive: the count rule vs item-KNN.

### 10b. Evidence split

Test sessions are grouped by the target's evidence: (i) its `link` level in
`context_collab_v3` (none; weak or medium; strong) and (ii) its training
popularity tercile within the domain (rare, middle, popular). Per model,
pooled over its 15 cells: MRR and HR@1 of Exp9b final, item-KNN and the count
rule in each group, and Exp9b vs item-KNN within each group (paired sign-flip
test, Holm over the six groups).

### 10c. Non-inferiority and equivalence to item-KNN

Per model, pooled over its 15 cells, the per-session difference Exp9b final
minus item-KNN in reciprocal rank and in HR@1. 95% CI from a bootstrap that
resamples users (10,000 resamples; the same user can appear at L1, L2 and L3).
Margins fixed here: 0.02 MRR and 0.03 HR@1 (about twice the mean Experiment 9a
gain, the smallest change this project treats as worth having). Non-inferior:
CI lower end above minus the margin. Equivalent: CI inside plus or minus the
margin. Superior: CI lower end above 0.

### 10d. Session-KNN (SKNN)

Session-based KNN (Jannach and Ludewig, 2017): every user's training sequence
is a session; the current session is the last 20 history items; neighbours are
the k most similar training sessions (cosine on binary item sets) among the m
most recent sessions sharing an item; a candidate's score is the summed
similarity of the neighbours containing it. k in {50, 100, 200, 500} and m in
{500, 1000, all} are chosen per domain by validation-session MRR only.

### 10e. SASRec

SASRec (Kang and McAuley, 2018) trained per domain on the leave-one-out
training frame (every user's last item removed): maximum length 50, hidden
size 64, 2 blocks, 1 head, dropout 0.2, Adam 1e-3, batch 128, binary
cross-entropy with one sampled negative, seed 0, up to 200 epochs with the
epoch chosen by validation-session MRR over the 20-candidate pools. Candidates
are scored by the final hidden state's dot product with their embeddings. No
other setting is tuned. Trained on a Kaggle GPU.

Primary for 10d and 10e: Exp9b final vs SKNN and vs SASRec per model, MRR and
HR@1, Holm over the model's 15 cells; plus the 10c intervals against each.

### 10f. Confirmation on fresh sessions

A new sample with sampling seed 1, drawn only from sessions outside every
earlier sample (the seed-0 sample of 500 per domain), 500 at L2 and 300 at L1
and L3 per domain, the same pools and levels. Run: Exp9b (`--experiment
counts_choice`) for Qwen 2.5 7B and Gemma 3 4B; item-KNN, the count rule, SKNN
and SASRec are scored on the same sessions. Pre-registered hypotheses, tested
only here: (H1) each model is non-inferior to item-KNN (10c margins) on MRR and
HR@1; (H2) Qwen 7B's pooled MRR is above item-KNN (one-sided). The debiased
ensemble's slot priors use the new sample's validation sessions only.

### 10g. Titles hidden and counts hidden (Qwen 2.5 7B, all five domains)

- Titles hidden (`context_collab_v3_anon`): every item, in the history, the
  candidates and inside the count fields, is shown as "item <id>"; counts as
  in Exp9b; same eight prompts and balanced second look.
- Counts hidden (`--experiment title_choice`): titles only, no grounding fields;
  the same eight prompts answered with letters, the same debiased ensemble and
  balanced second look.
Compared with Exp9b final on the seed-0 sessions (MRR and HR@1, Holm over 15
cells): the drop when titles are hidden measures what language adds; the drop
when counts are hidden measures what the counts add.

No setting above is tuned on test sessions. A non-significant difference is
not evidence of equality; only 10c and H1 test equality.

## Addendum v38: Experiment 10h, a larger confirmation on unseen sessions

Recorded 2026-11-28, before any Experiment 10h run, after the Experiment 10f
confirmation results (seed 1) were seen. Experiment 10h repeats the 10f
confirmation on a larger, fully unseen sample. Nothing in Experiments 1-10g
changes, and the 10f result stays reported as it is.

- **Sample.** Sampling seed 2, 1,000 sessions per level (L1, L2, L3) per
  domain, the same 1,000 users at every level, all five Amazon domains. It is
  drawn only from sessions outside every earlier run: the seed-0 sample, the
  seed-1 confirmation sample and every session of the early pilots, listed per
  domain from `results/` in `kaggle_inputs/used_sessions/<domain>.json`
  (Games 1,731, Film 1,097, TV 1,095, Books 1,000, Music 1,000 sessions). The
  same 30% validation split of users applies; slot priors use the new sample's
  validation sessions only.
- **Run.** Exp9b (`--experiment counts_choice`, `--num-parallel 4`, pinned
  model digests and Ollama 0.32.15, temperature 0) for all five models:
  Qwen 2.5 7B, Gemma 3 4B, Qwen 2.5 3B, Llama 3.2 3B and Llama 3.2 1B, one
  Kaggle kernel per model and domain. Item-KNN and the count rule are scored on
  the same sessions.
- **Hypotheses, tested only on the seed-2 test sessions.** (H1) Qwen 7B and
  Gemma 4B are each non-inferior to item-KNN (10c margins, 0.02 MRR, 0.03
  HR@1) on MRR and HR@1; (H2) Qwen 7B's pooled MRR is above item-KNN
  (one-sided). Same user-cluster bootstrap (10,000 resamples) as 10c. The other
  three models are reported with the same intervals as secondary results.
- **Supporting, not confirmatory.** The seed-1 and seed-2 test sessions pooled.
- If a run stops early (Kaggle's time limit), its finished sessions are
  reported and the shortfall is recorded; no run is repeated to change a
  result.
