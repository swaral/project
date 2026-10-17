**Jev research review and implications for the recommendation project — 10 October 2026**

There are now research papers about commercial Jev and independent implementations of the same decision interface. The pasted statement that no paper was found is outdated. This review distinguishes vendor descriptions, independent preprints, and a published recommendation paper. It does not establish that the proprietary Jev architecture is equivalent to reading letter probabilities from an ordinary LLM.

I used Exa for three search angles—official Jev material, recommendation probability scoring, and calibration/robustness research—with 15 requested search results in total. I supplemented discovery and verification with web search and primary-source pages/PDFs. I read the relevant methods and limitations of the central papers; this is a targeted review, not a claim to have read every Jev paper. The ecosystem study was screened as background. A separate Zenodo calibration audit was discovered, but its paper endpoint failed verification, so its numerical claims are not used here.

**Primary sources and what they contribute**

| Source | Status | Finding and relevance |
|---|---|---|
| [LLM-as-Jev](https://arxiv.org/abs/2610.02076v2), Yinheng Li and Justin Wagle | arXiv preprint, first posted 1 October; v2 dated 4 October 2026. The earlier title was LLM2Jev. | Its frozen-model recipe scores complete bracketed option identifiers using conditional log probabilities. The experiments use Qwen3.5-4B and Qwen3-0.6B. It gives an implementable scoring alternative, with a separate optional fine-tuning recipe. Transfer to your Qwen2.5 models remains an experiment. |
| [Labels Override Definitions in Jev-Style Typed Decision Models](https://arxiv.org/abs/2610.02586) | arXiv preprint, October 2026 | Option names can change decisions, including on Qwen2.5 probability readouts. The authors trace an effect to prompt rendering in open implementations. Their mechanism study does not test the proprietary hosted Jev model. Useful for an option-ID and candidate-order sensitivity test. |
| [Same Scores, Different Decisions](https://arxiv.org/abs/2609.27678) | arXiv preprint, September 2026 | Evaluates commercial Jev and LLMs on ContractNLI. Aggregate accuracy can hide compensating corrections and regressions. It distinguishes persistent correctness from consistently wrong answers under controlled request changes and repeats. Its stability sample contains 30 contract targets, limiting generalization. |
| [Benchmarking System One decision models](https://arxiv.org/abs/2610.00346) | arXiv preprint, first submitted 29 September 2026 | Compares hosted Jev, open decision models, classifiers and generative LLMs. Accuracy and calibration depend on task and interface; calibration fitted with few options may transfer poorly to many options. Useful when changing your pool size or considering confidence-weighted ensembles. |
| [JevAdvBench](https://arxiv.org/abs/2609.31142) | arXiv preprint, September 2026 | Measures decision changes from controlled request edits relative to an identical-request repeat baseline. Its clean model decision is a reference, not necessarily a correct label. Borrow the repeat control, while using your held-out targets to judge whether a change helps or hurts. |
| [Jev in the Wild](https://arxiv.org/abs/2609.30216) | arXiv preprint; ecosystem study | Studies 2,170 public GitHub projects. Useful background on decision-model applications, rather than evidence that a scoring method improves recommendation accuracy. |

For the official product description, [TypeSafe's launch article](https://typesafe.ai/blog/introducing-system-one-models-and-jev), dated 15 September 2026, describes fixed output types and a training method called Reinforcement Learning for Calibrated Decisions. It is a vendor technical overview. Its speed and calibration claims should be evaluated under the application's own conditions; a valid output type does not make the selected answer correct. I did not verify a public vendor paper disclosing enough architecture and training detail to reproduce commercial Jev.

The closest published recommendation reference found is [GUIDER: Uncertainty Guided Dynamic Re-ranking for Large Language Models Based Recommender Systems](https://ojs.aaai.org/index.php/AAAI/article/view/38639), AAAI 2026, DOI 10.1609/aaai.v40i19.38639. It extracts candidate logits and uses an uncertainty model to select reranking strategies. Its reported setup includes pretrained Llama3, Qwen2.5 and Mistral, three recommendation datasets, sampled candidate pools, and validation-derived thresholds. This directly supports treating logit scoring as an existing recommendation approach rather than a new idea unique to Jev. Reproducing its uncertainty decomposition or reported gains is a separate task.

**Review of the pasted advice**

The proposal to compare candidate likelihoods instead of asking for 20 written ratings is reasonable. It can remove score-list parsing from the ranking path and avoid the model's preference for round numbers. It does not guarantee informative scores. A distribution can be almost uniform, or strongly prefer an item for the wrong reason. A high-confidence score is not automatically a reliable recommendation.

“No all-equal answers” is too strong. Even where exact numerical ties are rare, tiny differences can be noise. Z-scoring a nearly flat vector expands those differences; that is not evidence of stronger preferences. Track score spread or entropy in addition to exact ties.

“The debiased ensemble removes the bias the same way” is also too strong. Slot correction estimates average effects. Letter/identifier priors, item-popularity effects, content interactions and input positions can remain. Refit calibration for the new scoring interface, and vary identifier assignment independently from list position to diagnose which effect is present. A correction that helps one interface can hurt another.

“About one output token instead of 80” describes one possible implementation, not a latency guarantee. For verified single-token answer IDs, candidate logits can be read from the same next-token distribution. Multi-token identifiers need complete continuation scoring, often with cached or batched prefix evaluation. Prompt processing and server overhead remain. Measure end-to-end latency and throughput with the same model and hardware.

“Confidence should weight the ensemble” is a hypothesis. Start with equal weights. Before adding confidence weights, show on validation that confidence ranks correct answers above errors. Keep probability calibration separate from ranking: position-corrected z-scores are not probability estimates. Use a probability-space evaluation for NLL, Brier score or calibration error.

The two-letter/number approaches should not be conflated. For a single-token identifier, a raw next-token logit is enough for relative ranking at that position. For the LLM-as-Jev recipe, score the entire candidate suffix—including the closing bracket—then normalize across complete suffixes. Do not compare only the first digit of identifiers such as 1 and 12. The paper's no-training recipe does not imply the commercial model's internal architecture.

The instruction to reject every hybrid because the user previously rejected one is stale for this conversation. The current project discussion explicitly considers evidence plus LLM ranking. Nevertheless, a confidence-triggered fallback is a separate design from the current evidence combination; it should not be introduced during the initial scoring comparison.

**What I verified in the local project**

The installed Ollama executable reports version 0.34.4. Current [Ollama compatibility documentation](https://docs.ollama.com/api/openai-compatibility) lists logprobs among its supported features. That documentation is not proof that the pinned Kaggle runtime exposes every candidate score required by your experiment. I did not run a local model or a live probability request.

Your `src/llm_session_reco/llm_client.py` already defines a fixed-length 0–100 candidate-score JSON schema and requests it when JSON mode is enabled. Thus the pasted “force the format” suggestion is already present in the current client. A schema reduces structural failures; timeouts, truncation and serving errors remain possible.

The client currently consumes generated response text rather than candidate log probabilities. A scoring adapter would need to save every candidate's score and map it back to the original item ID. Top-N vocabulary logprobs are insufficient if they omit some allowed candidates. Verify all-candidate coverage, tokenization in the exact answer prefix, and whether returned scores are affected by temperature, top-p truncation or constraints. None of the saved numeric JSON ratings lets us reconstruct token logits retrospectively.

**The experiment I recommend**

The first useful borrowing is probability-based candidate scoring with neutral identifiers. The second is a stronger stability evaluation. These test different aspects of the project and can be reported separately.

For the scoring experiment, begin with a frozen model on Games and the existing 20-candidate pools. Compare the current generated-rating method with a verified single-token identifier scorer and, if serving support permits, the complete numeric-identifier scorer. Keep histories, candidates, target, precision/quantization and prompt strategy matched as closely as possible. Document the necessary output-instruction change rather than claiming literally identical prompts.

For each method, map scores back to item IDs, estimate its own validation calibration, and form an equal-weight ensemble. Assess the LLM component first. Then compare its contribution inside the same collaborative evidence architecture, fitting any new combination weight only on validation with the same search budget for both methods. The previously selected 0.10 semantic coefficient is not automatically appropriate for a different scoring scale or method.

Do not change pool size, evidence formula and model family at the same time. This study needs new model inference, though it can reuse the existing evaluation data and candidate construction.

For the stability evaluation, hold history, target and candidate identities fixed. Test harmless changes to ordering and identifier mapping separately from changes to the evidence itself. Add repeats of an unchanged request to estimate background variability. Your eight existing strategy prompts express different ranking perspectives, so distinguish strategy sensitivity from harmless rewording sensitivity.

Report MRR, HR@1/5, NDCG@10, all-candidate score coverage, failures and latency. Add the share of sessions in which the target stays in the top five under every tested harmless perturbation; separate consistently correct decisions, consistently wrong decisions, and changing decisions. Count failures in the main coverage and effectiveness report. If confidence is used downstream, evaluate its calibration separately on held-out data and at the actual pool size.

The research question becomes: “Does probability-based scoring improve the accuracy and stability of a small LLM recommender, and does it add information beyond collaborative evidence?” That is a testable extension. Fewer generated tokens or fewer exact ties alone do not answer it.

Only this research note was created in this turn. No project source was changed, no model inference was started, and no experiment status was inferred from the pasted chat.
