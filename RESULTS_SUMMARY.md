# Results summary (status on 2026-10-12)

Zero-shot LLM next-item session recommendation: 20 candidates per session
(target + 19 negatives), difficulty levels L1 (random), L2 (popularity
matched), L3 (attribute matched), eight strategy prompts per session, debiased
prompt ensemble. Item-KNN is the benchmark to beat. Pre-registrations and
results are in `EXPERIMENT_SPEC.md` (latest results: Addendum v31).

## Final architecture

Grounding text (`co_chosen_with`, `link`, `follows`, counted from training
interactions) -> eight strategy prompts with shuffled candidates labelled
A-T -> one zero-shot LLM answers one letter -> the probabilities of all 20
letters score the candidates -> debiased ensemble (z-score, validation slot
priors, mean) -> ranking. No training; the LLM is the only ranker.

## Experiments

| Exp | What it tests | Models / domains | Status |
|---|---|---|---|
| 1 | Title only, written scores | Qwen 3B, Qwen 7B, Llama 3B, Gemma 4B, Llama 1B | Done |
| 3 | Grounding, written scores | Same | Done |
| 4 | + evidence score in the prompt | Qwen 3B, Games | Done (v27): no gain |
| 5 | + "give the score weight" sentence | Qwen 3B, Games | Done (v28): no gain |
| 6 | Grounding, letter probabilities | Qwen 3B Games; Qwen 7B, Llama 1B Film/TV/Books/Music | Done except Llama 1B Books+Music (running) |
| 7 | Strict evidence rule in words + letters | Qwen 3B, Games L2-L3 | Done (v29): no gain |
| 8 | Exp6 + history ratings + an LLM second pass over its own top 5 (one run) | Qwen 7B, Books+Music | Pre-registered (v32), code and kernels ready, **not run** |

## Key results (MRR unless stated)

1. Grounding helps 3-4B models strongly (Qwen 3B, Llama 3B, Gemma 4B on Games:
   +0.04 to +0.20, significant in most cells); for Qwen 7B on Film/TV it brings
   no significant MRR gain (it raises HR@5 but lowers HR@1); Llama 1B with
   written scores stays near random with or without it.
2. Telling the LLM to follow the evidence (Exp4, 5, 7) never improved accuracy.
3. Letter probabilities (Exp6): Llama 1B from random level (~0.19) to
   0.30-0.43 (+0.09 to +0.23, all significant on Film/TV); Qwen 3B +0.02 to
   +0.03 (not significant); Qwen 7B about 0 on average (mixed by domain). Prompt
   agreement rose in every Qwen 7B cell; no all-tied answers.
4. Item-KNN stays ahead on MRR and HR@1 for every model. Qwen 7B is not
   significantly below item-KNN on Books, and its HR@5 and HR@10 exceed
   item-KNN in all 12 domain x level cells.
5. Drift: identical requests give identical answers (unbatched); reversing
   only the candidate letters changes the top pick in about 40-60% of answers.
6. The debiased ensemble is the best aggregation in most cells (RWRA is close
   to the naive mean).

## Where the files are

| What | Path |
|---|---|
| Runs (trials, per-run reports, manifests) | `results/pilot_*` |
| Gemma 4B (Exp1, Exp3) | `results/pilot_gemma3_4b_*_2026-10-09/` |
| Qwen 3B Exp4-Exp7 | `results/pilot_3b_{evidence,evidence_guided,choice,strict_choice}_*_2026-10-10/` |
| Qwen 7B, Llama 1B (Addendum v30) | `results/pilot_7b_*2026-10-10/`, `results/pilot_llama32_1b_*` |
| Addendum v30 comparisons | `results/v30_analysis/` |
| Exploratory analyses and their scripts | `results/exploratory_2026-10-09_10/` |
| Comparison scripts | `scripts/compare_grounding.py`, `scripts/compare_evidence_grounding.py`, `scripts/compare_experiments.py` |

## Still open

- Experiment 8 (v32) is ready but not launched: kernel `llm-reco-7b-rated-choice-ladder-books-music-np4`;
  primary test Exp8 final vs Exp6 with `scripts/compare_rerank.py` (Exp6 orders in `results/v30_analysis/exp6_first_pass/`).

- Llama 1B Exp6 Books+Music (running), then the final 12-cell Llama 1B tests.
- Experiment 1 on Books+Music was not run (GPU quota), so "does grounding help"
  is tested on Games, Film and TV only.
- Known limits: per-user leave-one-out statistics (not a global time cutoff);
  Qwen 7B Film/TV Exp1/Exp3 are older runs; batched serving (four prompts per
  GPU) was used for most Addendum v30 runs.
