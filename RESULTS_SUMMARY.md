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
| 6 | Grounding, letter probabilities | Qwen 3B Games; Qwen 7B, Llama 1B Film/TV/Books/Music | Done |
| 7 | Strict evidence rule in words + letters | Qwen 3B, Games L2-L3 | Done (v29): no gain |
| 8 | Exp6 + history ratings + an LLM second pass over its own top 5 (one run) | All 5 models on all 5 domains | Done (v32-v34): helps 3B-7B models (Qwen 7B most: 12/12 cells, 3 significant; Qwen 3B 12/12, Gemma 4B 12/12, Llama 3B 8/12), hurts Llama 1B |
| 9 | 9a: balanced second look (5 rotations); 9b: grounding with counts + 9a | All 5 models x 5 domains (both) | Done (v35, v36): 9a small gains, fixes Llama 1B; 9b brings every 3B-7B model to item-KNN level (Qwen 7B above it on average), never significantly below |

## Key results (MRR unless stated)

1. Grounding helps 3-4B models strongly (Qwen 3B, Llama 3B, Gemma 4B on Games:
   +0.04 to +0.20, significant in most cells); for Qwen 7B on Film/TV it brings
   no significant MRR gain (it raises HR@5 but lowers HR@1); Llama 1B with
   written scores stays near random with or without it.
2. Telling the LLM to follow the evidence (Exp4, 5, 7) never improved accuracy.
3. Letter probabilities (Exp6): Llama 1B from random level (~0.19) to
   0.30-0.44 (+0.09 to +0.25, Holm-significant in all 12 Film/TV/Books/Music
   cells; still below item-KNN in all 12); Qwen 3B +0.02 to
   +0.03 (not significant); Qwen 7B about 0 on average (mixed by domain). Prompt
   agreement rose in every Qwen 7B cell; no all-tied answers.
4. Item-KNN stays ahead on MRR and HR@1 for every model. Qwen 7B is not
   significantly below item-KNN on Books, and its HR@5 and HR@10 exceed
   item-KNN in all 12 domain x level cells.
5. Drift: identical requests give identical answers (unbatched); reversing
   only the candidate letters changes the top pick in about 40-60% of answers.
6. The debiased ensemble is the best aggregation in most cells (RWRA is close
   to the naive mean).
7. Exp8 (second LLM look at its own top 5, plus history ratings) beats Exp6 in
   all 24 cells (Qwen 7B +0.03 to +0.08 MRR, 3 cells Holm-significant; Qwen 3B
   +0.00 to +0.08, 2 significant). The gain comes from the second look (HR@1
   up everywhere); ratings alone change nothing. Qwen 7B Exp8 is no longer
   significantly below item-KNN anywhere and is above it on Books MRR.
8. Exp8 on Games (v33, five models): gains are small and not significant
   (+0.03 to +0.04 at L1 for 3B-7B models, about 0 at L2-L3); Llama 1B gets
   worse (-0.02 to -0.04). Every model stays below item-KNN on Games. The
   second look needs a model of about 3B or more.
9. Exp8 complete (v34): Llama 3B better than Exp6 in 8/12 Film/TV/Books/Music
   cells (Film L3 significant), Gemma 4B in 12/12 (none significant; above
   item-KNN on Film L3), Llama 1B worse in 10/12 (5 significantly).
10. Exp9 (v35): the balanced second look (9a) removes the letter effect and
   fixes Llama 1B (+0.045 MRR over Exp8, 7 cells significant) and helps every
   model slightly. Grounding with counts (9b) is the big step: Qwen 7B reaches
   MRR 0.520 / HR@1 0.386 against item-KNN's 0.508 / 0.381 (above in 10 of 15
   cells, significantly in 2, never significantly below); Gemma 4B is level
   with item-KNN (0.505 vs 0.503 over 12 cells).
11. Exp9b for every model (v36): Qwen 7B 0.520, Qwen 3B 0.506, Gemma 4B 0.503,
   Llama 3B 0.490 MRR vs item-KNN about 0.50; none significantly below
   item-KNN in any of 60 cells. Llama 1B improves most over Exp8 (+0.072) but
   stays significantly below item-KNN (0.404 vs 0.497).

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


- Experiment 1 on Books+Music was not run (GPU quota), so "does grounding help"
  is tested on Games, Film and TV only.
- Known limits: per-user leave-one-out statistics (not a global time cutoff);
  Qwen 7B Film/TV Exp1/Exp3 are older runs; batched serving (four prompts per
  GPU) was used for most Addendum v30 runs.
