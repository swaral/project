"""Addendum v35, Experiment 9a: balanced second look vs Experiment 8 and Experiment 6.

For one model, builds the 15 domain x level cells and runs compare_rerank.py
twice: Exp9a final vs Exp8 final (primary) and Exp9a final vs Exp6 first pass.
Prints, per comparison, the mean MRR and HR@1 of both sides and item-KNN and
how many cells improved / are Holm-significant, from the JSON written.

    python scripts/analyse_exp9a.py --model g4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
DOMAINS = ("amazon_games", "amazon_film", "amazon_tv", "amazon_books", "amazon_music")
LEVELS = (("random", "L1"), ("popularity_matched", "L2"), ("attribute_matched", "L3"))
PAIR = {"amazon_film": "film_tv", "amazon_tv": "film_tv", "amazon_books": "books_music", "amazon_music": "books_music"}

# Experiment 8 run folders and Experiment 6 first-pass files per model.
EXP8 = {
    "q7": {"games": "pilot_7b_exp8_games_np4_2026-10-17", "film_tv": "pilot_7b_exp8_film_tv_np4_2026-10-12",
           "books_music": "pilot_7b_exp8_books_music_np4_2026-10-12"},
    "q3": {"games": "pilot_3b_exp8_games_np4_2026-10-17", "film_tv": "pilot_3b_exp8_film_tv_np4_2026-10-12",
           "books_music": "pilot_3b_exp8_books_music_np4_2026-10-12"},
    "g4": {"games": "pilot_gemma3_4b_exp8_games_np4_2026-10-17", "film_tv": "pilot_gemma3_4b_exp8_film_tv_np4_2026-10-20",
           "books_music": "pilot_gemma3_4b_exp8_books_music_np4_2026-10-20"},
    "l3": {"games": "pilot_llama32_3b_exp8_games_np4_2026-10-17", "film_tv": "pilot_llama32_3b_exp8_film_tv_np4_2026-10-20",
           "books_music": "pilot_llama32_3b_exp8_books_music_np4_2026-10-20"},
    "l1": {"games": "pilot_llama32_1b_exp8_games_np4_2026-10-17", "film_tv": "pilot_llama32_1b_exp8_film_tv_np4_2026-10-20",
           "books_music": "pilot_llama32_1b_exp8_books_music_np4_2026-10-20"},
}
EXP9A = {"q7": "pilot_7b_exp9a_all5_2026-10-21", "q3": "pilot_3b_exp9a_all5_2026-10-21",
         "g4": "pilot_gemma3_4b_exp9a_all5_2026-10-21", "l3": "pilot_llama32_3b_exp9a_all5_2026-10-21",
         "l1": "pilot_llama32_1b_exp9a_all5_2026-10-21"}


def exp6_file(model: str, domain: str, pool: str) -> Path:
    if domain == "amazon_games":
        return R / "v32_analysis/games_exp6_first_pass" / f"{model}_{pool}.jsonl"
    if model == "q7":
        return R / "v30_analysis/exp6_first_pass" / f"{domain}_{pool}.jsonl"
    if model == "q3":
        return R / "v32_analysis/q3_exp6_first_pass" / f"{domain}_{pool}.jsonl"
    return R / "v32_analysis/exp6_first_pass_v34" / f"{model}_{domain}_{pool}.jsonl"


def cells(model: str, baseline: str) -> list[str]:
    args = []
    for domain in DOMAINS:
        group = "games" if domain == "amazon_games" else PAIR[domain]
        for pool, level in LEVELS:
            e9 = R / EXP9A[model] / f"{domain}_{pool}_shuffled_rotation_rerank_rerank.jsonl"
            if baseline == "exp8":
                other = R / EXP8[model][group] / f"{domain}_{pool}_shuffled_rated_choice_rerank.jsonl"
                kind = "final"
            else:
                other, kind = exp6_file(model, domain, pool), "first"
            args += ["--cell", f"{domain.replace('amazon_', '')}_{level}", domain, str(e9), "final", str(other), kind]
    return args


def summarise(path: Path, label: str) -> None:
    c = json.loads(path.read_text(encoding="utf-8"))["cells"]
    for metric, family in (("RR", "comparisons"), ("HR@1", "hr1_comparisons")):
        a = np.mean([x["metrics"]["a"][metric] for x in c.values()])
        b = np.mean([x["metrics"]["b"][metric] for x in c.values()])
        k = np.mean([x["metrics"]["item_knn"][metric] for x in c.values()])
        diffs = [x[family]["a_vs_b"] for x in c.values()]
        up = sum(d["mean_difference"] > 0 for d in diffs)
        sig_up = sum(d["mean_difference"] > 0 and d["p_holm"] < 0.05 for d in diffs)
        sig_down = sum(d["mean_difference"] < 0 and d["p_holm"] < 0.05 for d in diffs)
        name = "MRR" if metric == "RR" else metric
        print(f"  {label:18s} {name:5s} Exp9a {a:.3f} vs {b:.3f} (KNN {k:.3f}) | better in {up}/15,"
              f" significantly better {sig_up}, significantly worse {sig_down}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(EXP9A), required=True)
    args = parser.parse_args()
    print(f"== {args.model}")
    for baseline, label in (("exp8", "vs Exp8 (primary)"), ("exp6", "vs Exp6")):
        out = R / "v35_analysis" / f"{args.model}_exp9a_vs_{baseline}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/compare_rerank.py"), *cells(args.model, baseline),
                        "--output", str(out)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        summarise(out, label)


if __name__ == "__main__":
    main()
