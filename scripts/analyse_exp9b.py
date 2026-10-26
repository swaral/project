"""Addendum v35, Experiment 9b: grounding with counts plus the balanced second look.

For one model, builds the 15 domain x level cells and runs compare_rerank.py
three times: Exp9b final vs Exp8 final (primary), Exp9b first pass vs Exp6
first pass (the effect of the counts alone), and Exp9b final vs Exp6. Prints
mean MRR / HR@1 of both sides and item-KNN, cells improved and Holm-significant
cells, then the cells where Exp9b final is above item-KNN.

    python scripts/analyse_exp9b.py --model q7
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyse_exp9a import DOMAINS, EXP8, LEVELS, PAIR, R, exp6_file, summarise  # noqa: E402

EXP9B = {
    "q7": {"games": "pilot_7b_exp9b_games_np4_2026-10-21", "film_tv": "pilot_7b_exp9b_film_tv_np4_2026-10-21",
           "books_music": "pilot_7b_exp9b_books_music_np4_2026-10-21"},
    "g4": {"games": "pilot_gemma3_4b_exp9b_games_np4_2026-10-26",
           "film_tv": "pilot_gemma3_4b_exp9b_film_tv_np4_2026-10-21",
           "books_music": "pilot_gemma3_4b_exp9b_books_music_np4_2026-10-21"},
    # Addendum v36.
    "q3": {"games": "pilot_3b_exp9b_games_np4_2026-10-26", "film_tv": "pilot_3b_exp9b_film_tv_np4_2026-10-26",
           "books_music": "pilot_3b_exp9b_books_music_np4_2026-10-26"},
    "l3": {"games": "pilot_llama32_3b_exp9b_games_np4_2026-10-26",
           "film_tv": "pilot_llama32_3b_exp9b_film_tv_np4_2026-10-26",
           "books_music": "pilot_llama32_3b_exp9b_books_music_np4_2026-10-26"},
    "l1": {"games": "pilot_llama32_1b_exp9b_games_np4_2026-10-26",
           "film_tv": "pilot_llama32_1b_exp9b_film_tv_np4_2026-10-26",
           "books_music": "pilot_llama32_1b_exp9b_books_music_np4_2026-10-26"},
}


def cells(model: str, comparison: str) -> list[str]:
    args = []
    for domain in DOMAINS:
        group = "games" if domain == "amazon_games" else PAIR[domain]
        for pool, level in LEVELS:
            e9 = R / EXP9B[model][group] / f"{domain}_{pool}_shuffled_counts_choice_rerank.jsonl"
            if not e9.is_file():
                continue  # a run not made (e.g. held by the GPU quota) is left out and reported
            if comparison == "final_vs_exp8":
                spec = [str(e9), "final", str(R / EXP8[model][group] / f"{domain}_{pool}_shuffled_rated_choice_rerank.jsonl"), "final"]
            elif comparison == "first_vs_exp6":
                spec = [str(e9), "first", str(exp6_file(model, domain, pool)), "first"]
            else:
                spec = [str(e9), "final", str(exp6_file(model, domain, pool)), "first"]
            args += ["--cell", f"{domain.replace('amazon_', '')}_{level}", domain, *spec]
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(EXP9B), required=True)
    args = parser.parse_args()
    print(f"== {args.model} ({len(cells(args.model, 'final_vs_exp8')) // 7} cells)")
    for comparison, label in (("final_vs_exp8", "final vs Exp8"), ("first_vs_exp6", "first vs Exp6"),
                              ("final_vs_exp6", "final vs Exp6")):
        out = R / "v35_analysis" / f"{args.model}_exp9b_{comparison}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/compare_rerank.py"), *cells(args.model, comparison),
                        "--output", str(out)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
        summarise(out, label)
    c = json.loads((R / "v35_analysis" / f"{args.model}_exp9b_final_vs_exp8.json").read_text(encoding="utf-8"))["cells"]
    print("  cell        MRR 9b / KNN (p_holm)          HR@1 9b / KNN (p_holm)")
    for name, x in c.items():
        m, k, h = x["metrics"], x["comparisons"]["a_vs_item_knn"], x["hr1_comparisons"]["a_vs_item_knn"]
        print(f"  {name:10s}  {m['a']['RR']:.3f} / {m['item_knn']['RR']:.3f} ({k['p_holm']:.3f})"
              f"     {m['a']['HR@1']:.3f} / {m['item_knn']['HR@1']:.3f} ({h['p_holm']:.3f})")


if __name__ == "__main__":
    main()
