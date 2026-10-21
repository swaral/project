"""Exploratory (validation sessions only): score candidate letters that fall
outside the returned top-20 tokens at a floor instead of zero.

top_logprobs returns the 20 most likely vocabulary tokens, so a candidate
letter missing from them has a probability no larger than the smallest
returned token's. The current rule scores it 0 (as if p < e^-30). Variants:

- zero:   current rule
- floor:  missing letters get the smallest returned token probability
- half:   half of that

For each model's Experiment 6 runs, the debiased first pass (slot priors from
complete validation sessions) is rebuilt under each rule and scored on
VALIDATION sessions only, so no test session informs the choice.
"""

from __future__ import annotations

import copy
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from llm_session_reco.metrics import tie_aware_metrics  # noqa: E402
from scripts.rerank_top5 import first_pass_records  # noqa: E402
from scripts.run_ensemble import CHOICE_LOG_RANGE  # noqa: E402

RUNS = {
    "Qwen 7B": ["pilot_7b_choice_books_music_np4_2026-10-10", "pilot_7b_choice_film_tv_2026-10-10",
                "pilot_7b_choice_games_np4_2026-10-17"],
    "Qwen 3B": ["pilot_3b_choice_books_music_np4_2026-10-12", "pilot_3b_choice_film_tv_np4_2026-10-12",
                "pilot_3b_choice_ladder_games_2026-10-10"],
    "Gemma 4B": ["pilot_gemma3_4b_choice_books_music_np4_2026-10-20", "pilot_gemma3_4b_choice_film_tv_np4_2026-10-20",
                 "pilot_gemma3_4b_choice_games_np4_2026-10-17"],
    "Llama 3B": ["pilot_llama32_3b_choice_books_music_np4_2026-10-20", "pilot_llama32_3b_choice_film_tv_np4_2026-10-20",
                 "pilot_llama32_3b_choice_games_np4_2026-10-17"],
    "Llama 1B": ["pilot_llama32_1b_choice_books_music_np4_2026-10-10", "pilot_llama32_1b_choice_film_tv_np4_2026-10-10",
                 "pilot_llama32_1b_choice_games_np4_2026-10-17"],
}
POOL_OF = {"random": "random", "popularity_matched": "popularity_matched", "attribute_matched": "attribute_matched"}


def score(p: float) -> float:
    return min(100.0, max(0.0, 100.0 + 100.0 * math.log(p) / CHOICE_LOG_RANGE)) if p > 0 else 0.0


def rescore(record: dict, rule: str) -> dict:
    out = copy.deepcopy(record)
    for trial in out["member_trials"]:
        lp, labels, tops = trial.get("letter_probabilities"), trial.get("letter_labels"), trial.get("top_logprobs")
        if not trial.get("parse_success") or not lp or not labels or not tops or rule == "zero":
            continue
        floor = min(math.exp(float(t["logprob"])) for t in tops)
        fill = floor if rule == "floor" else floor / 2
        trial["position_scores"] = [score(lp[l] if lp[l] > 0 else fill) for l in labels]
    return out


def main() -> None:
    results = {}
    for model, dirs in RUNS.items():
        per_rule = {rule: {"RR": [], "HR@1": []} for rule in ("zero", "floor", "half")}
        for d in dirs:
            for path in sorted(glob.glob(str(ROOT / "results" / d / "*_shuffled_choice_pilot_trials.jsonl"))):
                name = Path(path).name
                domain = "_".join(name.split("_")[:2])
                pool = next(p for p in POOL_OF if f"_{p}_" in name)
                pools = [json.loads(l) for l in open(ROOT / f"data/processed/{domain}_pool_{pool}.jsonl", encoding="utf-8")]
                trials = [json.loads(l) for l in open(path, encoding="utf-8")]
                for rule in per_rule:
                    recs = first_pass_records([rescore(r, rule) for r in trials], pools, "context_collab_v2")
                    for r in recs:
                        if r["split"] != "validation":
                            continue
                        order = r["first_pass_order"]
                        m = tie_aware_metrics({i: float(len(order) - k) for k, i in enumerate(order)}, r["target_item_id"])
                        per_rule[rule]["RR"].append(m["RR"])
                        per_rule[rule]["HR@1"].append(m["HR@1"])
        results[model] = {rule: {k: float(np.mean(v)) for k, v in ms.items()} | {"n": len(ms["RR"])}
                          for rule, ms in per_rule.items()}
        z, f, h = (results[model][r] for r in ("zero", "floor", "half"))
        print(f"{model:9s} n={z['n']:5d}  MRR zero {z['RR']:.4f} floor {f['RR']:.4f} half {h['RR']:.4f}"
              f" | HR@1 zero {z['HR@1']:.4f} floor {f['HR@1']:.4f} half {h['HR@1']:.4f}")
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
