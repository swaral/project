"""Grounded LLM ensembles against item-KNN on the same candidates (Addendum v24).

For one or more (trials, pools) cells of a grounded run, on test sessions
where all eight prompts parsed:

- debiased ensemble (z-score, slot priors fitted on that cell's validation
  sessions, equal weights), RWRA as recorded, naive mean of raw scores;
- item-KNN rebuilt from training data only.

Primary (pre-registered): debiased ensemble vs item-KNN, paired sign-flip
test on reciprocal rank with a paired bootstrap 95% CI, Holm across all cells
given in one call. Secondary, Holm as its own family: RWRA vs item-KNN.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores  # noqa: E402
from llm_session_reco.metrics import tie_aware_metrics  # noqa: E402
from llm_session_reco.statistics import holm_adjust, paired_bootstrap_ci, paired_sign_flip_test  # noqa: E402
from scripts.compare_grounding import GROUNDING_CONTEXT, _by_prompt, _item_knn_ranker  # noqa: E402
from scripts.evaluate_debiased import read_jsonl  # noqa: E402


def _compare(a: list[float], b: list[float], *, n_boot: int, seed: int) -> dict:
    ci = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    return {"mean_difference": ci["mean_difference"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            "p_value": paired_sign_flip_test(a, b, seed=seed)["p_value"], "n_pairs": ci["n_pairs"]}


def evaluate_cell(trials: list[dict], pools: list[dict], item_knn, *, n_boot: int = 2000, seed: int = 0) -> dict:
    split = {p["session_id"]: p["split"] for p in pools}
    records = [r for r in trials if r["session_id"] in split]
    answers = {r["session_id"]: _by_prompt(r, GROUNDING_CONTEXT) for r in records}
    prompts = sorted({p for a in answers.values() for p in a})
    if not prompts:
        raise ValueError(f"no {GROUNDING_CONTEXT} members in the trials")
    complete = [r for r in records if set(answers[r["session_id"]]) == set(prompts)]
    priors = fit_slot_priors(a for r in complete if split[r["session_id"]] == "validation"
                             for a in answers[r["session_id"]].values())
    rr: dict[str, list[float]] = {"debiased": [], "rwra": [], "naive": [], "item_knn": []}
    flat = []
    for record in complete:
        flat += [len(set(a.item_scores.values())) == 1 for a in answers[record["session_id"]].values()]
        if split[record["session_id"]] != "test":
            continue
        rwra = (record.get("reliability_weighted") or {}).get("position_scores")
        if not rwra:
            continue
        target, pool = record["target_item_id"], list(record["candidate_item_ids"])
        session = answers[record["session_id"]].values()
        rr["debiased"].append(tie_aware_metrics(mean_scores([calibrated_scores(a, priors) for a in session]), target)["RR"])
        rr["rwra"].append(tie_aware_metrics(dict(zip(pool, rwra)), target)["RR"])
        rr["naive"].append(tie_aware_metrics(mean_scores([a.item_scores for a in session]), target)["RR"])
        rr["item_knn"].append(tie_aware_metrics(item_knn(record["prefix_item_ids"], pool), target)["RR"])
    return {
        "pool_size": len(complete[0]["candidate_item_ids"]) if complete else None,
        "test_sessions_compared": len(rr["item_knn"]),
        "flat_answer_share": float(np.mean(flat)) if flat else None,
        "mrr": {k: float(np.mean(v)) for k, v in rr.items()},
        "debiased_vs_item_knn": _compare(rr["debiased"], rr["item_knn"], n_boot=n_boot, seed=seed),
        "rwra_vs_item_knn": _compare(rr["rwra"], rr["item_knn"], n_boot=n_boot, seed=seed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cell", nargs=4, action="append", required=True,
                        metavar=("NAME", "DOMAIN", "TRIALS", "POOLS"),
                        help="one cell: a label, its domain, grounded trials JSONL and pools JSONL")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rankers: dict[str, object] = {}
    cells = {}
    for name, domain, trials, pools in args.cell:
        if domain not in rankers:
            rankers[domain] = _item_knn_ranker(domain, args.data_root, args.processed_dir)
        cells[name] = evaluate_cell(read_jsonl(Path(trials)), read_jsonl(Path(pools)), rankers[domain],
                                    n_boot=args.n_boot, seed=args.seed)
    for key in ("debiased_vs_item_knn", "rwra_vs_item_knn"):
        for name, p in holm_adjust({n: c[key]["p_value"] for n, c in cells.items()}).items():
            cells[name][key]["p_holm"] = p
    summary = {"cells": cells, "note": "pre-registered (Addendum v24); Holm across all cells per comparison"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, c in cells.items():
        d = c["debiased_vs_item_knn"]
        print(f"{name}: n={c['test_sessions_compared']} debiased={c['mrr']['debiased']:.3f} "
              f"item_knn={c['mrr']['item_knn']:.3f} diff={d['mean_difference']:+.3f} p_holm={d['p_holm']:.4f}")


if __name__ == "__main__":
    main()
