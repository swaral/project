"""Compare two runs of the same sessions, and each with item-KNN (Addendum v30).

Each ``--cell`` names a domain, its pools file, and two trials files with the
context their members used: run A (e.g. Experiment 6) and run B (e.g.
Experiment 3 or 1). On test sessions where all eight prompts parsed in both
runs, it reports for A, B and item-KNN: MRR, HR@1/5/10 and NDCG@5/10 of the
debiased ensemble (slot priors fitted on each run's complete validation
sessions), plus RWRA and the naive mean as recorded, prompt agreement
(tau-b), all-tied answers and parse failures.

Comparisons use reciprocal rank with the paired sign-flip test and a paired
bootstrap 95% CI. Holm runs across all cells given in one call, separately
for A vs B, A vs item-KNN and B vs item-KNN.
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
from scripts.compare_grounding import _agreement, _by_prompt  # noqa: E402
from scripts.evaluate_debiased import read_jsonl  # noqa: E402

METRICS = ("RR", "HR@1", "HR@5", "HR@10", "NDCG@5", "NDCG@10")
COMPARISONS = ("a_vs_b", "a_vs_item_knn", "b_vs_item_knn")


def _compare(a: list[float], b: list[float], *, n_boot: int, seed: int) -> dict:
    ci = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    return {"mean_difference": ci["mean_difference"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            "p_value": paired_sign_flip_test(a, b, seed=seed)["p_value"], "n_pairs": ci["n_pairs"]}


def _run(trials: list[dict], split: dict[str, str], context: str) -> dict:
    records = {r["session_id"]: r for r in trials if r["session_id"] in split}
    answers = {s: _by_prompt(r, context) for s, r in records.items()}
    prompts = {p for a in answers.values() for p in a}
    if not prompts:
        raise ValueError(f"no {context} members in the trials")
    complete = {s: a for s, a in answers.items() if set(a) == prompts}
    priors = fit_slot_priors(a for s, aa in complete.items() if split[s] == "validation" for a in aa.values())
    trials_all = [t for r in records.values() for t in r.get("member_trials", [])]
    parsed = [a for aa in answers.values() for a in aa.values()]
    return {
        "records": records,
        "answers": complete,
        "debiased": {s: mean_scores([calibrated_scores(a, priors) for a in aa.values()]) for s, aa in complete.items()},
        "parse_failure_share": 1 - len(parsed) / len(trials_all) if trials_all else None,
        "flat_answer_share": float(np.mean([len(set(a.item_scores.values())) == 1 for a in parsed])) if parsed else None,
    }


def _recorded(record: dict, key: str) -> dict[int, float] | None:
    scores = (record.get(key) or {}).get("position_scores")
    return dict(zip(record["candidate_item_ids"], scores)) if scores else None


def evaluate_cell(trials_a: list[dict], context_a: str, trials_b: list[dict], context_b: str,
                  pools: list[dict], item_knn, *, n_boot: int = 2000, seed: int = 0) -> dict:
    split = {p["session_id"]: p["split"] for p in pools}
    runs = {"a": _run(trials_a, split, context_a), "b": _run(trials_b, split, context_b)}
    for s, r in runs["a"]["records"].items():
        other = runs["b"]["records"].get(s)
        if other is not None and (other["candidate_item_ids"] != r["candidate_item_ids"]
                                  or other["target_item_id"] != r["target_item_id"]):
            raise ValueError(f"session {s} was scored on different candidates in the two runs")
    test = sorted(s for s in runs["a"]["debiased"] if split[s] == "test" and s in runs["b"]["debiased"])
    metrics = {name: {m: [] for m in METRICS} for name in ("a", "b", "item_knn")}
    extra = {f"{run}_{kind}": [] for run in ("a", "b") for kind in ("rwra", "naive")}
    agreement = {"a": [], "b": []}
    for s in test:
        record = runs["a"]["records"][s]
        target, pool = record["target_item_id"], list(record["candidate_item_ids"])
        scored = {"a": runs["a"]["debiased"][s], "b": runs["b"]["debiased"][s],
                  "item_knn": item_knn(record["prefix_item_ids"], pool)}
        for name, scores in scored.items():
            for m, v in tie_aware_metrics(scores, target).items():
                if m in METRICS:
                    metrics[name][m].append(v)
        for run in ("a", "b"):
            r = runs[run]["records"][s]
            for kind, key in (("rwra", "reliability_weighted"), ("naive", "naive_mean")):
                recorded = _recorded(r, key)
                if recorded:
                    extra[f"{run}_{kind}"].append(tie_aware_metrics(recorded, target)["RR"])
            agreement[run].append(_agreement(runs[run]["answers"][s], pool))
    rr = {name: metrics[name]["RR"] for name in metrics}
    return {
        "context_a": context_a,
        "context_b": context_b,
        "test_sessions_compared": len(test),
        "metrics": {name: {m: float(np.mean(v)) if v else None for m, v in ms.items()} for name, ms in metrics.items()},
        "mrr_other_aggregations": {k: float(np.mean(v)) if v else None for k, v in extra.items()},
        "agreement_tau_b": {k: float(np.mean(v)) if v else None for k, v in agreement.items()},
        "parse_failure_share": {k: runs[k]["parse_failure_share"] for k in runs},
        "flat_answer_share": {k: runs[k]["flat_answer_share"] for k in runs},
        "comparisons": {
            "a_vs_b": _compare(rr["a"], rr["b"], n_boot=n_boot, seed=seed),
            "a_vs_item_knn": _compare(rr["a"], rr["item_knn"], n_boot=n_boot, seed=seed),
            "b_vs_item_knn": _compare(rr["b"], rr["item_knn"], n_boot=n_boot, seed=seed),
        },
    }


def holm_across_cells(cells: dict[str, dict]) -> None:
    for key in COMPARISONS:
        for name, p in holm_adjust({n: c["comparisons"][key]["p_value"] for n, c in cells.items()}).items():
            cells[name]["comparisons"][key]["p_holm"] = p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cell", nargs=7, action="append", required=True,
                        metavar=("NAME", "DOMAIN", "POOLS", "TRIALS_A", "CONTEXT_A", "TRIALS_B", "CONTEXT_B"),
                        help="one cell: a label, its domain, pools JSONL, and the two runs with their contexts")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from scripts.compare_grounding import _item_knn_ranker

    rankers: dict[str, object] = {}
    cells = {}
    for name, domain, pools, trials_a, context_a, trials_b, context_b in args.cell:
        if domain not in rankers:
            rankers[domain] = _item_knn_ranker(domain, args.data_root, args.processed_dir)
        cells[name] = evaluate_cell(read_jsonl(Path(trials_a)), context_a, read_jsonl(Path(trials_b)), context_b,
                                    read_jsonl(Path(pools)), rankers[domain], n_boot=args.n_boot, seed=args.seed)
    holm_across_cells(cells)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cells": cells, "note": "pre-registered in Addendum v30"}, indent=2),
                           encoding="utf-8")
    for name, c in cells.items():
        m, d = c["metrics"], c["comparisons"]["a_vs_b"]
        print(f"{name}: n={c['test_sessions_compared']} A={m['a']['RR']:.3f} B={m['b']['RR']:.3f} "
              f"item_knn={m['item_knn']['RR']:.3f} A-B={d['mean_difference']:+.3f} p_holm={d['p_holm']:.4f}")


if __name__ == "__main__":
    main()
