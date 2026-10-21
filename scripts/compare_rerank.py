"""Experiment 8 comparisons (Addendum v32).

Each ``--cell`` gives two rankings of the same sessions, each as a file
written by ``rerank_top5.py`` and the order to read from it: ``first`` (the
debiased first pass) or ``final`` (after the second pass). On test sessions
present in both, it reports MRR, HR@1/5/10 and NDCG@5/10 of A, B and item-KNN,
the share of sessions whose second pass failed, and how often the second pass
moved the first-pass top candidate. A and B are compared on reciprocal rank
with the paired sign-flip test and a paired bootstrap 95% CI; Holm runs across
all cells given in one call, per comparison.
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

from llm_session_reco.metrics import tie_aware_metrics  # noqa: E402
from llm_session_reco.statistics import holm_adjust, paired_bootstrap_ci, paired_sign_flip_test  # noqa: E402
from scripts.evaluate_debiased import read_jsonl  # noqa: E402

METRICS = ("RR", "HR@1", "HR@5", "HR@10", "NDCG@5", "NDCG@10")
COMPARISONS = ("a_vs_b", "a_vs_item_knn", "b_vs_item_knn")
KINDS = {"first": "first_pass_order", "final": "final_order"}


def _scores(order: list[int]) -> dict[int, float]:
    return {item: float(len(order) - rank) for rank, item in enumerate(order)}


def _compare(a: list[float], b: list[float], *, n_boot: int, seed: int) -> dict:
    ci = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    return {"mean_difference": ci["mean_difference"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            "p_value": paired_sign_flip_test(a, b, seed=seed)["p_value"], "n_pairs": ci["n_pairs"]}


def evaluate_cell(run_a: list[dict], kind_a: str, run_b: list[dict], kind_b: str, item_knn, *,
                  n_boot: int = 2000, seed: int = 0) -> dict:
    a = {r["session_id"]: r for r in run_a if r["split"] == "test"}
    b = {r["session_id"]: r for r in run_b if r["split"] == "test"}
    test = sorted(set(a) & set(b))
    for s in test:
        if (a[s]["candidate_item_ids"] != b[s]["candidate_item_ids"]
                or a[s]["target_item_id"] != b[s]["target_item_id"]):
            raise ValueError(f"session {s} was scored on different candidates in the two runs")
    metrics = {name: {m: [] for m in METRICS} for name in ("a", "b", "item_knn")}
    for s in test:
        record, target = a[s], a[s]["target_item_id"]
        scored = {"a": _scores(a[s][KINDS[kind_a]]), "b": _scores(b[s][KINDS[kind_b]]),
                  "item_knn": item_knn(record["prefix_item_ids"], record["candidate_item_ids"])}
        for name, scores in scored.items():
            for m, v in tie_aware_metrics(scores, target).items():
                if m in METRICS:
                    metrics[name][m].append(v)

    def rerank_stats(runs: dict, kind: str) -> dict | None:
        if kind != "final":
            return None
        rows = [runs[s] for s in test]
        return {"second_pass_failed_share": float(np.mean([r["second_pass_failed"] is not None for r in rows])),
                "top_candidate_changed_share": float(np.mean([r["final_order"][0] != r["first_pass_order"][0]
                                                              for r in rows]))}

    rr = {name: metrics[name]["RR"] for name in metrics}
    hr1 = {name: metrics[name]["HR@1"] for name in metrics}
    return {
        "kind_a": kind_a, "kind_b": kind_b, "test_sessions_compared": len(test),
        "metrics": {name: {m: float(np.mean(v)) if v else None for m, v in ms.items()} for name, ms in metrics.items()},
        "rerank_a": rerank_stats(a, kind_a), "rerank_b": rerank_stats(b, kind_b),
        "comparisons": {
            "a_vs_b": _compare(rr["a"], rr["b"], n_boot=n_boot, seed=seed),
            "a_vs_item_knn": _compare(rr["a"], rr["item_knn"], n_boot=n_boot, seed=seed),
            "b_vs_item_knn": _compare(rr["b"], rr["item_knn"], n_boot=n_boot, seed=seed),
        },
        # Addendum v35: the same paired tests on HR@1 (a separate Holm family).
        "hr1_comparisons": {
            "a_vs_b": _compare(hr1["a"], hr1["b"], n_boot=n_boot, seed=seed),
            "a_vs_item_knn": _compare(hr1["a"], hr1["item_knn"], n_boot=n_boot, seed=seed),
            "b_vs_item_knn": _compare(hr1["b"], hr1["item_knn"], n_boot=n_boot, seed=seed),
        },
    }


def holm_across_cells(cells: dict[str, dict]) -> None:
    for family in ("comparisons", "hr1_comparisons"):
        for key in COMPARISONS:
            present = {n: c[family][key]["p_value"] for n, c in cells.items() if family in c}
            for name, p in holm_adjust(present).items():
                cells[name][family][key]["p_holm"] = p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cell", nargs=6, action="append", required=True,
                        metavar=("NAME", "DOMAIN", "FILE_A", "KIND_A", "FILE_B", "KIND_B"),
                        help="one cell: a label, its domain, and two rerank_top5.py files with first|final")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    from scripts.compare_grounding import _item_knn_ranker

    rankers: dict[str, object] = {}
    cells = {}
    for name, domain, file_a, kind_a, file_b, kind_b in args.cell:
        if kind_a not in KINDS or kind_b not in KINDS:
            parser.error("kinds must be first or final")
        if domain not in rankers:
            rankers[domain] = _item_knn_ranker(domain, args.data_root, args.processed_dir)
        cells[name] = evaluate_cell(read_jsonl(Path(file_a)), kind_a, read_jsonl(Path(file_b)), kind_b,
                                    rankers[domain], n_boot=args.n_boot, seed=args.seed)
    holm_across_cells(cells)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cells": cells, "note": "pre-registered in Addendum v32"}, indent=2),
                           encoding="utf-8")
    for name, c in cells.items():
        m, d = c["metrics"], c["comparisons"]["a_vs_b"]
        print(f"{name}: n={c['test_sessions_compared']} A={m['a']['RR']:.3f} B={m['b']['RR']:.3f} "
              f"item_knn={m['item_knn']['RR']:.3f} A-B={d['mean_difference']:+.3f} p_holm={d['p_holm']:.4f}")


if __name__ == "__main__":
    main()
