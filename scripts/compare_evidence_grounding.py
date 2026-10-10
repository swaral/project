"""Experiment 4: grounding with the evidence-rule score (Addendum v27).

For each cell (one ladder level of one domain), on test sessions where all
eight prompts parsed in Experiment 4 (``context_evidence_v1``), Experiment 3
(``context_collab_v2``) and Experiment 1 (``context_title_v1``):

Primary (Holm across both comparisons in every cell given in one call):

1. Experiment 4 debiased ensemble vs Experiment 3 debiased ensemble (does
   showing the score help the LLM use the evidence?);
2. Experiment 4 debiased ensemble vs the evidence rule alone (does the LLM
   add anything beyond the score it is shown?).

Secondary (Holm across cells, per comparison): Experiment 4 vs item-KNN and
vs Experiment 1. Also reported: prompt agreement (tau-b) in Experiments 3
and 4, the all-tied answer share, and how often the ensemble's top candidate
has the session's highest evidence score.

Accuracy uses reciprocal rank with the paired sign-flip test and a paired
bootstrap 95% CI. Each run's debiased ensemble uses slot priors fitted on its
own validation sessions where all eight prompts parsed.

Addendum v28 reuses this design for Experiments 5 and 6: ``--evidence-context``
and ``--baseline-context`` name the run under test and the run it is compared
with (Experiment 5: ``context_evidence_v2`` vs ``context_evidence_v1``;
Experiment 6: its ``context_collab_v2`` choice run vs Experiment 3). It also
reports, per run, the share of test sessions where the target is in the top
five of all eight prompts, of none, or of some (correct-and-stable).
"""

from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores  # noqa: E402
from llm_session_reco.metrics import tie_aware_metrics  # noqa: E402
from llm_session_reco.statistics import holm_adjust, paired_bootstrap_ci, paired_sign_flip_test  # noqa: E402
from scripts.compare_grounding import GROUNDING_CONTEXT, TITLE_CONTEXT, _agreement, _by_prompt  # noqa: E402
from scripts.evaluate_debiased import read_jsonl  # noqa: E402

EVIDENCE_CONTEXT = "context_evidence_v1"
PRIMARY = ("evidence_vs_grounded", "evidence_vs_rule")
SECONDARY = ("evidence_vs_item_knn", "evidence_vs_title_only")

Ranker = Callable[[Sequence[int], Sequence[int]], dict[int, float]]


def _compare(a: list[float], b: list[float], *, n_boot: int, seed: int) -> dict:
    ci = paired_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    return {"mean_difference": ci["mean_difference"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
            "p_value": paired_sign_flip_test(a, b, seed=seed)["p_value"], "n_pairs": ci["n_pairs"]}


def _complete(trials: list[dict], split: dict[str, str], context: str) -> dict[str, dict]:
    answers = {r["session_id"]: _by_prompt(r, context) for r in trials if r["session_id"] in split}
    prompts = {p for a in answers.values() for p in a}
    if not prompts:
        raise ValueError(f"no {context} members in the trials")
    return {s: a for s, a in answers.items() if set(a) == prompts}


def _debiased(answers: dict[str, dict], split: dict[str, str]) -> dict[str, dict[int, float]]:
    priors = fit_slot_priors(a for s, aa in answers.items() if split[s] == "validation" for a in aa.values())
    return {s: mean_scores([calibrated_scores(a, priors) for a in aa.values()]) for s, aa in answers.items()}


def _stability(answers: dict, target: int) -> str:
    """Target in the top five of all prompts, of none, or of some (tie-aware)."""

    hits = [tie_aware_metrics(a.item_scores, target)["HR@5"] for a in answers.values()]
    if all(h == 1.0 for h in hits):
        return "all_prompts_top5"
    if all(h == 0.0 for h in hits):
        return "no_prompt_top5"
    return "some_prompts_top5"


def evaluate_cell(evidence_trials: list[dict], grounded_trials: list[dict], title_trials: list[dict],
                  pools: list[dict], evidence_rule: Ranker, item_knn: Ranker, *,
                  n_boot: int = 2000, seed: int = 0, evidence_context: str = EVIDENCE_CONTEXT,
                  baseline_context: str = GROUNDING_CONTEXT) -> dict:
    split = {p["session_id"]: p["split"] for p in pools}
    runs = {"evidence": _complete(evidence_trials, split, evidence_context),
            "grounded": _complete(grounded_trials, split, baseline_context),
            "title_only": _complete(title_trials, split, TITLE_CONTEXT)}
    debiased = {name: _debiased(answers, split) for name, answers in runs.items()}
    records = {r["session_id"]: r for r in evidence_trials if r["session_id"] in split}
    for name, trials in (("grounded", grounded_trials), ("title_only", title_trials)):
        for r in trials:
            own = records.get(r["session_id"])
            if own is not None and (own["candidate_item_ids"] != r["candidate_item_ids"]
                                    or own["target_item_id"] != r["target_item_id"]):
                raise ValueError(f"session {r['session_id']} was scored on different candidates in {name}")
    test = sorted(s for s in runs["evidence"] if split[s] == "test" and all(s in runs[n] for n in runs))
    rr: dict[str, list[float]] = {k: [] for k in ("evidence", "grounded", "title_only", "rule", "item_knn")}
    agreement = {"evidence": [], "grounded": []}
    follows_rule = []
    stability = {name: [] for name in runs}
    for s in test:
        record = records[s]
        pool, target, prefix = list(record["candidate_item_ids"]), record["target_item_id"], record["prefix_item_ids"]
        rule = evidence_rule(prefix, pool)
        for name in ("evidence", "grounded", "title_only"):
            rr[name].append(tie_aware_metrics(debiased[name][s], target)["RR"])
        rr["rule"].append(tie_aware_metrics(rule, target)["RR"])
        rr["item_knn"].append(tie_aware_metrics(item_knn(prefix, pool), target)["RR"])
        for name in agreement:
            agreement[name].append(_agreement(runs[name][s], pool))
        for name in stability:
            stability[name].append(_stability(runs[name][s], target))
        top = max(debiased["evidence"][s].values())
        best = [i for i, v in debiased["evidence"][s].items() if v == top]
        follows_rule.append(float(np.mean([rule[i] == max(rule.values()) for i in best])))
    flat = [len(set(a.item_scores.values())) == 1 for aa in runs["evidence"].values() for a in aa.values()]
    cmp = lambda a, b: _compare(rr[a], rr[b], n_boot=n_boot, seed=seed)  # noqa: E731
    return {
        "evidence_context": evidence_context,
        "baseline_context": baseline_context,
        "test_sessions_compared": len(test),
        "correct_and_stable": {
            name: {kind: float(np.mean([v == kind for v in values])) if values else None
                   for kind in ("all_prompts_top5", "some_prompts_top5", "no_prompt_top5")}
            for name, values in stability.items()
        },
        "mrr": {k: float(np.mean(v)) for k, v in rr.items()},
        "agreement_tau_b": {k: float(np.mean(v)) for k, v in agreement.items()},
        "flat_answer_share_evidence": float(np.mean(flat)),
        "top_candidate_has_highest_evidence_share": float(np.mean(follows_rule)),
        "primary": {"evidence_vs_grounded": cmp("evidence", "grounded"), "evidence_vs_rule": cmp("evidence", "rule")},
        "secondary": {"evidence_vs_item_knn": cmp("evidence", "item_knn"),
                      "evidence_vs_title_only": cmp("evidence", "title_only")},
    }


def holm_across_cells(cells: dict[str, dict]) -> None:
    """Primary: one Holm family over both comparisons in every cell; secondary: per comparison."""

    primary = {(c, k): cells[c]["primary"][k]["p_value"] for c in cells for k in PRIMARY}
    for (c, k), p in holm_adjust(primary).items():
        cells[c]["primary"][k]["p_holm"] = p
    for k in SECONDARY:
        for c, p in holm_adjust({c: cells[c]["secondary"][k]["p_value"] for c in cells}).items():
            cells[c]["secondary"][k]["p_holm"] = p


def _rankers(domain: str, data_root: Path, processed_dir: Path, items_file: Path) -> tuple[Ranker, Ranker]:
    from scripts.compare_grounding import _item_knn_ranker
    from scripts.run_ensemble import _context_feature_builder, _load_item_context

    titles, genres, _ = _load_item_context(domain, data_root, None, items_file)
    builder = _context_feature_builder(Namespace(items_file=items_file, domain=domain, data_root=data_root),
                                       titles, genres)

    def evidence_rule(prefix: Sequence[int], candidates: Sequence[int]) -> dict[int, float]:
        return {i: float(v) for i, v in builder.evidence_scores(prefix, candidates).items()}

    return evidence_rule, _item_knn_ranker(domain, data_root, processed_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cell", nargs=5, action="append", required=True,
                        metavar=("NAME", "POOLS", "EVIDENCE_TRIALS", "GROUNDED_TRIALS", "TITLE_TRIALS"),
                        help="one cell: a label, its pools JSONL and the Experiment 4, 3 and 1 trials JSONL")
    parser.add_argument("--domain", required=True)
    parser.add_argument("--evidence-context", default=EVIDENCE_CONTEXT,
                        help="context of the run under test (EVIDENCE_TRIALS)")
    parser.add_argument("--baseline-context", default=GROUNDING_CONTEXT,
                        help="context of the run it is compared with (GROUNDED_TRIALS)")
    parser.add_argument("--items-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    evidence_rule, item_knn = _rankers(args.domain, args.data_root, args.processed_dir, args.items_file)
    cells = {name: evaluate_cell(read_jsonl(Path(e)), read_jsonl(Path(g)), read_jsonl(Path(t)),
                                 read_jsonl(Path(pools)), evidence_rule, item_knn,
                                 n_boot=args.n_boot, seed=args.seed,
                                 evidence_context=args.evidence_context,
                                 baseline_context=args.baseline_context)
             for name, pools, e, g, t in args.cell}
    holm_across_cells(cells)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"cells": cells, "note": "pre-registered in Addenda v27/v28"}, indent=2),
                           encoding="utf-8")
    for name, c in cells.items():
        m = c["mrr"]
        print(f"{name}: n={c['test_sessions_compared']} evidence={m['evidence']:.3f} grounded={m['grounded']:.3f} "
              f"rule={m['rule']:.3f} item_knn={m['item_knn']:.3f} "
              f"p_holm(vs grounded)={c['primary']['evidence_vs_grounded']['p_holm']:.4f} "
              f"p_holm(vs rule)={c['primary']['evidence_vs_rule']['p_holm']:.4f}")


if __name__ == "__main__":
    main()
