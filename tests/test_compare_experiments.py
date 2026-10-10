import random

import pytest

from scripts.compare_experiments import evaluate_cell, holm_across_cells

PROMPTS = ("baseline_scores_v1", "next_step_v2", "skip_risk_v2")


def _trial(variant, context, presented, target, signal, rng):
    return {"variant_id": variant, "context_variant_id": context, "parse_success": True,
            "presented_candidate_item_ids": presented,
            "position_scores": [50 + rng.gauss(0, 5) + (signal if item == target else 0) for item in presented]}


def _runs(sessions=200, seed=4):
    rng = random.Random(seed)
    a, b, pools = [], [], []
    for i in range(sessions):
        pool = list(range(100, 120))
        target = pool[rng.randrange(20)]
        orders = {p: rng.sample(pool, len(pool)) for p in PROMPTS}
        base = {"session_id": f"user-{i}", "candidate_item_ids": pool, "target_item_id": target,
                "prefix_item_ids": [target]}
        a.append({**base, "member_trials": [_trial(p, "ctx_a", orders[p], target, 15.0, rng) for p in PROMPTS],
                  "naive_mean": {"position_scores": [float(x == target) for x in pool]}})
        b.append({**base, "member_trials": [_trial(p, "ctx_b", orders[p], target, 0.0, rng) for p in PROMPTS]})
        pools.append({"session_id": base["session_id"], "split": "validation" if i < 60 else "test"})
    return a, b, pools


def _knn(prefix, candidates):
    return {i: float(i == prefix[0]) for i in candidates}


def test_two_runs_are_compared_with_each_other_and_item_knn():
    a, b, pools = _runs()
    cell = evaluate_cell(a, "ctx_a", b, "ctx_b", pools, _knn, n_boot=200)
    assert cell["test_sessions_compared"] == 140
    m = cell["metrics"]
    assert m["item_knn"]["RR"] == 1.0 and m["item_knn"]["HR@1"] == 1.0
    assert m["a"]["RR"] > m["b"]["RR"]
    assert set(m["a"]) == {"RR", "HR@1", "HR@5", "HR@10", "NDCG@5", "NDCG@10"}
    assert cell["mrr_other_aggregations"]["a_naive"] == 1.0
    assert cell["mrr_other_aggregations"]["b_rwra"] is None
    assert cell["comparisons"]["a_vs_b"]["mean_difference"] > 0
    assert cell["flat_answer_share"]["a"] == 0.0
    cells = {"L1": cell, "L2": evaluate_cell(a, "ctx_a", b, "ctx_b", pools, _knn, n_boot=50)}
    holm_across_cells(cells)
    assert cells["L1"]["comparisons"]["a_vs_b"]["p_holm"] < 0.05


def test_runs_on_different_candidates_are_rejected():
    a, b, pools = _runs(sessions=80)
    b[70]["target_item_id"] = -1
    with pytest.raises(ValueError, match="different candidates"):
        evaluate_cell(a, "ctx_a", b, "ctx_b", pools, _knn, n_boot=20)
