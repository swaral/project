import random

import pytest

from scripts.compare_evidence_grounding import EVIDENCE_CONTEXT, evaluate_cell, holm_across_cells
from scripts.compare_grounding import GROUNDING_CONTEXT, TITLE_CONTEXT

PROMPTS = ("baseline_scores_v1", "next_step_v2", "skip_risk_v2")


def _trial(variant, context, presented, target, signal, rng):
    return {"variant_id": variant, "context_variant_id": context, "parse_success": True,
            "presented_candidate_item_ids": presented,
            "position_scores": [50 + rng.gauss(0, 5) + (signal if item == target else 0) for item in presented]}


def _runs(sessions=240, seed=3, signals=None):
    signals = signals or {EVIDENCE_CONTEXT: 20.0, GROUNDING_CONTEXT: 5.0, TITLE_CONTEXT: 0.0}
    rng = random.Random(seed)
    runs, pools = {c: [] for c in signals}, []
    for i in range(sessions):
        pool = list(range(100, 120))
        target = pool[rng.randrange(20)]
        orders = {p: rng.sample(pool, len(pool)) for p in PROMPTS}
        base = {"session_id": f"user-{i}", "candidate_item_ids": pool, "target_item_id": target,
                "prefix_item_ids": [target]}
        for context, signal in signals.items():
            runs[context].append({**base, "member_trials": [_trial(p, context, orders[p], target, signal, rng)
                                                            for p in PROMPTS]})
        pools.append({"session_id": base["session_id"], "split": "validation" if i < 80 else "test"})
    return runs, pools


def _rule(prefix, candidates):
    # A stand-in rule that gives the target (read from the prefix) and the next item a tie at the top.
    partner = 100 + (prefix[0] - 99) % 20
    return {i: 7.0 if i in (prefix[0], partner) else 0.0 for i in candidates}


def _blind(prefix, candidates):
    return {i: 0.0 for i in candidates}


def test_evidence_run_is_compared_with_grounding_and_the_rule():
    runs, pools = _runs()
    cell = evaluate_cell(runs[EVIDENCE_CONTEXT], runs[GROUNDING_CONTEXT], runs[TITLE_CONTEXT], pools,
                         _rule, _blind, n_boot=200)
    assert cell["test_sessions_compared"] == 160
    assert cell["mrr"]["evidence"] > cell["mrr"]["grounded"] > cell["mrr"]["title_only"]
    assert abs(cell["mrr"]["rule"] - 0.75) < 1e-9  # a two-way tie at the top
    assert cell["primary"]["evidence_vs_grounded"]["mean_difference"] > 0
    assert cell["primary"]["evidence_vs_rule"]["mean_difference"] > 0
    assert cell["flat_answer_share_evidence"] == 0.0
    stable = cell["correct_and_stable"]["evidence"]
    assert sum(stable.values()) == pytest.approx(1.0)
    assert stable["all_prompts_top5"] > cell["correct_and_stable"]["title_only"]["all_prompts_top5"]
    cells = {"L1": cell, "L2": dict(cell, primary={k: dict(v) for k, v in cell["primary"].items()},
                                     secondary={k: dict(v) for k, v in cell["secondary"].items()})}
    holm_across_cells(cells)
    assert all("p_holm" in c["primary"][k] for c in cells.values() for k in c["primary"])
    assert cells["L1"]["primary"]["evidence_vs_grounded"]["p_holm"] < 0.05


def test_sessions_scored_on_different_candidates_are_rejected():
    runs, pools = _runs(sessions=100)
    runs[GROUNDING_CONTEXT][90]["target_item_id"] = -1
    try:
        evaluate_cell(runs[EVIDENCE_CONTEXT], runs[GROUNDING_CONTEXT], runs[TITLE_CONTEXT], pools,
                      _rule, _blind, n_boot=50)
    except ValueError as error:
        assert "different candidates" in str(error)
    else:
        raise AssertionError("expected a ValueError")
