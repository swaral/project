"""Addendum v32: the LLM second pass over its own top five, and its comparison script."""

import math
import random

import pytest

from llm_session_reco.llm_client import LLMRequestError, LLMResponse
from scripts.compare_rerank import evaluate_cell, holm_across_cells
from scripts.rerank_top5 import first_pass_records, presented_orders, rerank_session

PROMPTS = ("baseline_scores_v1", "next_step_v2", "skip_risk_v2")


def _records(sessions=60, seed=1):
    rng = random.Random(seed)
    trials, pools = [], []
    for i in range(sessions):
        pool = list(range(100, 120))
        target = pool[rng.randrange(20)]
        members = []
        for p in PROMPTS:
            presented = rng.sample(pool, 20)
            members.append({"variant_id": p, "context_variant_id": "ctx", "parse_success": True,
                            "presented_candidate_item_ids": presented,
                            "position_scores": [50 + rng.gauss(0, 5) + (8 if x == target else 0) for x in presented]})
        trials.append({"session_id": f"user-{i}", "candidate_item_ids": pool, "target_item_id": target,
                       "prefix_item_ids": [1, 2], "member_trials": members})
        pools.append({"session_id": f"user-{i}", "split": "validation" if i < 20 else "test"})
    return trials, pools


def test_first_pass_orders_every_complete_session_by_its_debiased_score():
    trials, pools = _records()
    trials[5]["member_trials"][0]["parse_success"] = False
    records = first_pass_records(trials, pools, "ctx")
    assert len(records) == 59 and "user-5" not in {r["session_id"] for r in records}
    record = records[0]
    assert sorted(record["first_pass_order"]) == record["candidate_item_ids"]
    assert record["split"] in ("validation", "test")


def test_presented_orders_are_a_seeded_shuffle_and_its_reverse():
    a, b = presented_orders([1, 2, 3, 4, 5], "user-1", seed=0)
    assert sorted(a) == [1, 2, 3, 4, 5] and b == a[::-1]
    assert presented_orders([1, 2, 3, 4, 5], "user-1", seed=0) == [a, b]


class _FakeClient:
    """Always prefers the item it is told to, whatever letter it gets."""

    def __init__(self, favourite, fail=False):
        self.favourite, self.fail, self.calls = favourite, fail, 0

    def generate(self, system, user):
        self.calls += 1
        if self.fail:
            raise LLMRequestError("server down")
        letter = user.split(f"title=item{self.favourite}")[0].rsplit("\n", 1)[-1].split(".")[0]
        top = [{"token": letter, "logprob": math.log(0.8)}] + [
            {"token": x, "logprob": math.log(0.05)} for x in "ABCDE" if x != letter]
        return LLMResponse(raw_text=letter, model="fake", request_id=None, latency_ms=1.0, usage=None,
                           top_logprobs=top)


def _render(order):
    return "system", "\n".join(f"{chr(65 + k)}. title=item{i}" for k, i in enumerate(order))


def test_second_pass_moves_the_preferred_item_to_the_top_and_keeps_the_rest():
    record = {"session_id": "user-3", "first_pass_order": list(range(1, 21))}
    client = _FakeClient(favourite=4)
    result = rerank_session(record, client, _render, top_k=5, seed=0)
    assert client.calls == 2
    assert result["final_order"][0] == 4
    assert sorted(result["final_order"][:5]) == [1, 2, 3, 4, 5]
    assert result["final_order"][5:] == list(range(6, 21))
    assert result["second_pass_probability"][4] == pytest.approx(0.8)
    assert result["second_pass_failed"] is None


def test_a_failed_second_pass_keeps_the_first_pass_order():
    record = {"session_id": "user-3", "first_pass_order": list(range(1, 21))}
    result = rerank_session(record, _FakeClient(favourite=4, fail=True), _render, top_k=5, seed=0)
    assert result["final_order"] == list(range(1, 21))
    assert "server down" in result["second_pass_failed"]


def test_compare_rerank_reads_first_and_final_orders():
    rows = []
    for i in range(80):
        pool = list(range(1, 21))
        target = 3
        first = [5, 4, 3, 2, 1] + list(range(6, 21))
        final = [3, 5, 4, 2, 1] + list(range(6, 21))
        rows.append({"session_id": f"u{i}", "split": "test", "candidate_item_ids": pool, "target_item_id": target,
                     "prefix_item_ids": [99], "first_pass_order": first, "final_order": final,
                     "second_pass_failed": None})
    knn = lambda prefix, candidates: {c: 0.0 for c in candidates}  # noqa: E731
    cell = evaluate_cell(rows, "final", rows, "first", knn, n_boot=100)
    assert cell["metrics"]["a"]["RR"] == 1.0 and cell["metrics"]["b"]["RR"] == pytest.approx(1 / 3)
    assert cell["rerank_a"]["top_candidate_changed_share"] == 1.0 and cell["rerank_b"] is None
    cells = {"x": cell, "y": evaluate_cell(rows, "final", rows, "first", knn, n_boot=50)}
    holm_across_cells(cells)
    assert cells["x"]["comparisons"]["a_vs_b"]["p_holm"] < 0.05


def test_rotations_put_every_candidate_at_every_letter_exactly_once():
    orders = presented_orders([1, 2, 3, 4, 5], "user-1", seed=0, scheme="rotations")
    assert len(orders) == 5 and orders[0] == presented_orders([1, 2, 3, 4, 5], "user-1", seed=0)[0]
    for slot in range(5):
        assert sorted(order[slot] for order in orders) == [1, 2, 3, 4, 5]


class _MiddleBiasedClient:
    """Puts extra weight on letter C whatever is shown there, plus a small real preference."""

    def __init__(self, favourite):
        self.favourite = favourite

    def generate(self, system, user):
        lines = user.split("\n")
        weights = {}
        for line in lines:
            letter, item = line.split(". title=item")
            weights[letter] = (6.0 if letter == "C" else 1.0) * (1.5 if int(item) == self.favourite else 1.0)
        total = sum(weights.values())
        top = [{"token": k, "logprob": math.log(v / total)} for k, v in weights.items()]
        return LLMResponse(raw_text="C", model="fake", request_id=None, latency_ms=1.0, usage=None,
                           top_logprobs=top)


def test_rotations_with_mean_logprob_cancel_a_letter_bias():
    record = {"session_id": "user-7", "first_pass_order": list(range(1, 21))}
    mirrored = rerank_session(record, _MiddleBiasedClient(favourite=2), _render, top_k=5, seed=0)
    middle = presented_orders(list(range(1, 6)), "user-7", seed=0)[0][2]
    assert mirrored["final_order"][0] == middle != 2
    balanced = rerank_session(record, _MiddleBiasedClient(favourite=2), _render, top_k=5, seed=0,
                              orders="rotations", combine_rule="mean_logprob")
    assert len(balanced["calls"]) == 5 and balanced["final_order"][0] == 2
    assert balanced["orders"] == "rotations" and balanced["combine"] == "mean_logprob"
