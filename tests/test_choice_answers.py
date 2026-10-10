"""Addendum v28: letter-choice answers scored by token probabilities, and the
Experiment 5 guidance sentence."""

import io
import json
import math

import pytest

from llm_session_reco import llm_client
from llm_session_reco.llm_client import ChatCompletionsClient, LLMRequestError
from llm_session_reco.prompts import STRATEGY_PROMPT_SET, choice_labels, render_baseline_prompt
from scripts.run_ensemble import choice_scores

TITLES = {1: "Toy Story (1995)", 2: "Toy Story 2 (1999)", 3: "Shrek (2001)", 4: "Heat (1995)"}
FIELDS = ({}, {i: f"co_chosen_with=none; link=none; follows=none; evidence_score={i}" for i in (2, 3, 4)})


def test_choice_prompt_labels_candidates_with_letters_and_asks_for_one():
    prompt = render_baseline_prompt([1], [2, 3, 4], TITLES, variant_id="next_step_v2", answer_format="choice")
    assert "A. title=Toy Story 2 (1999)\nB. title=Shrek (2001)\nC. title=Heat (1995)" in prompt.user_message
    assert "Which candidate would most" in prompt.user_message
    assert "- Return only the letter, with no other text." in prompt.user_message
    assert "scores array" not in prompt.user_message
    assert "1. title=Toy Story (1995)" in prompt.user_message  # history keeps numbers


def test_reversed_choice_labels_run_from_the_bottom():
    assert choice_labels(3) == ["A", "B", "C"]
    assert choice_labels(3, reverse=True) == ["C", "B", "A"]
    prompt = render_baseline_prompt([1], [2, 3, 4], TITLES, answer_format="choice_reversed")
    assert "C. title=Toy Story 2 (1999)\nB. title=Shrek (2001)\nA. title=Heat (1995)" in prompt.user_message
    with pytest.raises(ValueError):
        choice_labels(27)


def test_every_strategy_prompt_has_a_choice_instruction():
    for variant in STRATEGY_PROMPT_SET:
        render_baseline_prompt([1], [2, 3], TITLES, variant_id=variant, answer_format="choice")


def test_guidance_sentence_comes_after_each_strategy_instruction():
    for variant in STRATEGY_PROMPT_SET:
        prompt = render_baseline_prompt([1], [2, 3, 4], TITLES, variant_id=variant,
                                        context_variant_id="context_evidence_v2", item_fields=FIELDS,
                                        domain_noun="game")
        text = prompt.user_message
        guidance = text.index("Each candidate has an evidence_score from 0 to 7")
        assert text.index("Item context format:") < guidance < text.index("Candidate positions to rank")
        assert "connect it to this user's games" in text
    plain = render_baseline_prompt([1], [2, 3, 4], TITLES, context_variant_id="context_evidence_v1",
                                   item_fields=FIELDS)
    assert "Each candidate has an evidence_score" not in plain.user_message


def test_choice_scores_sum_letter_tokens_and_keep_the_order():
    top = [{"token": "B", "logprob": math.log(0.6)}, {"token": " B", "logprob": math.log(0.1)},
           {"token": "A", "logprob": math.log(0.2)}, {"token": "a", "logprob": math.log(0.05)},
           {"token": "Z", "logprob": math.log(0.01)}]
    scores, probabilities = choice_scores(top, ["A", "B", "C"])
    assert probabilities == pytest.approx({"A": 0.2, "B": 0.7, "C": 0.0})
    assert scores[1] > scores[0] > scores[2] == 0.0
    assert scores[1] == pytest.approx(100 + 100 * math.log(0.7) / 30)
    assert choice_scores([{"token": "A", "logprob": 0.0}], ["A"])[0] == [100.0]
    assert choice_scores([{"token": "A", "logprob": -40.0}], ["A"])[0] == [0.0]


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _client_with(monkeypatch, payload, sent):
    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return _Response(json.dumps(payload).encode())
    monkeypatch.setattr(llm_client, "urlopen", fake_urlopen)
    return ChatCompletionsClient(model="m", api_key=None, base_url="http://x/v1", choice_mode=True)


def test_choice_client_asks_for_one_token_with_logprobs(monkeypatch):
    sent = []
    payload = {"choices": [{"message": {"content": "B"}, "logprobs": {"content": [
        {"token": "B", "logprob": -0.1, "top_logprobs": [{"token": "B", "logprob": -0.1},
                                                          {"token": "A", "logprob": -2.5}]}]}}]}
    response = _client_with(monkeypatch, payload, sent).generate("system", "user")
    assert sent[0]["max_tokens"] == 1 and sent[0]["logprobs"] is True and sent[0]["top_logprobs"] == 20
    assert "response_format" not in sent[0]
    assert response.raw_text == "B"
    assert response.top_logprobs == [{"token": "B", "logprob": -0.1}, {"token": "A", "logprob": -2.5}]


def test_choice_client_fails_when_the_server_gives_no_logprobs(monkeypatch):
    with pytest.raises(LLMRequestError, match="logprobs"):
        _client_with(monkeypatch, {"choices": [{"message": {"content": "B"}}]}, []).generate("s", "u")


def test_strict_sentence_follows_the_choice_instruction():
    fields = ({}, {i: "co_chosen_with=none; link=none; follows=none" for i in (2, 3, 4)})
    prompt = render_baseline_prompt([1], [2, 3, 4], TITLES, variant_id="skip_risk_v2",
                                    context_variant_id="context_evidence_v3", item_fields=fields,
                                    domain_noun="game", answer_format="choice")
    text = prompt.user_message
    strict = text.index("Use the evidence about other users strictly.")
    assert text.index("least likely to skip") < strict < text.index("Candidates (exactly 3")
    assert "You must choose a candidate" in text
    assert "C. title=Heat (1995); co_chosen_with=none; link=none; follows=none\n" in text
    assert "evidence_score" not in text and "evidence score" not in text
