"""Experiment 8 second pass (Addendum v32): the LLM re-ranks its own top five.

The first pass is a debiased ensemble of the eight strategy prompts (slot
priors fitted on that run's validation sessions where all eight prompts
parsed); candidates are ordered by that score, ties by pool position. Either
give the first-pass trials (``--trials --pools --first-pass-context``), or a
first-pass file written earlier with ``--write-first-pass``.

For every session, the top ``--top-k`` candidates are shown twice, in a
seeded order and in its reverse (``--orders mirror``, Addendum v32), or once
per cyclic rotation of that order (``--orders rotations``, Addendum v35), so
every candidate takes every letter exactly once; labelled with letters, with the same history
and item fields as the first pass (the collaborative fields are computed over
all 20 candidates, as the first pass saw them). The model answers one letter;
each candidate's second-pass score is the mean of its letter probabilities
(``--combine mean_prob``, v32) or of their logarithms (``--combine
mean_logprob``, v35: with full rotations a letter's bias then adds the same
amount to every candidate, so it cancels). The final order puts the top
candidates in descending second-pass probability (ties by first-pass order)
and keeps every other candidate where the first pass put it. If a call fails,
the session keeps its first-pass order and is marked.

The LLM is the only ranker in both passes; nothing is trained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from argparse import Namespace
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores  # noqa: E402
from llm_session_reco.context_features import ANON_CONTEXTS, anonymize_titles  # noqa: E402
from llm_session_reco.llm_client import LLMRequestError, create_client  # noqa: E402
from llm_session_reco.prompts import choice_labels, render_baseline_prompt  # noqa: E402
from scripts.compare_grounding import _by_prompt  # noqa: E402
from scripts.evaluate_debiased import read_jsonl  # noqa: E402
from scripts.run_ensemble import _context_feature_builder, _load_item_context, choice_scores  # noqa: E402

RERANK_VARIANT = "baseline_scores_v1"


def first_pass_records(trials: list[dict], pools: list[dict], context: str) -> list[dict]:
    """Every session where all prompts parsed, with its debiased first-pass order."""

    split = {p["session_id"]: p["split"] for p in pools}
    records = {r["session_id"]: r for r in trials if r["session_id"] in split}
    answers = {s: _by_prompt(r, context) for s, r in records.items()}
    prompts = {p for a in answers.values() for p in a}
    if not prompts:
        raise ValueError(f"no {context} members in the trials")
    complete = {s: a for s, a in answers.items() if set(a) == prompts}
    priors = fit_slot_priors(a for s, aa in complete.items() if split[s] == "validation" for a in aa.values())
    out = []
    for s in sorted(complete):
        record = records[s]
        pool = [int(i) for i in record["candidate_item_ids"]]
        scores = mean_scores([calibrated_scores(a, priors) for a in complete[s].values()])
        order = sorted(pool, key=lambda i: (-scores[i], pool.index(i)))
        out.append({"session_id": s, "split": split[s], "target_item_id": int(record["target_item_id"]),
                    "candidate_item_ids": pool, "prefix_item_ids": [int(i) for i in record["prefix_item_ids"]],
                    "first_pass_order": order})
    return out


ORDER_SCHEMES = ("mirror", "rotations")
COMBINE_RULES = ("mean_prob", "mean_logprob")
LOG_FLOOR = 1e-12


def presented_orders(top: list[int], session_id: str, seed: int, scheme: str = "mirror") -> list[list[int]]:
    """A seeded order of the top candidates and its reverse, or all its cyclic rotations."""

    key = int(hashlib.sha256(f"{seed}:{session_id}:rerank".encode()).hexdigest(), 16)
    order = list(top)
    random.Random(key).shuffle(order)
    if scheme == "rotations":
        return [order[k:] + order[:k] for k in range(len(order))]
    if scheme != "mirror":
        raise ValueError(f"unknown order scheme {scheme!r}")
    return [order, order[::-1]]


def combine(values: list[float], rule: str) -> float:
    """Mean letter probability, or mean log-probability, of one candidate."""

    if rule == "mean_logprob":
        return sum(math.log(v + LOG_FLOOR) for v in values) / len(values)
    if rule != "mean_prob":
        raise ValueError(f"unknown combine rule {rule!r}")
    return sum(values) / len(values)


def rerank_session(record: dict, client, render, *, top_k: int, seed: int,
                   orders: str = "mirror", combine_rule: str = "mean_prob") -> dict:
    """Second pass for one session. ``render(order) -> (system, user)`` builds a prompt."""

    first = record["first_pass_order"]
    top = first[:top_k]
    calls, probabilities, failed = [], {i: [] for i in top}, None
    for order in presented_orders(top, record["session_id"], seed, orders):
        labels = choice_labels(len(order))
        system, user = render(order)
        try:
            response = client.generate(system, user)
            _, letter_p = choice_scores(response.top_logprobs or [], labels)
        except (LLMRequestError, ValueError, KeyError) as error:
            failed = str(error)
            break
        for label, item in zip(labels, order):
            probabilities[item].append(letter_p[label])
        calls.append({"order": order, "letter_probabilities": letter_p, "raw_response": response.raw_text,
                      "latency_ms": response.latency_ms})
    if failed is None:
        second = {i: combine(p, combine_rule) for i, p in probabilities.items()}
        final = sorted(top, key=lambda i: (-second[i], top.index(i))) + first[top_k:]
    else:
        second, final = None, list(first)
    return {**record, "top_k": top_k, "orders": orders, "combine": combine_rule, "calls": calls,
            "second_pass_probability": second,
            "second_pass_failed": failed, "final_order": final}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", required=True)
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--items-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--context", required=True, help="item fields shown in the second pass")
    parser.add_argument("--first-pass", type=Path, help="first-pass JSONL written by --write-first-pass")
    parser.add_argument("--trials", type=Path, help="first-pass trials JSONL (with --pools)")
    parser.add_argument("--pools", type=Path)
    parser.add_argument("--first-pass-context", help="member context of the first-pass trials")
    parser.add_argument("--write-first-pass", type=Path, help="save the first pass and, with --first-pass-only, stop")
    parser.add_argument("--first-pass-only", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--orders", choices=ORDER_SCHEMES, default="mirror")
    parser.add_argument("--combine", choices=COMBINE_RULES, default="mean_prob")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-runtime-minutes", type=float, default=None)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.first_pass:
        records = read_jsonl(args.first_pass)
    elif args.trials and args.pools and args.first_pass_context:
        records = first_pass_records(read_jsonl(args.trials), read_jsonl(args.pools), args.first_pass_context)
    else:
        parser.error("give --first-pass, or --trials with --pools and --first-pass-context")
    if args.write_first_pass:
        args.write_first_pass.parent.mkdir(parents=True, exist_ok=True)
        args.write_first_pass.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    if args.first_pass_only:
        print(json.dumps({"first_pass_sessions": len(records), "written": str(args.write_first_pass)}))
        return
    if args.output is None:
        parser.error("--output is required unless --first-pass-only")

    titles, genres, noun = _load_item_context(args.domain, args.data_root, None, args.items_file)
    if args.context in ANON_CONTEXTS:
        titles = anonymize_titles(titles)  # Addendum v37: titles hidden
    builder = _context_feature_builder(Namespace(items_file=args.items_file, domain=args.domain,
                                                 data_root=args.data_root), titles, genres)
    examples = {str(r["session_id"]): r for r in read_jsonl(args.examples)}
    client = create_client("chat-completions", model=args.model, base_url=args.base_url, temperature=0.0,
                           top_p=1.0, max_tokens=1, timeout_seconds=args.timeout, json_mode=False,
                           candidate_count=args.top_k, choice_mode=True)
    done = set()
    if args.resume and args.output.is_file():
        done = {r["session_id"] for r in read_jsonl(args.output)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started, written, failed = time.monotonic(), 0, 0
    with args.output.open("a" if args.resume else "w", encoding="utf-8") as handle:
        for record in records:
            if record["session_id"] in done:
                continue
            if args.max_runtime_minutes and time.monotonic() - started > args.max_runtime_minutes * 60:
                break
            example = examples[record["session_id"]]
            # A slim first-pass file may leave the history out; it is the clean example's.
            record.setdefault("prefix_item_ids", [int(i) for i in example["prefix_item_ids"]])
            prefix, pool = record["prefix_item_ids"], record["candidate_item_ids"]
            user_id = int(example["user_id"])
            if args.context == "context_title_v1":  # Addendum v37: no item fields at all
                history_fields, candidate_fields = {}, {i: "" for i in pool}
            else:
                history_fields, candidate_fields = builder.fields(args.context, user_id, prefix, pool)

            def render(order, prefix=prefix, history_fields=history_fields, candidate_fields=candidate_fields):
                prompt = render_baseline_prompt(
                    prefix, order, titles, variant_id=RERANK_VARIANT, context_variant_id=args.context,
                    item_genres=genres, domain_noun=noun, answer_format="choice",
                    item_fields=(history_fields, {i: candidate_fields[i] for i in order}))
                return prompt.system_message, prompt.user_message

            result = rerank_session(record, client, render, top_k=args.top_k, seed=args.seed,
                                    orders=args.orders, combine_rule=args.combine)
            failed += result["second_pass_failed"] is not None
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            written += 1
    print(json.dumps({"output": str(args.output), "sessions_written": written, "skipped_existing": len(done),
                      "second_pass_failures": failed, "context": args.context, "top_k": args.top_k,
                      "orders": args.orders, "combine": args.combine}, indent=2))


if __name__ == "__main__":
    main()
