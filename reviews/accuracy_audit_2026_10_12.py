"""Read-only audit of saved zero-shot choice runs; writes review artifacts only.

Run from the repository root with .venv/Scripts/python.exe reviews/accuracy_audit_2026_10_12.py.
No model calls. Alternative aggregations are evaluated ONLY on cross-fitted
validation sessions. Existing-method test metrics are reproduced for diagnosis.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores, member_answers
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.prompts import STRATEGY_PROMPT_SET

RUNS = [
    ("qwen3b", "pilot_3b_choice_ladder_games_2026-10-10", ["games"]),
    ("qwen7b", "pilot_7b_choice_film_tv_2026-10-10", ["film", "tv"]),
    ("qwen7b", "pilot_7b_choice_books_music_np4_2026-10-10", ["books", "music"]),
    ("llama1b", "pilot_llama32_1b_choice_film_tv_np4_2026-10-10", ["film", "tv"]),
]
LEVELS = {"random": "L1", "popularity_matched": "L2", "attribute_matched": "L3"}
MODES = ["current", "probability_z", "probability_mean", "rank_z", "censored_log_z"]


def read(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric_mean(scores, targets):
    rows = [tie_aware_metrics(dict(enumerate(s)), int(t)) for s, t in zip(scores, targets)]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def standardize(x):
    spread = x.std(axis=-1, keepdims=True)
    return np.divide(x - x.mean(axis=-1, keepdims=True), spread,
                     out=np.zeros_like(x), where=spread > 0)


def calibrated_predict(values, slots, fit_ids, eval_ids, raw_mean=False):
    if raw_mean:
        return values[eval_ids].mean(axis=1)
    z = standardize(values)
    # Values are in presented order, so the last axis directly indexes slots.
    priors = z[fit_ids].mean(axis=0)
    corrected = z[eval_ids] - priors
    flat = values[eval_ids].std(axis=-1) == 0
    corrected[flat] = 0
    # slots[n, member, canonical_item] gives that item's presented position.
    return np.take_along_axis(corrected, slots[eval_ids], axis=-1).mean(axis=1)


def audit_cell(path, pools_path, model, domain, level):
    records = read(path)
    pools = {r["session_id"]: r for r in read(pools_path)}
    assert len({r["session_id"] for r in records}) == len(records)
    complete = []
    missing, target_missing, mass, zero_mass, raw_invalid, tokens = [], [], [], 0, 0, []
    label_picks = Counter()
    for r in records:
        p = pools[r["session_id"]]
        assert r["candidate_item_ids"] == p["candidate_item_ids"]
        assert r["target_item_id"] == p["target_item_id"]
        assert len(set(r["candidate_item_ids"])) == 20
        trials = {t["variant_id"]: t for t in r["member_trials"] if t["parse_success"]}
        if set(trials) != set(STRATEGY_PROMPT_SET):
            continue
        r["_trials"] = [trials[v] for v in STRATEGY_PROMPT_SET]
        complete.append(r)
        for t in r["_trials"]:
            labels = t["letter_labels"]
            probs = t["letter_probabilities"]
            assert len(labels) == 20 and len(set(labels)) == 20
            assert set(t["presented_candidate_item_ids"]) == set(r["candidate_item_ids"])
            ps = np.array([probs[label] for label in labels])
            expected = np.zeros(20)
            positive = ps > 0
            expected[positive] = np.clip(100 + 100 * np.log(ps[positive]) / 30, 0, 100)
            np.testing.assert_allclose(expected, t["position_scores"], atol=1e-10)
            missing.append(int(np.sum(ps == 0)))
            target_label = labels[t["presented_candidate_item_ids"].index(r["target_item_id"])]
            target_missing.append(probs[target_label] == 0)
            mass.append(float(ps.sum()))
            zero_mass += int(ps.sum() == 0)
            raw_invalid += int(t["raw_response"].strip() not in labels)
            tokens.append(t["usage"]["prompt_tokens"])
            label_picks[labels[int(np.argmax(ps))]] += 1

    n = len(complete)
    slots = np.empty((n, 8, 20), dtype=int)
    arrays = {mode: np.empty((n, 8, 20)) for mode in MODES}
    targets, val_ids, test_ids, folds = [], [], [], []
    for k, r in enumerate(complete):
        sid = r["session_id"]
        targets.append(r["candidate_item_ids"].index(r["target_item_id"]))
        (val_ids if pools[sid]["split"] == "validation" else test_ids).append(k)
        folds.append(int.from_bytes(hashlib.sha256(f"{domain}:{sid}".encode()).digest()[:8], "big") % 3)
        for j, t in enumerate(r["_trials"]):
            presented = t["presented_candidate_item_ids"]
            slots[k, j] = [presented.index(item) for item in r["candidate_item_ids"]]
            probs = np.array([t["letter_probabilities"][label] for label in t["letter_labels"]])
            conditional = probs / probs.sum() if probs.sum() else np.zeros(20)
            arrays["current"][k, j] = t["position_scores"]
            arrays["probability_z"][k, j] = conditional
            # For raw mean the vectors are already remapped into canonical order.
            arrays["probability_mean"][k, j] = conditional[slots[k, j]]
            arrays["rank_z"][k, j] = rankdata(t["position_scores"], method="average")
            floor = min(float(tk["logprob"]) for tk in t["top_logprobs"]) - 1
            logp = np.full(20, floor)
            np.log(probs, out=logp, where=probs > 0)
            arrays["censored_log_z"][k, j] = logp
    targets, folds = np.array(targets), np.array(folds)
    validation = {}
    for mode, values in arrays.items():
        predictions = np.empty((n, 20))
        for fold in range(3):
            train = [i for i in val_ids if folds[i] != fold]
            held = [i for i in val_ids if folds[i] == fold]
            assert train and held
            predictions[held] = calibrated_predict(values, slots, train, held, mode == "probability_mean")
        validation[mode] = metric_mean(predictions[val_ids], targets[val_ids])
    test_predictions = calibrated_predict(arrays["current"], slots, val_ids, test_ids)
    test_metrics = metric_mean(test_predictions, targets[test_ids])
    # Verify our vectorized calibration against the repository implementation.
    answers = {r["session_id"]: member_answers(r) for r in complete}
    priors = fit_slot_priors(a for i in val_ids for a in answers[complete[i]["session_id"]].values())
    for out_i, i in enumerate(test_ids):
        r = complete[i]
        reference = mean_scores([calibrated_scores(a, priors) for a in answers[r["session_id"]].values()])
        np.testing.assert_allclose(test_predictions[out_i], [reference[c] for c in r["candidate_item_ids"]], atol=1e-12)
    result = {
        "model": model, "domain": domain, "level": level,
        "source": str(path.relative_to(ROOT)), "source_sha256": sha(path), "pools_sha256": sha(pools_path),
        "records": len(records), "complete_records": n, "validation_n": len(val_ids), "test_n": len(test_ids),
        "answers": len(missing), "answers_with_missing_letters": float(np.mean(np.array(missing) > 0)),
        "mean_missing_letters": float(np.mean(missing)), "target_missing_share": float(np.mean(target_missing)),
        "mean_letter_mass": float(np.mean(mass)), "letter_mass_below_half": float(np.mean(np.array(mass) < .5)),
        "zero_letter_mass_answers": zero_mass, "invalid_raw_letter_answers": raw_invalid,
        "prompt_token_quantiles": dict(zip(["median", "p95", "max"], map(float, np.quantile(tokens, [.5, .95, 1])))),
        "top_letter_counts": dict(label_picks), "validation_crossfit_metrics": validation,
        "current_test_metrics": test_metrics,
    }
    rev_path = path.with_name(path.name.replace("choice_pilot", "choice_reversed_pilot"))
    if rev_path.exists():
        by_id = {r["session_id"]: r for r in complete}
        changes, paired_sessions = [], 0
        for reverse in read(rev_path):
            original = by_id[reverse["session_id"]]
            assert original["candidate_item_ids"] == reverse["candidate_item_ids"]
            assert original["prefix_item_ids"] == reverse["prefix_item_ids"]
            assert original["target_item_id"] == reverse["target_item_id"]
            orig_trials = {t["variant_id"]: t for t in original["member_trials"]}
            for b in reverse["member_trials"]:
                a = orig_trials[b["variant_id"]]
                assert a["presented_candidate_item_ids"] == b["presented_candidate_item_ids"]
                if a["parse_success"] and b["parse_success"]:
                    changes.append(int(np.argmax(a["position_scores"])) != int(np.argmax(b["position_scores"])))
            paired_sessions += 1
        result["reverse_labels"] = {"sessions": paired_sessions, "answer_pairs": len(changes),
                                    "top_candidate_change_rate": float(np.mean(changes)), "sha256": sha(rev_path)}
    return result, complete


def history_audit(domain, records):
    from llm_session_reco.domains import load_domain
    data = load_domain(f"amazon_{domain}", ROOT / "data/raw", ROOT / "data/processed")
    users = {int(r["session_id"].removeprefix("user-")): r for r in records}
    sampled = data.ratings[data.ratings.user_id.isin(users)].sort_values(["user_id", "timestamp", "item_id"])
    dislikes, nonpositive, ratings, with_dislikes, lengths, gaps = 0, 0, 0, 0, [], []
    for uid, rows in sampled.groupby("user_id", sort=False):
        prefix = rows.iloc[:-1]
        assert prefix.item_id.astype(int).tolist() == users[uid]["prefix_item_ids"]
        d = int((prefix.rating <= 2).sum())
        dislikes += d
        nonpositive += int((prefix.rating < 4).sum())
        ratings += len(prefix)
        with_dislikes += int(d > 0)
        lengths.append(len(prefix))
        gaps.extend(np.diff(rows.timestamp.to_numpy()).tolist())
    return {"unique_sampled_users": len(users), "history_interactions": ratings,
            "history_rating_le2_share": dislikes / ratings,
            "history_rating_lt4_share": nonpositive / ratings,
            "users_with_history_rating_le2_share": with_dislikes / len(users),
            "history_length_quantiles": dict(zip(["median", "p95", "max"], map(float, np.quantile(lengths, [.5, .95, 1])))),
            "interaction_gap_days_quantiles": dict(zip(["median", "p90"], map(float, np.quantile(gaps, [.5, .9]) / 86400))),
            "interaction_gap_over_30_days_share": float(np.mean(np.array(gaps) > 30 * 86400))}


def main():
    cells, histories = {}, {}
    for model, folder, domains in RUNS:
        for domain in domains:
            for pool, level in LEVELS.items():
                path = ROOT / "results" / folder / f"amazon_{domain}_{pool}_shuffled_choice_pilot_trials.jsonl"
                pools = ROOT / "data/processed" / f"amazon_{domain}_pool_{pool}.jsonl"
                key = f"{model}_{domain}_{level}"
                cell, complete = audit_cell(path, pools, model, domain, level)
                cells[key] = cell
                histories.setdefault(domain, {}).update({r["session_id"]: r for r in complete})
                print(key, "audited", flush=True)
    val_macro = {mode: float(np.mean([c["validation_crossfit_metrics"][mode]["RR"] for c in cells.values()])) for mode in MODES}
    out = {"scope": "Existing 21 choice-run cells; no new inference; alternatives assessed on validation only.",
           "crossfit": "Three folds, session hash within domain; slot priors fitted on other validation folds.",
           "limitations": ["Validation selection is exploratory, not independent confirmation.",
                           "Same users recur across levels/models; cells are not independent samples.",
                           "Censored log floor is a heuristic; missing token probabilities cannot be recovered."],
           "mode_definitions": {"current": "Stored clipped log scores, z-score, slot priors, mean",
                                "probability_z": "Conditional letter probabilities, z-score, slot priors, mean",
                                "probability_mean": "Conditional letter probabilities, uncalibrated arithmetic mean",
                                "rank_z": "Tie-preserving per-member ranks, z-score, slot priors, mean",
                                "censored_log_z": "Known log probabilities; missing = smallest returned token logprob minus 1; z-score, priors, mean"},
           "validation_macro_mrr": val_macro,
           "validation_selected_mode": max(val_macro, key=val_macro.get),
           "cells": cells,
           "history_diagnostics": {d: history_audit(d, list(rs.values())) for d, rs in histories.items()}}
    output = ROOT / "reviews/accuracy_audit_2026-10-12.json"
    output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"validation_macro_mrr": val_macro, "output": str(output)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
