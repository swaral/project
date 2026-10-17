"""Exploratory CPU replay of evidence-rule tie breaking; no LLM calls.

Run from the repository root with Python. Uses existing 20-candidate Gemma
Games runs. Does not simulate how an LLM would answer a new evidence prompt.
Existing test data are reused for diagnosis, not confirmatory evaluation.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from llm_session_reco.baselines import build_item_popularity
from llm_session_reco.benchmark import ItemKNNRetriever
from llm_session_reco.context_features import ContextFeatureBuilder
from llm_session_reco.debiasing import (
    calibrated_scores, fit_slot_priors, mean_scores, member_answers,
)
from llm_session_reco.domains import load_domain
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.session_dataset import build_leave_one_out_training_ratings
from llm_session_reco.statistics import paired_bootstrap_ci


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    processed = ROOT / "data/processed"
    grounded_dir = ROOT / "results/pilot_gemma3_4b_grounded_ladder_games_2026-10-09"
    title_dir = ROOT / "results/pilot_gemma3_4b_strategy_ladder_games_2026-10-09"
    print("Rebuilding the original collaborative features from local training data...", flush=True)
    data = load_domain("amazon_games", ROOT / "data/raw", processed)
    training = build_leave_one_out_training_ratings(data.ratings)
    popularity = build_item_popularity(training)
    catalog = sorted(set(int(i) for i in data.ratings["item_id"].unique()) & set(data.item_titles))
    knn = ItemKNNRetriever(training, catalog, popularity)
    features = ContextFeatureBuilder(training, data.item_titles, data.item_genres, knn, year_source="first_seen")
    original = json.loads((grounded_dir / "gemma_vs_evidence_rule.json").read_text())
    source_paths = [
        ROOT / "data/raw/amazon-games/video_games_ratings.csv",
        processed / "amazon_games_items.jsonl",
        ROOT / "src/llm_session_reco/context_features.py",
        ROOT / "src/llm_session_reco/benchmark.py",
        ROOT / "src/llm_session_reco/debiasing.py",
        grounded_dir / "gemma_vs_evidence_rule.json",
        Path(__file__),
    ]
    output = {
        "purpose": "Exploratory offline diagnostic on previously examined test data; not a new prompt experiment",
        "rule": "E=2*link_level+I(follows!=none); strong=3, medium=2, weak=1, none=0",
        "tie_break": "Lexicographic tuples preserve all strict ordering in earlier components",
        "calibration": "Validation only; compare all valid member answers versus complete-eight-member sessions",
        "limitations": [
            "Rebuilds original per-user leave-one-out statistics; does not repair global temporal leakage",
            "Reuses old LLM outputs; does not predict responses to new evidence cards or instructions",
            "Complete-case cohort for comparability; deployment needs fallback and all-session evaluation",
            "Oracle uses target only to quantify a diagnostic ceiling; not a deployable method",
            "Bootstrap intervals are exploratory, not adjusted hypothesis tests",
        ],
        "cells": {},
    }
    rows = []
    for level, pool_type in [("L1", "random"), ("L2", "popularity_matched"), ("L3", "attribute_matched")]:
        paths = {
            "pools": processed / f"amazon_games_pool_{pool_type}.jsonl",
            "g": grounded_dir / f"amazon_games_{pool_type}_shuffled_grounded_pilot_trials.jsonl",
            "t": title_dir / f"amazon_games_{pool_type}_shuffled_strategy_pilot_trials.jsonl",
        }
        source_paths.extend(paths.values())
        pools = {r["session_id"]: r for r in read(paths["pools"])}
        records = {k: read(paths[k]) for k in ("g", "t")}
        answers = {k: {r["session_id"]: member_answers(r) for r in records[k]} for k in ("g", "t")}
        priors, counts = {}, {}
        for k in ("g", "t"):
            valid = [r for r in records[k] if pools[r["session_id"]]["split"] == "validation"]
            complete = [r for r in valid if len(answers[k][r["session_id"]]) == 8]
            counts[k] = {"validation_sessions": len(valid), "validation_complete": len(complete),
                         "valid_member_answers": sum(len(answers[k][r["session_id"]]) for r in valid)}
            for policy, subset in [("all", valid), ("complete", complete)]:
                priors[k, policy] = fit_slot_priors(a for r in subset for a in answers[k][r["session_id"]].values())
        title_records = {r["session_id"]: r for r in records["t"]}
        values, diagnostics = {}, []
        n_available = n_grounded_complete = 0
        print(f"Replaying {level}...", flush=True)
        for r in records["g"]:
            sid = r["session_id"]
            if pools[sid]["split"] != "test":
                continue
            n_available += 1
            if len(answers["g"][sid]) != 8:
                continue
            n_grounded_complete += 1
            if len(answers["t"].get(sid, {})) != 8:
                continue
            pool, target, prefix = r["candidate_item_ids"], r["target_item_id"], r["prefix_item_ids"]
            t = title_records[sid]
            assert pool == t["candidate_item_ids"] == pools[sid]["candidate_item_ids"]
            assert target == t["target_item_id"] == pools[sid]["target_item_id"]
            assert prefix == t["prefix_item_ids"]
            ga = {a.member.split(":")[0]: a for a in answers["g"][sid].values()}
            ta = {a.member.split(":")[0]: a for a in answers["t"][sid].values()}
            assert ga.keys() == ta.keys() and all(ga[p].slot_of_item == ta[p].slot_of_item for p in ga)
            fields = features._collab_fields(prefix[-features.history_window:], pool)
            evidence, links, follows = {}, {}, {}
            for item in pool:
                match = re.search(r"; link=(strong|medium|weak|none); follows=(.*)$", fields[item])
                assert match, fields[item]
                links[item] = {"strong": 3, "medium": 2, "weak": 1, "none": 0}[match[1]]
                follows[item] = int(match[2] != "none")
                evidence[item] = 2 * links[item] + follows[item]
            collaborative = knn.scores(prefix)
            k_scores = {i: float(collaborative[knn.column[i]]) for i in pool}
            llm = {
                (k, policy): mean_scores([calibrated_scores(a, priors[k, policy]) for a in answers[k][sid].values()])
                for k in ("g", "t") for policy in ("all", "complete")
            }
            scores = {"evidence_rule": evidence, "item_knn": k_scores}
            scores.update({f"{k}_debiased_{policy}": s for (k, policy), s in llm.items()})
            scores.update({
                "rule_then_grounded_llm": {i: (evidence[i], llm["g", "complete"][i]) for i in pool},
                "rule_then_title_llm": {i: (evidence[i], llm["t", "complete"][i]) for i in pool},
                "rule_then_knn": {i: (evidence[i], k_scores[i]) for i in pool},
                "knn_then_title_llm": {i: (k_scores[i], llm["t", "complete"][i]) for i in pool},
                "rule_then_knn_then_title_llm": {i: (evidence[i], k_scores[i], llm["t", "complete"][i]) for i in pool},
                "oracle_within_rule_ties_ONLY": {i: (evidence[i], int(i == target)) for i in pool},
            })
            metrics = {name: tie_aware_metrics(s, target) for name, s in scores.items()}
            for name, m in metrics.items():
                values.setdefault(name, []).append(m)
            detail = {
                "target_tie_size": sum(evidence[i] == evidence[target] for i in pool),
                "top_tie_size": sum(evidence[i] == max(evidence.values()) for i in pool),
                "target_top_evidence": int(evidence[target] == max(evidence.values())),
                "candidate_linked_share": float(np.mean([links[i] > 0 for i in pool])),
                "candidate_follows_share": float(np.mean(list(follows.values()))),
                "all_evidence_flat": int(len(set(evidence.values())) == 1),
            }
            diagnostics.append(detail)
            rows.append({"level": level, "session_id": sid, "target_item_id": target,
                         "rr": {name: m["RR"] for name, m in metrics.items()}, **detail})
        means = {name: {metric: float(np.mean([m[metric] for m in ms])) for metric in ms[0]} for name, ms in values.items()}
        rr = {name: [m["RR"] for m in ms] for name, ms in values.items()}
        expected = original["preregistered_gemma_vs_evidence_rule"][level]
        reproduction = {
            "saved_n": expected["n"], "replayed_n": len(diagnostics),
            "rule_mrr_difference_from_saved": means["evidence_rule"]["RR"] - expected["evidence_rule"],
            "complete_calibration_llm_difference_from_saved": means["g_debiased_complete"]["RR"] - expected["gemma_debiased"],
            "all_valid_calibration_llm_difference_from_saved": means["g_debiased_all"]["RR"] - expected["gemma_debiased"],
        }
        assert reproduction["saved_n"] == reproduction["replayed_n"], reproduction
        assert abs(reproduction["rule_mrr_difference_from_saved"]) < 1e-12, reproduction
        comparisons = {}
        for name in ("rule_then_grounded_llm", "rule_then_title_llm", "rule_then_knn"):
            difference = np.asarray(rr[name]) - np.asarray(rr["evidence_rule"])
            comparisons[name] = {
                **paired_bootstrap_ci(rr[name], rr["evidence_rule"], n_boot=2000, seed=0),
                "sessions_better": int((difference > 1e-12).sum()),
                "sessions_worse": int((difference < -1e-12).sum()),
                "sessions_equal": int((abs(difference) <= 1e-12).sum()),
            }
        output["cells"][level] = {
            "pool_type": pool_type, "n_test_available": n_available,
            "n_grounded_complete": n_grounded_complete, "n_compared": len(diagnostics),
            "calibration_counts": counts, "reproduction": reproduction,
            "metrics": means, "exploratory_comparisons_vs_rule": comparisons,
            "exploratory_stronger_controls": {
                name: {"reference": reference,
                       **paired_bootstrap_ci(rr[name], rr[reference], n_boot=2000, seed=0)}
                for name, reference in [
                    ("knn_then_title_llm", "item_knn"),
                    ("rule_then_knn_then_title_llm", "rule_then_knn"),
                ]
            },
            "diagnostic_means": {k: float(np.mean([d[k] for d in diagnostics])) for k in diagnostics[0]},
        }
        print(json.dumps({"level": level, "n": len(diagnostics), "MRR": {k: round(v["RR"], 6) for k, v in means.items()},
                          "reproduction": reproduction}), flush=True)
    output["input_sha256"] = {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
    destination = ROOT / "reviews/evidence_rule_replay_2026-10-10.json"
    destination.write_text(json.dumps(output, indent=2), encoding="utf-8")
    destination.with_suffix(".jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    print(f"Saved {destination}", flush=True)


if __name__ == "__main__":
    main()
