"""Validation-selected evidence formula study using saved title-only outputs.

This is an exploratory CPU diagnostic, not a preregistered experiment.
No pipeline edits or new LLM calls. Run from the repository root.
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
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores, member_answers
from llm_session_reco.domains import load_domain
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.session_dataset import build_leave_one_out_training_ratings
from llm_session_reco.statistics import paired_bootstrap_ci

MODELS = {
    "Qwen2.5-3B": "pilot_3b_strategy_ladder_2026-09-29",
    "Qwen2.5-7B": "pilot_7b_strategy_ladder_2026-10-01",
    "Llama3.2-3B": "pilot_llama32_3b_strategy_ladder_games_2026-10-08",
    "Gemma3-4B": "pilot_gemma3_4b_strategy_ladder_games_2026-10-09",
}
POOLS = {"L1": "random", "L2": "popularity_matched", "L3": "attribute_matched"}
PLAN = {
    "status": "Exploratory; saved test results have previously been examined",
    "domain": "Games", "models": MODELS, "levels": POOLS, "pool_size": 20,
    "cohort": "All sessions with eight valid title-only prompt answers per model and level",
    "calibration": "Three-fold cross-fitted slot priors for validation predictions; complete-validation priors for test",
    "selection": "One common parameter setting across all 12 cells, equal-cell validation MRR; no test-based selection",
    "coefficient_grid": [0.5, 1.0, 2.0],
    "support_shrinkage_grid": [0.0, 5.0, 20.0],
    "transition_weight_grid": [0.0, 0.25, 0.5, 1.0],
    "semantic_weight_grid": [0.0, 0.1, 0.25, 0.5, 1.0],
    "transition_formula": "Weighted mean of count(h->i)/(all outgoing transitions from h+5), latest five history items, weights 1/(distance+1)",
    "continuous_formula": "C_lambda(i)=sum_last20 cosine(h,i)*n_hi/(n_hi+lambda); lambda=0 exactly uses current item-KNN scores",
    "evidence_formula": "B=Z(C_lambda)+beta*Z(T); Z standardizes across the candidate pool, constants become zero",
    "soft_formula": "Rank by (B+gamma*Z(title-only debiased score), title-only debiased score)",
    "lexicographic": "Secondary score resolves exact ties only; no arbitrary item-ID tie breaking",
    "selection_sequence": "Select (lambda,beta) using validation, then gamma conditional on that choice; also evaluate fixed controls",
    "inference": "Per-cell paired bootstrap intervals are exploratory and unadjusted; no independence assumed across levels or models",
}


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def z(v):
    v = np.asarray(v, dtype=float)
    return (v - v.mean()) / v.std() if v.std() > 0 else np.zeros_like(v)


def metric(row, components):
    if not isinstance(components, tuple):
        components = (components,)
    scores = {i: tuple(float(c[j]) for c in components) for j, i in enumerate(row["pool"])}
    return tie_aware_metrics(scores, row["target"])


def score(row, kind, parameters=()):
    f, s = row["features"], row["semantic"]
    if kind == "old_rule":
        return f["E"]
    if kind == "old_groups":
        return f["E"], s
    if kind == "llm":
        return s
    if kind == "knn":
        return f["C"][0.0]
    if kind == "knn_then_llm":
        return f["C"][0.0], s
    if kind == "max50_then_llm":
        return f["max50"], s
    if kind == "max20_then_llm":
        return f["max20"], s
    if kind == "old_then_knn_then_llm":
        return f["E"], f["C"][0.0], s
    if kind == "coefficient":
        return parameters[0] * f["L"] + f["F"], s
    if kind == "soft_old":
        return z(f["E"]) + parameters[0] * z(s), s
    if kind in ("continuous", "soft_continuous", "continuous_evidence_only"):
        shrinkage, beta = parameters[:2]
        base = z(f["C"][shrinkage]) + beta * z(f["T"])
        if kind == "continuous_evidence_only":
            return base
        gamma = parameters[2] if kind == "soft_continuous" else 0.0
        return base + gamma * z(s), s
    raise ValueError(kind)


def main():
    outdir = ROOT / "reviews"
    (outdir / "evidence_formula_plan_2026-10-10.json").write_text(json.dumps(PLAN, indent=2), encoding="utf-8")
    print("Loading historical Games interactions and evidence statistics...", flush=True)
    data = load_domain("amazon_games", ROOT / "data/raw", ROOT / "data/processed")
    training = build_leave_one_out_training_ratings(data.ratings)
    popularity = build_item_popularity(training)
    catalog = sorted(set(map(int, data.ratings["item_id"].unique())) & set(data.item_titles))
    knn = ItemKNNRetriever(training, catalog, popularity)
    builder = ContextFeatureBuilder(training, data.item_titles, data.item_genres, knn, year_source="first_seen")
    outgoing = {h: sum(v.values()) for h, v in builder.transitions.items()}
    feature_cache, cells, sources = {}, {}, [Path(__file__), ROOT / "data/raw/amazon-games/video_games_ratings.csv", ROOT / "data/processed/amazon_games_items.jsonl"]
    previous = {(r["level"], r["session_id"]): r for r in read(outdir / "evidence_rule_replay_2026-10-10.jsonl")}
    reproduction_count = 0

    def features(prefix, pool):
        key = (tuple(prefix), tuple(pool))
        if key in feature_cache:
            return feature_cache[key]
        recent = prefix[-50:]
        history = [knn.column[h] for h in recent]
        candidates = [knn.column[i] for i in pool]
        counts = (knn.matrix[:, history].T @ knn.matrix[:, candidates]).toarray()
        denominator = knn.norms[history, None] * knn.norms[None, candidates]
        cosine = np.divide(counts, denominator, out=np.zeros_like(counts), where=denominator > 0)
        fields = builder._collab_fields(recent, pool)
        links, follows = [], []
        for i in pool:
            match = re.search(r"; link=(strong|medium|weak|none); follows=(.*)$", fields[i])
            assert match
            links.append({"none": 0, "weak": 1, "medium": 2, "strong": 3}[match[1]])
            follows.append(int(match[2] != "none"))
        l, f = np.array(links), np.array(follows)
        all_knn = knn.scores(prefix)
        c = {0.0: np.asarray([all_knn[knn.column[i]] for i in pool])}
        assert np.allclose(c[0.0], cosine[-20:].sum(axis=0), rtol=1e-12, atol=1e-12)
        for shrinkage in (5.0, 20.0):
            c[shrinkage] = (cosine[-20:] * counts[-20:] / (counts[-20:] + shrinkage)).sum(axis=0)
        t = np.zeros(len(pool))
        weights = [1.0 / (d + 1) for d in range(min(5, len(prefix)))]
        for weight, h in zip(weights, reversed(prefix[-5:])):
            t += weight * np.array([builder.transitions[h][i] / (outgoing.get(h, 0) + 5.0) for i in pool])
        t /= sum(weights)
        value = {"E": 2*l+f, "L": l, "F": f, "C": c, "T": t,
                 "max50": cosine.max(axis=0), "max20": cosine[-20:].max(axis=0)}
        feature_cache[key] = value
        return value

    for level, pool_type in POOLS.items():
        pool_path = ROOT / f"data/processed/amazon_games_pool_{pool_type}.jsonl"
        sources.append(pool_path)
        pools = {r["session_id"]: r for r in read(pool_path)}
        for model, directory in MODELS.items():
            path = ROOT / "results" / directory / f"amazon_games_{pool_type}_shuffled_strategy_pilot_trials.jsonl"
            sources.append(path)
            records = read(path)
            answers = {r["session_id"]: member_answers(r) for r in records}
            valid = [r for r in records if len(answers[r["session_id"]]) == 8]
            validation = [r for r in valid if pools[r["session_id"]]["split"] == "validation"]
            folds = {r["session_id"]: int(hashlib.sha256(r["session_id"].encode()).hexdigest(), 16) % 3 for r in validation}
            priors = {"test": fit_slot_priors(a for r in validation for a in answers[r["session_id"]].values())}
            for fold in range(3):
                priors[fold] = fit_slot_priors(a for r in validation if folds[r["session_id"]] != fold for a in answers[r["session_id"]].values())
            cell = {"model": model, "level": level, "validation": [], "test": [], "planned": len(records), "valid": len(valid)}
            for r in valid:
                sid, pool, prefix = r["session_id"], r["candidate_item_ids"], r["prefix_item_ids"]
                assert pool == pools[sid]["candidate_item_ids"] and r["target_item_id"] == pools[sid]["target_item_id"]
                assert len(pool) == 20 and len(set(pool)) == 20
                assert all(a.member.endswith(":context_title_v1") and set(a.item_scores) == set(pool) for a in answers[sid].values())
                split = pools[sid]["split"]
                prior = priors[folds[sid]] if split == "validation" else priors["test"]
                s = mean_scores([calibrated_scores(a, prior) for a in answers[sid].values()])
                row = {"session_id": sid, "pool": pool, "target": r["target_item_id"],
                       "features": features(prefix, pool), "semantic": np.array([s[i] for i in pool])}
                cell[split].append(row)
                # Scalar changes 2 -> 3 -> 5 do not change lexicographic order.
                for a in (3.0, 5.0):
                    assert metric(row, score(row, "old_groups"))["RR"] == metric(row, score(row, "coefficient", (a,)))["RR"]
                old = previous.get((level, sid)) if model == "Gemma3-4B" and split == "test" else None
                if old:
                    assert abs(metric(row, score(row, "old_groups"))["RR"] - old["rr"]["rule_then_title_llm"]) < 1e-12
                    reproduction_count += 1
            cells[f"{model}/{level}"] = cell
            print(f"Prepared {model} {level}: {len(cell['validation'])} validation, {len(cell['test'])} test", flush=True)

    def select(kind, options):
        table = []
        for parameters in options:
            per_cell = {k: float(np.mean([metric(r, score(r, kind, parameters))["RR"] for r in c["validation"]])) for k, c in cells.items()}
            table.append({"parameters": parameters, "mean_validation_mrr": float(np.mean(list(per_cell.values()))), "per_cell": per_cell})
        # Parameters are enumerated in increasing complexity; exact ties retain the first.
        chosen = max(table, key=lambda r: r["mean_validation_mrr"])
        return chosen, table

    print("Selecting common formula settings using cross-fitted validation predictions...", flush=True)
    coefficient, coefficient_grid = select("coefficient", [(2.0,), (1.0,), (0.5,)])
    continuous, continuous_grid = select("continuous", [(l, b) for l in PLAN["support_shrinkage_grid"] for b in PLAN["transition_weight_grid"]])
    soft_old, soft_old_grid = select("soft_old", [(g,) for g in PLAN["semantic_weight_grid"]])
    soft_new, soft_new_grid = select("soft_continuous", [(*continuous["parameters"], g) for g in PLAN["semantic_weight_grid"]])
    selected = {"coefficient": coefficient, "continuous": continuous, "soft_old": soft_old, "soft_continuous": soft_new}
    (outdir / "evidence_formula_validation_choices_2026-10-10.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(json.dumps({k: {"parameters": v["parameters"], "validation_mrr": v["mean_validation_mrr"]} for k, v in selected.items()}), flush=True)
    methods = {k: (k, ()) for k in ("old_rule", "old_groups", "llm", "knn", "knn_then_llm", "max50_then_llm", "max20_then_llm", "old_then_knn_then_llm")}
    methods.update({k: (k, v["parameters"]) for k, v in selected.items()})
    # Attribution controls added after the initial test-table inspection.
    # They reuse frozen validation settings; they are not new tuned formulas.
    chosen_lambda, chosen_beta = continuous["parameters"]
    methods.update({
        "continuous_evidence_only": ("continuous_evidence_only", (chosen_lambda, chosen_beta)),
        "support_only_then_llm": ("continuous", (chosen_lambda, 0.0)),
        "transition_only_change_then_llm": ("continuous", (0.0, chosen_beta)),
    })
    result = {"plan": PLAN, "selected": selected,
              "additional_attribution_controls": "After the initial table, evaluated the selected continuous evidence without LLM, and separate support/transition ablations; weights remain validation-selected",
              "validation_search": {"coefficient": coefficient_grid, "continuous": continuous_grid, "soft_old": soft_old_grid, "soft_continuous": soft_new_grid},
              "previous_Gemma_session_RR_reproduced": reproduction_count,
              "cells": {}, "limitations": ["Previously examined tests; exploratory selection of method families", "All four models on one domain only", "Static per-user leave-one-out statistics retain the earlier temporal limitations", "Complete-case inference; no new LLM prompts or fallback evaluation", "12 cells reuse users and are not independent samples"]}
    per_session = []
    for key, cell in cells.items():
        values = {name: [metric(r, score(r, kind, parameters)) for r in cell["test"]] for name, (kind, parameters) in methods.items()}
        metrics = {name: {m: float(np.mean([r[m] for r in rows])) for m in rows[0]} for name, rows in values.items()}
        rr = {name: [r["RR"] for r in rows] for name, rows in values.items()}
        comparisons = {f"{name}_vs_{base}": paired_bootstrap_ci(rr[name], rr[base], n_boot=2000, seed=0)
                       for name in ("continuous", "soft_continuous", "knn_then_llm") for base in ("old_groups", "knn")}
        comparisons.update({f"{name}_vs_continuous_evidence_only": paired_bootstrap_ci(rr[name], rr["continuous_evidence_only"], n_boot=2000, seed=0)
                            for name in ("continuous", "soft_continuous")})
        result["cells"][key] = {"model": cell["model"], "level": cell["level"], "n_validation": len(cell["validation"]),
                                "n_test": len(cell["test"]), "planned": cell["planned"], "valid": cell["valid"],
                                "metrics": metrics, "exploratory_comparisons": comparisons,
                                "target_has_no_link_share": float(np.mean([r["features"]["L"][r["pool"].index(r["target"])] == 0 for r in cell["test"]]))}
        for j, r in enumerate(cell["test"]):
            per_session.append({"cell": key, "session_id": r["session_id"], "RR": {name: v[j] for name, v in rr.items()}})
        print(json.dumps({"cell": key, "n": len(cell["test"]), "MRR": {name: round(m["RR"], 6) for name, m in metrics.items()}}), flush=True)
    result["macro_MRR_descriptive_only"] = {name: float(np.mean([c["metrics"][name]["RR"] for c in result["cells"].values()])) for name in methods}
    sources.extend(ROOT / f"src/llm_session_reco/{name}.py" for name in ("context_features", "benchmark", "debiasing", "metrics", "session_dataset"))
    result["input_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    output = outdir / "evidence_formula_results_2026-10-10.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    output.with_suffix(".jsonl").write_text("\n".join(json.dumps(r) for r in per_session) + "\n", encoding="utf-8")
    print("Saved " + str(output), flush=True)


if __name__ == "__main__":
    main()
