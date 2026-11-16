"""Addendum v37, Experiment 10a-10c: count rule, evidence split, equivalence.

Reads the saved Experiment 9b runs (seed-0 sessions, all five models), and for
every test session scores three rankings of the same 20 candidates:

- ``exp9b``: the LLM's final order (scored as 20..1);
- ``item_knn``: the item-KNN benchmark;
- ``count_rule``: the pre-registered rule over the ``context_collab_v3``
  numbers the LLM sees: follows times, then the largest "N of M users", then
  supported_by, then the link level; candidates equal on all four tie.

It writes one row per (model, session) to ``sessions.csv`` (reused by later
Experiment 10 steps), and three result files:

- ``10a_count_rule.json``: Exp9b vs count rule per cell (MRR and HR@1, paired
  sign-flip test, Holm over each model's 15 cells), and count rule vs item-KNN;
- ``10b_evidence_split.json``: per model and evidence group (target link level;
  target popularity tercile over the catalogue), the three methods' MRR/HR@1
  and Exp9b vs item-KNN (Holm over the six groups);
- ``10c_equivalence.json``: per model, pooled over its cells, the mean
  difference Exp9b minus item-KNN with a 95% CI from a bootstrap that resamples
  users, against the margins 0.02 (MRR) and 0.03 (HR@1).

    python scripts/exp10_local.py
"""

from __future__ import annotations

import csv
import json
import sys
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from llm_session_reco.baselines import build_item_popularity  # noqa: E402
from llm_session_reco.domains import load_domain  # noqa: E402
from llm_session_reco.metrics import tie_aware_metrics  # noqa: E402
from llm_session_reco.session_dataset import build_leave_one_out_training_ratings  # noqa: E402
from llm_session_reco.statistics import holm_adjust, paired_sign_flip_test  # noqa: E402
from scripts.analyse_exp9a import DOMAINS, LEVELS, PAIR  # noqa: E402
from scripts.analyse_exp9b import EXP9B  # noqa: E402
from scripts.compare_grounding import _item_knn_ranker  # noqa: E402
from scripts.run_ensemble import _context_feature_builder, _load_item_context  # noqa: E402

R = ROOT / "results"
OUT = R / "v37_analysis"
MODELS = {"q7": "Qwen 2.5 7B", "q3": "Qwen 2.5 3B", "g4": "Gemma 3 4B", "l3": "Llama 3.2 3B", "l1": "Llama 3.2 1B"}
LINK_POINTS = {"strong": 3, "medium": 2, "weak": 1, "none": 0}
MARGINS = {"RR": 0.02, "HR@1": 0.03}
N_BOOT = 10_000


def rule_key(c: dict) -> tuple:
    top = c["support"][0][1] if c["support"] else 0
    return (c["follows_times"], top, c["supported"], LINK_POINTS[c["link"]])


def as_scores(keys: dict[int, tuple]) -> dict[int, float]:
    """Equal keys get equal scores, so ties stay ties in the metrics."""

    order = {k: rank for rank, k in enumerate(sorted(set(keys.values())))}
    return {item: float(order[k]) for item, k in keys.items()}


def metrics(scores: dict[int, float], target: int) -> tuple[float, float]:
    m = tie_aware_metrics(scores, target)
    return m["RR"], m["HR@1"]


def build_rows() -> list[dict]:
    rows = []
    for domain in DOMAINS:
        group = "games" if domain == "amazon_games" else PAIR[domain]
        items = ROOT / f"data/processed/{domain}_items.jsonl"
        titles, genres, _ = _load_item_context(domain, ROOT / "data/raw", None, items)
        builder = _context_feature_builder(Namespace(items_file=items, domain=domain, data_root=ROOT / "data/raw"),
                                           titles, genres)
        knn = _item_knn_ranker(domain, ROOT / "data/raw", ROOT / "data/processed")
        data = load_domain(domain, ROOT / "data/raw", ROOT / "data/processed")
        popularity = build_item_popularity(build_leave_one_out_training_ratings(data.ratings))
        cuts = np.quantile([popularity.get(int(i), 0) for i in data.item_titles], [1 / 3, 2 / 3])
        cache: dict[tuple, dict] = {}
        for model in MODELS:
            for pool, level in LEVELS:
                path = R / EXP9B[model][group] / f"{domain}_{pool}_shuffled_counts_choice_rerank.jsonl"
                for line in open(path, encoding="utf-8"):
                    r = json.loads(line)
                    if r["split"] != "test":
                        continue
                    key = (pool, r["session_id"])
                    if key not in cache:
                        prefix, cands = r["prefix_item_ids"], r["candidate_item_ids"]
                        counts = builder.collab_counts(list(prefix[-builder.history_window:]), cands)
                        t = int(r["target_item_id"])
                        pop = popularity.get(t, 0)
                        cache[key] = {
                            "knn": metrics(knn(prefix, cands), t),
                            "rule": metrics(as_scores({i: rule_key(counts[i]) for i in cands}), t),
                            "link": counts[t]["link"],
                            "pop": "rare" if pop <= cuts[0] else "middle" if pop <= cuts[1] else "popular",
                        }
                    c = cache[key]
                    order = r["final_order"]
                    llm = metrics({i: float(len(order) - k) for k, i in enumerate(order)}, int(r["target_item_id"]))
                    rows.append({"model": model, "domain": domain.replace("amazon_", ""), "level": level,
                                 "session_id": r["session_id"], "rr_exp9b": llm[0], "hr1_exp9b": llm[1],
                                 "rr_knn": c["knn"][0], "hr1_knn": c["knn"][1],
                                 "rr_rule": c["rule"][0], "hr1_rule": c["rule"][1],
                                 "target_link": c["link"], "target_pop": c["pop"]})
        print(f"{domain}: {len(cache)} test sessions scored", flush=True)
    return rows


def compare(rows: list[dict], a: str, b: str, metric: str) -> dict:
    key = "rr" if metric == "RR" else "hr1"
    x = [r[f"{key}_{a}"] for r in rows]
    y = [r[f"{key}_{b}"] for r in rows]
    return {"a": float(np.mean(x)), "b": float(np.mean(y)), "diff": float(np.mean(x) - np.mean(y)),
            "p": paired_sign_flip_test(x, y, seed=0)["p_value"], "n": len(rows)}


def by(rows: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def analyse_10a(rows: list[dict]) -> dict:
    result = {}
    for model, mrows in by(rows, "model").items():
        cells = by(mrows, "domain", "level")
        res = {}
        for metric in ("RR", "HR@1"):
            per = {f"{d}_{l}": compare(c, "exp9b", "rule", metric) for (d, l), c in cells.items()}
            for name, p in holm_adjust({n: v["p"] for n, v in per.items()}).items():
                per[name]["p_holm"] = p
            res[metric] = {"pooled_exp9b_vs_rule": compare(mrows, "exp9b", "rule", metric),
                           "pooled_rule_vs_knn": compare(mrows, "rule", "knn", metric), "cells": per}
        result[MODELS[model[0]]] = res
    return result


def analyse_10b(rows: list[dict]) -> dict:
    result = {}
    for model, mrows in by(rows, "model").items():
        groups = {**{f"link={k[0]}": v for k, v in by(mrows, "target_link").items()},
                  **{f"popularity={k[0]}": v for k, v in by(mrows, "target_pop").items()}}
        # The pre-registered link groups merge weak and medium.
        merged = [r for r in mrows if r["target_link"] in ("weak", "medium")]
        groups = {k: v for k, v in groups.items() if k not in ("link=weak", "link=medium")}
        groups["link=weak_or_medium"] = merged
        res = {}
        for metric in ("RR", "HR@1"):
            key = "rr" if metric == "RR" else "hr1"
            per = {}
            for g, gr in sorted(groups.items()):
                c = compare(gr, "exp9b", "knn", metric)
                c["rule"] = float(np.mean([r[f"{key}_rule"] for r in gr]))
                per[g] = c
            for name, p in holm_adjust({n: v["p"] for n, v in per.items()}).items():
                per[name]["p_holm"] = p
            res[metric] = per
        result[MODELS[model[0]]] = res
    return result


def user_bootstrap(rows: list[dict], a: str, b: str, key: str, seed: int = 0) -> tuple[float, float, float]:
    users = defaultdict(lambda: [0.0, 0])
    for r in rows:
        u = users[(r["domain"], r["session_id"])]
        u[0] += r[f"{key}_{a}"] - r[f"{key}_{b}"]
        u[1] += 1
    sums = np.array([v[0] for v in users.values()])
    counts = np.array([v[1] for v in users.values()], dtype=float)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(N_BOOT // 1000):
        idx = rng.integers(0, len(sums), size=(1000, len(sums)), dtype=np.int32)
        means.append(sums[idx].sum(axis=1) / counts[idx].sum(axis=1))
    means = np.concatenate(means)
    return float(sums.sum() / counts.sum()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def analyse_10c(rows: list[dict], against: str = "knn") -> dict:
    result = {}
    for model, mrows in by(rows, "model").items():
        res = {}
        for metric, key in (("RR", "rr"), ("HR@1", "hr1")):
            diff, lo, hi = user_bootstrap(mrows, "exp9b", against, key)
            m = MARGINS[metric]
            res[metric] = {"diff": diff, "ci_low": lo, "ci_high": hi, "margin": m,
                           "non_inferior": lo > -m, "equivalent": lo > -m and hi < m, "superior": lo > 0,
                           "sessions": len(mrows), "users": len({(r["domain"], r["session_id"]) for r in mrows})}
        result[MODELS[model[0]]] = res
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_rows()
    with open(OUT / "sessions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name, result in (("10a_count_rule", analyse_10a(rows)), ("10b_evidence_split", analyse_10b(rows)),
                         ("10c_equivalence", analyse_10c(rows))):
        (OUT / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {name}.json")


if __name__ == "__main__":
    main()
