"""Addendum v38, Experiment 10h: larger confirmation on unseen sessions (sample seed 2).

For each model with confirmation runs, scores every fresh test session by the
Exp9b final order, item-KNN and the count rule, then tests the pre-registered
hypotheses on the pooled sessions: H1 non-inferiority to item-KNN (MRR margin
0.02, HR@1 margin 0.03; 95% CI from a bootstrap that resamples users) and, for
Qwen 7B, H2 MRR above item-KNN (CI lower end above 0). Domains whose run is not
finished yet are skipped and listed.

    python scripts/exp10h_confirm.py
"""

from __future__ import annotations

import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.analyse_exp9a import DOMAINS, LEVELS  # noqa: E402
from scripts.compare_grounding import _item_knn_ranker  # noqa: E402
from scripts.exp10_local import MARGINS, as_scores, metrics, rule_key, user_bootstrap  # noqa: E402
from scripts.run_ensemble import _context_feature_builder, _load_item_context  # noqa: E402

R = ROOT / "results"
OUT = R / "v37_analysis"
# One kernel per model and domain; H1/H2 concern Qwen 7B and Gemma 4B, the rest are secondary.
RUNS = {"Qwen 2.5 7B": "pilot_7b_exp10h_{group}_np4_2026-11-28",
        "Gemma 3 4B": "pilot_gemma3_4b_exp10h_{group}_np4_2026-11-28",
        "Qwen 2.5 3B": "pilot_3b_exp10h_{group}_np4_2026-11-28",
        "Llama 3.2 3B": "pilot_llama32_3b_exp10h_{group}_np4_2026-11-28",
        "Llama 3.2 1B": "pilot_llama32_1b_exp10h_{group}_np4_2026-11-28"}


def main() -> None:
    rows, missing = [], []
    for domain in DOMAINS:
        group = domain.replace("amazon_", "")
        present = {m: R / p.format(group=group) for m, p in RUNS.items()
                   if (R / p.format(group=group) / "run_manifest.json").is_file()}
        missing += [f"{m}: {domain}" for m in RUNS if m not in present]
        if not present:
            continue
        items = ROOT / f"data/processed/{domain}_items.jsonl"
        titles, genres, _ = _load_item_context(domain, ROOT / "data/raw", None, items)
        builder = _context_feature_builder(Namespace(items_file=items, domain=domain, data_root=ROOT / "data/raw"),
                                           titles, genres)
        knn = _item_knn_ranker(domain, ROOT / "data/raw", ROOT / "data/processed")
        cache = {}
        for model, run in present.items():
            for pool, level in LEVELS:
                for line in open(run / f"{domain}_{pool}_shuffled_counts_choice_rerank.jsonl", encoding="utf-8"):
                    r = json.loads(line)
                    if r["split"] != "test":
                        continue
                    key = (pool, r["session_id"])
                    t = int(r["target_item_id"])
                    if key not in cache:
                        prefix, cands = r["prefix_item_ids"], r["candidate_item_ids"]
                        counts = builder.collab_counts(list(prefix[-builder.history_window:]), cands)
                        cache[key] = (metrics(knn(prefix, cands), t),
                                      metrics(as_scores({i: rule_key(counts[i]) for i in cands}), t))
                    order = r["final_order"]
                    llm = metrics({i: float(len(order) - k) for k, i in enumerate(order)}, t)
                    (kr, kh), (rr, rh) = cache[key]
                    rows.append({"model": model, "domain": domain.replace("amazon_", ""), "level": level,
                                 "session_id": r["session_id"], "rr_exp9b": llm[0], "hr1_exp9b": llm[1],
                                 "rr_knn": kr, "hr1_knn": kh, "rr_rule": rr, "hr1_rule": rh})
        print(f"{domain}: {len(cache)} fresh test sessions", flush=True)
    result = {"missing_runs": missing}
    for model in RUNS:
        mrows = [r for r in rows if r["model"] == model]
        if not mrows:
            continue
        res = {"sessions": len(mrows), "domains": sorted({r["domain"] for r in mrows})}
        for metric, key in (("RR", "rr"), ("HR@1", "hr1")):
            diff, lo, hi = user_bootstrap(mrows, "exp9b", "knn", key)
            res[metric] = {"exp9b": float(np.mean([r[f"{key}_exp9b"] for r in mrows])),
                           "item_knn": float(np.mean([r[f"{key}_knn"] for r in mrows])),
                           "count_rule": float(np.mean([r[f"{key}_rule"] for r in mrows])),
                           "diff_vs_knn": diff, "ci_low": lo, "ci_high": hi,
                           "H1_non_inferior": lo > -MARGINS[metric], "superior": lo > 0}
        result[model] = res
        print(f"{model}: {res['sessions']} sessions in {res['domains']}")
        for metric in ("RR", "HR@1"):
            x = res[metric]
            print(f"  {metric:4s} Exp9b {x['exp9b']:.3f} KNN {x['item_knn']:.3f} rule {x['count_rule']:.3f}"
                  f" | diff {x['diff_vs_knn']:+.4f} [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}]"
                  f" non-inferior={x['H1_non_inferior']} superior={x['superior']}")
    if missing:
        print("not finished yet:", ", ".join(missing))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "10h_confirmation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(OUT / "confirmation10h_sessions.csv", "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
