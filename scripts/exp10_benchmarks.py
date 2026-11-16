"""Addendum v37, Experiments 10d-10e: Exp9b final vs SKNN and vs SASRec.

Joins ``results/v37_analysis/sessions.csv`` (Exp9b and item-KNN per test
session, from exp10_local.py) with a benchmark's per-session file
(``sknn_sessions.csv`` or the SASRec CSVs) and reports, per model: the
benchmark's and Exp9b's MRR and HR@1, Exp9b vs the benchmark per cell (paired
sign-flip test, Holm over the model's cells), and the pooled difference with a
95% CI from a bootstrap that resamples users (10c margins).

    python scripts/exp10_benchmarks.py --benchmark sknn --file results/v37_analysis/sknn_sessions.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from llm_session_reco.statistics import holm_adjust  # noqa: E402
from scripts.exp10_local import MARGINS, MODELS, by, compare, user_bootstrap  # noqa: E402

OUT = ROOT / "results/v37_analysis"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--benchmark", required=True, help="column suffix, e.g. sknn or sasrec")
    parser.add_argument("--file", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    b = args.benchmark
    bench = {}
    for path in args.file:
        for r in csv.DictReader(open(path, encoding="utf-8")):
            if r.get("split", "test") == "test":
                bench[(r["domain"], r["level"], r["session_id"])] = (float(r[f"rr_{b}"]), float(r[f"hr1_{b}"]))
    rows = []
    for r in csv.DictReader(open(OUT / "sessions.csv", encoding="utf-8")):
        key = (r["domain"], r["level"], r["session_id"])
        if key in bench:
            row = {k: (float(v) if k.startswith(("rr_", "hr1_")) else v) for k, v in r.items()}
            row[f"rr_{b}"], row[f"hr1_{b}"] = bench[key]
            rows.append(row)
    result = {}
    for (model,), mrows in by(rows, "model").items():
        res = {"sessions": len(mrows)}
        for metric, key in (("RR", "rr"), ("HR@1", "hr1")):
            cells = {f"{d}_{l}": compare(c, "exp9b", b, metric) for (d, l), c in by(mrows, "domain", "level").items()}
            for name, p in holm_adjust({n: v["p"] for n, v in cells.items()}).items():
                cells[name]["p_holm"] = p
            diff, lo, hi = user_bootstrap(mrows, "exp9b", b, key)
            m = MARGINS[metric]
            res[metric] = {"exp9b": float(np.mean([r[f"{key}_exp9b"] for r in mrows])),
                           b: float(np.mean([r[f"{key}_{b}"] for r in mrows])),
                           "item_knn": float(np.mean([r[f"{key}_knn"] for r in mrows])),
                           "diff": diff, "ci_low": lo, "ci_high": hi, "non_inferior": lo > -m,
                           "superior": lo > 0, "inferior": hi < 0,
                           "cells_better_sig": sum(c["diff"] > 0 and c["p_holm"] < 0.05 for c in cells.values()),
                           "cells_worse_sig": sum(c["diff"] < 0 and c["p_holm"] < 0.05 for c in cells.values()),
                           "cells": cells}
        result[MODELS[model]] = res
        print(f"{MODELS[model]:13s} MRR Exp9b {res['RR']['exp9b']:.3f} vs {b} {res['RR'][b]:.3f} (KNN {res['RR']['item_knn']:.3f})"
              f" diff {res['RR']['diff']:+.4f} [{res['RR']['ci_low']:+.4f},{res['RR']['ci_high']:+.4f}]"
              f" cells +{res['RR']['cells_better_sig']}/-{res['RR']['cells_worse_sig']} | HR@1 {res['HR@1']['exp9b']:.3f} vs {res['HR@1'][b]:.3f}"
              f" [{res['HR@1']['ci_low']:+.4f},{res['HR@1']['ci_high']:+.4f}]")
    (OUT / f"10_{b}_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
