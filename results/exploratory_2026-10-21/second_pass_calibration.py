"""Exploratory (validation sessions only): remove letter bias from the Exp8
second pass.

The second pass shows the top five as A-E twice (a seeded order and its
reverse), so the middle item is C both times. Here each letter's typical
log-probability is estimated on validation sessions (leave-one-session-out,
so no session calibrates itself) and subtracted before the two calls are
averaged. Reported: validation MRR and HR@1 of the first pass, the current
final order, and the calibrated final order, plus how often the final #1 is
the middle item.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from llm_session_reco.metrics import tie_aware_metrics  # noqa: E402

RUNS = {
    "Qwen 7B": "pilot_7b_exp8_*_2026-10-1[27]",
    "Qwen 3B": "pilot_3b_exp8_*_2026-10-1[27]",
    "Gemma 4B": "pilot_gemma3_4b_exp8_*_2026-10-*",
    "Llama 3B": "pilot_llama32_3b_exp8_*_2026-10-*",
    "Llama 1B": "pilot_llama32_1b_exp8_*_2026-10-*",
}
LETTERS = "ABCDE"
EPS = 1e-12


def metrics(order: list[int], target: int) -> dict:
    return tie_aware_metrics({i: float(len(order) - k) for k, i in enumerate(order)}, target)


def main() -> None:
    out = {}
    for model, pattern in RUNS.items():
        rows = []
        for path in glob.glob(str(ROOT / "results" / pattern / "*_rerank.jsonl")):
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                if r["split"] == "validation" and r["second_pass_failed"] is None and len(r["calls"]) == 2:
                    rows.append(r)
        # per-letter mean log-probability, with leave-one-session-out
        total, count = defaultdict(float), defaultdict(int)
        for r in rows:
            for call in r["calls"]:
                for letter in LETTERS:
                    total[letter] += math.log(call["letter_probabilities"][letter] + EPS)
                    count[letter] += 1
        res = {"first": defaultdict(list), "current": defaultdict(list), "calibrated": defaultdict(list)}
        middle_current = middle_cal = 0
        for r in rows:
            own = defaultdict(float)
            for call in r["calls"]:
                for letter in LETTERS:
                    own[letter] += math.log(call["letter_probabilities"][letter] + EPS)
            prior = {l: (total[l] - own[l]) / (count[l] - 2) for l in LETTERS}
            top = r["first_pass_order"][:5]
            cal = defaultdict(list)
            for call in r["calls"]:
                for letter, item in zip(LETTERS, call["order"]):
                    cal[item].append(math.log(call["letter_probabilities"][letter] + EPS) - prior[letter])
            score = {i: float(np.mean(cal[i])) for i in top}
            calibrated = sorted(top, key=lambda i: (-score[i], top.index(i))) + r["first_pass_order"][5:]
            middle = r["calls"][0]["order"][2]
            middle_current += r["final_order"][0] == middle
            middle_cal += calibrated[0] == middle
            for name, order in (("first", r["first_pass_order"]), ("current", r["final_order"]),
                                ("calibrated", calibrated)):
                m = metrics(order, r["target_item_id"])
                res[name]["RR"].append(m["RR"])
                res[name]["HR@1"].append(m["HR@1"])
        summary = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in res.items()}
        summary["n"] = len(rows)
        summary["final_is_middle"] = {"current": middle_current / len(rows), "calibrated": middle_cal / len(rows)}
        out[model] = summary
        f, c, k = summary["first"], summary["current"], summary["calibrated"]
        print(f"{model:9s} n={len(rows):4d} MRR first {f['RR']:.4f} current {c['RR']:.4f} calibrated {k['RR']:.4f}"
              f" | HR@1 first {f['HR@1']:.4f} current {c['HR@1']:.4f} calibrated {k['HR@1']:.4f}"
              f" | middle wins {summary['final_is_middle']['current']:.1%} -> {summary['final_is_middle']['calibrated']:.1%}")
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
