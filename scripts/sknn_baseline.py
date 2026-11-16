"""Addendum v37, Experiment 10d: session-KNN (SKNN) on the 20-candidate pools.

Every user's sequence in the leave-one-out training frame is one session. For
a test session, the current session is the last 20 history items; neighbours
are the k most similar training sessions (cosine on binary item sets) among
the m most recent ones sharing at least one item with it, never the user's own
training session. A candidate's score is the summed similarity of the
neighbours that contain it (Jannach and Ludewig, 2017).

k in {50, 100, 200, 500} and m in {500, 1000, all} are chosen per domain by the
mean MRR over the validation sessions of the three levels. The chosen setting
then scores the test sessions. Sessions are those of the saved Experiment 9b
runs (seed 0), so results join ``results/v37_analysis/sessions.csv``.

    python scripts/sknn_baseline.py [--sessions-from results/...]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from llm_session_reco.domains import load_domain  # noqa: E402
from llm_session_reco.metrics import tie_aware_metrics  # noqa: E402
from llm_session_reco.session_dataset import build_leave_one_out_training_ratings  # noqa: E402
from scripts.analyse_exp9a import DOMAINS, LEVELS, PAIR  # noqa: E402
from scripts.analyse_exp9b import EXP9B  # noqa: E402

R = ROOT / "results"
KS = (50, 100, 200, 500)
MS = (500, 1000, None)
CURRENT_LEN = 20


class SessionKNN:
    def __init__(self, training) -> None:
        ordered = training.sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")
        self.items: dict[int, set[int]] = {}
        self.last_time: dict[int, int] = {}
        for user, rows in ordered.groupby("user_id", sort=False):
            self.items[int(user)] = set(int(i) for i in rows["item_id"])
            self.last_time[int(user)] = int(rows["timestamp"].max())
        self.sessions_of: dict[int, list[int]] = defaultdict(list)
        for user, items in self.items.items():
            for i in items:
                self.sessions_of[i].append(user)
        for i in self.sessions_of:  # most recent first
            self.sessions_of[i].sort(key=lambda u: -self.last_time[u])

    def neighbours(self, current: list[int], user: int, m: int | None) -> list[tuple[float, int]]:
        cur = set(current)
        pool: dict[int, int] = {}
        for i in cur:
            for u in self.sessions_of.get(i, ()):
                if u != user:
                    pool[u] = self.last_time[u]
        candidates = sorted(pool, key=lambda u: -pool[u])
        if m is not None:
            candidates = candidates[:m]
        sims = []
        for u in candidates:
            s = self.items[u]
            overlap = len(cur & s)
            if overlap:
                sims.append((overlap / math.sqrt(len(cur) * len(s)), u))
        sims.sort(reverse=True)
        return sims[:max(KS)]  # no setting uses more neighbours

    def scores(self, sims: list[tuple[float, int]], k: int, candidates: list[int]) -> dict[int, float]:
        out = {i: 0.0 for i in candidates}
        for sim, u in sims[:k]:
            s = self.items[u]
            for i in candidates:
                if i in s:
                    out[i] += sim
        return out


def sessions(domain: str) -> list[dict]:
    group = "games" if domain == "amazon_games" else PAIR[domain]
    rows = []
    for pool, level in LEVELS:
        path = R / EXP9B["q7"][group] / f"{domain}_{pool}_shuffled_counts_choice_rerank.jsonl"
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            rows.append({"level": level, "session_id": r["session_id"], "split": r["split"],
                         "prefix": [int(i) for i in r["prefix_item_ids"]],
                         "candidates": [int(i) for i in r["candidate_item_ids"]],
                         "target": int(r["target_item_id"])})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=R / "v37_analysis")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_rows, tuning = [], {}
    for domain in DOMAINS:
        data = load_domain(domain, ROOT / "data/raw", ROOT / "data/processed")
        training = build_leave_one_out_training_ratings(data.ratings)
        knn = SessionKNN(training)
        user_of = {}
        for line in open(ROOT / f"data/processed/{domain}_clean_examples.jsonl", encoding="utf-8"):
            e = json.loads(line)
            user_of[str(e["session_id"])] = int(e["user_id"])
        rows = sessions(domain)
        grid = {}
        cached = {}
        for m in MS:
            for r in rows:
                cached[(m, r["level"], r["session_id"])] = knn.neighbours(r["prefix"][-CURRENT_LEN:], user_of[r["session_id"]], m)
            for k in KS:
                rr = [tie_aware_metrics(knn.scores(cached[(m, r["level"], r["session_id"])], k, r["candidates"]),
                                        r["target"])["RR"] for r in rows if r["split"] == "validation"]
                grid[f"k={k},m={m or 'all'}"] = float(np.mean(rr))
        best = max(grid, key=grid.get)
        k = int(best.split(",")[0][2:])
        m_text = best.split(",")[1][2:]
        m = None if m_text == "all" else int(m_text)
        tuning[domain] = {"validation_mrr": grid, "chosen": best}
        for r in rows:
            if r["split"] != "test":
                continue
            met = tie_aware_metrics(knn.scores(cached[(m, r["level"], r["session_id"])], k, r["candidates"]), r["target"])
            out_rows.append({"domain": domain.replace("amazon_", ""), "level": r["level"], "session_id": r["session_id"],
                             "rr_sknn": met["RR"], "hr1_sknn": met["HR@1"]})
        print(f"{domain}: chose {best} (validation MRR {grid[best]:.4f}); {sum(1 for r in rows if r['split'] == 'test')} test sessions",
              flush=True)
    with open(args.output_dir / "sknn_sessions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    (args.output_dir / "sknn_tuning.json").write_text(json.dumps(tuning, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
