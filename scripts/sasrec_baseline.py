"""Addendum v37, Experiment 10e: SASRec on the 20-candidate pools.

SASRec (Kang and McAuley, 2018) is trained per domain on the leave-one-out
training frame (every user's last item removed): maximum length 50, hidden
size 64, 2 blocks, 1 head, dropout 0.2, Adam 1e-3, batch 128, binary
cross-entropy with one sampled negative, seed 0. Every 5 epochs (up to 200)
it scores the validation sessions' 20 candidates; the state with the best
validation MRR is kept (training stops after 5 evaluations without a gain).
That state scores the test sessions by the dot product of the last hidden
state with each candidate's embedding. Needs PyTorch (run on a Kaggle GPU).

``--sessions`` is a JSONL file with session_id, level, split, candidates and
target per session (history comes from the clean examples).

    python scripts/sasrec_baseline.py --domain amazon_books --sessions S.jsonl --output out.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from llm_session_reco.domains import load_domain  # noqa: E402
from llm_session_reco.metrics import tie_aware_metrics  # noqa: E402
from llm_session_reco.session_dataset import build_leave_one_out_training_ratings  # noqa: E402

MAX_LEN, HIDDEN, BLOCKS, HEADS, DROPOUT = 50, 64, 2, 1, 0.2
LR, BATCH, MAX_EPOCHS, EVAL_EVERY, PATIENCE = 1e-3, 128, 200, 5, 5


class SASRec(nn.Module):
    def __init__(self, n_items: int) -> None:
        super().__init__()
        self.item = nn.Embedding(n_items + 1, HIDDEN, padding_idx=0)
        self.pos = nn.Embedding(MAX_LEN, HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(HIDDEN, HEADS, HIDDEN, DROPOUT, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, BLOCKS)
        self.norm = nn.LayerNorm(HIDDEN)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(seq.size(1), device=seq.device).unsqueeze(0)
        keep = (seq != 0).unsqueeze(-1).float()
        x = self.drop(self.item(seq) * HIDDEN ** 0.5 + self.pos(positions)) * keep
        # Causal attention only: a padding mask on left-padded rows would leave the
        # first positions with nothing to attend to (NaN); padding is zeroed instead.
        causal = torch.triu(torch.ones(seq.size(1), seq.size(1), dtype=torch.bool, device=seq.device), 1)
        x = self.encoder(x, mask=causal) * keep
        return self.norm(x)


def left_pad(items: list[int]) -> list[int]:
    items = items[-MAX_LEN:]
    return [0] * (MAX_LEN - len(items)) + items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--domain", required=True)
    parser.add_argument("--sessions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_domain(args.domain, args.data_root, args.processed_dir)
    training = build_leave_one_out_training_ratings(data.ratings)
    catalog = sorted(set(int(i) for i in data.item_titles) | set(int(i) for i in training["item_id"]))
    index = {item: k + 1 for k, item in enumerate(catalog)}
    ordered = training.sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")
    seqs = [[index[int(i)] for i in g["item_id"]] for _, g in ordered.groupby("user_id", sort=False)]
    seqs = [s for s in seqs if len(s) >= 2]
    prefix = {}
    for line in open(args.processed_dir / f"{args.domain}_clean_examples.jsonl", encoding="utf-8"):
        e = json.loads(line)
        prefix[str(e["session_id"])] = [int(i) for i in e["prefix_item_ids"]]
    sessions = [json.loads(line) for line in open(args.sessions, encoding="utf-8")]
    val = [s for s in sessions if s["split"] == "validation"]

    model = SASRec(len(catalog)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98))
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    n_items = len(catalog)

    def batches():
        order = np.random.permutation(len(seqs))
        for start in range(0, len(order), BATCH):
            inp, pos, neg = [], [], []
            for k in order[start:start + BATCH]:
                s = seqs[k][-(MAX_LEN + 1):]
                seen = set(s)
                inp.append(left_pad(s[:-1]))
                pos.append(left_pad(s[1:]))
                negs = []
                for _ in range(len(s) - 1):
                    j = random.randint(1, n_items)
                    while j in seen:
                        j = random.randint(1, n_items)
                    negs.append(j)
                neg.append(left_pad(negs))
            yield (torch.tensor(inp, device=device), torch.tensor(pos, device=device),
                   torch.tensor(neg, device=device))

    @torch.no_grad()
    def score(rows: list[dict]) -> list[dict[int, float]]:
        model.eval()
        out = []
        for start in range(0, len(rows), 256):
            chunk = rows[start:start + 256]
            seq = torch.tensor([left_pad([index[i] for i in prefix[r["session_id"]] if i in index]) for r in chunk],
                               device=device)
            h = model(seq)[:, -1, :]
            for row, hidden in zip(chunk, h):
                cands = [int(i) for i in row["candidates"]]
                emb = model.item(torch.tensor([index.get(i, 0) for i in cands], device=device))
                out.append(dict(zip(cands, (emb @ hidden).tolist())))
        model.train()
        return out

    def val_mrr() -> float:
        return float(np.mean([tie_aware_metrics(sc, int(r["target"]))["RR"] for sc, r in zip(score(val), val)]))

    best, best_state, best_epoch, stale, started = -1.0, None, 0, 0, time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        for inp, pos, neg in batches():
            h = model(inp)
            pos_logit = (h * model.item(pos)).sum(-1)
            neg_logit = (h * model.item(neg)).sum(-1)
            mask = (pos != 0).float()
            loss = ((loss_fn(pos_logit, torch.ones_like(pos_logit)) + loss_fn(neg_logit, torch.zeros_like(neg_logit)))
                    * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % EVAL_EVERY == 0:
            mrr = val_mrr()
            print(f"{args.domain} epoch {epoch}: loss {loss.item():.4f} validation MRR {mrr:.4f}", flush=True)
            if mrr > best:
                best, best_epoch, stale = mrr, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
    model.load_state_dict(best_state)
    rows = []
    for sc, r in zip(score(sessions), sessions):
        m = tie_aware_metrics(sc, int(r["target"]))
        rows.append({"domain": args.domain.replace("amazon_", ""), "level": r["level"], "session_id": r["session_id"],
                     "split": r["split"], "rr_sasrec": m["RR"], "hr1_sasrec": m["HR@1"]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.output.with_suffix(".json")).write_text(json.dumps(
        {"domain": args.domain, "best_epoch": best_epoch, "validation_mrr": best, "minutes": (time.time() - started) / 60,
         "items": n_items, "training_sequences": len(seqs)}, indent=2), encoding="utf-8")
    print(f"{args.domain}: best epoch {best_epoch}, validation MRR {best:.4f}")


if __name__ == "__main__":
    main()
