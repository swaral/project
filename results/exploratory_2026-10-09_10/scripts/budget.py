"""Exploratory: equal-call-budget comparison of single-model vs Qwen3B+Llama3B debiased ensembles."""
import json, random, sys
from itertools import combinations
from pathlib import Path
import numpy as np
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.statistics import paired_sign_flip_test
from scripts.compare_grounding import GROUNDING_CONTEXT, _by_prompt
def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
DIRS = {'q': ('3b', '2026-10-05'), 'l': ('llama32_3b', '2026-10-08')}
def load(m, dom, pool, split):
    tag, date = DIRS[m]
    d = f"results/pilot_{tag}_grounded_{'ladder_games' if dom == 'amazon_games' else 'film_tv'}_{date}"
    recs = {r['session_id']: r for r in read(f'{d}/{dom}_{pool}_shuffled_grounded_pilot_trials.jsonl') if r['session_id'] in split}
    ans = {s: _by_prompt(r, GROUNDING_CONTEXT) for s, r in recs.items()}
    ans = {s: a for s, a in ans.items() if len(a) == 8}
    pri = fit_slot_priors(x for s, a in ans.items() if split[s] == 'validation' for x in a.values())
    return recs, {s: {p: calibrated_scores(x, pri) for p, x in a.items()} for s, a in ans.items()}
rng = random.Random(0)
rows = []
for dom in ('amazon_games', 'amazon_film', 'amazon_tv'):
    for lvl, pool in (('L1', 'random'), ('L2', 'popularity_matched'), ('L3', 'attribute_matched')):
        split = {p['session_id']: p['split'] for p in read(f'data/processed/{dom}_pool_{pool}.jsonl')}
        (qr, qc), (_, lc) = load('q', dom, pool, split), load('l', dom, pool, split)
        test = sorted(s for s in qc if split[s] == 'test' and s in lc)
        P = sorted(qc[test[0]])
        tgt = {s: qr[s]['target_item_id'] for s in test}
        def mrr_per_session(members):  # members: list of ('q'|'l', prompt)
            return [tie_aware_metrics(mean_scores([(qc if m == 'q' else lc)[s][p] for m, p in members]), tgt[s])['RR'] for s in test]
        res = {}
        # budget 8
        res['q8'] = mrr_per_session([('q', p) for p in P])
        res['l8'] = mrr_per_session([('l', p) for p in P])
        splits = list(combinations(P, 4)); rng.shuffle(splits); splits = splits[:35]  # each split + complement covers all 70
        mixed = []
        for S in splits:
            for A in (S, tuple(p for p in P if p not in S)):
                B = [p for p in P if p not in A]
                mixed.append(mrr_per_session([('q', p) for p in A] + [('l', p) for p in B]))
        res['mix4+4'] = list(np.mean(mixed, axis=0))
        # budget 4
        sub4 = list(combinations(P, 4)); rng.shuffle(sub4); sub4 = sub4[:30]
        res['q4'] = list(np.mean([mrr_per_session([('q', p) for p in S]) for S in sub4], axis=0))
        res['l4'] = list(np.mean([mrr_per_session([('l', p) for p in S]) for S in sub4], axis=0))
        m22 = []
        for _ in range(60):
            A = rng.sample(P, 2); B = rng.sample([p for p in P if p not in A], 2)
            m22.append(mrr_per_session([('q', p) for p in A] + [('l', p) for p in B]))
        res['mix2+2'] = list(np.mean(m22, axis=0))
        best8 = 'q8' if np.mean(res['q8']) >= np.mean(res['l8']) else 'l8'
        best4 = 'q4' if np.mean(res['q4']) >= np.mean(res['l4']) else 'l4'
        row = dict(cell=f"{dom.replace('amazon_', '')} {lvl}", n=len(test), **{k: float(np.mean(v)) for k, v in res.items()},
                   p8=paired_sign_flip_test(res['mix4+4'], res[best8], seed=0)['p_value'],
                   p4=paired_sign_flip_test(res['mix2+2'], res[best4], seed=0)['p_value'], best8=best8, best4=best4)
        rows.append(row); print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
