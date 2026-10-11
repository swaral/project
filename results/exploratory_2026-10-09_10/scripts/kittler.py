"""Exploratory: Kittler combination rules, cross-model ensembles, rarity split (saved Exp3 trials)."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.statistics import paired_sign_flip_test
from scripts.compare_grounding import GROUNDING_CONTEXT, _by_prompt, _item_knn_ranker
def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
def rr(s, t): return tie_aware_metrics(s, t)['RR']
RUNS = {'q3': '3b', 'l3': 'llama32_3b', 'q7': '7b'}
DATE = {'q3': '2026-10-05', 'q7': '2026-10-05', 'l3': '2026-10-08'}
def load(model, dom, pool, split):
    d = f"results/pilot_{RUNS[model]}_grounded_{'ladder_games' if dom == 'amazon_games' else 'film_tv'}_{DATE[model]}"
    recs = {r['session_id']: r for r in read(f'{d}/{dom}_{pool}_shuffled_grounded_pilot_trials.jsonl') if r['session_id'] in split}
    ans = {s: _by_prompt(r, GROUNDING_CONTEXT) for s, r in recs.items()}
    ans = {s: a for s, a in ans.items() if len(a) == 8}
    pri = fit_slot_priors(x for s, a in ans.items() if split[s] == 'validation' for x in a.values())
    cal = {s: [calibrated_scores(x, pri) for x in a.values()] for s, a in ans.items()}
    return recs, ans, cal
rows = []
for dom in ('amazon_games', 'amazon_film', 'amazon_tv'):
    knn = _item_knn_ranker(dom, Path('data/raw'), Path('data/processed'))
    pop = {int(k): v for k, v in json.load(open(f'data/processed/{dom}_item_popularity.json')).items()}
    for lvl, pool in (('L1', 'random'), ('L2', 'popularity_matched'), ('L3', 'attribute_matched')):
        split = {p['session_id']: p['split'] for p in read(f'data/processed/{dom}_pool_{pool}.jsonl')}
        R = {m: load(m, dom, pool, split) for m in RUNS}
        test2 = sorted(s for s in R['q3'][1] if split[s] == 'test' and s in R['l3'][1])
        test3 = [s for s in test2 if s in R['q7'][1]]
        v = {k: [] for k in ('q3_sum', 'q3_product', 'q3_max', 'q3_min', 'q3_median', 'q3_vote', 'l3_sum', 'q3l3_sum', 'knn')}
        tgt_pop = []
        for s in test2:
            r = R['q3'][0][s]; t = r['target_item_id']; pool_ids = list(r['candidate_item_ids'])
            cal_q, cal_l = R['q3'][2][s], R['l3'][2][s]
            raw = [x.item_scores for x in R['q3'][1][s].values()]
            norm = [{i: (sc[i] + 1e-3) / (sum(sc.values()) + 1e-3 * len(sc)) for i in sc} for sc in raw]   # scores -> probabilities
            v['q3_sum'].append(rr(mean_scores(cal_q), t))
            v['q3_product'].append(rr({i: sum(math.log(p[i]) for p in norm) for i in pool_ids}, t))
            v['q3_max'].append(rr({i: max(p[i] for p in norm) for i in pool_ids}, t))
            v['q3_min'].append(rr({i: min(p[i] for p in norm) for i in pool_ids}, t))
            v['q3_median'].append(rr({i: float(np.median([c[i] for c in cal_q])) for i in pool_ids}, t))
            votes = {i: 0.0 for i in pool_ids}
            for c in cal_q:
                top = max(c.values()); winners = [i for i in c if c[i] == top]
                for i in winners: votes[i] += 1 / len(winners)
            mq = mean_scores(cal_q)
            v['q3_vote'].append(rr({i: votes[i] + 1e-6 * mq[i] for i in pool_ids}, t))
            v['l3_sum'].append(rr(mean_scores(cal_l), t))
            v['q3l3_sum'].append(rr(mean_scores(cal_q + cal_l), t))
            v['knn'].append(rr(knn(r['prefix_item_ids'], pool_ids), t))
            tgt_pop.append(pop.get(t, 0))
        three = {'q3': [], 'q3l3': [], 'q3l3q7': [], 'knn': []}
        for s in test3:
            t = R['q3'][0][s]['target_item_id']; r = R['q3'][0][s]
            three['q3'].append(rr(mean_scores(R['q3'][2][s]), t))
            three['q3l3'].append(rr(mean_scores(R['q3'][2][s] + R['l3'][2][s]), t))
            three['q3l3q7'].append(rr(mean_scores(R['q3'][2][s] + R['l3'][2][s] + R['q7'][2][s]), t))
            three['knn'].append(rr(knn(r['prefix_item_ids'], list(r['candidate_item_ids'])), t))
        tp = np.array(tgt_pop); lo, hi = np.quantile(tp, [1/3, 2/3])
        groups = np.where(tp <= lo, 'rare', np.where(tp <= hi, 'mid', 'popular'))
        rarity = {g: (float(np.mean(np.array(v['q3l3_sum'])[groups == g])), float(np.mean(np.array(v['knn'])[groups == g])), int((groups == g).sum())) for g in ('rare', 'mid', 'popular')}
        best_single = 'q3_sum' if np.mean(v['q3_sum']) >= np.mean(v['l3_sum']) else 'l3_sum'
        row = dict(cell=f"{dom.replace('amazon_', '')} {lvl}", n=len(test2), n3=len(test3),
                   **{k: float(np.mean(x)) for k, x in v.items()},
                   p_pair_vs_best=paired_sign_flip_test(v['q3l3_sum'], v[best_single], seed=0)['p_value'],
                   p_pair_vs_knn=paired_sign_flip_test(v['q3l3_sum'], v['knn'], seed=0)['p_value'],
                   three={k: float(np.mean(x)) for k, x in three.items()},
                   p3_vs_knn=paired_sign_flip_test(three['q3l3q7'], three['knn'], seed=0)['p_value'] if three['knn'] else None,
                   rarity=rarity)
        rows.append(row); print(json.dumps(row), flush=True)
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
