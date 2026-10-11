"""Exploratory: grounded (evidence) prompts + multi-model debiased ensemble, 9 cells.
Single models (8 calls), pairs (16), all three (24), mixed 8-call ensembles (each prompt from a random
model), against the evidence-only rule and item-KNN, on common test sessions."""
import json, random, sys
from argparse import Namespace
from itertools import combinations
from pathlib import Path
import numpy as np
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.statistics import holm_adjust, paired_sign_flip_test
from scripts.compare_grounding import GROUNDING_CONTEXT, _by_prompt, _item_knn_ranker
from scripts.run_ensemble import _context_feature_builder


def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


TAGS = {'q3': ('3b', '2026-10-05'), 'l3': ('llama32_3b', '2026-10-08'), 'q7': ('7b', '2026-10-05')}
LINK = {"strong": 3, "medium": 2, "weak": 1, "none": 0}
rng = random.Random(0)
rows = []
for dom in ('amazon_games', 'amazon_film', 'amazon_tv'):
    items = read(f'data/processed/{dom}_items.jsonl')
    titles = {int(r['item_id']): str(r['title']) for r in items}
    genres = {int(r['item_id']): str(r['genres']) for r in items}
    builder = _context_feature_builder(Namespace(items_file=Path(f'data/processed/{dom}_items.jsonl'), domain=dom,
                                                 data_root=Path('data/raw')), titles, genres)
    knn = _item_knn_ranker(dom, Path('data/raw'), Path('data/processed'))
    for lvl, pool in (('L1', 'random'), ('L2', 'popularity_matched'), ('L3', 'attribute_matched')):
        split = {p['session_id']: p['split'] for p in read(f'data/processed/{dom}_pool_{pool}.jsonl')}
        cal, recs = {}, None
        for m, (tag, date) in TAGS.items():
            d = f"results/pilot_{tag}_grounded_{'ladder_games' if dom == 'amazon_games' else 'film_tv'}_{date}"
            rs = {x['session_id']: x for x in read(f'{d}/{dom}_{pool}_shuffled_grounded_pilot_trials.jsonl') if x['session_id'] in split}
            ans = {s: _by_prompt(x, GROUNDING_CONTEXT) for s, x in rs.items()}
            ans = {s: a for s, a in ans.items() if len(a) == 8}
            pri = fit_slot_priors(a for s, aa in ans.items() if split[s] == 'validation' for a in aa.values())
            cal[m] = {s: {p: calibrated_scores(a, pri) for p, a in aa.items()} for s, aa in ans.items()}
            recs = recs or rs
        test = sorted(s for s in cal['q3'] if split[s] == 'test' and all(s in cal[m] for m in TAGS))
        P = sorted(cal['q3'][test[0]])
        tgt = {s: recs[s]['target_item_id'] for s in test}

        def rr_of(members):
            return [tie_aware_metrics(mean_scores([cal[m][s][p] for m, p in members]), tgt[s])['RR'] for s in test]

        res = {m: rr_of([(m, p) for p in P]) for m in TAGS}
        for a, b in combinations(TAGS, 2):
            res[f'{a}+{b}'] = rr_of([(m, p) for m in (a, b) for p in P])
        res['all3'] = rr_of([(m, p) for m in TAGS for p in P])
        draws = [[(rng.choice(list(TAGS)), p) for p in P] for _ in range(60)]
        res['mixed8'] = list(np.mean([rr_of(d) for d in draws], axis=0))
        rule, kn = [], []
        for s in test:
            rec = recs[s]
            prefix, cand = rec['prefix_item_ids'], list(rec['candidate_item_ids'])
            f = builder._collab_fields(list(prefix[-builder.history_window:]), cand)
            sc = {i: 2 * LINK[v.split('link=')[1].split(';')[0]] + float(not v.endswith('follows=none')) for i, v in f.items()}
            rule.append(tie_aware_metrics(sc, tgt[s])['RR'])
            kn.append(tie_aware_metrics(knn(prefix, cand), tgt[s])['RR'])
        res['evidence_rule'], res['item_knn'] = rule, kn
        best = max(TAGS, key=lambda m: np.mean(res[m]))
        row = {'cell': f"{dom.replace('amazon_', '')} {lvl}", 'n': len(test), 'best_single': best,
               **{k: float(np.mean(v)) for k, v in res.items()},
               'p_all3_vs_best': paired_sign_flip_test(res['all3'], res[best], seed=0)['p_value'],
               'p_mixed8_vs_best': paired_sign_flip_test(res['mixed8'], res[best], seed=0)['p_value'],
               'p_all3_vs_rule': paired_sign_flip_test(res['all3'], rule, seed=0)['p_value'],
               'p_all3_vs_knn': paired_sign_flip_test(res['all3'], kn, seed=0)['p_value']}
        rows.append(row)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
for key in ('p_all3_vs_best', 'p_mixed8_vs_best', 'p_all3_vs_rule', 'p_all3_vs_knn'):
    for i, p in holm_adjust({i: r[key] for i, r in enumerate(rows)}).items():
        rows[i][key + '_holm'] = p
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
