import json, sys
from argparse import Namespace
from pathlib import Path
import numpy as np
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores, member_answers
from llm_session_reco.metrics import tie_aware_metrics
from scripts.compare_grounding import _item_knn_ranker
from scripts.run_ensemble import _context_feature_builder
def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
R = 'results/'
RUNS = {'Exp1 title only': ('pilot_3b_strategy_ladder_2026-09-29', 'strategy'),
        'Exp3 grounding': ('pilot_3b_grounded_ladder_games_2026-10-05', 'grounded'),
        'Exp6 final (letters)': ('pilot_3b_choice_ladder_games_2026-10-10', 'choice')}
items = read('data/processed/amazon_games_items.jsonl')
titles = {int(r['item_id']): r['title'] for r in items}; genres = {int(r['item_id']): r['genres'] for r in items}
b = _context_feature_builder(Namespace(items_file=Path('data/processed/amazon_games_items.jsonl'), domain='amazon_games', data_root=Path('data/raw')), titles, genres)
knn = _item_knn_ranker('amazon_games', Path('data/raw'), Path('data/processed'))
K = ('RR', 'HR@1', 'HR@5', 'HR@10', 'NDCG@5', 'NDCG@10')
out = {}
for lvl, pool in (('L1', 'random'), ('L2', 'popularity_matched'), ('L3', 'attribute_matched')):
    split = {p['session_id']: p['split'] for p in read(f'data/processed/amazon_games_pool_{pool}.jsonl')}
    deb, recs = {}, None
    for name, (d, tag) in RUNS.items():
        rs = {r['session_id']: r for r in read(f'{R}{d}/amazon_games_{pool}_shuffled_{tag}_pilot_trials.jsonl') if r['session_id'] in split}
        ans = {s: member_answers(r) for s, r in rs.items()}; ans = {s: a for s, a in ans.items() if len(a) == 8}
        pri = fit_slot_priors(a for s, aa in ans.items() if split[s] == 'validation' for a in aa.values())
        deb[name] = {s: mean_scores([calibrated_scores(a, pri) for a in aa.values()]) for s, aa in ans.items()}
        recs = recs or rs
    test = sorted(s for s in deb['Exp1 title only'] if split[s] == 'test' and all(s in deb[n] for n in RUNS))
    scorers = {n: (lambda s, n=n: deb[n][s]) for n in RUNS}
    scorers['Evidence rule'] = lambda s: {i: float(v) for i, v in b.evidence_scores(recs[s]['prefix_item_ids'], recs[s]['candidate_item_ids']).items()}
    scorers['item-KNN'] = lambda s: knn(recs[s]['prefix_item_ids'], list(recs[s]['candidate_item_ids']))
    scorers['Random'] = lambda s: {i: 0.0 for i in recs[s]['candidate_item_ids']}
    out[lvl] = {'n': len(test)}
    for n, f in scorers.items():
        ms = [tie_aware_metrics(f(s), recs[s]['target_item_id']) for s in test]
        out[lvl][n] = {k: float(np.mean([m[k] for m in ms])) for k in K}
json.dump(out, open(sys.argv[1], 'w'), indent=1)
names = list(out['L1'])[1:]
for n in names:
    avg = {k: np.mean([out[l][n][k] for l in out]) for k in K}
    print(f'{n:22s}', ' '.join(f'{k}={avg[k]:.3f}' for k in K))
for l in out:
    print(l, 'n', out[l]['n'])
    for n in names: print(f'   {n:22s}', ' '.join(f'{out[l][n][k]:.3f}' for k in K))
