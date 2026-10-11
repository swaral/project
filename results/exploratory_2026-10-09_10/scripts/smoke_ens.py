import json, sys
from argparse import Namespace
from pathlib import Path
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores, member_answers
from llm_session_reco.metrics import tie_aware_metrics
from scripts.compare_grounding import _item_knn_ranker
from scripts.run_ensemble import _context_feature_builder
def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
S = 'C:/Users/user/AppData/Local/Temp/claude/C--Users-user-Desktop-projectclaude-projectt/69c57eed-a812-4b84-a847-db8ff264340f/scratchpad/exp4_smoke/evidence.jsonl'
pool = 'attribute_matched'
split = {p['session_id']: p['split'] for p in read(f'data/processed/amazon_games_pool_{pool}.jsonl')}
runs = {'exp1': f'results/pilot_3b_strategy_ladder_2026-09-29/amazon_games_{pool}_shuffled_strategy_pilot_trials.jsonl',
        'exp3': f'results/pilot_3b_grounded_ladder_games_2026-10-05/amazon_games_{pool}_shuffled_grounded_pilot_trials.jsonl'}
priors, recs = {}, {}
for k, p in runs.items():
    rs = read(p)
    priors[k] = fit_slot_priors(a for r in rs if split[r['session_id']] == 'validation' for a in member_answers(r).values())
    recs[k] = next(r for r in rs if r['session_id'] == 'user-1133')
recs['exp4'] = read(S)[0]
priors['exp4'] = priors['exp3']  # no Exp4 validation yet: Exp3's slot priors as a stand-in
def rank(scores, t):
    return round(1 / tie_aware_metrics(scores, t)['RR'], 1)
items = read('data/processed/amazon_games_items.jsonl')
titles = {int(r['item_id']): r['title'] for r in items}; genres = {int(r['item_id']): r['genres'] for r in items}
b = _context_feature_builder(Namespace(items_file=Path('data/processed/amazon_games_items.jsonl'), domain='amazon_games', data_root=Path('data/raw')), titles, genres)
knn = _item_knn_ranker('amazon_games', Path('data/raw'), Path('data/processed'))
r = recs['exp4']; pool_ids, t, prefix = list(r['candidate_item_ids']), r['target_item_id'], r['prefix_item_ids']
for k in ('exp1', 'exp3', 'exp4'):
    rec = recs[k]
    ans = member_answers(rec)
    out = {'naive': rank(mean_scores([a.item_scores for a in ans.values()]), t),
           'rwra': rank(dict(zip(pool_ids, rec['reliability_weighted']['position_scores'])), t),
           'debiased': rank(mean_scores([calibrated_scores(a, priors[k]) for a in ans.values()]), t)}
    print(k, out)
print('evidence_rule', rank({i: float(v) for i, v in b.evidence_scores(prefix, pool_ids).items()}, t))
print('item_knn', rank(knn(prefix, pool_ids), t))
