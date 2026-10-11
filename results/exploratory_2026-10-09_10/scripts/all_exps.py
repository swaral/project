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
RUNS = {'Exp1 title': ('pilot_3b_strategy_ladder_2026-09-29', 'strategy'),
        'Exp3 grounded': ('pilot_3b_grounded_ladder_games_2026-10-05', 'grounded'),
        'Exp4 +score': ('pilot_3b_evidence_ladder_games_2026-10-10', 'evidence'),
        'Exp5 +score+guide': ('pilot_3b_evidence_guided_ladder_games_2026-10-10', 'evidence_guided'),
        'Exp6 grounded, letters': ('pilot_3b_choice_ladder_games_2026-10-10', 'choice')}
items = read('data/processed/amazon_games_items.jsonl')
titles = {int(r['item_id']): r['title'] for r in items}; genres = {int(r['item_id']): r['genres'] for r in items}
b = _context_feature_builder(Namespace(items_file=Path('data/processed/amazon_games_items.jsonl'), domain='amazon_games', data_root=Path('data/raw')), titles, genres)
knn = _item_knn_ranker('amazon_games', Path('data/raw'), Path('data/processed'))
table = {}
for lvl, pool in (('L1', 'random'), ('L2', 'popularity_matched'), ('L3', 'attribute_matched')):
    split = {p['session_id']: p['split'] for p in read(f'data/processed/amazon_games_pool_{pool}.jsonl')}
    deb, recs, rwra = {}, {}, {}
    for name, (d, tag) in RUNS.items():
        rs = {r['session_id']: r for r in read(f'{R}{d}/amazon_games_{pool}_shuffled_{tag}_pilot_trials.jsonl') if r['session_id'] in split}
        ans = {s: member_answers(r) for s, r in rs.items()}; ans = {s: a for s, a in ans.items() if len(a) == 8}
        pri = fit_slot_priors(a for s, aa in ans.items() if split[s] == 'validation' for a in aa.values())
        deb[name] = {s: mean_scores([calibrated_scores(a, pri) for a in aa.values()]) for s, aa in ans.items()}
        rwra[name] = {s: dict(zip(rs[s]['candidate_item_ids'], rs[s]['reliability_weighted']['position_scores'])) for s in ans if (rs[s].get('reliability_weighted') or {}).get('position_scores')}
        recs = recs or rs
    test = sorted(s for s in deb['Exp1 title'] if split[s] == 'test' and all(s in deb[n] and s in rwra[n] for n in RUNS))
    rr = lambda sc, s: tie_aware_metrics(sc, recs[s]['target_item_id'])['RR']
    row = {'n': len(test)}
    for n in RUNS:
        row[n] = (float(np.mean([rr(deb[n][s], s) for s in test])), float(np.mean([rr(rwra[n][s], s) for s in test])))
    row['Evidence rule'] = float(np.mean([rr({i: float(v) for i, v in b.evidence_scores(recs[s]['prefix_item_ids'], recs[s]['candidate_item_ids']).items()}, s) for s in test]))
    row['item-KNN'] = float(np.mean([rr(knn(recs[s]['prefix_item_ids'], list(recs[s]['candidate_item_ids'])), s) for s in test]))
    table[lvl] = row
    print(lvl, json.dumps({k: (tuple(round(x, 3) for x in v) if isinstance(v, tuple) else (round(v, 3) if isinstance(v, float) else v)) for k, v in row.items()}))
json.dump(table, open(sys.argv[1], 'w'), indent=1)
# Exp5 copy rate and repeat noise
D5 = R + 'pilot_3b_evidence_guided_ladder_games_2026-10-10'
for pool in ('random', 'popularity_matched', 'attribute_matched'):
    n = cp = fl = 0
    for r in read(f'{D5}/amazon_games_{pool}_shuffled_evidence_guided_pilot_trials.jsonl'):
        ev = b.evidence_scores(r['prefix_item_ids'], r['candidate_item_ids'])
        for t in r['member_trials']:
            if not t['parse_success']: continue
            n += 1; s = [float(x) for x in t['position_scores']]
            fl += len(set(s)) == 1; cp += s == [float(ev[i]) for i in t['presented_candidate_item_ids']]
    print(f'Exp5 {pool}: exact copy of evidence score {cp/n:.1%}, all-equal {fl/n:.1%}')
orig = {r['session_id']: r for r in read(f'{D5}/amazon_games_popularity_matched_shuffled_evidence_guided_pilot_trials.jsonl')}
same = diff_rank = tot = 0; rr_a, rr_b = [], []
for r in read(f'{D5}/amazon_games_popularity_matched_shuffled_evidence_guided_repeat_pilot_trials.jsonl'):
    o = orig[r['session_id']]
    for x, y in zip(o['member_trials'], r['member_trials']):
        tot += 1; same += x['raw_response'] == y['raw_response']
        if x.get('target_rank') and y.get('target_rank'):
            diff_rank += x['target_rank'] != y['target_rank']
print(f'Repeat (identical requests): {tot} answers; identical text {same/tot:.1%}; target rank changed in {diff_rank/tot:.1%}')
