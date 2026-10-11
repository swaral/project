import json, sys
from argparse import Namespace
from pathlib import Path
sys.path[:0] = ['.', 'src']
from scripts.run_ensemble import _context_feature_builder
from llm_session_reco.prompts import render_baseline_prompt
def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
D = 'results/pilot_3b_evidence_ladder_games_2026-10-10'
items = read('data/processed/amazon_games_items.jsonl')
titles = {int(r['item_id']): str(r['title']) for r in items}; genres = {int(r['item_id']): str(r['genres']) for r in items}
b = _context_feature_builder(Namespace(items_file=Path('data/processed/amazon_games_items.jsonl'), domain='amazon_games', data_root=Path('data/raw')), titles, genres)
ex = {r['session_id']: r for r in read('data/processed/amazon_games_clean_examples.jsonl')}
r = next(x for x in read(f'{D}/amazon_games_random_shuffled_evidence_pilot_trials.jsonl') if x['session_id'] == 'user-1133')
t = next(m for m in r['member_trials'] if m['variant_id'] == 'baseline_scores_v1')
pres, prefix = t['presented_candidate_item_ids'], r['prefix_item_ids']
f = b.fields('context_evidence_v1', int(ex['user-1133']['user_id']), prefix, r['candidate_item_ids'])
p = render_baseline_prompt(prefix, pres, titles, variant_id='baseline_scores_v1', context_variant_id='context_evidence_v1', domain_noun='game', item_fields=f)
print('SYSTEM:', p.system_message); print('USER:'); print(p.user_message)
print('\nMODEL ANSWER:', t['raw_response'][:400]); print('target slot', pres.index(r['target_item_id']) + 1, 'target rank', t['target_rank'])
