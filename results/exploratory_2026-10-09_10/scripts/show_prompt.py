import json, sys
from argparse import Namespace
from pathlib import Path
sys.path[:0] = ['.', 'src']
from scripts.run_ensemble import _context_feature_builder
from llm_session_reco.prompts import render_baseline_prompt
def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
DOM='amazon_games'; G='results/pilot_gemma3_4b_grounded_ladder_games_2026-10-09'
items = read(f'data/processed/{DOM}_items.jsonl')
titles = {int(r['item_id']): str(r['title']) for r in items}; genres = {int(r['item_id']): str(r['genres']) for r in items}
b = _context_feature_builder(Namespace(items_file=Path(f'data/processed/{DOM}_items.jsonl'), domain=DOM, data_root=Path('data/raw')), titles, genres)
trials = {pool: {r['session_id']: r for r in read(f'{G}/{DOM}_{pool}_shuffled_grounded_pilot_trials.jsonl')} for pool in ('random','popularity_matched','attribute_matched')}
ex = {r['session_id']: r for r in read(f'data/processed/{DOM}_clean_examples.jsonl')}
common = [s for s in trials['random'] if all(s in trials[p] for p in trials) and len(ex[s]['prefix_item_ids']) <= 6]
sid = sorted(common)[3]
for pool in trials:
    r = trials[pool][sid]; t = [m for m in r['member_trials'] if m['variant_id']=='baseline_scores_v1'][0]
    pres = t['presented_candidate_item_ids']; prefix = r['prefix_item_ids']
    f = b.fields('context_collab_v2', int(ex[sid]['user_id']), prefix, r['candidate_item_ids'])
    p = render_baseline_prompt(prefix, pres, titles, variant_id='baseline_scores_v1', context_variant_id='context_collab_v2', domain_noun='game', item_fields=f)
    print(f'===== {pool}  session={sid}  target={titles[r["target_item_id"]]}  target_slot={pres.index(r["target_item_id"])+1}  gemma_target_rank={t["target_rank"]}')
    print(p.system_message); print(p.user_message); print()
