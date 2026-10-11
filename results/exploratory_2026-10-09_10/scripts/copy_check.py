import json, sys
from argparse import Namespace
from collections import Counter
from pathlib import Path
import numpy as np
sys.path[:0] = ['.', 'src']
from scipy.stats import spearmanr
from scripts.run_ensemble import _context_feature_builder
def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
D = 'results/pilot_3b_evidence_ladder_games_2026-10-10'
items = read('data/processed/amazon_games_items.jsonl')
titles = {int(r['item_id']): str(r['title']) for r in items}; genres = {int(r['item_id']): str(r['genres']) for r in items}
b = _context_feature_builder(Namespace(items_file=Path('data/processed/amazon_games_items.jsonl'), domain='amazon_games', data_root=Path('data/raw')), titles, genres)
for pool in ('random', 'popularity_matched', 'attribute_matched'):
    kinds, per_prompt = Counter(), {}
    for r in read(f'{D}/amazon_games_{pool}_shuffled_evidence_pilot_trials.jsonl'):
        ev = b.evidence_scores(r['prefix_item_ids'], r['candidate_item_ids'])
        for t in r['member_trials']:
            if not t.get('parse_success'):
                kinds['failed'] += 1; continue
            s = [float(x) for x in t['position_scores']]; e = [ev[i] for i in t['presented_candidate_item_ids']]
            if len(set(s)) == 1: k = 'all_equal'
            elif s == [float(x) for x in e]: k = 'exact_copy'
            elif len(set(e)) > 1 and spearmanr(s, e).statistic > 0.95: k = 'same_order_as_score'
            else: k = 'own_judgement'
            kinds[k] += 1; per_prompt.setdefault(t['variant_id'], Counter())[k] += 1
    n = sum(kinds.values())
    print(pool, {k: f'{v/n:.1%}' for k, v in kinds.most_common()})
    print('   exact copy by prompt:', {p.replace('_v2','').replace('_v1',''): f"{c['exact_copy']/sum(c.values()):.0%}" for p, c in per_prompt.items()})
