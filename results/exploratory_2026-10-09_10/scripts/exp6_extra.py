import json, sys
import numpy as np
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import member_answers
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.statistics import paired_sign_flip_test
def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
D = 'results/pilot_3b_choice_ladder_games_2026-10-10'
c = json.load(open(f'{D}/choice_vs_grounded.json'))['cells']
print('raw p Exp6 vs Exp3:', {k: round(v['primary']['evidence_vs_grounded']['p_value'], 4) for k, v in c.items()})
for run, d, ctx in (('exp6', D, 'choice'), ('exp3', 'results/pilot_3b_grounded_ladder_games_2026-10-05', 'grounded')):
    out = {}
    for p in ('random', 'popularity_matched', 'attribute_matched'):
        m = json.load(open(f'{d}/amazon_games_{p}_shuffled_{ctx}_pilot_debiased.json'))['methods']
        out[p] = {k: round(m[k]['RR'], 3) for k in ('rwra_recorded', 'naive_mean', 'debiased_ensemble', 'single_prompt_preselected')}
    print(run, out)
# correct-and-stable with "more likely than not in the top five"
split = {}
for p in ('random', 'popularity_matched', 'attribute_matched'):
    split = {x['session_id']: x['split'] for x in read(f'data/processed/amazon_games_pool_{p}.jsonl')}
    row = {}
    for run, path in (('exp1', f'results/pilot_3b_strategy_ladder_2026-09-29/amazon_games_{p}_shuffled_strategy_pilot_trials.jsonl'),
                      ('exp3', f'results/pilot_3b_grounded_ladder_games_2026-10-05/amazon_games_{p}_shuffled_grounded_pilot_trials.jsonl'),
                      ('exp4', f'results/pilot_3b_evidence_ladder_games_2026-10-10/amazon_games_{p}_shuffled_evidence_pilot_trials.jsonl'),
                      ('exp6', f'{D}/amazon_games_{p}_shuffled_choice_pilot_trials.jsonl')):
        kinds = []
        for r in read(path):
            if split.get(r['session_id']) != 'test': continue
            a = member_answers(r)
            if len(a) != 8: continue
            hits = [tie_aware_metrics(x.item_scores, r['target_item_id'])['HR@5'] >= 0.5 for x in a.values()]
            kinds.append('all' if all(hits) else 'none' if not any(hits) else 'some')
        row[run] = {k: f"{kinds.count(k)/len(kinds):.0%}" for k in ('all', 'some', 'none')}
    print('stable', p, row)
# Exp6 letter diagnostics
mass, missing = [], []
for p in ('random', 'popularity_matched', 'attribute_matched'):
    for r in read(f'{D}/amazon_games_{p}_shuffled_choice_pilot_trials.jsonl'):
        for t in r['member_trials']:
            pr = t.get('letter_probabilities') or {}
            if pr: mass.append(sum(pr.values())); missing.append(sum(v == 0 for v in pr.values()))
print('letter prob mass: mean %.3f, share<0.5 %.3f; missing letters per answer: mean %.2f, max %d' % (np.mean(mass), np.mean(np.array(mass) < 0.5), np.mean(missing), max(missing)))
# reversed letters vs normal on the same 100 sessions (per prompt answers, before ensembling)
normal = {r['session_id']: r for r in read(f'{D}/amazon_games_popularity_matched_shuffled_choice_pilot_trials.jsonl')}
rev = read(f'{D}/amazon_games_popularity_matched_shuffled_choice_reversed_pilot_trials.jsonl')
a_rr, b_rr, top_slot_n, top_slot_r, same_top = [], [], [], [], 0
letter_pick_n, letter_pick_r = {}, {}
for r in rev:
    n = normal[r['session_id']]
    for x, y in zip(n['member_trials'], r['member_trials']):
        assert x['presented_candidate_item_ids'] == y['presented_candidate_item_ids']
        if not (x['parse_success'] and y['parse_success']): continue
        a_rr.append(1 / x['target_rank'] if x['target_rank'] else 0); b_rr.append(1 / y['target_rank'] if y['target_rank'] else 0)
        sx = int(np.argmax(x['position_scores'])); sy = int(np.argmax(y['position_scores']))
        top_slot_n.append(sx); top_slot_r.append(sy); same_top += sx == sy
        letter_pick_n[x['letter_labels'][sx]] = letter_pick_n.get(x['letter_labels'][sx], 0) + 1
        letter_pick_r[y['letter_labels'][sy]] = letter_pick_r.get(y['letter_labels'][sy], 0) + 1
N = len(a_rr)
print(f'reversed check: {N} prompt answers; same top candidate {same_top/N:.0%}; mean RR normal {np.mean(a_rr):.3f} vs reversed {np.mean(b_rr):.3f}, sign-flip p={paired_sign_flip_test(a_rr, b_rr, seed=0)["p_value"]:.4f}')
print('  top slot 1-3 share: normal %.2f reversed %.2f' % (np.mean(np.array(top_slot_n) < 3), np.mean(np.array(top_slot_r) < 3)))
print('  most-picked letters normal', sorted(letter_pick_n.items(), key=lambda x: -x[1])[:5], 'reversed', sorted(letter_pick_r.items(), key=lambda x: -x[1])[:5])
