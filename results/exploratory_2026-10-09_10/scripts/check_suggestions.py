import json, random, sys
from itertools import combinations
import numpy as np
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores, member_answers
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.statistics import paired_sign_flip_test
def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
D = 'results/pilot_3b_choice_ladder_games_2026-10-10'
# 1. missing letters, and missing target
for pool in ('random', 'popularity_matched', 'attribute_matched'):
    split = {p['session_id']: p['split'] for p in read(f'data/processed/amazon_games_pool_{pool}.jsonl')}
    n = miss_any = miss_t = 0
    for r in read(f'{D}/amazon_games_{pool}_shuffled_choice_pilot_trials.jsonl'):
        if split[r['session_id']] != 'test': continue
        for t in r['member_trials']:
            pr = t.get('letter_probabilities')
            if not pr: continue
            n += 1; lab = dict(zip(t['presented_candidate_item_ids'], t['letter_labels']))
            miss_any += any(v == 0 for v in pr.values()); miss_t += pr[lab[r['target_item_id']]] == 0
    print(f'{pool}: answers missing >=1 letter {miss_any/n:.1%}; missing the target {miss_t/n:.1%}')
# 2. label-assignment ensemble on the 100 L2 sessions run with both letter assignments
split = {p['session_id']: p['split'] for p in read('data/processed/amazon_games_pool_popularity_matched.jsonl')}
normal_all = read(f'{D}/amazon_games_popularity_matched_shuffled_choice_pilot_trials.jsonl')
pri = fit_slot_priors(a for r in normal_all if split[r['session_id']] == 'validation' for a in member_answers(r).values())
normal = {r['session_id']: r for r in normal_all}
rev = {r['session_id']: r for r in read(f'{D}/amazon_games_popularity_matched_shuffled_choice_reversed_pilot_trials.jsonl')}
sessions = sorted(rev)
P = sorted({m['variant_id'] for m in rev[sessions[0]]['member_trials']})
def z_only(a):  # z-score without slot priors (the reversed run has no validation fit)
    v = np.array(list(a.item_scores.values())); sd = v.std() or 1.0
    return {i: (x - v.mean()) / sd for i, x in a.item_scores.items()}
A = {s: {m.split(':')[0]: a for m, a in member_answers(normal[s]).items()} for s in sessions}
B = {s: {m.split(':')[0]: a for m, a in member_answers(rev[s]).items()} for s in sessions}
ok = [s for s in sessions if len(A[s]) == 8 and len(B[s]) == 8]
def rr(members, s):
    return tie_aware_metrics(mean_scores(members), normal[s]['target_item_id'])['RR']
res = {'8 strategies x normal letters (debiased, current)': [rr([calibrated_scores(A[s][p], pri) for p in P], s) for s in ok],
       '8 strategies x normal letters (z only)': [rr([z_only(A[s][p]) for p in P], s) for s in ok],
       '8 strategies x reversed letters (z only)': [rr([z_only(B[s][p]) for p in P], s) for s in ok],
       '8 strategies x both letters, 16 calls (z only)': [rr([z_only(A[s][p]) for p in P] + [z_only(B[s][p]) for p in P], s) for s in ok]}
four = list(combinations(P, 4))
res['4 strategies x both letters, 8 calls (z only, avg of 70 choices)'] = list(np.mean([[rr([z_only(A[s][p]) for p in S] + [z_only(B[s][p]) for p in S], s) for s in ok] for S in four], axis=0))
res['4 strategies x normal letters, 4 calls (z only, avg)'] = list(np.mean([[rr([z_only(A[s][p]) for p in S], s) for s in ok] for S in four], axis=0))
print(f'label ensemble check on {len(ok)} L2 sessions (validation + test, no tuning):')
base = res['8 strategies x normal letters (z only)']
for k, v in res.items():
    print(f'  {np.mean(v):.3f}  {k}' + ('' if v is base else f'   (vs 8x normal z-only: {np.mean(v)-np.mean(base):+.3f}, p={paired_sign_flip_test(v, base, seed=0)["p_value"]:.3f})'))
# 3. confidence check: top probability >= 0.99 -> is it the target?
for pool in ('random', 'popularity_matched', 'attribute_matched'):
    hits = []
    for r in read(f'{D}/amazon_games_{pool}_shuffled_choice_pilot_trials.jsonl'):
        for t in r['member_trials']:
            pr = t.get('letter_probabilities')
            if not pr: continue
            top = max(pr, key=pr.get)
            if pr[top] >= 0.99:
                lab = dict(zip(t['letter_labels'], t['presented_candidate_item_ids']))
                hits.append(lab[top] == r['target_item_id'])
    print(f'{pool}: answers with top prob >= 0.99: {len(hits)}; correct {np.mean(hits):.0%}')
