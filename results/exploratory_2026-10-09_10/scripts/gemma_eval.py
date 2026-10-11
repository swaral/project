"""Addendum v26: Gemma 3 4B grounded debiased vs the evidence-only rule (pre-registered, Holm across
the three Games levels), plus a descriptive Gemma / Qwen 3B / Llama 3B / item-KNN table on common sessions.
Usage: gemma_eval.py GEMMA_GROUNDED_DIR OUTPUT_JSON"""
import json, sys
from argparse import Namespace
from pathlib import Path
import numpy as np
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.statistics import holm_adjust, paired_bootstrap_ci, paired_sign_flip_test
from scripts.compare_grounding import GROUNDING_CONTEXT, _by_prompt, _item_knn_ranker
from scripts.run_ensemble import _context_feature_builder


def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


DOM = 'amazon_games'
DIRS = {'gemma3_4b': sys.argv[1],
        'qwen3b': 'results/pilot_3b_grounded_ladder_games_2026-10-05',
        'llama3b': 'results/pilot_llama32_3b_grounded_ladder_games_2026-10-08'}
LINK = {"strong": 3, "medium": 2, "weak": 1, "none": 0}
items = read(f'data/processed/{DOM}_items.jsonl')
titles = {int(r['item_id']): str(r['title']) for r in items}
genres = {int(r['item_id']): str(r['genres']) for r in items}
builder = _context_feature_builder(Namespace(items_file=Path(f'data/processed/{DOM}_items.jsonl'), domain=DOM,
                                             data_root=Path('data/raw')), titles, genres)
knn = _item_knn_ranker(DOM, Path('data/raw'), Path('data/processed'))
cells, pre_p, pre = {}, {}, {}
for lvl, pool in (('L1', 'random'), ('L2', 'popularity_matched'), ('L3', 'attribute_matched')):
    split = {p['session_id']: p['split'] for p in read(f'data/processed/{DOM}_pool_{pool}.jsonl')}
    deb, recs, flat = {}, {}, {}
    for name, d in DIRS.items():
        rs = {x['session_id']: x for x in read(f'{d}/{DOM}_{pool}_shuffled_grounded_pilot_trials.jsonl') if x['session_id'] in split}
        ans = {s: _by_prompt(x, GROUNDING_CONTEXT) for s, x in rs.items()}
        ans = {s: a for s, a in ans.items() if len(a) == 8}
        pri = fit_slot_priors(a for s, aa in ans.items() if split[s] == 'validation' for a in aa.values())
        deb[name] = {s: mean_scores([calibrated_scores(a, pri) for a in aa.values()]) for s, aa in ans.items()}
        flat[name] = float(np.mean([len(set(a.item_scores.values())) == 1 for aa in ans.values() for a in aa.values()]))
        recs[name] = rs

    def rule(s):
        rec = recs['gemma3_4b'][s]
        prefix, cand = rec['prefix_item_ids'], list(rec['candidate_item_ids'])
        f = builder._collab_fields(list(prefix[-builder.history_window:]), cand)
        return {i: 2 * LINK[v.split('link=')[1].split(';')[0]] + float(not v.endswith('follows=none')) for i, v in f.items()}

    rr = lambda scores, s: tie_aware_metrics(scores, recs['gemma3_4b'][s]['target_item_id'])['RR']
    # Pre-registered: Gemma test sessions where all eight prompts parsed.
    test_g = sorted(s for s in deb['gemma3_4b'] if split[s] == 'test')
    g = [rr(deb['gemma3_4b'][s], s) for s in test_g]
    e = [rr(rule(s), s) for s in test_g]
    ci = paired_bootstrap_ci(g, e, n_boot=2000, seed=0)
    pre[lvl] = {'n': len(test_g), 'gemma_debiased': float(np.mean(g)), 'evidence_rule': float(np.mean(e)),
                'difference': ci['mean_difference'], 'ci': [ci['ci_low'], ci['ci_high']],
                'p_value': paired_sign_flip_test(g, e, seed=0)['p_value']}
    # Descriptive: common test sessions of all three models.
    common = sorted(s for s in test_g if all(s in deb[m] for m in DIRS))
    row = {'n_common': len(common)}
    for m in DIRS:
        row[m] = float(np.mean([rr(deb[m][s], s) for s in common]))
    row['evidence_rule'] = float(np.mean([rr(rule(s), s) for s in common]))
    row['item_knn'] = float(np.mean([rr(knn(recs['gemma3_4b'][s]['prefix_item_ids'], list(recs['gemma3_4b'][s]['candidate_item_ids'])), s) for s in common]))
    row['flat_answer_share'] = flat
    cells[lvl] = row
for lvl, p in holm_adjust({k: v['p_value'] for k, v in pre.items()}).items():
    pre[lvl]['p_holm'] = p
out = {'preregistered_gemma_vs_evidence_rule': pre, 'descriptive_common_sessions': cells,
       'note': 'Addendum v26; debiased = z-score, validation slot priors, equal-weight mean'}
Path(sys.argv[2]).write_text(json.dumps(out, indent=2), encoding='utf-8')
for lvl in pre:
    p, c = pre[lvl], cells[lvl]
    print(f"{lvl}: gemma {p['gemma_debiased']:.3f} vs rule {p['evidence_rule']:.3f} diff {p['difference']:+.3f} "
          f"p_holm {p['p_holm']:.4f} | common n={c['n_common']} " +
          " ".join(f"{k}={c[k]:.3f}" for k in ('gemma3_4b', 'qwen3b', 'llama3b', 'evidence_rule', 'item_knn')) +
          f" flat={ {k: round(v, 3) for k, v in c['flat_answer_share'].items()} }")
