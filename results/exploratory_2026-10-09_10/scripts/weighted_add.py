"""Exploratory: weighted add  Final = title-only LLM debiased + w * E',  E' = -2 + 5E/7 (E = 2*link + follows).
w chosen per cell on validation sessions from a grid, then frozen for test. 30 cells (4 models)."""
import json, sys
from argparse import Namespace
from pathlib import Path
import numpy as np
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores, member_answers
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.statistics import holm_adjust, paired_sign_flip_test
from scripts.compare_grounding import _item_knn_ranker
from scripts.run_ensemble import _context_feature_builder


def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


R = 'results/'
RUNS = {  # model: {domain-group: (title dir, grounded dir)}
    'qwen3b': {'games': ('pilot_3b_strategy_ladder_2026-09-29', 'pilot_3b_grounded_ladder_games_2026-10-05'),
               'filmtv': ('pilot_3b_strategy_film_tv_2026-09-29', 'pilot_3b_grounded_film_tv_2026-10-05')},
    'qwen7b': {'games': ('pilot_7b_strategy_ladder_2026-10-01', 'pilot_7b_grounded_ladder_games_2026-10-05'),
               'filmtv': ('pilot_7b_strategy_film_tv_2026-10-01', 'pilot_7b_grounded_film_tv_2026-10-05')},
    'llama3b': {'games': ('pilot_llama32_3b_strategy_ladder_games_2026-10-08', 'pilot_llama32_3b_grounded_ladder_games_2026-10-08'),
                'filmtv': ('pilot_llama32_3b_strategy_film_tv_2026-10-08', 'pilot_llama32_3b_grounded_film_tv_2026-10-08')},
    'gemma4b': {'games': ('pilot_gemma3_4b_strategy_ladder_games_2026-10-09', 'pilot_gemma3_4b_grounded_ladder_games_2026-10-09')},
}
LINK = {"strong": 3, "medium": 2, "weak": 1, "none": 0}
GRID = [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8]


def debiased(path, split):
    recs = {r['session_id']: r for r in read(path) if r['session_id'] in split}
    ans = {s: member_answers(r) for s, r in recs.items()}
    ans = {s: a for s, a in ans.items() if len(a) == 8}
    pri = fit_slot_priors(a for s, aa in ans.items() if split[s] == 'validation' for a in aa.values())
    return recs, {s: mean_scores([calibrated_scores(a, pri) for a in aa.values()]) for s, aa in ans.items()}


rows = []
for dom in ('amazon_games', 'amazon_film', 'amazon_tv'):
    grp = 'games' if dom == 'amazon_games' else 'filmtv'
    items = read(f'data/processed/{dom}_items.jsonl')
    titles = {int(r['item_id']): str(r['title']) for r in items}
    genres = {int(r['item_id']): str(r['genres']) for r in items}
    b = _context_feature_builder(Namespace(items_file=Path(f'data/processed/{dom}_items.jsonl'), domain=dom,
                                           data_root=Path('data/raw')), titles, genres)
    knn = _item_knn_ranker(dom, Path('data/raw'), Path('data/processed'))
    for lvl, pool in (('L1', 'random'), ('L2', 'popularity_matched'), ('L3', 'attribute_matched')):
        split = {p['session_id']: p['split'] for p in read(f'data/processed/{dom}_pool_{pool}.jsonl')}
        ecache = {}
        for model, runs in RUNS.items():
            if grp not in runs:
                continue
            tdir, gdir = runs[grp]
            trecs, tl = debiased(f'{R}{tdir}/{dom}_{pool}_shuffled_strategy_pilot_trials.jsonl', split)
            _, gr = debiased(f'{R}{gdir}/{dom}_{pool}_shuffled_grounded_pilot_trials.jsonl', split)

            def E(s):
                if s not in ecache:
                    rec = trecs[s]; cand = list(rec['candidate_item_ids'])
                    f = b._collab_fields(list(rec['prefix_item_ids'][-b.history_window:]), cand)
                    ecache[s] = {i: 2 * LINK[v.split('link=')[1].split(';')[0]] + float(not v.endswith('follows=none')) for i, v in f.items()}
                return ecache[s]
            rr = lambda sc, s: tie_aware_metrics(sc, trecs[s]['target_item_id'])['RR']
            add = lambda s, w: {i: tl[s][i] + w * (-2 + 5 * E(s)[i] / 7) for i in tl[s]}
            val = [s for s in tl if split[s] == 'validation']
            vmrr = {w: np.mean([rr(add(s, w), s) for s in val]) for w in GRID}
            w = max(GRID, key=lambda x: vmrr[x])
            test = sorted(s for s in tl if split[s] == 'test' and s in gr)
            res = {'current_grounded': [rr(gr[s], s) for s in test],
                   'title_llm': [rr(tl[s], s) for s in test],
                   'evidence_rule': [rr(E(s), s) for s in test],
                   'groups_first': [rr({i: (E(s)[i], tl[s][i]) for i in tl[s]}, s) for s in test],
                   'weighted_add': [rr(add(s, w), s) for s in test],
                   'item_knn': [rr(knn(trecs[s]['prefix_item_ids'], list(trecs[s]['candidate_item_ids'])), s) for s in test]}
            row = {'model': model, 'cell': f"{dom.replace('amazon_', '')} {lvl}", 'n': len(test), 'w': w,
                   **{k: float(np.mean(v)) for k, v in res.items()}}
            for ref in ('evidence_rule', 'item_knn', 'current_grounded', 'groups_first'):
                row[f'p_vs_{ref}'] = paired_sign_flip_test(res['weighted_add'], res[ref], seed=0)['p_value']
            rows.append(row)
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
for ref in ('evidence_rule', 'item_knn', 'current_grounded', 'groups_first'):
    for i, p in holm_adjust({i: r[f'p_vs_{ref}'] for i, r in enumerate(rows)}).items():
        rows[i][f'p_vs_{ref}_holm'] = p
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
