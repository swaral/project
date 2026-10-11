"""Exploratory: (1) can the grounding fields be built without the item-KNN class?
(2) how well does the grounding evidence rank candidates on its own, with no LLM?"""
import json, math, sys
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path[:0] = ['.', 'src']
from llm_session_reco.debiasing import calibrated_scores, fit_slot_priors, mean_scores
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.statistics import paired_sign_flip_test
from scripts.compare_grounding import GROUNDING_CONTEXT, _by_prompt, _item_knn_ranker
from scripts.run_ensemble import _context_feature_builder
from llm_session_reco.context_features import _short


def read(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]


def direct_collab(builder, users_of, recent, candidates):
    """Same three fields, from plain co-occurrence counts (no ItemKNNRetriever)."""
    hist = [h for h in recent if h in users_of]
    best = {}
    for item in candidates:
        top, partner = 0.0, None
        u = users_of.get(item)
        if u:
            for h in hist:
                c = len(u & users_of[h]) / math.sqrt(len(u) * len(users_of[h]))
                if c > top:
                    top, partner = c, h
        best[item] = (top, partner)
    linked = sorted((v[0], item) for item, v in best.items() if v[0] > 0)[::-1]
    strength = {item: "strong" if r < 5 else "medium" if r < 10 else "weak" for r, (_, item) in enumerate(linked)}
    last = list(recent[-builder.transition_window:])
    out = {}
    for item in candidates:
        p = best[item][1]
        f = max(last, key=lambda h: builder.transitions[h][item], default=None)
        ft = _short(builder.titles[f]) if f is not None and builder.transitions[f][item] > 0 else "none"
        out[item] = f"co_chosen_with={_short(builder.titles[p]) if p is not None else 'none'}; link={strength.get(item, 'none')}; follows={ft}"
    return out


LINK = {"strong": 3, "medium": 2, "weak": 1, "none": 0}
DIRS = {'qwen3b': ('3b', '2026-10-05'), 'llama3b': ('llama32_3b', '2026-10-08')}
rows = []
by_group = defaultdict(lambda: defaultdict(list))
examples = []
for dom in ('amazon_games', 'amazon_film', 'amazon_tv'):
    items = read(f'data/processed/{dom}_items.jsonl')
    titles = {int(r['item_id']): str(r['title']) for r in items}
    genres = {int(r['item_id']): str(r['genres']) for r in items}
    builder = _context_feature_builder(Namespace(items_file=Path(f'data/processed/{dom}_items.jsonl'), domain=dom,
                                                 data_root=Path('data/raw')), titles, genres)
    r = builder.retriever
    catalog = set(int(i) for i in r.items)
    users_of = defaultdict(set)
    from llm_session_reco.domains import load_domain
    from llm_session_reco.session_dataset import build_leave_one_out_training_ratings
    tr = build_leave_one_out_training_ratings(load_domain(dom, Path('data/raw'), Path('data/processed')).ratings)
    for u, i in zip(tr['user_id'], tr['item_id']):
        if int(i) in catalog:
            users_of[int(i)].add(int(u))
    knn = _item_knn_ranker(dom, Path('data/raw'), Path('data/processed'))
    for lvl, pool in (('L1', 'random'), ('L2', 'popularity_matched'), ('L3', 'attribute_matched')):
        split = {p['session_id']: p['split'] for p in read(f'data/processed/{dom}_pool_{pool}.jsonl')}
        llm = {}
        recs = None
        for name, (tag, date) in DIRS.items():
            d = f"results/pilot_{tag}_grounded_{'ladder_games' if dom == 'amazon_games' else 'film_tv'}_{date}"
            rs = {x['session_id']: x for x in read(f'{d}/{dom}_{pool}_shuffled_grounded_pilot_trials.jsonl') if x['session_id'] in split}
            ans = {s: _by_prompt(x, GROUNDING_CONTEXT) for s, x in rs.items()}
            ans = {s: a for s, a in ans.items() if len(a) == 8}
            pri = fit_slot_priors(a for s, aa in ans.items() if split[s] == 'validation' for a in aa.values())
            llm[name] = {s: mean_scores([calibrated_scores(a, pri) for a in aa.values()]) for s, aa in ans.items()}
            recs = recs or rs
        test = sorted(s for s in llm['qwen3b'] if split[s] == 'test' and s in llm['llama3b'])
        mismatch = 0
        rr = defaultdict(list)
        for s in test:
            rec = recs[s]
            prefix, cand, tgt = rec['prefix_item_ids'], list(rec['candidate_item_ids']), rec['target_item_id']
            recent = list(prefix[-builder.history_window:])
            fields = builder._collab_fields(recent, cand)
            mismatch += fields != direct_collab(builder, users_of, recent, cand)
            link = {i: LINK[f.split('link=')[1].split(';')[0]] for i, f in fields.items()}
            fol = {i: float(not f.endswith('follows=none')) for i, f in fields.items()}
            rr['evidence_link'].append(tie_aware_metrics(link, tgt)['RR'])
            rr['evidence_link+follows'].append(tie_aware_metrics({i: 2 * link[i] + fol[i] for i in cand}, tgt)['RR'])
            rr['qwen3b'].append(tie_aware_metrics(llm['qwen3b'][s], tgt)['RR'])
            rr['llama3b'].append(tie_aware_metrics(llm['llama3b'][s], tgt)['RR'])
            g = ('strong' if link[tgt] == 3 else 'medium' if link[tgt] == 2 else 'weak' if link[tgt] == 1 else 'none') + ('+follows' if fol[tgt] else '')
            by_group[g]['rule'].append(rr['evidence_link+follows'][-1])
            by_group[g]['qwen3b'].append(rr['qwen3b'][-1])
            by_group[g]['llama3b'].append(rr['llama3b'][-1])
            if dom == 'amazon_games' and lvl == 'L1' and g == 'strong+follows' and rr['evidence_link+follows'][-1] == 1.0 and rr['qwen3b'][-1] <= 0.34 and len(examples) < 1:
                q = llm['qwen3b'][s]
                order = sorted(cand, key=lambda i: -q[i])
                examples.append({'history': [titles[h] for h in prefix[-5:]], 'target': titles[tgt],
                                 'rows': [(order.index(i) + 1, titles[i][:45], fields[i], round(q[i], 2), i == tgt) for i in cand if link[i] >= 2]})
            rr['item_knn'].append(tie_aware_metrics(knn(prefix, cand), tgt)['RR'])
        row = {'cell': f"{dom.replace('amazon_', '')} {lvl}", 'n': len(test), 'field_mismatches': mismatch,
               **{k: float(np.mean(v)) for k, v in rr.items()}}
        for m in ('qwen3b', 'llama3b'):
            row[f'p_{m}_vs_evidence'] = paired_sign_flip_test(rr[m], rr['evidence_link+follows'], seed=0)['p_value']
        rows.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
tot = sum(len(v['rule']) for v in by_group.values())
for g in ('strong+follows', 'strong', 'medium+follows', 'medium', 'weak+follows', 'weak', 'none'):
    v = by_group[g]
    if v['rule']:
        print(g, f"share={len(v['rule'])/tot:.3f}", {k: round(float(np.mean(x)), 3) for k, x in v.items()})
print(json.dumps(examples, indent=1, ensure_ascii=False))
