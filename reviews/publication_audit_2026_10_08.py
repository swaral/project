"""Read-only audit of saved experiments; writes only audit summaries."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from llm_session_reco.debiasing import member_answers, fit_slot_priors, calibrated_scores, mean_scores
from llm_session_reco.metrics import tie_aware_metrics
from llm_session_reco.statistics import holm_adjust
from llm_session_reco.domains import load_domain
from llm_session_reco.session_dataset import build_leave_one_out_training_ratings
from scripts.compare_grounding import _by_prompt, _agreement, TITLE_CONTEXT, GROUNDING_CONTEXT

def read(p):
    return [json.loads(l) for l in Path(p).open(encoding='utf-8') if l.strip()]

out = {'cells': [], 'data': [], 'invariants': {}, 'metadata': []}
for model in ('3b', '7b'):
    for dom in ('amazon_games', 'amazon_film', 'amazon_tv'):
        gd = ROOT / 'results' / (f'pilot_{model}_grounded_ladder_games_2026-10-05' if dom == 'amazon_games' else f'pilot_{model}_grounded_film_tv_2026-10-05')
        td = ROOT / 'results' / (f'pilot_{model}_strategy_ladder_' if dom == 'amazon_games' else f'pilot_{model}_strategy_film_tv_')
        td = Path(str(td) + ('2026-09-29' if model == '3b' else '2026-10-01'))
        for level, pool in [('L1','random'), ('L2','popularity_matched'), ('L3','attribute_matched')]:
            title = {r['session_id']:r for r in read(td / f'{dom}_{pool}_shuffled_strategy_pilot_trials.jsonl')}
            ground = read(gd / f'{dom}_{pool}_shuffled_grounded_pilot_trials.jsonl')
            pools = {r['session_id']:r for r in read(ROOT / f'data/processed/{dom}_pool_{pool}.jsonl')}
            stored = json.loads((gd / f'grounded_vs_title/{dom}_{pool}.json').read_text())
            vals = {k:[] for k in ('rwra_title_only','rwra_grounded','debiased_title_only','debiased_grounded','agreement_title_only','agreement_grounded','naive_title_only','naive_grounded')}
            slot_mismatch = prefix_mismatch = bad_pool = 0
            priors = {}
            for label, records, ctx in [('title_only',title.values(),TITLE_CONTEXT),('grounded',ground,GROUNDING_CONTEXT)]:
                priors[label] = fit_slot_priors(a for r in records if pools[r['session_id']]['split']=='validation' for a in _by_prompt(r,ctx).values())
            ntest=0
            for r in ground:
                s=r['session_id']; t=title[s]
                bad_pool += r['candidate_item_ids'] != pools[s]['candidate_item_ids'] or r['target_item_id'] != pools[s]['target_item_id']
                prefix_mismatch += r['prefix_item_ids'] != t['prefix_item_ids']
                if pools[s]['split']!='test':continue
                ntest+=1
                ga,ta=_by_prompt(r,GROUNDING_CONTEXT),_by_prompt(t,TITLE_CONTEXT)
                if len(ga)!=8 or set(ga)!=set(ta):continue
                slot_mismatch += any(ga[p].slot_of_item != ta[p].slot_of_item for p in ga)
                for label, record, answers in [('title_only',t,ta),('grounded',r,ga)]:
                    target=record['target_item_id']; ids=record['candidate_item_ids']
                    vals['rwra_'+label].append(tie_aware_metrics(dict(zip(ids,record['reliability_weighted']['position_scores'])),target)['RR'])
                    vals['naive_'+label].append(tie_aware_metrics(mean_scores([a.item_scores for a in answers.values()]),target)['RR'])
                    vals['debiased_'+label].append(tie_aware_metrics(mean_scores([calibrated_scores(a,priors[label]) for a in answers.values()]),target)['RR'])
                    vals['agreement_'+label].append(_agreement(answers,ids))
            discrepancy=max(abs(float(np.mean(v))-stored['mean'][k]) for k,v in vals.items() if k in stored['mean'])
            hy=json.loads((gd/f'{dom}_{pool}_shuffled_grounded_pilot_hybrid.json').read_text())
            de=json.loads((gd/f'{dom}_{pool}_shuffled_grounded_pilot_debiased.json').read_text())
            row={'model':model,'domain':dom,'level':level,'n_test':ntest,'n_paired':len(vals['rwra_grounded']), 'max_stored_mean_error':discrepancy, 'order_mismatch':slot_mismatch,'prefix_mismatch':prefix_mismatch,'pool_mismatch':bad_pool,'means':{k:float(np.mean(v)) for k,v in vals.items()},'item_knn':stored['mean']['item_knn'],'primary':stored['primary_comparisons'],'secondary':stored['secondary_comparisons'],'hybrid':hy['primary_comparisons']['hybrid_vs_nonllm_blend'],'rwra_vs_naive':de['rwra_comparisons'].get('rwra_recorded_vs_naive_mean')}
            out['cells'].append(row)
            print(model,dom,level,'verified',round(discrepancy,12),flush=True)

for dom in ('amazon_games','amazon_film','amazon_tv','amazon_books','amazon_music'):
    data=load_domain(dom,ROOT/'data/raw',ROOT/'data/processed')
    train=build_leave_one_out_training_ratings(data.ratings)
    examples=read(ROOT/f'data/processed/{dom}_clean_examples.jsonl')
    first=data.ratings.groupby('user_id').timestamp.min()
    targets=np.array([e['target_timestamp'] for e in examples])
    spans=np.array([(e['target_timestamp']-first.loc[e['user_id']])/86400 for e in examples])
    times=np.sort(train.timestamp.to_numpy())
    future_fraction=(len(times)-np.searchsorted(times,targets,side='right'))/len(times)
    item_first=train.groupby('item_id').timestamp.min().to_dict()
    sampled=read(ROOT/f'data/processed/{dom}_pool_popularity_matched.jsonl')
    ex={e['session_id']:e for e in examples}
    future_candidates=0; sessions_future=0; total_neg=0
    for p in sampled:
        e=ex[p['session_id']]
        flags=[item_first.get(i,-1)>e['target_timestamp'] for i in p['candidate_item_ids'] if i!=p['target_item_id']]
        future_candidates+=sum(flags); sessions_future+=any(flags); total_neg+=len(flags)
    row={'domain':dom,'users':int(data.ratings.user_id.nunique()),'ratings':len(data.ratings),'items':len(data.item_titles),'eligible_examples':len(examples),'span_days_median':float(np.median(spans)),'span_days_p90':float(np.quantile(spans,.9)),'fraction_spans_over_30d':float(np.mean(spans>30)),'median_training_fraction_after_target':float(np.median(future_fraction)),'fraction_targets_before_last_training_event':float(np.mean(future_fraction>0)),'l2_sessions':len(sampled),'l2_sessions_with_candidate_first_observed_after_target':sessions_future,'l2_negative_fraction_first_observed_after_target':future_candidates/total_neg}
    out['data'].append(row)
    items=read(ROOT/f'data/processed/{dom}_items.jsonl')
    out['metadata'].append({'domain':dom,'items':len(items), **{f'nonempty_{field}':sum(bool(r.get(field)) for r in items)/len(items) for field in ('subgenre','format','price')}})
    print(json.dumps(row),flush=True)

for model in ('3b','7b'):
    rows=[r for r in out['cells'] if r['model']==model]
    out['invariants'][model]={'rwra_better_title_sig':sum(r['primary']['rwra_grounded_vs_title_only']['p_holm']<.05 and r['primary']['rwra_grounded_vs_title_only']['mean_difference']>0 for r in rows),'agreement_sig':sum(r['primary']['agreement_grounded_vs_title_only']['p_holm']<.05 for r in rows),'rwra_below_knn_sig':sum(r['primary']['rwra_grounded_vs_item_knn']['p_holm']<.05 and r['primary']['rwra_grounded_vs_item_knn']['mean_difference']<0 for r in rows),'hybrid_global9_holm':holm_adjust({r['domain']+'_'+r['level']:r['hybrid']['p_value'] for r in rows})}
dest=ROOT/'tmp/publication_audit_2026_10_08.json'
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out,indent=2),encoding='utf-8')
print('WROTE',dest,flush=True)
