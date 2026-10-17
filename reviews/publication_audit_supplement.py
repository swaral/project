import json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.compare_grounding import _item_knn_ranker, _by_prompt, GROUNDING_CONTEXT, TITLE_CONTEXT
from llm_session_reco.metrics import tie_aware_metrics
def read(p): return [json.loads(l) for l in p.open(encoding='utf-8') if l.strip()]
out=[]
for domain in ('amazon_games','amazon_film','amazon_tv'):
    ranker=_item_knn_ranker(domain,ROOT/'data/raw',ROOT/'data/processed')
    for model in ('3b','7b'):
        gd=ROOT/'results'/(f'pilot_{model}_grounded_ladder_games_2026-10-05' if domain=='amazon_games' else f'pilot_{model}_grounded_film_tv_2026-10-05')
        td=ROOT/'results'/((f'pilot_{model}_strategy_ladder_' if domain=='amazon_games' else f'pilot_{model}_strategy_film_tv_')+('2026-09-29' if model=='3b' else '2026-10-01'))
        for level,pool in (('L1','random'),('L2','popularity_matched'),('L3','attribute_matched')):
            ground=read(gd/f'{domain}_{pool}_shuffled_grounded_pilot_trials.jsonl')
            title={r['session_id']:r for r in read(td/f'{domain}_{pool}_shuffled_strategy_pilot_trials.jsonl')}
            splits={r['session_id']:r['split'] for r in read(ROOT/f'data/processed/{domain}_pool_{pool}.jsonl')}
            ties=[];weights=[];rr=[];ids=set();failed=0;total=0
            for r in ground:
                ids.add(r['session_id'])
                answers=_by_prompt(r,GROUNDING_CONTEXT)
                for a in answers.values():
                    scores=list(a.item_scores.values());ties.append(len(set(scores))<len(scores))
                weights.extend(abs(w-0.125) for w in r['member_weights'])
                if splits[r['session_id']]!='test':continue
                total+=1
                if len(answers)!=8 or len(_by_prompt(title[r['session_id']],TITLE_CONTEXT))!=8:
                    failed+=1;continue
                rr.append(tie_aware_metrics(ranker(r['prefix_item_ids'],r['candidate_item_ids']),r['target_item_id'])['RR'])
            saved=json.loads((gd/f'grounded_vs_title/{domain}_{pool}.json').read_text())['mean']['item_knn']
            row=dict(model=model,domain=domain,level=level,rows=len(ground),unique_histories=len(ids),test_rows=total,paired_exclusions=failed,knn_mrr=float(np.mean(rr)),knn_error=abs(float(np.mean(rr))-saved),fraction_members_with_ties=float(np.mean(ties)),mean_absolute_weight_deviation_from_uniform=float(np.mean(weights)))
            out.append(row);print(json.dumps(row),flush=True)
(ROOT/'tmp').mkdir(parents=True,exist_ok=True)
(ROOT/'tmp/publication_audit_supplement.json').write_text(json.dumps(out,indent=2))
