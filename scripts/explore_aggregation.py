"""Exploratory CPU-only replay of nine combiners on 36 saved experiment cells.

Original trial files are read only. Historical calibration is reproduced
explicitly; the production function now preserves constant answers. Results
are exploratory because the saved test outcomes have already been inspected.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from llm_session_reco.debiasing import fit_slot_priors, member_answers, zscore
from llm_session_reco.ensemble import compute_score_reliability_weights
from llm_session_reco.prompts import STRATEGY_PROMPT_SET
from llm_session_reco.statistics import holm_adjust, paired_bootstrap_ci, paired_sign_flip_test
from llm_session_reco.metrics import tie_aware_metrics
from scripts.compare_grounding import _item_knn_ranker

LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
REFERENCE = 'debiased_historical'


def read(path):
    with path.open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rr(scores, target_index):
    values = np.asarray(scores)
    greater = int(np.sum(values > values[target_index]))
    equal = int(np.sum(values == values[target_index]))
    return float(np.mean(1 / np.arange(greater + 1, greater + equal + 1)))


def rank_fusion(vectors, k):
    # Midranks give equal evidence to tied candidates; no arbitrary ordering.
    return np.mean(1 / (k + rankdata(-vectors, method='average', axis=1)), axis=0)


def prepare(records, pools, context):
    members = sorted(f'{p}:{context}' for p in STRATEGY_PROMPT_SET)
    mapped = {}
    seen = set()
    for record in records:
        session = record['session_id']
        if session in seen:
            raise ValueError(f'duplicate session {session}')
        seen.add(session)
        pool = pools[session]
        if record['candidate_item_ids'] != pool['candidate_item_ids'] or record['target_item_id'] != pool['target_item_id']:
            raise ValueError(f'candidate/target mismatch: {session}')
        answers = {k: v for k, v in member_answers(record).items() if k in members}
        mapped[session] = answers
    priors = fit_slot_priors(a for r in records if pools[r['session_id']]['split'] == 'validation'
                            for a in mapped[r['session_id']].values())
    out = {'validation': [], 'test': []}
    attempted = {'validation': 0, 'test': 0}
    constant = {'validation': 0, 'test': 0}
    valid_count = {'validation': 0, 'test': 0}
    for record in records:
        session = record['session_id']
        split = pools[session]['split']
        attempted[split] += 1
        answers = mapped[session]
        for answer in answers.values():
            valid_count[split] += 1
            constant[split] += len(set(answer.item_scores.values())) == 1
        if set(answers) != set(members):
            continue
        items = record['candidate_item_ids']
        raw = np.array([[answers[m].item_scores[i] for i in items] for m in members])
        normalized_by_member = {m: zscore(answers[m].item_scores) for m in members}
        normalized = np.array([[normalized_by_member[m][i] for i in items] for m in members])
        bias = np.array([[priors.get(m, {}).get(answers[m].slot_of_item[i], 0.0) for i in items] for m in members])
        informative = (np.ptp(raw, axis=1) > 0).astype(float)[:, None]
        out[split].append((record, raw, normalized, bias, informative))
    if not out['validation'] or not out['test']:
        raise ValueError('need complete validation and test histories')
    return out, attempted, constant, valid_count


def run_cell(records, pools, context, knn, knn_cache, k, n_boot, seed):
    data, attempted, constant, valid_count = prepare(records, pools, context)
    val_mrr = {}
    for lam in LAMBDAS:
        val_mrr[lam] = float(np.mean([
            rr(np.mean(z - lam * bias * informative, axis=0), record['candidate_item_ids'].index(record['target_item_id']))
            for record, raw, z, bias, informative in data['validation']
        ]))
    # Explicit deterministic tie policy: favor the existing full correction.
    selected = max(LAMBDAS, key=lambda lam: (val_mrr[lam], lam))
    metrics = {}
    all_target_ids = []
    for record, raw, z, bias, informative in data['test']:
        items, target = record['candidate_item_ids'], record['target_item_id']
        target_index = items.index(target)
        recorded = record.get('reliability_weighted') or {}
        if len(recorded.get('position_scores', [])) != len(items):
            raise ValueError('missing historical RWRA scores')
        weights = compute_score_reliability_weights(raw.tolist())
        vectors = {
            REFERENCE: np.mean(z - bias, axis=0),
            'debiased_flat_safe': np.mean(z - bias * informative, axis=0),
            'partial_debiased_flat_safe': np.mean(z - selected * bias * informative, axis=0),
            'zscore_mean': np.mean(z, axis=0),
            'rwra_recorded': recorded['position_scores'],
            'rwra_score_tau_b_v2': np.average(raw, axis=0, weights=weights),
            'naive_mean': np.mean(raw, axis=0),
            'rrf_raw': rank_fusion(raw, k),
            'rrf_historical_corrected': rank_fusion(z - bias, k),
        }
        for name, vector in vectors.items():
            metrics.setdefault(name, []).append(rr(vector, target_index))
        cache_key = (record['session_id'], tuple(items))
        if cache_key not in knn_cache:
            knn_cache[cache_key] = tie_aware_metrics(knn(record['prefix_item_ids'], items), target)['RR']
        metrics.setdefault('item_knn', []).append(knn_cache[cache_key])
        all_target_ids.append(record['session_id'])
    reference = metrics[REFERENCE]
    comparisons = {}
    for name, values in metrics.items():
        if name in (REFERENCE, 'item_knn'):
            continue
        comparisons[name] = {
            **paired_bootstrap_ci(values, reference, n_boot=n_boot, seed=seed),
            **paired_sign_flip_test(values, reference, seed=seed),
        }
    for name, adjusted in holm_adjust({name: c['p_value'] for name, c in comparisons.items()}).items():
        comparisons[name]['p_holm_cell'] = adjusted
    return {
        'validation_complete': len(data['validation']), 'test_complete': len(reference),
        'attempted_histories': attempted, 'constant_valid_answers': constant, 'valid_answers': valid_count,
        'selected_lambda': selected, 'validation_mrr_by_lambda': val_mrr,
        'test_session_ids': all_target_ids,
        'mean_mrr': {name: float(np.mean(values)) for name, values in metrics.items()},
        'comparisons_vs_historical_debiased': comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results/exploratory_aggregation_2026-10-08')
    parser.add_argument('--rrf-k', type=float, default=60.0)
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.rrf_k <= 0 or args.n_boot <= 0:
        parser.error('rrf-k and n-boot must be positive')
    cells = []
    for domain in ('amazon_games', 'amazon_film', 'amazon_tv'):
        knn = _item_knn_ranker(domain, ROOT/'data/raw', ROOT/'data/processed')
        cache = {}
        for model in ('3b', '7b'):
            for level, pool in (('L1','random'), ('L2','popularity_matched'), ('L3','attribute_matched')):
                pools_path = ROOT/f'data/processed/{domain}_pool_{pool}.jsonl'
                pools = {r['session_id']: r for r in read(pools_path)}
                for condition in ('title', 'grounded'):
                    if condition == 'title':
                        base = f'pilot_{model}_strategy_ladder_' if domain == 'amazon_games' else f'pilot_{model}_strategy_film_tv_'
                        directory = base + ('2026-09-29' if model == '3b' else '2026-10-01')
                        suffix, context = 'strategy', 'context_title_v1'
                    else:
                        directory = f'pilot_{model}_grounded_ladder_games_2026-10-05' if domain == 'amazon_games' else f'pilot_{model}_grounded_film_tv_2026-10-05'
                        suffix, context = 'grounded', 'context_collab_v2'
                    path = ROOT/'results'/directory/f'{domain}_{pool}_shuffled_{suffix}_pilot_trials.jsonl'
                    result = run_cell(read(path), pools, context, knn, cache, args.rrf_k, args.n_boot, args.seed)
                    result.update(model=model, domain=domain, level=level, condition=condition,
                                  trial_path=str(path.relative_to(ROOT)), trial_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  pool_sha256=hashlib.sha256(pools_path.read_bytes()).hexdigest())
                    cells.append(result)
                    print(f'{len(cells)}/36 {model} {domain} {level} {condition}: n={result["test_complete"]}', flush=True)
    adjusted = holm_adjust({f'{i}:{m}': c['p_value'] for i, cell in enumerate(cells)
                           for m, c in cell['comparisons_vs_historical_debiased'].items()})
    for i, cell in enumerate(cells):
        for m, c in cell['comparisons_vs_historical_debiased'].items():
            c['p_holm_study'] = adjusted[f'{i}:{m}']
    methods = list(cells[0]['mean_mrr'])
    summary = {}
    for method in methods:
        comparisons = [cell['comparisons_vs_historical_debiased'].get(method) for cell in cells]
        comparisons = [c for c in comparisons if c is not None]
        summary[method] = {
            'macro_mrr': float(np.mean([c['mean_mrr'][method] for c in cells])),
            'cells_higher': sum(c['mean_mrr'][method] > c['mean_mrr'][REFERENCE] + 1e-12 for c in cells),
            'wins_raw_p05': sum(c['mean_difference'] > 0 and c['p_value'] < .05 for c in comparisons),
            'losses_raw_p05': sum(c['mean_difference'] < 0 and c['p_value'] < .05 for c in comparisons),
            'wins_study_holm_p05': sum(c['mean_difference'] > 0 and c['p_holm_study'] < .05 for c in comparisons),
        }
    report = {'exploratory': True, 'reference': REFERENCE, 'rrf_k': args.rrf_k, 'lambda_grid': LAMBDAS,
              'lambda_selection': 'maximum validation MRR; ties favor larger lambda; never selected on test',
              'tie_policy': 'midrank RRF; tau-b on aligned scores; undefined tau=0; flat safeguard in guarded methods',
              'macro_note': 'equal weight per cell; repeated users and overlapping conditions are not independent replications',
              'scope_note': 'does not test learned prompt weights, conditional routing, new prompts, or new models',
              'n_boot': args.n_boot, 'sign_flip_permutations': 10000, 'seed': args.seed,
              'summary': summary, 'cells': cells}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'analysis.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (args.output_dir/'per_cell.csv').open('w', newline='', encoding='utf-8') as handle:
        fields = ['model','domain','level','condition','test_complete','selected_lambda','method','mrr','delta','p_raw','p_holm_cell','p_holm_study']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cell in cells:
            for method, mrr in cell['mean_mrr'].items():
                c = cell['comparisons_vs_historical_debiased'].get(method, {})
                writer.writerow({**{f: cell[f] for f in fields[:6]}, 'method': method, 'mrr': mrr,
                                 'delta': mrr-cell['mean_mrr'][REFERENCE], 'p_raw': c.get('p_value'),
                                 'p_holm_cell': c.get('p_holm_cell'), 'p_holm_study': c.get('p_holm_study')})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
