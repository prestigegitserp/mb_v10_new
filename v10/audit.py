"""V8 audit without fixed assumptions about an ablation count."""
from pathlib import Path
import json
import pandas as pd
from .core9.selection import REPLICATE_KEY, select_validation_winners
from .readiness import build_checklist


def audit_selection(root):
    root=Path(root)
    report=build_checklist(root)
    errors=list(report['errors'])
    candidates=root/'search/hyperparameter_validation_all.csv'
    winners=root/'search/validation_winners.csv'
    if not candidates.is_file() or not winners.is_file():
        errors.append('Missing validation search; run scan before auditing a tuned study')
    else:
        try:
            scans, recorded = pd.read_csv(candidates), pd.read_csv(winners)
            path = root/'search'/'V8_SEARCH_PLAN.json'
            plan = json.loads(path.read_text(encoding='utf8')) if path.is_file() else {}
            if 'jobs' in plan:
                counts = {job['tag']: job['candidates'] for job in plan['jobs']}
                if scans.scan_job.value_counts().to_dict() != counts:
                    errors.append('Validation rows do not match the candidate count of each search job')
            splits = set(plan.get('split_seeds', recorded.split_seed))
            seeds = plan.get('model_seeds')
            if set(scans.split_seed) != splits or (seeds is not None and set(scans.model_seed) != set(seeds)):
                errors.append('Validation rows use different split or model seeds from the study')
            seed_count = len(seeds) if seeds is not None else int(recorded.n.max())
            best, _ = select_validation_winners(scans, len(splits), seed_count,
                                                metric=plan.get('selection_metric', 'val_RMSE'))
            fields = list(REPLICATE_KEY) + ['val_mean', 'n']
            paired = recorded[fields].merge(best[fields], on=list(REPLICATE_KEY), how='outer',
                                             validate='one_to_one', indicator=True)
            wrong = ((paired['_merge'] != 'both') | (paired.n_x != paired.n_y)
                     | paired.val_mean_x.isna()
                     | ((paired.val_mean_x-paired.val_mean_y).abs() > 1e-7))
            for (method, seed) in paired.loc[wrong, ['method', 'split_seed']].drop_duplicates().itertuples(index=False):
                errors.append(f'Recorded winner differs from the best VALIDATION candidate: {method}, split {seed}')
        except (ValueError, KeyError) as exc:
            errors.append(f'Invalid validation search evidence: {exc}')
    if not report['complete_primary']:errors.append('Primary TEST is missing or incomplete')
    warnings = ['A passing artifact audit is not a confirmatory statistical or novelty claim']
    if report['missing_final_job_score_archives']:
        warnings.append(f'{report["missing_final_job_score_archives"]} per-job score hashes could not be verified from this bundle')
    if report['refit']['status'] == 'partial':
        warnings.append(f'Refit coverage is partial: {report["refit"]["paired_runs"]}/{report["refit"]["expected_runs"]}')
    if report['refit']['status'] == 'invalid':
        errors.append('Refit contains duplicate or unmatched locked runs')
    result=dict(status='FAIL' if errors else 'PASS',errors=errors,warnings=warnings,
        checks=report)
    (root/'V8_VALIDATION_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
