"""Count the v10 training jobs of each stage and project wall time (planning aid only).

Timing reference: configs/reference_timings_rtx5090.csv, measured from the V8
'tuned light' runs on an RTX 5090 (Methods: 120 epochs x 2 steps; baselines capped
at 200 epochs). Methods 1-7 are scaled by (max_epochs*steps)/(120*2) (an upper bound,
early stopping usually ends sooner); uncapped baselines get a x2 allowance. A fixed
per-candidate overhead (data, evaluation, reports) is added. Supply your own
--calibration CSV (columns method, train_wall_sec) for a different machine.

    python estimate_v10.py --profile paper --protocol aemc-paper --dataset ml-1m --include-refit
"""
import argparse
from pathlib import Path
import pandas as pd
from paper_v10 import budget_for

ROOT = Path(__file__).resolve().parent
METHODS = ('MF', 'BiasMF', 'MBMF-F', 'MBMF-C', 'MBMF-N', 'AutoRec', 'AEMC-NE') + tuple(f'Method{i}' for i in range(1, 9))
PROPOSED = tuple(f'Method{i}' for i in range(1, 8))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--profile', choices=('light', 'paper'), default='light')
    p.add_argument('--dataset', choices=('synthetic', 'ml-100k', 'ml-1m', 'ml-10m', 'jester', 'bookcrossing'), default='ml-1m')
    p.add_argument('--protocol', choices=('common', 'aemc-paper', 'autorec-paper', 'aemc-mcar', 'aemc-mnar'), default='common')
    p.add_argument('--split-seeds')
    p.add_argument('--model-seeds')
    p.add_argument('--search-all-splits', action='store_true')
    p.add_argument('--include-refit', action='store_true')
    p.add_argument('--calibration', type=Path, help='CSV with method,train_wall_sec measured on your machine')
    p.add_argument('--overhead-sec', type=float, default=20., help='per-candidate data/eval/report overhead')
    p.add_argument('--methods', help='subset')
    a = p.parse_args(argv)
    b = budget_for(a.profile, a.dataset, a.protocol)
    if a.split_seeds is not None:
        b['split_seeds'] = a.split_seeds
    if a.model_seeds is not None:
        b['model_seeds'] = a.model_seeds
    table = pd.read_csv(a.calibration or ROOT / 'configs/reference_timings_rtx5090.csv')
    if 'dataset' in table and not a.calibration:
        ref = table[table.dataset == a.dataset]
        scale_note = ''
        if ref.empty:  # unseen dataset: borrow ML-1M and flag it
            ref = table[table.dataset == ('bookcrossing' if a.dataset == 'ml-10m' else 'ml-1m')]
            scale_note = 'reference dataset substituted (no measured run for this dataset)'
        table = ref
    else:
        scale_note = 'user calibration'
    median = table.groupby('method').train_wall_sec.median().to_dict()
    methods = tuple(m.strip() for m in a.methods.split(',')) if a.methods else METHODS
    factor = (int(b['max_epochs']) * int(b['steps_per_epoch'])) / (120 * 2)

    def seconds(method, n=1):
        t = median.get(method, 30.)
        t = t * factor if method in PROPOSED else t * (2 if method != 'Method8' else factor)
        return n * (t + a.overhead_sec)

    splits = len(str(b['split_seeds']).split(','))
    seeds = len(str(b['model_seeds']).split(','))
    scan_splits = splits if a.search_all_splits else min(splits, int(b['search_split_count']))
    scan_seeds = seeds if a.search_all_splits else 1
    jobs = int(b['search_jobs_per_method'])
    grid = len(str(b['loss_grid']).split(',')) + (2 if float(b['loss_refine_step']) > 0 else 0)
    ks = len(str(b['kstudy_k']).split(','))
    keep = len(str(b['keep_rates']).split(','))
    rows = []

    def add(stage, method, n):
        rows.append(dict(stage=stage, method=method, trainings=n, hours=seconds(method, n) / 3600))

    for m in methods:
        mbmf = 3 if m.startswith('MBMF-') else 1           # three angle initialisations in the scan
        candidates = min(jobs, 4 if m.startswith('MBMF-') else 7 if m == 'Method8' else jobs)
        add(f'scan ({scan_splits} splits x {scan_seeds} seeds)', m, candidates * mbmf * scan_splits * scan_seeds)
        add(f'test ({splits} splits x {seeds} seeds)', m, splits * seeds)
        if a.include_refit:
            add(f'refit ({splits} splits x {seeds} seeds)', m, splits * seeds)
        if m in PROPOSED:
            add('lossweights (grid + 2 locked)', m, (grid + 2) * scan_splits * scan_seeds)
            add('ablation (core)', m, 6 * scan_splits * scan_seeds)
        if m not in ('AutoRec', 'AEMC-NE'):
            add(f'kstudy ({ks} K)', m, ks * scan_splits * scan_seeds)
        add(f'sparsity ({keep} rates)', m, keep * scan_splits * scan_seeds)
    frame = pd.DataFrame(rows)
    summary = frame.groupby('stage', sort=False)[['trainings', 'hours']].sum().reset_index()
    total = summary.hours.sum()
    print(f'profile={a.profile} protocol={a.protocol} dataset={a.dataset} | budget: {b}')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    print(f'\nTOTAL ~ {total:.1f} h (planning range {0.5 * total:.1f}-{1.6 * total:.1f} h). {scale_note}')
    print('Approximate training counts. Use paper_v10.py --stage plan for the deduplicated scan. '
          'After a light run, pass --calibration <light run>/<dataset>/final_locked_test_all.csv.')
    return dict(summary=summary.to_dict(orient='records'), total_hours=total)


if __name__ == '__main__':
    main()
