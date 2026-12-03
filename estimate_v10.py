"""Count the v10 training jobs of each stage and project wall time (planning aid only).

Timing reference: configs/reference_timings_rtx5090.csv, measured from the V8
'tuned light' runs on an RTX 5090 (Methods: 120 epochs x 2 steps; baselines capped
at 200 epochs). Methods 1-7 are scaled by (max_epochs*steps)/(120*2) (an upper bound,
early stopping usually ends sooner); uncapped baselines get a x2 allowance. A fixed
per-candidate overhead (data, evaluation, reports) is added. Supply your own
--calibration CSV (columns method, train_wall_sec) for a different machine.

    python estimate_v10.py --profile paper --dataset ml-1m
"""
import argparse
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ('MF', 'BiasMF', 'MBMF-F', 'MBMF-C', 'MBMF-N', 'AutoRec', 'AEMC-NE') + tuple(f'Method{i}' for i in range(1, 9))
PROPOSED = tuple(f'Method{i}' for i in range(1, 8))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--profile', choices=('light', 'paper'), default='light')
    p.add_argument('--dataset', choices=('synthetic', 'ml-100k', 'ml-1m', 'ml-10m', 'jester', 'bookcrossing'), default='ml-1m')
    p.add_argument('--calibration', type=Path, help='CSV with method,train_wall_sec measured on your machine')
    p.add_argument('--overhead-sec', type=float, default=20., help='per-candidate data/eval/report overhead')
    p.add_argument('--methods', help='subset')
    a = p.parse_args(argv)
    budgets = json.loads((ROOT / 'configs/budgets.json').read_text())[a.profile]
    b = {**budgets['default'], **budgets.get(a.dataset, {})}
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
    jobs = int(b['search_jobs_per_method'])
    grid = len(str(b['loss_grid']).split(',')) + (2 if float(b['loss_refine_step']) > 0 else 0)
    ks = len(str(b['kstudy_k']).split(','))
    keep = len(str(b['keep_rates']).split(','))
    rows = []

    def add(stage, method, n):
        rows.append(dict(stage=stage, method=method, trainings=n, hours=seconds(method, n) / 3600))

    for m in methods:
        mbmf = 3 if m.startswith('MBMF-') else 1           # three angle initialisations in the scan
        add('scan (1 split, 1 seed)', m, min(jobs, 4 if m.startswith('MBMF-') else 5 if m == 'Method8' else jobs) * mbmf)
        add(f'test ({splits} splits x {seeds} seeds)', m, splits * seeds)
        if m in PROPOSED:
            add('lossweights (grid + 2 locked)', m, grid + 2)
            add('ablation (core)', m, 6)
        if m not in ('AutoRec', 'AEMC-NE'):
            add(f'kstudy ({ks} K)', m, ks)
        add(f'sparsity ({keep} rates)', m, keep)
    frame = pd.DataFrame(rows)
    summary = frame.groupby('stage', sort=False)[['trainings', 'hours']].sum().reset_index()
    total = summary.hours.sum()
    print(f'profile={a.profile} dataset={a.dataset} | budget: {b}')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    print(f'\nTOTAL ~ {total:.1f} h (planning range {0.5 * total:.1f}-{1.6 * total:.1f} h). {scale_note}')
    print('Projection only: early stopping, GPU load and disk speed change the real time. '
          'After a light run, pass --calibration <light run>/<dataset>/final_locked_test_all.csv.')
    return dict(summary=summary.to_dict(orient='records'), total_hours=total)


if __name__ == '__main__':
    main()
