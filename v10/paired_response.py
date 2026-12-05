"""Paired point forecasts for the locked primary and fixed-budget refit phases."""

import hashlib
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .export import export_workbook
from .frozen_response import DATASET_SHAPES, compare


OPPONENTS = ('AEMC-NE', 'AutoRec')
PHASE_TABLES = {'primary': 'final_locked_test_all.csv', 'refit': 'refit/refit_locked_test_all.csv'}
MODE_COLUMNS = {'base': 'raw', 'native': 'native', 'shared': 'corrected'}
METRICS = ('RMSE', 'MAE')
RUN_KEYS = ['split_seed', 'model_seed', 'method']
COHORT_KEYS = ['test_pair_sha256', 'test_labels_sha256']
PAPER = ('https://proceedings.iclr.cc/paper_files/paper/2024/file/'
         '6cd3ac24cdb789beeaa9f7145670fcae-Paper-Conference.pdf')
AUTOREC_PAPER = 'https://users.cecs.anu.edu.au/~u5098633/papers/www15.pdf'
REFERENCES = {
    'ml-100k': [('AEMC-NE', 'aemc-paper', .8767, .0089, PAPER),
                ('AutoRec (AEMC reproduction)', 'aemc-paper', .8818, .0082, PAPER)],
    'ml-1m': [('AEMC-NE', 'aemc-paper', .8248, .0024, PAPER),
              ('AutoRec (AEMC reproduction)', 'aemc-paper', .8291, .0021, PAPER),
              ('I-AutoRec', 'autorec-paper', .831, None, AUTOREC_PAPER),
              ('Deep I-AutoRec', 'autorec-paper', .827, None, AUTOREC_PAPER)],
}


def _archive(folder, stored):
    if pd.isna(stored) or not str(stored).lower().endswith('.npz'):
        raise ValueError(f'Missing forecast archive declaration for {folder}')
    # A complete archived study can be moved to another machine or OS.
    name = str(stored).replace('\\', '/').rsplit('/', 1)[-1]
    path = folder/'predictions'/name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _locked_rows(root, dataset, phase, protocol):
    table = pd.read_csv(root/PHASE_TABLES[phase])
    required = {'dataset', 'selection_basis', 'selection_scope', *RUN_KEYS, *COHORT_KEYS,
                'train_prediction_file', 'val_base_prediction_file',
                'test_base_prediction_file', 'test_prediction_file',
                'val_base_RMSE', 'val_base_MAE', 'test_base_RMSE', 'test_base_MAE', 'test_RMSE', 'test_MAE'}
    if not required.issubset(table) or not table.selection_basis.eq('base_mean').all():
        raise ValueError(f'{phase} is missing separately frozen base forecasts. Start the study with --paired-response.')
    if table.empty or not table.dataset.eq(dataset).all() or table.duplicated(RUN_KEYS).any():
        raise ValueError(f'Invalid {phase} dataset or duplicate/missing locked results')
    methods = sorted(table.method.unique())
    if not {'Method7', *OPPONENTS}.issubset(methods):
        raise ValueError(f'{phase} must include Method7 and both AutoRec and AEMC-NE')
    splits, seeds = sorted(table.split_seed.unique()), sorted(table.model_seed.unique())
    if set(table[RUN_KEYS].itertuples(index=False, name=None)) != set(itertools.product(splits, seeds, methods)):
        raise ValueError(f'Incomplete method, split or model-seed coverage in {phase}')
    recipe = root.parent/'V10_RECIPE.json'
    if recipe.is_file():
        saved = json.loads(recipe.read_text(encoding='utf8'))
        budget = saved.get('effective_budgets', {}).get(dataset, {})
        for actual, setting in [(splits, 'split_seeds'), (seeds, 'model_seeds')]:
            if setting in budget and set(actual) != {int(s) for s in str(budget[setting]).split(',')}:
                raise ValueError(f'{phase} does not cover the frozen {setting} recipe')
        planned_methods = saved.get('settings', {}).get('methods')
        if planned_methods and set(methods) != {m.strip() for m in planned_methods.split(',')}:
            raise ValueError(f'{phase} does not cover the frozen method recipe')
    groups = {}
    for row in table.itertuples(index=False):
        name, split, seed = row.method, row.split_seed, row.model_seed
        folder = root/('final' if phase == 'primary' else 'refit')/name/f'split_{split}'
        if phase == 'refit':
            folder /= f'seed_{seed}'
        manifest = json.loads((folder/f'V8_PROTOCOL_{split}.json').read_text(encoding='utf8'))
        identity = manifest['data_signature']
        signature = row.test_pair_sha256, row.test_labels_sha256
        if (manifest['protocol'] != protocol or manifest['split_seed'] != split or
                (identity['num_users'], identity['num_items']) != DATASET_SHAPES[dataset] or
                (identity['test_pair_sha256'], manifest['test_labels_sha256']) != signature):
            raise ValueError(f'Protocol or TEST provenance mismatch at {folder}')
        files = dict(
            train=_archive(folder, row.train_prediction_file), val=_archive(folder, row.val_base_prediction_file),
            test=_archive(folder, row.test_base_prediction_file), native=_archive(folder, row.test_prediction_file),
            signature=(identity['num_items'], *signature),
            validation_metrics=(row.val_base_RMSE, row.val_base_MAE),
            base_metrics=(row.test_base_RMSE, row.test_base_MAE), native_metrics=(row.test_RMSE, row.test_MAE))
        if manifest.get('independent_mean_response'):
            files['val_signature'] = identity['num_items'], identity['selection_sha256']
            for block in ('fit', 'hold'):
                role = 'response_'+block
                files[role] = _archive(folder, getattr(row, role+'_prediction_file'))
                files[role+'_signature'] = identity['num_items'], identity[f'calibration_{block}_sha256']
        groups.setdefault((split, seed), {})[name] = files
    policies = {'response_fit' in files for methods in groups.values() for files in methods.values()}
    if len(policies) > 1:
        raise ValueError(f'Mixed Validation role policies in {phase}')
    if (table.groupby('split_seed')[COHORT_KEYS].nunique(dropna=False) != 1).any().any():
        raise ValueError(f'Methods or seeds in {phase} have different TEST cohort hashes')
    return table, groups


def _views(comparison):
    views = []
    columns = ['dataset', *RUN_KEYS, 'test_cohort_sha256', 'test_pairs']
    for mode, prefix in MODE_COLUMNS.items():
        measures = [prefix+'_test_'+metric for metric in METRICS]
        view = comparison[columns+measures].dropna(subset=measures).copy()
        view = view.rename(columns=dict(zip(measures, METRICS, strict=True)))
        views.append(view.assign(view=mode))
    return pd.concat(views, ignore_index=True)


def _summarize(values, grouping, measures):
    outer = values.groupby([*grouping, 'split_seed'], as_index=False)[measures].mean()
    summary = outer.groupby(grouping)[measures].agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(column) for column in summary.columns]
    return outer, summary.reset_index()


def _paired(views):
    key = ['split_seed', 'model_seed', 'view', 'test_cohort_sha256']
    target = views[~views.method.isin(OPPONENTS)]
    matches = []
    for opponent in OPPONENTS:
        control = views.loc[views.method.eq(opponent), key+list(METRICS)]
        merged = target.merge(control, on=key, how='left', validate='many_to_one', suffixes=('', '_opponent'))
        if merged.RMSE_opponent.isna().any():
            raise ValueError(f'Missing paired forecasts for {opponent}')
        for metric in METRICS:
            merged['gap_'+metric] = merged[metric]-merged[metric+'_opponent']
        matches.append(merged.assign(opponent=opponent))
    return pd.concat(matches, ignore_index=True)


def _reference_table(dataset, protocol, phase, summary):
    fields = ['reference', 'paper_protocol', 'paper_RMSE', 'paper_SD', 'source']
    reference = pd.DataFrame(REFERENCES[dataset], columns=fields)
    reference['context'] = 'different protocol or training budget'
    if phase == 'primary':
        reference.loc[reference.paper_protocol.eq(protocol), 'context'] = 'matched protocol family, independent splits'
    merged = summary[['method', 'view', 'RMSE_mean', 'RMSE_count']].merge(reference, how='cross')
    merged['RMSE_minus_published'] = merged.RMSE_mean-merged.paper_RMSE
    return merged


def _phase_report(out, dataset, protocol, phase, source, locked, groups, plots):
    tables = out/'tables'
    tables.mkdir(parents=True)
    scores = compare(dataset, groups, out/'fits', strict_base=True, nested=True, paired_intervals=True)
    fit_records = [json.loads(p.read_text(encoding='utf8')) for p in sorted((out/'fits').glob('FROZEN_RESPONSE_FIT_*.json'))]
    views = _views(scores)
    outer, summary = _summarize(views, ['method', 'view'], list(METRICS))
    paired = _paired(views)
    gaps = ['gap_'+m for m in METRICS]
    outer_gaps, summary_gaps = _summarize(paired, ['method', 'opponent', 'view'], gaps)
    for metric in gaps:
        tolerance = 1.e-7
        wins = outer_gaps[metric] < -tolerance
        losses = outer_gaps[metric] > tolerance
        tally = outer_gaps.assign(wins=wins, ties=~(wins | losses), losses=losses)
        tally = tally.groupby(['method', 'opponent', 'view'], as_index=False)[['wins', 'ties', 'losses']].sum()
        summary_gaps = summary_gaps.merge(tally.rename(columns={c: metric+'_'+c for c in ['wins', 'ties', 'losses']}),
                                          validate='one_to_one')
    exposure = pd.read_csv(out/'fits/FROZEN_RESPONSE_EXPOSURE.csv')
    gains = scores[scores.method.ne('Spectral-only')][[
        'dataset', *RUN_KEYS, 'delta_RMSE', 'delta_MAE', 'fit_status', 'base_out_of_range_fraction',
        'clip_only_test_RMSE', 'clip_only_test_MAE', 'shared_minus_clip_RMSE', 'shared_minus_clip_MAE']]
    frames = dict(scoring_modes=views, outer_split_means=outer, method_summary=summary,
                  paired_gaps=paired, paired_outer_splits=outer_gaps, paired_summary=summary_gaps,
                  shared_minus_base=gains, exposure=exposure,
                  paper_reference_context=_reference_table(dataset, protocol, phase, summary))
    for name, frame in frames.items():
        frame.to_csv(tables/(name+'.csv'), index=False)
    conditional_intervals = out/'fits'/'FROZEN_PAIRED_USER_INTERVALS.csv'
    if conditional_intervals.is_file():
        pd.read_csv(conditional_intervals).to_csv(tables/'paired_user_intervals.csv', index=False)
    from . import fit_audit
    from .reporting import _histories, _write, render_training
    jobs = [(method, split, seed, files['train'].parent.parent)
            for (split,seed), methods in groups.items() for method,files in methods.items()]
    history_rows = locked.assign(artifact_root=[str(groups[(r.split_seed,r.model_seed)][r.method]['train'].parent.parent)
                                               for r in locked.itertuples()])
    history, events, auxiliary = _histories(source.parent, False, history_rows)
    _write(history, tables/'epoch_history.csv')
    _write(auxiliary, tables/'auxiliary_phase_history.csv')
    _write(events, tables/'phase_and_execution_diagnostics.csv')
    audit_frames = fit_audit.write(tables, events.to_dict('records'), jobs, shared=fit_records)
    export_workbook(out, pair_data='Original locked NPZ archives and the Validation-derived coefficients in fits/.')
    if plots:
        from .paired_response_figures import render
        smoke = _smoke_study(source)
        render(out, summary, outer_gaps, gains, exposure,
               title=f'{dataset} / {protocol} / {phase}', smoke=smoke)
        render_training(out/'figures', locked, history, auxiliary, smoke=smoke)
        fit_audit.render(out/'figures', audit_frames, smoke=smoke)
    scopes = locked.selection_scope.value_counts().to_dict()
    pane = summary.pivot(index='method', columns='view', values='RMSE_mean')
    lines = ['| Method | Base RMSE | Native RMSE | Shared RMSE |', '|---|---:|---:|---:|']
    for method, values in pane.iterrows():
        columns = [f'{values[mode]:.6f}' if pd.notna(values[mode]) else '—' for mode in MODE_COLUMNS]
        lines.append('| '+' | '.join([str(method), *columns])+' |')
    (out/'README.md').write_text(
        f'# {dataset} · {protocol} · {phase}\n\n'
        'Base means exclude validation-fitted mean adjustments. Native means include each run’s own point response. '
        'Shared fits the same correction family from the base forecasts and Validation of each model. '
        'All models use identical TRAIN, Validation and TEST pairs within each phase.\n\n'
        'Model seeds are averaged within each outer split before summarizing splits. The SD describes split variation. '
        'Negative paired gaps favor the listed method. Published means use independent split realizations. '
        'No significance test is applied to overlapping resplits.\n\n' + '\n'.join(lines)+'\n\n'
        'Shared outputs are point forecasts. Native probability and structural-bound outputs remain in the main publication report.\n',
        encoding='utf8')
    return dict(locked_runs=len(locked), outer_splits=int(locked.split_seed.nunique()),
                model_seeds=sorted(int(seed) for seed in locked.model_seed.unique()),
                methods=sorted(locked.method.unique()), selection_scope=scopes,
                response_validation_scope=fit_records[0]['response_validation_scope'],
                scores_sha256=hashlib.sha256((tables/'scoring_modes.csv').read_bytes()).hexdigest(),
                tables=[dict(path=str(p.relative_to(out)), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in sorted(tables.glob('*.csv'))],
                figures=[str(p.relative_to(out)) for p in sorted((out/'figures').glob('*'))],
                locked_source=str(source), locked_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def _smoke_study(source):
    from .figures import _smoke
    return _smoke(source.parent)


def _check_refit_roles(primary, refit, dataset):
    from .frozen_response import read_role
    users, items = DATASET_SHAPES[dataset]
    for key, methods in refit.items():
        for method, new in methods.items():
            if 'response_fit' not in new:
                continue
            previous = primary[key][method]
            for name in ('val', 'response_fit', 'response_hold'):
                a = read_role(previous[name], users*items, use_prediction=False,
                              expected_role=previous.get(name+'_signature'))
                b = read_role(new[name], users*items, use_prediction=False, expected_role=new.get(name+'_signature'))
                old = set(zip(a['pairs'].tolist(), a['truth'].tolist(), strict=True))
                if not set(zip(b['pairs'].tolist(), b['truth'].tolist(), strict=True)) <= old:
                    raise ValueError(f'Refit switched a pair into another Validation role: {name}')


def report_study(root, dataset, protocol, *, phase='all', plots=True):
    root = Path(root)
    phases = [phase] if phase != 'all' else ['primary', 'refit']
    loaded = {key: _locked_rows(root, dataset, key, protocol) for key in phases}
    if 'refit' in loaded:
        primary, primary_groups = loaded['primary'] if 'primary' in loaded else _locked_rows(root, dataset, 'primary', protocol)
        columns = RUN_KEYS+COHORT_KEYS
        if not primary[columns].sort_values(RUN_KEYS).reset_index(drop=True).equals(
                loaded['refit'][0][columns].sort_values(RUN_KEYS).reset_index(drop=True)):
            raise ValueError('Primary and Refit are not matched on every TEST split, model seed and method')
        _check_refit_roles(primary_groups, loaded['refit'][1], dataset)
    target = root/'paired_response'
    target.mkdir(exist_ok=True)
    from .locking import study_lock
    from .engine import json_write
    with study_lock(target), TemporaryDirectory(dir=target) as staging:
        staged = Path(staging)
        for key, (locked, groups) in loaded.items():
            source = root/PHASE_TABLES[key]
            detail = _phase_report(staged/key, dataset, protocol, key, source, locked, groups, plots)
            output = target/key
            output.mkdir(exist_ok=True)
            for path in sorted((staged/key).rglob('*')):
                if path.is_file():
                    destination = output/path.relative_to(staged/key)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(destination)
            json_write(output/'PAIRED_RESPONSE_MANIFEST.json', dict(
                status='COMPLETE', dataset=dataset, protocol=protocol, phase=key, base_selected_on='Validation',
                shared_fit_on='Validation', shared_neural_updates=0, test_selection=False, plots=plots,
                smoke=_smoke_study(source), **detail))
    return [target/key for key in phases]
