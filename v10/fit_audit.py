"""Rebuild the TRAIN and Validation fit records used by each frozen policy."""

import json

import pandas as pd


SCHEMAS = {
    'ridge_coefficients': ['method', 'fit_kind', 'fit_role', 'feature', 'coefficient', 'applied'],
    'ridge_fit_summary': ['method', 'fit_kind', 'fit_role', 'status', 'penalty'],
    'validation_ridge_paths': ['method', 'fit_kind', 'fit_role', 'stage', 'penalty', 'fold', 'adjusted_RMSE'],
    'train_feature_folds': ['method', 'fold', 'feature_fit_pairs', 'hold_pairs', 'feature_fit_sha256', 'held_pairs_sha256'],
    'kernel_training_folds': ['method', 'fold', 'direction', 'ridge', 'fitted_targets'],
    'factor_training_paths': ['method', 'fit_scope', 'fold', 'iteration', 'rank', 'ridge', 'fit_RMSE', 'penalized_objective'],
    'router_strength_path': ['method', 'strength', 'MSE'],
    'native_response_grid': ['method', 'fit_role', 'geometry_scale', 'response_scale', 'val_RMSE'],
    'validation_role_coverage': ['method', 'train_pairs', 'selection', 'calibration_fit', 'calibration_hold'],
}
ACCEPTED = {'TRAIN_FIT', 'VALIDATION_SELECTED', 'HOLD_ACCEPTED'}


def build(events, *, role_records=(), shared=()):
    rows = {name: [] for name in SCHEMAS}

    def ridge(meta, record, kind, role, names=(), *, applied=None):
        status = record.get('status', 'TRAIN_FIT' if kind == 'train_anchor' else 'UNAVAILABLE')
        weights = record.get('coefficients')
        common = dict(**meta, fit_kind=kind, fit_role=role)
        scalars = {k: v for k, v in record.items() if isinstance(v, (int, float, str, bool)) or v is None}
        rows['ridge_fit_summary'].append({**common, **scalars, 'status': status})
        if weights is not None:
            names = record.get('feature_names') or names or [f'column_{j}' for j in range(len(weights))]
            for name, value in zip(names, weights, strict=True):
                rows['ridge_coefficients'].append(dict(**common, feature=name, coefficient=value,
                    applied=status in ACCEPTED if applied is None else applied))
        for field, stage in [('penalty_fold_metrics', 'penalty_crossfit'), ('nested_fold_metrics', 'nested_policy'),
                             ('feature_fold_diagnostics', 'train_anchor_fit')]:
            for values in record.get(field, []):
                rows['validation_ridge_paths'].append(dict(**common, stage=stage, **values))

    for event in events:
        kind = event['phase']
        meta = {k: v for k, v in event.items() if k not in ('phase', 'details_json')}
        value = json.loads(event['details_json'])
        if kind == 'v109_train_fits':
            if value['anchor']:
                ridge(meta, value['anchor'], 'train_anchor', 'TRAIN')
            for fold in value['fold_features']:
                entries = {k: v for k,v in fold.items() if k not in ('kernel_directions','factor_history')}
                rows['train_feature_folds'].append(dict(**meta, **entries))
                for direction in fold.get('kernel_directions', []):
                    rows['kernel_training_folds'].append(dict(**meta, **entries, **direction))
                for step in fold.get('factor_history', []):
                    rows['factor_training_paths'].append(dict(**meta, **entries, fit_scope='TRAIN complement', **step))
            for step in value.get('factor_full_fit', []):
                rows['factor_training_paths'].append(dict(**meta, fit_scope='full TRAIN', **step))
        elif kind == 'v8_routing':
            for candidate in value.get('strength_path', []):
                rows['router_strength_path'].append(dict(**meta, **candidate,
                    selected=candidate['strength']==value['selected_router_strength']))
        elif kind == 'v8_response':
            role = value.get('validation_role', 'checkpoint_validation')
            hold = value.get('hold', {})
            for candidate in value.get('candidates', []):
                selected = (value.get('selected_scale') == candidate['response_scale'] and
                            value.get('selected_geometry_scale') == candidate['geometry_scale'])
                rows['native_response_grid'].append(dict(**meta, fit_role=role, **candidate, selected=selected,
                    active=selected and hold.get('status') != 'HOLD_IDENTITY'))
            if value.get('conditional'):
                conditional = value['conditional']
                ridge(meta, conditional, 'native_ridge', role,
                      applied=conditional.get('status') == 'VALIDATION_SELECTED' and hold.get('status') != 'HOLD_IDENTITY')
            if hold:
                ridge(meta, hold, 'native_gate', 'response_hold')

    for record in shared:
        role = 'response_fit' if record.get('response_validation_scope') == 'independent_fit_hold' else 'checkpoint_validation'
        for method, details in record['models'].items():
            meta = {k: record[k] for k in ('dataset', 'split_seed', 'model_seed')}
            ridge(dict(**meta, method=method), details, 'shared_ridge', role, record.get('feature_names', ()))
    rows['validation_role_coverage'].extend(role_records)
    return {name: pd.DataFrame(records) if records else pd.DataFrame(columns=SCHEMAS[name])
            for name, records in rows.items()}


def roles_from_jobs(jobs):
    records = []
    for method, split, seed, folder in jobs:
        manifest = folder/f'V8_PROTOCOL_{split}.json'
        if not manifest.is_file():
            continue
        data = json.loads(manifest.read_text(encoding='utf8'))
        fields = ('protocol', 'train_pairs', 'validation_original', 'selection', 'calibration_fit', 'calibration_hold',
                  'role_sha256', 'independent_mean_response', 'refit_roles_inherited')
        digests = {k: v for k,v in data.get('data_signature', {}).items()
                   if k in ('train_sha256', 'selection_sha256', 'calibration_fit_sha256', 'calibration_hold_sha256')}
        records.append(dict(method=method, split_seed=split, model_seed=seed, **digests,
                            **{k: data[k] for k in fields if k in data}))
    return records


def write(tables, events, jobs, *, shared=()):
    from .reporting import _write
    frames = build(events, role_records=roles_from_jobs(jobs), shared=shared)
    for name, frame in frames.items():
        _write(frame, tables/(name+'.csv'))
    return frames


def render(folder, frames, *, smoke=False):
    import numpy as np
    from .figures import _save, _style
    coefficients = frames['ridge_coefficients']
    paths = frames['validation_ridge_paths']
    summary = frames['ridge_fit_summary']
    coverage = frames['validation_role_coverage']
    native = frames['native_response_grid']
    kernels = frames['kernel_training_folds']
    factors = frames['factor_training_paths']
    router = frames['router_strength_path']
    with _style() as plt:
        if not coefficients.empty:
            fig, axes = plt.subplots(1, coefficients.fit_kind.nunique(), squeeze=False,
                                     figsize=(4.4*coefficients.fit_kind.nunique(), 7), constrained_layout=True)
            for ax, (kind, frame) in zip(axes.flat, coefficients.groupby('fit_kind'), strict=True):
                matrix = frame.pivot_table(index='feature', columns='method', values='coefficient')
                scale = max(float(np.nanmax(abs(matrix.to_numpy()))), 1.e-7)
                image = ax.imshow(matrix.to_numpy(), cmap='RdBu_r', vmin=-scale, vmax=scale, aspect='auto')
                ax.set_yticks(range(len(matrix)), matrix.index, fontsize=7)
                ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha='right', fontsize=8)
                ax.set_title(kind.replace('_', ' ').capitalize())
                fig.colorbar(image, ax=ax, shrink=.65)
            fig.suptitle('Ridge coefficients · recorded fits')
            _save(fig, folder, 'ridge_coefficients', smoke)
        if not summary.empty:
            names = summary.method + ' · ' + summary.fit_kind.str.replace('_', ' ')
            counts = pd.crosstab(names, summary.status)
            fig, ax = plt.subplots(figsize=(7.1, max(3.2, .30*len(counts)+1.4)), constrained_layout=True)
            counts.plot.barh(stacked=True, ax=ax, width=.68)
            ax.set(xlabel='Recorded fits', ylabel='', title='Training and Validation fit decisions')
            ax.legend(fontsize=7, ncol=2, loc='best', title=None)
            _save(fig, folder, 'ridge_fit_decisions', smoke)
        penalties = paths[paths.stage.eq('penalty_crossfit')]
        if not penalties.empty:
            fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
            for (method, kind), frame in penalties.groupby(['method', 'fit_kind']):
                score = frame.groupby('penalty').adjusted_RMSE.mean()
                ax.semilogx(score.index, score, marker='o', label=f'{method} · {kind}')
            ax.set(xlabel='Ridge penalty', ylabel='Mean fold RMSE on response fitting data')
            ax.legend(fontsize=7, ncol=2)
            _save(fig, folder, 'ridge_penalty_path', smoke)
        train = paths[paths.stage.eq('train_anchor_fit')]
        if not train.empty:
            fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
            means = train.groupby('fold')[['raw_RMSE', 'adjusted_RMSE']].mean()
            ax.plot(means.index+1, means.raw_RMSE, 'o-', label='Spectral start')
            ax.plot(means.index+1, means.adjusted_RMSE, 's-', label='Fitted TRAIN ridge')
            ax.set(xlabel='Feature fold', ylabel='TRAIN fit RMSE')
            ax.legend(fontsize=8)
            _save(fig, folder, 'train_anchor_fit', smoke)
        if {'hold_raw_RMSE', 'hold_candidate_RMSE'} <= set(summary):
            passed = summary.dropna(subset=['hold_raw_RMSE', 'hold_candidate_RMSE']).copy()
            if not passed.empty:
                passed['delta'] = passed.hold_candidate_RMSE-passed.hold_raw_RMSE
                names = passed.method+' · '+passed.fit_kind
                fig, ax = plt.subplots(figsize=(7, max(3, .32*names.nunique()+1.4)), constrained_layout=True)
                for j, (name, frame) in enumerate(passed.groupby(names)):
                    colors = np.where(frame.status.eq('HOLD_ACCEPTED'), '#077e77', '#a96239')
                    ax.scatter(frame.delta, np.full(len(frame), j), c=colors, label=name)
                ax.set_yticks(range(names.nunique()), sorted(names.unique()))
                ax.axvline(0, color='.45', lw=.8)
                ax.set_xlabel('Candidate − Base RMSE on untouched response hold')
                _save(fig, folder, 'validation_hold_checks', smoke)
        if not native.empty:
            fig, ax = plt.subplots(figsize=(6.3, 3.5), constrained_layout=True)
            for method, frame in native.groupby('method'):
                minimum = frame.groupby('response_scale').val_RMSE.mean()
                ax.plot(minimum.index, minimum, 'o-', label=method)
            ax.set(xlabel='Native response scale', ylabel='Mean Validation RMSE across recorded grid points')
            ax.legend(fontsize=8, ncol=2)
            _save(fig, folder, 'native_response_grid', smoke)
        if not kernels.empty:
            counts = kernels.groupby('direction')[['exact_targets', 'approximated_targets']].mean()
            fig, ax = plt.subplots(figsize=(6.3, 3.1), constrained_layout=True)
            ax.barh(counts.index, counts.exact_targets, label='Exact ridge')
            ax.barh(counts.index, counts.approximated_targets, left=counts.exact_targets, label='Nyström ridge')
            ax.set_xlabel('Mean fitted targets per TRAIN feature fold')
            ax.legend(fontsize=8)
            _save(fig, folder, 'kernel_history_fits', smoke)
        if not factors.empty:
            fig, ax = plt.subplots(figsize=(6.3, 3.4), constrained_layout=True)
            for name, frame in factors.groupby('fit_scope'):
                line = frame.groupby('iteration').penalized_objective.mean()
                ax.plot(line.index, line, 'o-', label=name)
            ax.set(xlabel='Alternating ridge iteration', ylabel='Mean penalized TRAIN objective')
            ax.legend(fontsize=8)
            _save(fig, folder, 'factor_history_convergence', smoke)
        if not router.empty:
            fig, ax = plt.subplots(figsize=(6.3, 3.4), constrained_layout=True)
            line = router.groupby('strength').MSE.mean()
            ax.plot(line.index, line, 'o-')
            accepted = router[router.selected]
            ax.scatter(accepted.strength, accepted.MSE, c='#077e77', s=24, label='Selected strength')
            ax.set(xlabel='Weight of conditional covariance gate', ylabel='TRAIN OOF hold MSE')
            ax.legend(fontsize=8)
            _save(fig, folder, 'router_strength_selection', smoke)
        if not coverage.empty and {'selection', 'calibration_fit', 'calibration_hold'} <= set(coverage):
            means = coverage[['selection', 'calibration_fit', 'calibration_hold']].mean()
            fig, ax = plt.subplots(figsize=(5.4, 3.2), constrained_layout=True)
            ax.barh(['Checkpoint selection', 'Response fit', 'Response hold'], means, color='#316c82')
            ax.set_xlabel('Mean Validation ratings per run')
            _save(fig, folder, 'validation_role_sizes', smoke)
