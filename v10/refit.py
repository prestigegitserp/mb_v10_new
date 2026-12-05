"""Fixed-epoch refitting and paired reporting for complete or interrupted studies."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LARGE_PATIENCE = 1_000_000
RUN_KEY = ['dataset', 'method', 'split_seed', 'model_seed']
POINT_METRICS = ('test_RMSE', 'test_MAE')
PROBABILITY_METRICS = ('test_Probability_NLL', 'test_RankedProbabilityScore', 'test_Brier_multiclass')


def monitor_fraction(dataset, requested=None):
    """Use a larger held-out calibration set when MovieLens validation is small."""
    fraction = (.45 if dataset == 'ml-100k' else .1) if requested is None else float(requested)
    if not 0 < fraction < 1:
        raise ValueError('Refit monitor fraction must be in (0,1)')
    return fraction


def fix_epochs(cfg, method, epochs):
    """Freeze the epoch budget; the runtime retains that final mean checkpoint."""
    if method == 'AEMC-NE' and int(epochs) == 0 and cfg.aemcne.warm_start_epochs:
        cfg.aemcne.max_epochs = 0
        return 0
    e = max(1, int(epochs))
    if method in cfg.v8.models:
        m = cfg.v8.models[method]
        m.encoder_decay_reference_epochs = m.encoder_decay_reference_epochs or m.max_epochs
        m.max_epochs, m.val_patience = e, LARGE_PATIENCE
        m.validate()
    elif method == "Method8":
        cfg.v8.method8 = {**cfg.v8.method8, "max_epochs": e, "eval_every": e, "val_patience": LARGE_PATIENCE}
    elif method.startswith("MBMF-"):
        cfg.core_config.paper.max_epochs = e
        cfg.v8.mbmf_val_patience = LARGE_PATIENCE
    elif method in ("MF", "BiasMF"):
        cfg.biasmf.max_epochs, cfg.biasmf.val_patience = e, LARGE_PATIENCE
    elif method == "AutoRec":
        cfg.autorec.max_epochs, cfg.autorec.val_patience = e, LARGE_PATIENCE
    elif method == "AEMC-NE":
        cfg.aemcne.max_epochs = e
    else:
        raise ValueError(method)
    return e


def run(pub, core, base, root, args):
    from . import engine, search
    from .recovery import input_digest
    from .reporting import _write
    from .selection import prepare_locked_plan
    root = Path(root)
    final_file = root / "final_locked_test_all.csv"
    if not final_file.is_file():
        raise ValueError("Run the primary test stage before refit")
    final = pd.read_csv(final_file)
    final = final[final.method.isin(base.methods)]
    if final.empty or final.duplicated(RUN_KEY).any():
        raise ValueError('Refit requires unique primary locked results for the requested methods')
    transferred = root / "final_transferred_winners.csv"
    winners = pd.read_csv(transferred if transferred.is_file() else root / "search" / "validation_winners.csv")
    winners = winners[winners.method.isin(base.methods)]
    jobs = search.build_jobs(pub, base, engine.numbers(args.k), args.scan_mode)
    plan, _ = prepare_locked_plan(base, root, winners, jobs)   # provenance check only
    fraction = monitor_fraction(base.data.dataset, args.refit_monitor_fraction)
    out = root / "refit"
    out.mkdir(parents=True, exist_ok=True)
    study = dict(protocol=base.v8.protocol, primary_sha256=hashlib.sha256(final_file.read_bytes()).hexdigest(),
                 input_content_sha256=input_digest(base.data), monitor_fraction=fraction,
                 expected_runs=len(final), methods=sorted(final.method.unique()),
                 selection='Primary validation winner and epoch budget',
                 training_data='TRAIN and VALIDATION except a deterministic monitor subset',
                 mean_checkpoint='last epoch of the frozen budget',
                 preserves_primary_validation_roles=base.v8.independent_mean_response,
                 monitor_uses='metrics and the selected model postfit response or probability fitting',
                 test_used_for_selection=False)
    manifest = out / 'REFIT_PROTOCOL.json'
    if manifest.is_file() and json.loads(manifest.read_text()) != study:
        raise ValueError('Refit inputs or monitor policy changed. Use a fresh study folder.')
    if not args.dry_run:
        engine.json_write(manifest, study)
    frames = []
    for _, row in final.sort_values(['split_seed', 'method', 'model_seed']).iterrows():
        method, split, seed = str(row.method), int(row.split_seed), int(row.model_seed)
        tag = str(row.selected_search_job)
        cfg = copy.deepcopy(plan[tag])
        cfg.methods = (method,)
        cfg.core_config.split_seeds, cfg.core_config.model_seeds = (split,), (seed,)
        k = int(row.K) if pd.notna(row.K) else int(base.core_config.latent_dims[0])
        cfg.core_config.latent_dims = (k,)
        if method.startswith("MBMF-"):
            cfg.core_config.paper.init_modes = (str(row.init_mode),)
        epochs = fix_epochs(cfg, method, row.best_epoch if pd.notna(row.best_epoch) else 1)
        cfg.v8.train_transform = dict(kind="refit", monitor_fraction=fraction)
        cfg.validation_only = False
        if args.dry_run:
            print(f"[PLAN REFIT] {method} split={split} seed={seed} epochs={epochs} job={tag}")
            continue
        primary = _cohort(root / 'final' / method / f'split_{split}', split)
        if primary.get('input_content_sha256') != study['input_content_sha256']:
            raise ValueError(f'Raw data differ from primary {method}, split {split}, or primary provenance is missing')
        signature = primary['data_signature']
        cfg.v8.analysis_anchor = dict(data_signature={key: signature[key] for key in (
            'num_users', 'num_items', 'rating_min', 'rating_max', 'rating_step', 'test_pair_sha256')},
            test_labels_sha256=primary['test_labels_sha256'])
        print(f"\n[REFIT TRAIN+VAL] {base.data.dataset} / {method} / split={split} seed={seed}: {epochs} epochs", flush=True)
        folder = out / method / f'split_{split}' / f'seed_{seed}'
        table = engine.run_job(pub, core, cfg, folder, args=args,
                               extra=dict(type="refit", job=tag, epochs=epochs)).copy()
        if len(table) != 1 or int(table.best_epoch.iloc[0]) != epochs:
            raise RuntimeError(f'Refit did not produce the frozen epoch {epochs} at {folder}')
        frames.append(_decorate(table, row, primary, _cohort(folder, split), epochs))
        _write(pd.concat(frames, ignore_index=True, sort=False), out / 'refit_completed_runs.csv')
    if not frames:
        return
    _write(pd.concat(frames, ignore_index=True, sort=False), out / 'refit_locked_test_all.csv')
    rebuild(root, base.v8.protocol, plots=base.auto_generate_plots, reuse=bool(args.resume))


def _cohort(folder, split):
    path = folder / f'V8_PROTOCOL_{split}.json'
    return json.loads(path.read_text(encoding='utf8')) if path.is_file() else {}


def _decorate(table, row, primary, refit, epochs):
    hashes = [record.get('data_signature', {}).get('test_pair_sha256') for record in (primary, refit)]
    labels = [record.get('test_labels_sha256') for record in (primary, refit)]
    if (all(hashes) and hashes[0] != hashes[1]) or (all(labels) and labels[0] != labels[1]):
        raise ValueError('Primary and Refit have different TEST cohorts')
    if primary and refit and primary['train_pairs'] + primary['validation_original'] != refit['train_pairs'] + refit['validation_original']:
        raise ValueError('Primary and Refit have different observed training/tuning populations')
    return table.assign(selected_search_job=row.get('selected_search_job'), refit_epochs=epochs,
                        refit_train_pairs=refit.get('train_pairs'), refit_monitor_pairs=refit.get('validation_original'),
                        primary_test_RMSE=row.test_RMSE, primary_config_key=row.config_key,
                        selection_scope=row.get('selection_scope'), test_pair_sha256=hashes[1], test_labels_sha256=labels[1],
                        test_cohort_verification=('pairs_and_labels' if all(hashes + labels) else
                                                  'pairs_only' if all(hashes) else 'metadata_unavailable'))


def _completed_jobs(root, final):
    """Recover reportable runs if training stopped before a combined table existed."""
    frames = []
    for _, row in final.iterrows():
        split, seed = int(row.split_seed), int(row.model_seed)
        folder = root / 'refit' / row.method / f'split_{split}' / f'seed_{seed}'
        state_file, results_file = folder / 'V8_JOB_STATUS.json', folder / 'locked_test_runs.csv'
        if not state_file.is_file() or not results_file.is_file():
            continue
        state = json.loads(state_file.read_text(encoding='utf8'))
        if not state.get('training_complete', state.get('status') == 'COMPLETED'):
            continue
        digest = state.get('results_sha256')
        if digest and digest != hashlib.sha256(results_file.read_bytes()).hexdigest():
            raise ValueError(f'Refit result checksum mismatch at {folder}')
        epochs = state.get('extra', {}).get('epochs', row.get('best_epoch'))
        primary = _cohort(root / 'final' / row.method / f'split_{split}', split)
        frames.append(_decorate(pd.read_csv(results_file), row, primary, _cohort(folder, split), epochs))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def rebuild(root, protocol, *, plots=True, reuse=False):
    from .engine import json_write
    from .paper_tables import build as build_tables
    from .reporting import _write, generate_report

    root = Path(root)
    out = root / 'refit'
    primary = root / 'final_locked_test_all.csv'
    if not out.is_dir() or not primary.is_file():
        return
    final = pd.read_csv(primary)
    combined = out / 'refit_locked_test_all.csv'
    refit = pd.read_csv(combined) if combined.is_file() else _completed_jobs(root, final)
    if refit.empty:
        return
    metrics = [col for col in (*POINT_METRICS, *PROBABILITY_METRICS) if col in final and col in refit]
    primary_metrics = final[RUN_KEY + metrics].rename(columns={col: 'primary_' + col for col in metrics})
    refit = refit.drop(columns=['primary_' + col for col in metrics], errors='ignore')
    refit = refit.merge(primary_metrics, on=RUN_KEY, how='left', validate='one_to_one', indicator=True)
    if not refit.pop('_merge').eq('both').all():
        raise ValueError('Refit results without a primary method/split/seed match')
    for col in metrics:
        previous = refit['primary_' + col]
        paired = np.isfinite(previous) & np.isfinite(refit[col])
        refit['delta_' + col] = (refit[col] - previous).where(paired)
    refit['artifact_root'] = [str(out / row.method / f'split_{row.split_seed}' / f'seed_{row.model_seed}')
                              for row in refit.itertuples()]
    fields = RUN_KEY + [name for name in ('selected_search_job', 'refit_epochs', 'best_epoch', 'refit_train_pairs',
                                          'refit_monitor_pairs', 'test_cohort_verification') if name in refit]
    pair_rows = refit[fields + [name for col in metrics for name in ('primary_' + col, col, 'delta_' + col)]]
    _write(pair_rows, out / 'REFIT_PAIRED_RUNS.csv')
    rows = []
    for (dataset, method), raw in pair_rows.groupby(['dataset', 'method']):
        primary_count = final.dataset.eq(dataset) & final.method.eq(method)
        item = dict(dataset=dataset, method=method, outer_splits=raw.split_seed.nunique(),
                    paired_runs=len(raw), primary_runs=int(primary_count.sum()))
        for col in metrics:
            columns = ['primary_' + col, col, 'delta_' + col]
            matched = raw.dropna(subset=[columns[2]])
            outer = matched.groupby('split_seed')[columns].mean()
            delta = outer[columns[2]]
            item.update({f'primary_{col}': outer[columns[0]].mean(),
                         f'refit_{col}': outer[col].mean(), f'change_{col}': delta.mean(),
                         f'sd_change_{col}': delta.std(), f'better_splits_{col}': int(delta.lt(0).sum()),
                         f'paired_runs_{col}': len(matched), f'paired_splits_{col}': len(outer)})
        item['change'] = item.get('change_test_RMSE', np.nan)
        if {'refit_epochs', 'best_epoch'} <= set(raw):
            item['last_epoch_used_rate'] = raw.best_epoch.eq(raw.refit_epochs).mean()
        rows.append(item)
    summary = pd.DataFrame(rows)
    _write(summary, out / 'REFIT_VS_PRIMARY.csv')
    scope = 'complete' if len(final) == len(refit) else 'partial'
    status = dict(status=scope, protocol=protocol, primary_runs=len(final), paired_runs=len(refit),
                  verification=refit.get('test_cohort_verification', pd.Series(dtype=str)).value_counts().to_dict(),
                  unit='matched model seeds averaged within each outer split')
    json_write(out / 'REFIT_REPORT_STATUS.json', status)
    table_dir = out / 'publication' / 'tables'
    _write(summary, table_dir / 'refit_vs_primary.csv')
    _write(pair_rows, table_dir / 'refit_paired_runs.csv')
    _write(pd.DataFrame([status]), table_dir / 'refit_coverage.csv')
    paper = build_tables(out, refit, f'{protocol}+refit', coverage=scope)
    _write(paper, table_dir / 'refit_paper_table.csv')
    comparison = out / 'PAPER_REFERENCE_COMPARISON.csv'
    if comparison.is_file():
        _write(pd.read_csv(comparison), table_dir / 'refit_paper_reference.csv')
    generate_report(out, refit, plots=plots, compact=True, reuse=reuse)
    if plots:
        for name, family in [('refit_vs_primary', POINT_METRICS), ('refit_probability', PROBABILITY_METRICS)]:
            available = [col for col in family if col in metrics and summary['change_' + col].notna().any()]
            if available:
                _plot(out, summary, available, scope, name)
    return status


def _plot(out, summary, metrics, scope, name):
    from .figures import _save, _smoke, _style
    columns = ['change_' + col for col in metrics]
    ordered = summary.dropna(subset=columns, how='all').sort_values(columns[0], ascending=False)
    with _style() as plt:
        fig, axes = plt.subplots(1, len(metrics), squeeze=False, sharey=True,
                                 figsize=(3.8 * len(metrics), max(3, .26 * len(ordered) + 1.4)),
                                 constrained_layout=True)
        for axis, col in zip(axes.flat, metrics):
            matched = ordered.dropna(subset=['change_' + col])
            values = matched['change_' + col]
            axis.barh(matched.method, values, color=['#0072B2' if value < 0 else '#D55E00' for value in values])
            axis.axvline(0, color='#64717B', linewidth=.8)
            axis.set_xlabel('Refit − Primary ' + {'test_Probability_NLL': 'NLL',
                'test_RankedProbabilityScore': 'RPS', 'test_Brier_multiclass': 'Brier'}.get(col, col.removeprefix('test_')))
            axis.set_title(f"{int(matched['paired_runs_' + col].sum())} matched runs")
        fig.suptitle(f'Matched TEST change · {scope}')
        _save(fig, out / 'figures', name, _smoke(out))
