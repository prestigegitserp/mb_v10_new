"""MBMF v10 launcher: TRAIN/VAL search -> frozen TEST -> manuscript analyses.

Profiles (configs/budgets.json):
  light  quick but complete success check (1 split, 1 seed, short budgets)
  paper  research budget; AEMC-paper uses the archived 20-split design on ML-100K/1M
Protocols:
  common         per-user random 80/10/10, identical data for every model (main table)
  aemc-paper     global random 85.5/4.5/10 (AEMC-NE ICLR'24 protocol)
  autorec-paper  global random 81/9/10    (AutoRec WWW'15 protocol)
  aemc-mcar      AEMC-NE App. F: each rating missing (TEST) with p=0.10; 5% of observed = VAL
  aemc-mnar      AEMC-NE App. F: rating r missing with p(r)=sigmoid(r)-0.15 (high ratings
                 missing more often); 5% of observed = VAL. MovieLens scales only.

The first command of a study saves V10_RECIPE.json in --output. Later stages only
need --stage and --output; omitted settings are restored from the recipe and a
changed scientific setting is rejected (choose a new --output instead).
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DATASETS = ('synthetic', 'ml-100k', 'ml-1m', 'ml-10m', 'jester', 'bookcrossing')
STAGES = ('plan', 'smoke', 'scan', 'test', 'develop', 'optimize', 'refit', 'report-refit', 'response-report', 'lossweights', 'ablation', 'kstudy', 'sparsity',
          'calibration', 'density', 'report', 'status', 'audit', 'all',
          # optional, not part of `all`
          'lossstudy', 'ablation-fixed', 'convergence', 'temporal', 'curves')
# Stages that use only the screening split (and first model seed) of the study.
SEARCH_SCOPE = {'plan', 'scan', 'optimize', 'lossweights', 'lossstudy', 'ablation', 'ablation-fixed', 'kstudy', 'sparsity',
                'calibration', 'convergence'}
ALL_SEQUENCE = ['scan', 'test', 'lossweights', 'ablation', 'kstudy', 'sparsity', 'calibration', 'report', 'audit']
BUDGET_KEYS = ('split_seeds', 'model_seeds', 'k', 'search_jobs_per_method', 'max_epochs', 'steps_per_epoch',
               'kstudy_k', 'keep_rates', 'loss_grid', 'loss_refine_step', 'ablation_set', 'search_split_count')
DEFAULTS = dict(profile='light', protocol='common', datasets='ml-100k', data_root='./datasets', device='auto',
                threads=4, storage='auto', host_budget_mb=512, ssd_budget_gb=64., cache_dir='./v10_cache',
                no_plots=False, epoch_train_rmse='test-only', deterministic=False, include_temporal=False,
                search_all_splits=False, include_refit=False, refit_monitor_fraction=None,
                baseline_paper_replay=False, paired_response=False)
FLEXIBLE = {'stage', 'dry_run', 'resume', 'loss_methods', 'no_plots', 'threads', 'storage', 'host_budget_mb',
            'ssd_budget_gb', 'cache_dir', 'device', 'epoch_train_rmse', 'output', 'include_temporal',
            'include_refit'}


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', choices=STAGES, default='plan', help='what to run (see docs/ARGUMENTS_FA.md)')
    p.add_argument('--output', type=Path, required=True, help='study folder; holds V10_RECIPE.json')
    p.add_argument('--profile', choices=('light', 'paper'), help='budget profile from configs/budgets.json')
    p.add_argument('--protocol', choices=('common', 'aemc-paper', 'autorec-paper', 'aemc-mcar', 'aemc-mnar'),
                   help='data protocol')
    p.add_argument('--datasets', help="comma list or 'all'")
    p.add_argument('--data-root')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'cuda:0'))
    p.add_argument('--split-seeds', help='outer random splits (final TEST is run on all of them)')
    p.add_argument('--model-seeds', help='model initialisations per split in the final TEST')
    p.add_argument('--k', help='latent dimension(s) of the factor models in scan/final')
    p.add_argument('--methods', help='subset, e.g. Method7,AutoRec,AEMC-NE,BiasMF')
    p.add_argument('--search-jobs-per-method', type=int, help='validation search budget per method')
    p.add_argument('--baseline-paper-replay', action='store_true', default=None,
                   help='AutoRec/AEMC-NE published penalty grids on each paper-protocol split')
    p.add_argument('--max-epochs', type=int, help='epoch cap of Methods 1-8 (baselines keep their own caps)')
    p.add_argument('--steps-per-epoch', type=int, help='masked optimizer steps per epoch of Methods 1-7')
    p.add_argument('--baseline-max-epochs', type=int, help='optional cap for MF/BiasMF/MBMF/AutoRec/AEMC-NE (default: none)')
    p.add_argument('--kstudy-k', help='K values of the fixed-K sensitivity study')
    p.add_argument('--keep-rates', help='TRAIN keep rates of the sparsity study')
    p.add_argument('--loss-grid', help='beta values of the alpha/beta loss-weight study (alpha=1-beta)')
    p.add_argument('--loss-refine-step', type=float, help='refinement step around the best beta (0=off)')
    p.add_argument('--loss-methods', help='lossweights/lossstudy: subset of Method1..Method7')
    p.add_argument('--ablation-set', choices=('core', 'full'), help='core = one cut per mechanism')
    p.add_argument('--blend-methods', help='optional labelled 2-model ensemble control, e.g. AutoRec,Method7 '
                   '(weight chosen on VALIDATION only; reported separately)')
    p.add_argument('--optimize-level', choices=('light', 'full'),
                   help="optimize stage grid size (default: light for --profile light, full for paper)")
    p.add_argument('--optimized-configs', type=Path,
                   help='OPTIMIZED_CONFIGS.json from an optimize run; added as scan candidates (VALIDATION decides)')
    p.add_argument('--include-refit', action='store_true', default=None,
                   help="in 'all'/'develop'/'smoke': also run the separate fixed-epoch Refit phase")
    p.add_argument('--paired-response', action='store_true', default=None,
                   help='On ML-100K/1M, use disjoint selection, response fit and response hold for paired TEST')
    p.add_argument('--refit-monitor-fraction', type=float,
                   help='refit: share of VALIDATION held out (default 0.45 for ML-100K, 0.10 elsewhere)')
    p.add_argument('--search-all-splits', action='store_true', default=None,
                   help='strict per-split selection (search on every outer split; slower)')
    p.add_argument('--threads', type=int); p.add_argument('--host-budget-mb', type=int)
    p.add_argument('--ssd-budget-gb', type=float); p.add_argument('--cache-dir')
    p.add_argument('--storage', choices=('auto', 'resident', 'host', 'ssd'))
    for name in ('deterministic', 'no-plots', 'include-temporal'):
        p.add_argument('--' + name, action='store_true', default=None)
    p.add_argument('--plots', dest='no_plots', action='store_false', default=None, help='re-enable figures')
    p.add_argument('--epoch-train-rmse', action=argparse.BooleanOptionalAction, default=None,
                   help='also log TRAIN RMSE at every validation tick (slower)')
    p.add_argument('--dry-run', action='store_true', help='print the commands only')
    p.add_argument('--resume', action='store_true', help='accepted; every training stage resumes safely')
    return p


def budgets():
    return json.loads((ROOT / 'configs' / 'budgets.json').read_text(encoding='utf8'))


def budget_for(profile, dataset, protocol='common'):
    definitions = budgets()
    table = definitions[profile]
    budget = {**table['default'], **table.get(dataset, {})}
    protocol_settings = definitions['protocols'].get(protocol, {})
    if profile == 'paper' and dataset in protocol_settings.get('paper_datasets', ()):
        budget.update(split_seeds=protocol_settings['recommended_split_seeds'],
                      model_seeds=protocol_settings['paper_model_seeds'])
    return budget


def command_text(command):
    if sys.platform == 'win32':
        return '& ' + ' '.join("'" + str(arg).replace("'", "''") + "'" for arg in command)
    return shlex.join(command)


def resolve_recipe(a):
    given = vars(a).copy()
    root = a.output.resolve()
    for key in ('data_root', 'optimized_configs'):
        if given.get(key) is not None:
            given[key] = str(Path(given[key]).resolve())
    path = root / 'V10_RECIPE.json'
    document = json.loads(path.read_text(encoding='utf8')) if path.is_file() else {}
    saved = document.get('settings', {})
    for key, value in given.items():
        if key == 'optimized_configs' and saved.get(key) is None and not any(root.glob('*/search/V8_SEARCH_PLAN.json')):
            continue
        if key not in FLEXIBLE and value is not None and key in saved and value != saved[key]:
            raise ValueError(f'Existing study has {key}={saved[key]!r}; choose a fresh --output for {value!r}')
    values = {**saved, **{k: v for k, v in given.items() if v is not None}}
    for key, value in given.items():
        values.setdefault(key, value)
    for key, value in DEFAULTS.items():
        if values.get(key) is None:
            values[key] = value
    if values['baseline_paper_replay']:
        if values['paired_response']:
            raise ValueError('Paper baseline replay and paired response use separate studies')
        protocol = values['protocol']
        if protocol not in ('aemc-paper', 'autorec-paper'):
            raise ValueError('Paper baseline replay requires --protocol aemc-paper or autorec-paper')
        if not values.get('methods'):
            values['methods'] = 'AEMC-NE,AutoRec' if protocol == 'aemc-paper' else 'AutoRec'
        values['search_all_splits'] = True
        if values.get('split_seeds') is None:
            values['split_seeds'] = budgets()['protocols'][protocol]['recommended_split_seeds']
        if values.get('model_seeds') is None:
            values['model_seeds'] = '11'
    if saved and a.stage == 'smoke' and not saved.get('quick', False):
        raise ValueError('Smoke and research runs require separate --output folders')
    values['quick'] = a.stage == 'smoke' or bool(saved.get('quick', False))
    if values['quick'] and values['profile'] == 'paper':
        raise ValueError('Smoke cannot use the paper profile')
    if values['threads'] < 1 or values['host_budget_mb'] < 0 or values['ssd_budget_gb'] <= 0:
        raise ValueError('Invalid resource budget')
    fraction = values['refit_monitor_fraction']
    if fraction is not None and not 0 < fraction < 1:
        raise ValueError('Refit monitor fraction must be in (0,1)')
    for key in ('max_epochs', 'baseline_max_epochs', 'steps_per_epoch'):
        if values.get(key) is not None and values[key] < 1:
            raise ValueError(key + ' must be positive')
    values['data_root'] = str(Path(values['data_root']).resolve())
    values['cache_dir'] = str(Path(values['cache_dir']).resolve())
    values['output'] = root
    values['frozen_budgets'] = document.get('effective_budgets', {})
    return argparse.Namespace(**values), path


def effective(a, dataset):
    """Use the recorded research budget when continuing a saved study."""
    from v10.refit import monitor_fraction
    frozen = getattr(a, 'frozen_budgets', {})
    if dataset in frozen:
        out = frozen[dataset].copy()
        out.setdefault('refit_monitor_fraction', monitor_fraction(dataset, a.refit_monitor_fraction))
        return out
    out = budget_for(a.profile, dataset, a.protocol)
    out['refit_monitor_fraction'] = monitor_fraction(dataset, a.refit_monitor_fraction)
    for key in BUDGET_KEYS:
        if getattr(a, key, None) is not None:
            out[key] = getattr(a, key)
    if a.quick:
        out.update(split_seeds=str(out['split_seeds']).split(',')[0], model_seeds=str(out['model_seeds']).split(',')[0],
                   k=str(out['k']).split(',')[0], search_jobs_per_method=1, kstudy_k=str(out['k']).split(',')[0],
                   keep_rates='0.5', loss_grid='0,0.5', loss_refine_step=0.0)
    return out


def build_commands(a):
    datasets = DATASETS if a.datasets == 'all' else tuple(a.datasets.split(','))
    if not datasets or set(datasets) - set(DATASETS):
        raise ValueError('Unknown datasets')
    if a.stage == 'response-report':
        datasets = tuple(dataset for dataset in datasets if dataset in ('ml-100k', 'ml-1m'))
        if not datasets:
            raise ValueError('Paired response reports require ml-100k or ml-1m')
    commands = []
    if a.paired_response and a.methods and not {'Method7', 'AEMC-NE', 'AutoRec'}.issubset(
            {name.strip() for name in a.methods.split(',')}):
        raise ValueError('--paired-response requires Method7, AEMC-NE and AutoRec')
    for dataset in datasets:
        b = effective(a, dataset)
        splits = [s.strip() for s in str(b['split_seeds']).split(',') if s.strip()]
        seeds = [s.strip() for s in str(b['model_seeds']).split(',') if s.strip()]
        count = len(splits) if a.search_all_splits else max(1, int(b['search_split_count']))
        search_splits = ','.join(splits[:count])
        search_seeds = ','.join(seeds) if a.search_all_splits else seeds[0]
        config = ROOT / 'configs' / a.profile / (dataset + '.json')
        common = ['--datasets', dataset, '--data-root', a.data_root, '--output', str(a.output),
                  '--scan-mode', 'hybrid', '--v8-config', str(config),
                  '--v8-protocol', a.protocol, '--v8-device', a.device, '--v8-threads', str(a.threads),
                  '--v8-storage', a.storage, '--v8-host-budget-mb', str(a.host_budget_mb),
                  '--v8-ssd-budget-gb', str(a.ssd_budget_gb), '--v8-cache-dir', a.cache_dir,
                  '--v8-retain-candidates', 'metrics', '--v8-ablation-set', str(b['ablation_set'])]
        if a.baseline_paper_replay:
            common += ['--v8-paper-replay']
        supports_response = dataset in ('ml-100k', 'ml-1m')
        if a.paired_response and supports_response:
            common += ['--v8-base-mean-selection', '--v8-independent-mean-response']
        if a.methods:
            common += ['--methods', a.methods]
        if getattr(a, 'optimized_configs', None):
            common += ['--v8-optimized', str(Path(a.optimized_configs).resolve())]
        if getattr(a, 'blend_methods', None):
            common += ['--include-blend', '--blend-methods', a.blend_methods]
        if a.deterministic:
            common += ['--v8-deterministic']
        if a.no_plots:
            common += ['--v8-no-plots']
        if a.quick:
            common += ['--quick']
        common += ['--v8-search-jobs-per-method', str(b['search_jobs_per_method'])]
        for key in ('max_epochs', 'steps_per_epoch'):
            if b.get(key) is not None and not a.quick:
                common += ['--v8-' + key.replace('_', '-'), str(b[key])]
        if a.baseline_max_epochs is not None:
            common += ['--v8-baseline-max-epochs', str(a.baseline_max_epochs)]
        if a.loss_methods:
            common += ['--loss-methods', a.loss_methods]
        if a.stage == 'all':
            requested = ['scan', 'test', 'report', 'audit'] if a.baseline_paper_replay else list(ALL_SEQUENCE)
        elif a.stage in ('develop', 'smoke'):
            requested = ['scan', 'test']
        else:
            requested = [a.stage]
        if a.include_refit and a.stage in ('all', 'develop', 'smoke'):
            requested.insert(requested.index('test') + 1, 'refit')
        if a.stage == 'all' and dataset == 'synthetic':
            requested.insert(-2, 'density')
        if a.stage == 'all' and a.include_temporal and dataset.startswith('ml-'):
            requested.insert(-2, 'temporal')
        if a.paired_response and supports_response and any(stage in requested for stage in ('test', 'refit', 'report-refit')):
            anchor = 'refit' if 'refit' in requested else 'report-refit' if 'report-refit' in requested else 'test'
            requested.insert(requested.index(anchor)+1, 'response-report')
        for stage in requested:
            if stage == 'response-report':
                dataset_root = a.output/dataset
                includes_refit = ('refit' in requested or 'report-refit' in requested or
                                  (a.stage == 'response-report' and a.include_refit) or
                                  (dataset_root/'refit/refit_locked_test_all.csv').is_file())
                response_command = [sys.executable, str(ROOT/'compare_frozen_response.py'), '--study', str(dataset_root),
                                    '--dataset', dataset, '--protocol', a.protocol, '--threads', str(a.threads),
                                    '--phase', 'all' if includes_refit else 'primary']
                if a.no_plots:
                    response_command += ['--no-plots']
                commands.append((dataset, stage, response_command))
                continue
            command = {'test': 'final', 'report-refit': 'report'}.get(stage, stage)
            scope = stage in SEARCH_SCOPE
            stage_splits = search_splits if scope else ','.join(splits)
            stage_seeds = search_seeds if scope else ','.join(seeds)
            analysis_source = 'winners'
            if stage == 'optimize':
                stage_splits, stage_seeds = splits[0], seeds[0]
                if a.search_all_splits or not (a.output/dataset/'search'/'validation_winners.csv').is_file():
                    analysis_source = 'defaults'
            seeds_args = ['--split-seeds', stage_splits, '--model-seeds', stage_seeds]
            k = b['kstudy_k'] if stage == 'kstudy' else b['k']
            extra = ['--k', str(k), '--analysis-source', analysis_source]
            # TRAIN RMSE at every validation tick: by default only for the final
            # TEST models (TRAIN/VAL learning curves for the paper); search stays fast.
            train_curves = (stage in ('test', 'refit')) if a.epoch_train_rmse == 'test-only' else bool(a.epoch_train_rmse)
            extra += ['--epoch-train-rmse' if train_curves else '--no-epoch-train-rmse']
            if stage == 'scan':
                extra += ['--scan-only']
            if stage == 'sparsity':
                extra += ['--keep-rates', str(b['keep_rates'])]
            if stage == 'lossweights':
                extra += ['--loss-grid', str(b['loss_grid']), '--loss-refine-step', str(b['loss_refine_step'])]
            if stage == 'refit':
                extra += ['--refit-monitor-fraction', str(b['refit_monitor_fraction'])]
            if stage == 'report-refit':
                extra += ['--report-refit-only']
            elif stage == 'report' and a.stage == 'all':
                extra += ['--reuse-ready-reports']
            if stage == 'optimize':
                extra += ['--optimize-level', a.optimize_level or ('full' if a.profile == 'paper' else 'light')]
                extra += ['--optimize-validation-only']
            if command not in ('plan', 'report', 'curves', 'audit'):
                extra += ['--resume']
            commands.append((dataset, stage, [sys.executable, str(ROOT / 'run_v10.py'), command,
                                              *common, *seeds_args, *extra]))
    return commands


def print_recipe(a):
    datasets = DATASETS if a.datasets == 'all' else tuple(a.datasets.split(','))
    print('=' * 100)
    print(f'MBMF v10 | stage={a.stage} | profile={a.profile} | protocol={a.protocol} | output={a.output}')
    for dataset in datasets:
        b = effective(a, dataset)
        print(f'  [{dataset}] ' + ' | '.join(f'{k}={b[k]}' for k in BUDGET_KEYS))
    print('  Per-method epochs, learning rates, batch sizes and loss weights are printed by each stage and '
          'saved as <output>/<dataset>/RUN_SETTINGS_<stage>.md')
    print('=' * 100, flush=True)


def main(argv=None):
    p = parser()
    given = p.parse_args(argv)
    try:
        a, recipe_path = resolve_recipe(given)
        if a.stage == 'status':
            from v10.readiness import build_checklist
            for ds in (DATASETS if a.datasets == 'all' else a.datasets.split(',')):
                print(ds, json.dumps(build_checklist(a.output / ds), ensure_ascii=False, indent=2))
            return 0
        commands = build_commands(a)
    except (ValueError, KeyError) as exc:
        p.error(str(exc))
    print_recipe(a)
    if not a.dry_run:
        a.output.mkdir(parents=True, exist_ok=True)
        if not recipe_path.exists() or given.optimized_configs is not None:
            settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()
                        if k not in FLEXIBLE and k != 'frozen_budgets'}
            settings.update({k: getattr(a, k) for k in ('data_root', 'cache_dir', 'device', 'threads', 'storage',
                                                        'host_budget_mb', 'ssd_budget_gb', 'no_plots', 'epoch_train_rmse')})
            from v10 import __version__
            planned = {dataset: effective(a, dataset) for dataset, _, _ in commands}
            recipe_path.write_text(json.dumps(dict(version=10, release=__version__, settings=settings,
                                                   effective_budgets=planned), indent=2) + '\n', encoding='utf8')
    for dataset, stage, command in commands:
        print(f'\n>>> [{dataset}] stage={stage}\n' + command_text(command), flush=True)
        if a.dry_run:
            continue
        started = time.time()
        result = subprocess.run(command, cwd=ROOT)
        with (a.output / 'V10_RECIPE_RUNS.jsonl').open('a', encoding='utf8') as f:
            f.write(json.dumps(dict(dataset=dataset, stage=stage, command=command, start=started, end=time.time(),
                                    seconds=round(time.time() - started, 1), exit_code=result.returncode)) + '\n')
        print(f'<<< [{dataset}] stage={stage} finished in {(time.time() - started) / 60:.1f} min '
              f'(exit {result.returncode})', flush=True)
        if result.returncode:
            print('[INCOMPLETE] Stage failed; completed jobs are kept. Re-run the same command to resume.', flush=True)
            return result.returncode
    if not a.dry_run:
        from v10.readiness import build_checklist
        for dataset in (DATASETS if a.datasets == 'all' else a.datasets.split(',')):
            build_checklist(a.output / dataset)
        if a.stage == 'scan':
            print('[VAL ONLY] TEST has not run. Next: python paper_v10.py --stage test --output ' + str(a.output))
        elif a.stage in ('test', 'develop', 'smoke', 'all'):
            print('[TEST OUTPUTS] <output>/<dataset>/PAPER_TABLE.md, final_locked_test_summary.csv, '
                  'publication/figures/, MANUSCRIPT_CHECKLIST.md')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
