"""Publication plots built from the paired response tables."""

from .figures import _save, _style
from .paired_response import METRICS, MODE_COLUMNS, OPPONENTS


def render(out, summary, gaps, gains, exposure, *, title, smoke):
    folder = out/'figures'
    views = list(MODE_COLUMNS)
    focus = ['Method7', *OPPONENTS]
    with _style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        for ax, metric in zip(axes, METRICS, strict=True):
            for method, values in summary.groupby('method', sort=False):
                series = values.set_index('view')[metric+'_mean'].reindex(views)
                ax.plot(views, series, marker='o', markersize=4, label=method)
            ax.set_ylabel(f'TEST {metric}')
        axes[-1].legend(fontsize=7, loc='center left', bbox_to_anchor=(1, .5))
        fig.suptitle(title)
        _save(fig, folder, 'scoring_modes', smoke)

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        method_gaps = gaps[gaps.method.eq('Method7')]
        for ax, metric in zip(axes, METRICS, strict=True):
            ax.axhline(0, color='.45', linewidth=.8)
            for j, (name, values) in enumerate(method_gaps.groupby('opponent')):
                x = values.view.map({view: k+.14*j for k, view in enumerate(views)})
                ax.scatter(x, values['gap_'+metric], alpha=.5, s=18, label=name)
            ax.set_xticks([k+.07 for k in range(len(views))], views)
            ax.set_ylabel(f'Method7 − opponent {metric}')
        axes[-1].legend(fontsize=8)
        fig.suptitle(title+' · paired outer splits')
        _save(fig, folder, 'paired_gaps', smoke)

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        outer_gains = gains.groupby(['method', 'split_seed'], as_index=False)[['delta_RMSE', 'delta_MAE']].mean()
        for ax, metric in zip(axes, METRICS, strict=True):
            summary_gains = outer_gains.groupby('method')['delta_'+metric].mean().sort_values()
            ax.barh(summary_gains.index, summary_gains.values, color='#477D90')
            ax.axvline(0, color='.45', linewidth=.8)
            ax.set_xlabel(f'Shared − base {metric}')
        fig.suptitle(title)
        _save(fig, folder, 'correction_gain', smoke)

        # Each dot aggregates seed means within split, followed by split means.
        item = exposure[exposure.axis.eq('item') & exposure.method.isin(focus)]
        bands = ['0', '1–4', '5–20', '21–100', '101+']
        item = item.groupby(['method', 'view', 'train_ratings', 'split_seed'], as_index=False).RMSE.mean()
        means = item.groupby(['method', 'view', 'train_ratings']).RMSE.mean()
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        for ax, mode in zip(axes, ['base', 'shared'], strict=True):
            for name in focus:
                values = means.loc[(name, mode)].reindex(bands)
                ax.plot(bands, values, marker='o', markersize=4, label=name)
            ax.set_xlabel('Item ratings in TRAIN')
            ax.set_ylabel(f'{mode.capitalize()} TEST RMSE')
        axes[-1].legend(fontsize=8)
        fig.suptitle(title)
        _save(fig, folder, 'item_exposure', smoke)
