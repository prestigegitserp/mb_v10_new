"""MovieLens starting points for the independent 10.0.10 mechanisms."""
from dataclasses import replace


MOVIELENS = ('ml-100k', 'ml-1m')
MECHANISM_CUTS = {
    'Method1': ('uniform_tangent', dict(tangent_robust_scale=0.)),
    'Method2': ('diagonal_router_risk', dict(router_cross_risk=False)),
    'Method3': ('constant_radius_precision', dict(radius_degree_precision=0.)),
    'Method4': ('projected_moments', dict(moment_coordinates=False)),
    'Method5': ('fixed_posterior_mix', dict(posterior_variance_mix=0.)),
    'Method6': ('hard_reference_cells', dict(smooth_transport_reference=False)),
    'Method7': ('no_factor_history', dict(factor_history_rank=0)),
}


def method8_revision(dataset, values, *, regularized=False):
    large = dataset == 'ml-1m'
    return {**values, 'hidden_dim': 160 if large else 112, 'decoder_dim': 128 if large else 80,
            'loss_reduction': 'mse', 'masked_pairs': 24576 if large else 12288,
            'masked_steps': 3 if large else 2, 'history_power': .30 if large else .22,
            'lr': (.002 if large else .0025) if regularized else (.003 if large else .004),
            'weight_decay': .002 if regularized else .0005,
            'directional_loss': .22 if large else .16}


def revision_candidates(dataset, anchor):
    if dataset not in MOVIELENS:
        return []
    large = dataset == 'ml-1m'
    mode = dict(readout_mode='residual', readout_count_adaptive=True, adaptive_readout=True)
    width = 160 if large else 96
    masked = dict(mask_fraction=.13 if large else .17, mask_fraction_jitter=.05,
                  full_history_weight=0., response_shrinkage=False, calibrate_geometry=False)
    method = anchor.method
    if method == 'Method7':
        from .candidates import audited_trials
        old = dict(audited_trials(dataset, anchor))['kernel_anchor']
        first = replace(old, factor_history_rank=36 if large else 20, factor_history_ridge=4. if large else 6.,
                        innovation_anchor_ridge=.00005 if large else .0002, innovation_support_interactions=True,
                        innovation_offset_strength=.06 if large else .035, innovation_proposal_weight=.12 if large else .19,
                        ensemble_mean_weight=.78, ensemble_bootstrap_temperature=.60)
        second = replace(first, innovation_anchor_ridge=.0002 if large else .001,
                         innovation_offset_strength=.025, factor_history_ridge=6. if large else 9.)
    else:
        hypotheses = {
            'Method1': dict(**mode, tangent_robust_scale=.19 if large else .15, steering_enabled=True,
                            tangent_cavity=True, cavity_degree_normalization=True, cavity_strength=.65,
                            hidden_dim=width, readout_weight=.38 if large else .32, mechanism_auxiliary_weight=.22),
            'Method2': dict(**mode, router_covariance=True, router_enabled=True, router_context_only=True,
                            router_counts_only=False, router_fine_benefit=False, router_folds=3,
                            router_expert_epochs=min(anchor.router_expert_epochs, 40 if large else 32),
                            router_width=24 if large else 16, hidden_dim=width, mechanism_auxiliary_weight=.24),
            'Method3': dict(**mode, context_radius=True, graph_context_directions=True, radius_line_search=True,
                            radius_degree_precision=.45 if large else .9, radius_precision=1. if large else .65,
                            hidden_dim=96 if large else 64, wide_context_readout=True, readout_weight=.36,
                            collaborative_l2=100. if large else 60.),
            'Method4': dict(**mode, moment_coordinates=True, signed_moments=True, project_moments=True,
                            moment_context_prior=True, orthogonal_moment_loss=True,
                            moment_dispersion_weight=.18 if large else .24, hidden_dim=96 if large else 64,
                            wide_context_readout=True, readout_weight=.32, collaborative_l2=100. if large else 60.),
            'Method5': dict(**mode, posterior_variance_mix=1.2 if large else .8, posterior_mean_steps=1,
                            posterior_precision=15. if large else 9., posterior_relaxation=.38 if large else .30,
                            hidden_dim=112 if large else 64, readout_weight=.30),
            'Method6': dict(**mode, smooth_transport_reference=True, transport_enabled=True,
                            conditional_reference=True, hierarchical_reference=True, hard_transport_balance=False,
                            angular_reference_weight=.42 if large else .28, transport_moment_weight=.035,
                            reference_baseline_bins=4 if large else 3, reference_gain_bins=3,
                            hidden_dim=width, readout_weight=.29),
        }
        first = replace(anchor, **masked, **hypotheses[method])
        second = replace(first, collaborative_l2=max(first.collaborative_l2, 150. if large else 100.),
                         mask_fraction=.09 if large else .12, mask_fraction_jitter=.035,
                         encoder_decay_budget=max(first.encoder_decay_budget, .12))
    candidates = [('redesign', first.validate()), ('redesign_regularized', second.validate())]
    if method != 'Method7':
        from .candidates import local_spectral_options
        spectral = local_spectral_options(dataset)
        spectral.update(conditional_response=False, spectral_rank=128 if large else 48)
        anchored = replace(first, **spectral, context_anchor=True, context_anchor_scale=.24 if large else .19,
                           context_anchor_ridge=.00015 if large else .0005)
        candidates.append(('redesign_anchored', anchored.validate()))
    return candidates
