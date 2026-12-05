"""Bounded validation candidates motivated by the v10.0.x audit."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .config import ModelConfig


EXPERIMENTAL_READOUTS = frozenset({
    'adaptive_decoder_views', 'centered_masked_control', 'leave_one_out',
    'leave_one_out_adaptive_views', 'decoder_adaptive_views',
})


def archived_controls(dataset):
    path = Path(__file__).resolve().parents[1] / 'configs' / 'v100x_validation_controls.json'
    record = json.loads(path.read_text(encoding='utf8')).get(dataset, {})
    return record.get('models', {})


def archived_model(original, control):
    # Keep the new study's computational budget and probability protocol.
    values = control['overrides'].copy()
    for key in ('max_epochs', 'steps_per_epoch', 'router_expert_epochs', 'router_epochs',
                'shape_epochs', 'shape_patience', 'graph_probes', 'cg_steps',
                'posterior_probes', 'posterior_cg_steps', 'probability_fit'):
        values[key] = getattr(original, key)
    return ModelConfig(method=original.method, **values)


def local_spectral_options(dataset):
    local = dict(conditional_response=True, spectral_response=True, spectral_neighbors=True,
                 spectral_rank=192 if dataset == 'ml-1m' else 64)
    if dataset == 'ml-100k':
        local.update(spectral_exposure=.75, spectral_curvature=.5,
                     spectral_ridge=1.25, spectral_degree_penalty=.25)
    return local


def audited_trials(dataset, anchor):
    """Keep the old validation winner and test a few named changes around it."""
    method = anchor.method
    support = ('support_readout', dict(support_readout_strength=.20))
    decoder = ('decoder_control', dict(readout_mode='decoder'))
    quadratic = ('quadratic_history', dict(quadratic_history=True))
    conditional = ('conditional_response', dict(conditional_response=True))
    spectral = ('spectral_response', dict(conditional_response=True, spectral_response=True))
    local = local_spectral_options(dataset)
    probability = dict(ordinal_law='interval', joint_probability_weight=.08)
    jointly_trained = dict(**local, **probability, joint_spectral_weight=.55)
    innovation = dict(local, conditional_response=False, spectral_innovation_weight=.8,
                      full_history_weight=0., loo_reconstruction_weight=0.)
    calibrated_innovation = dict(innovation, conditional_response=True, nested_response_validation=True)
    supervised_innovation = dict(calibrated_innovation, innovation_proposal_weight=.22 if dataset == 'ml-1m' else .35)
    train_anchor = dict(innovation, innovation_anchor_ridge=.001, response_shrinkage=False,
                        innovation_proposal_weight=.22 if dataset == 'ml-1m' else .35)
    co_rating_anchor = dict(train_anchor, co_rating_innovation=True)
    kernel_anchor = dict(train_anchor, kernel_history=True,
                         kernel_history_ridge=.075 if dataset == 'ml-1m' else .35,
                         kernel_history_exposure=1.4 if dataset == 'ml-1m' else 2.,
                         kernel_history_landmarks=192 if dataset == 'ml-1m' else 384)
    kernel_corating = dict(kernel_anchor, co_rating_innovation=True)
    quadratic_conditional = ('quadratic_conditional', dict(quadratic_history=True, conditional_response=True))
    view_gate = ('adaptive_decoder_views', dict(adaptive_view_readout=True))
    centered = dict(history_signal='centered', full_history_weight=0.,
                    mask_fraction=.08, mask_fraction_jitter=.03)
    loo = dict(**centered, loo_reconstruction_weight=.50,
               loo_query_cap=16384 if dataset == 'ml-1m' else 8192)
    if dataset == 'ml-1m':
        # M6's two factors are crossed at the same width, signal and readout.
        loss_m1 = dict(prediction_weight=.05, mechanism_auxiliary_weight=.95)
        loss_m6 = dict(prediction_weight=.25, mechanism_auxiliary_weight=.75)
        trials = {
            'Method1': [('local_spectral_decoder', dict(readout_mode='decoder', **local)),
                        ('fixed_radii', dict(radius_enabled=False)), decoder,
                        ('damped_geometry', dict(readout_weight=.15, checkpoint_response_fit=True)),
                        ('spectral_decoder', dict(readout_mode='decoder', **spectral[1])),
                        ('quadratic_decoder', dict(readout_mode='decoder', quadratic_history=True)),
                        ('conditional_decoder', dict(readout_mode='decoder', conditional_response=True)),
                        ('balanced_loss', loss_m1),
                        ('fixed_radii_balanced_loss', dict(radius_enabled=False, **loss_m1)),
                        ('decoder_adaptive_views', dict(readout_mode='decoder', adaptive_view_readout=True)),
                        support],
            'Method2': [('fixed_gate', dict(router_enabled=False)),
                        ('count_only_gate', dict(router_counts_only=True)),
                        ('fixed_gate_support_readout', dict(router_enabled=False, support_readout_strength=.20)),
                        decoder],
            'Method3': [('global_radius', dict(context_radius=False)), decoder,
                        ('regularized_residual', dict(readout_mode='residual', wide_context_readout=True,
                                                      hidden_dim=128, collaborative_l2=100.)), support],
            'Method4': [('signed_moment_residual', dict(readout_mode='residual', wide_context_readout=True,
                                                        hidden_dim=128, collaborative_l2=100.)),
                        ('signed_moment_support', dict(moment_refinement=True, support_readout_strength=.15)),
                        ('moment_projection', dict(moment_projection_mode='mean-priority',
                                                   moment_dispersion_weight=.1))],
            'Method5': [('independent_posterior', dict(joint_posterior=False)),
                        ('short_regularized_posterior', dict(joint_posterior=False, val_patience=8,
                                                            hidden_dim=128, collaborative_l2=100.)),
                        ('regularized_posterior_decoder', dict(joint_posterior=False, val_patience=8,
                                                               wide_context_readout=True, readout_mode='residual',
                                                               hidden_dim=128, collaborative_l2=100.,
                                                               support_readout_strength=.15))],
            'Method6': [('no_transport', dict(transport_enabled=False)),
                        ('balanced_loss', loss_m6),
                        ('no_transport_balanced_loss', dict(transport_enabled=False, **loss_m6)),
                        ('no_transport_support', dict(transport_enabled=False, support_readout_strength=.20)),
                        decoder],
            'Method7': [('local_spectral_response', local),
                        ('kernel_anchor', kernel_anchor),
                        ('kernel_corating_anchor', kernel_corating),
                        ('co_rating_anchor', co_rating_anchor),
                        ('train_anchor', train_anchor),
                        ('supervised_innovation', supervised_innovation),
                        ('fold_aligned_innovation', innovation),
                        ('calibrated_innovation', calibrated_innovation),
                        ('probabilistic_innovation', dict(**innovation, **probability)),
                        ('local_joint_probability', dict(**local, **probability)),
                        ('joint_spectral_probability', jointly_trained),
                        spectral, conditional, support, decoder,
                        ('individual_mean_loss', dict(ensemble_mean_weight=0.)),
                        ('gated_history', dict(history_signal='gated')),
                        ('compact_dropout', dict(feature_dropout=.15)),
                        quadratic, quadratic_conditional,
                        view_gate, ('centered_masked_control', centered), ('leave_one_out', loo),
                        ('leave_one_out_adaptive_views', dict(**loo, adaptive_view_readout=True))],
        }
    elif dataset == 'ml-100k':
        trials = {
            'Method1': [('local_spectral_decoder', dict(readout_mode='decoder', **local)),
                        ('fixed_radii', dict(radius_enabled=False)), decoder, support],
            'Method2': [('fixed_gate', dict(router_enabled=False)),
                        ('no_view_consistency', dict(consistency_weight=0.)), decoder, support],
            'Method3': [('global_radius', dict(context_radius=False)),
                        ('regularized_residual', dict(readout_mode='residual', wide_context_readout=True,
                                                      hidden_dim=128, collaborative_l2=100.)), support],
            'Method4': [('signed_moment_support', dict(moment_refinement=True, support_readout_strength=.15)),
                        ('signed_moment_residual', dict(readout_mode='residual', wide_context_readout=True,
                                                        hidden_dim=128, collaborative_l2=100.))],
            'Method5': [('independent_posterior', dict(joint_posterior=False)),
                        ('regularized_posterior', dict(hidden_dim=128, collaborative_l2=100., val_patience=8)),
                        support],
            'Method6': [('transport_weight_zero', dict(transport_moment_weight=0.)),
                        ('transport_weight_high', dict(transport_moment_weight=.1)), support,
                        ('prediction_emphasis', dict(prediction_weight=.75, mechanism_auxiliary_weight=.25)),
                        ('no_transport', dict(transport_enabled=False))],
            'Method7': [('local_spectral_response', dict(**quadratic[1], **local)),
                        ('kernel_anchor', dict(**quadratic[1], **kernel_anchor)),
                        ('kernel_corating_anchor', dict(**quadratic[1], **kernel_corating)),
                        ('co_rating_anchor', dict(**quadratic[1], **co_rating_anchor)),
                        ('train_anchor', dict(**quadratic[1], **train_anchor)),
                        ('supervised_innovation', dict(**quadratic[1], **supervised_innovation)),
                        ('fold_aligned_innovation', dict(**quadratic[1], **innovation)),
                        ('calibrated_innovation', dict(**quadratic[1], **calibrated_innovation)),
                        ('probabilistic_innovation', dict(**quadratic[1], **innovation, **probability)),
                        ('local_joint_probability', dict(**quadratic[1], **local, **probability)),
                        ('joint_spectral_probability', dict(**quadratic[1], **jointly_trained)),
                        quadratic, quadratic_conditional, conditional, support, view_gate, ('centered_masked_control', centered),
                        ('leave_one_out', loo), ('leave_one_out_adaptive_views', dict(**loo, adaptive_view_readout=True)),
                        decoder],
        }
    else:
        trials = {method: [support]}
    if dataset in ('ml-100k', 'ml-1m') and method not in ('Method1', 'Method7'):
        trials[method].insert(0, ('local_spectral_response', local))
        if dataset == 'ml-1m':
            trials[method].append(spectral)
    if method != 'Method7':
        trials[method].append(conditional)
    variants = [(name, replace(anchor, **changes)) for name, changes in trials[method]]
    if anchor.lineage == 'v8' and anchor.response_shrinkage:
        variants.append(('calibrated_checkpoint', replace(anchor, checkpoint_response_fit=True)))
    return variants
