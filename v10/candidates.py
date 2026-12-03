"""Bounded validation candidates motivated by the v10.0.x audit."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .config import ModelConfig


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


def audited_trials(dataset, anchor):
    """Keep the old validation winner and test a few named changes around it."""
    method = anchor.method
    support = ('support_readout', dict(support_readout_strength=.20))
    decoder = ('decoder_control', dict(readout_mode='decoder'))
    if dataset == 'ml-1m':
        # M6's two factors are crossed at the same width, signal and readout.
        loss_m1 = dict(prediction_weight=.05, mechanism_auxiliary_weight=.95)
        loss_m6 = dict(prediction_weight=.25, mechanism_auxiliary_weight=.75)
        trials = {
            'Method1': [('fixed_radii', dict(radius_enabled=False)),
                        ('balanced_loss', loss_m1), decoder,
                        ('fixed_radii_balanced_loss', dict(radius_enabled=False, **loss_m1)), support],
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
            'Method7': [support, decoder, ('gated_history', dict(history_signal='gated')),
                        ('individual_mean_loss', dict(ensemble_mean_weight=0.)),
                        ('compact_dropout', dict(feature_dropout=.4, collaborative_l2=200.))],
        }
    elif dataset == 'ml-100k':
        trials = {
            'Method1': [('fixed_radii', dict(radius_enabled=False)), decoder, support],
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
            'Method7': [support, ('individual_mean_loss', dict(ensemble_mean_weight=0.)), decoder,
                        ('two_layer_history', dict(history_depth=2))],
        }
    else:
        return [('support_readout', replace(anchor, **support[1]))]
    return [(name, replace(anchor, **changes)) for name, changes in trials[method]]
