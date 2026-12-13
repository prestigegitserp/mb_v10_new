from dataclasses import dataclass
import math
@dataclass
class ModelConfig:
    method: str = 'BHE-CF'
    response_shrinkage: bool = True
    encoder_decay_horizon_epochs: int = 80
    encoder_decay_reference_epochs: int = 0
    prediction_weight: float = 1.0
    fused_history: bool = True
    pair_dot_chunk: int = 32768
    history_signal: str = 'residual'
    quadratic_history: bool = False
    history_gate_support_shrinkage: bool = False
    latent_dim: int = 20
    hidden_dim: int = 128
    max_epochs: int = 300
    eval_every: int = 5
    val_patience: int = 16
    steps_per_epoch: int = 5
    mask_fraction: float = 0.2
    mask_fraction_jitter: float = 0.0
    warmup_steps: int = 20
    lr: float = 0.001
    direction_lr: float = 0.002
    bias_lr: float = 0.003
    grad_clip: float = 5.0
    encoder_decay_budget: float = 0.05
    code_prior: float = 0.0001
    bias_prior: float = 0.001
    direction_prior: float = 0.0001
    count_tau: float = 10.0
    context_strength: float = 0.35
    radius_enabled: bool = True
    ensemble_members: int = 3
    mean_interior_epsilon: float = 1e-05
    feature_dropout: float = 0.15
    shape_lr: float = 0.001
    shape_full: bool = True
    batch_size: int = 4096
    readout_mode: str = 'geometric'
    readout_weight: float = 0.5
    readout_count_tau: float = 10.0
    readout_count_adaptive: bool = True
    collaborative_l2: float = 0.0
    history_activation: str = 'gelu'
    history_normalization: str = 'layernorm'
    history_pooling_power: float = 0.5
    wide_context_readout: bool = False
    full_history_weight: float = 0.0
    probability_fit: bool = True
    joint_probability_weight: float = 0.0
    joint_probability_cap: int = 4096
    ordinal_law: str = 'tilted'
    history_degree_gate: bool = True
    history_residual_skip: bool = True
    ensemble_bootstrap_temperature: float = 0.5
    identity_history: bool = True
    ensemble_mean_weight: float = 0.25
    probability_rps_weight: float = 0.05
    adaptive_readout: bool = True
    readout_gate_prior: float = 0.001
    support_readout_strength: float = 0.0
    adaptive_view_readout: bool = False
    loo_reconstruction_weight: float = 0.0
    calibrate_geometry: bool = True
    checkpoint_response_fit: bool = False
    conditional_response: bool = False
    nested_response_validation: bool = False
    spectral_response: bool = False
    spectral_rank: int = 96
    spectral_neighbors: bool = False
    joint_spectral_weight: float = 0.0
    spectral_innovation_weight: float = 0.0
    spectral_innovation_folds: int = 5
    learned_innovation_gate: bool = True
    innovation_proposal_weight: float = 0.0
    co_rating_innovation: bool = False
    innovation_anchor_ridge: float = 0.0
    kernel_history: bool = False
    kernel_history_ridge: float = 0.3
    kernel_history_exposure: float = 1.0
    kernel_history_landmarks: int = 192
    factor_history_rank: int = 0
    factor_history_ridge: float = 4.0
    factor_history_iterations: int = 10
    innovation_support_interactions: bool = False
    innovation_offset_strength: float = 0.0
    context_anchor: bool = False
    spectral_exposure: float = 0.5
    spectral_curvature: float = 0.0
    spectral_degree_penalty: float = 0.0
    spectral_ridge: float = 1.0
    continuous_response: bool = True
    gradient_diagnostics: bool = False
    history_depth: int = 1
    loss_weighting: str = 'fixed'

    def validate(self):
        if self.method!='BHE-CF':raise ValueError('Artifact supports only BHE-CF')
        if not self.spectral_response or not self.spectral_innovation_weight or not self.innovation_anchor_ridge:
            raise ValueError('Use the registered evidence-anchored configurations')
        if self.ensemble_members<1 or self.spectral_innovation_folds!=5 or self.max_epochs<1:
            raise ValueError('Invalid study budget')
        if self.response_shrinkage or self.conditional_response or self.probability_fit or self.joint_probability_weight:
            raise ValueError('Native response/shape changes disabled; run the explicit response and shape scripts')
        if self.full_history_weight or self.loo_reconstruction_weight or self.context_anchor or self.loss_weighting!='fixed':
            raise ValueError('Unsupported nonregistered training objective')
        if self.gradient_diagnostics or self.checkpoint_response_fit:
            raise ValueError('Use the registered fixed point-training path')
        return self
@dataclass
class StudyConfig:
    role_seed:int=73019
    validation_selection_fraction:float=.60
    validation_calibration_fraction:float=.20
    split_validation_roles:bool=True
    base_mean_selection:bool=True
    independent_mean_response:bool=True
    protocol:str='aemc-paper'
    def validate(self):
        if self.validation_selection_fraction<=0 or self.validation_calibration_fraction<=0 or self.validation_selection_fraction+self.validation_calibration_fraction>=1:
            raise ValueError('Disjoint selection/Fit/Hold required')
        return self
