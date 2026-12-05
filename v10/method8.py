"""Frozen Method10 control and the masked spherical Method8 variant."""
from dataclasses import replace
from pathlib import Path
import hashlib
import torch
from vendor_method10.method10 import (METHOD10_VERSION, Method10, Method10Config, _history_signature,
                                     train_method10, save_method10, load_method10)
from .masked_method8 import MaskedMethod8Config, MaskedSphericalMethod8, train_masked_method8

SOURCE_SHA256 = 'c76754f899c31a99a99eb99bfb8291b97e40d7eeda463f58ed47d6ae86e19c77'


def verify_source():
    path = Path(__file__).resolve().parents[1]/'vendor_method10/method10.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('The uploaded Method10 source was modified')


def configuration(values):
    cls = MaskedMethod8Config if 'masked_pairs' in values else Method10Config
    return cls(**values)


def create(data, values, k, seed, device):
    verify_source()
    config = replace(configuration(values), latent_dim=int(k))
    device = torch.device(device)
    devices = [device.index or 0] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        cls = MaskedSphericalMethod8 if isinstance(config, MaskedMethod8Config) else Method10
        model = cls(data, config, device)
    model._v8_model_seed = seed
    return model, config


def train(model, data):
    redesigned = isinstance(model, MaskedSphericalMethod8)
    result = train_masked_method8(model, data) if redesigned else train_method10(model, data, verbose=False)
    result.update(source_method='Method10', public_alias='Method8', source_sha256=SOURCE_SHA256,
                  original_objective_preserved=not redesigned)
    if not redesigned:
        result['recovery_capability'] = 'completed_candidate_only'
    return result


def save(path, model, *, data, train_info=None, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import json
    # Normalize metadata scalar subclasses; keep the original weights-only loader.
    clean=json.loads(json.dumps(train_info or {},default=str))
    temporary = path.with_name(path.name+'.partial')
    try:
        save_method10(temporary, model, data, clean)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load(path, data, device):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if 'masked_pairs' not in payload['config']:
        return load_method10(path, data, device)
    if payload['method'] != 'Method10' or payload['version'] != METHOD10_VERSION:
        raise ValueError('Unsupported Method8 checkpoint')
    if payload['data_signature'] != _history_signature(data):
        raise ValueError('Method8 checkpoint TRAIN history differs from the requested cohort')
    model, _ = create(data, payload['config'], payload['config']['latent_dim'], 1, device)
    model.load_state_dict(payload['state_dict'], strict=True)
    return model.eval(), payload
