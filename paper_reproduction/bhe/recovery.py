from dataclasses import asdict, is_dataclass
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import hashlib
import json
import os
import random
import tempfile
import time
import numpy as np
import torch

@contextmanager
def recovered_training_time():
    """Collect restored, disjoint phases once, including completed OOF experts."""
    phases = {}
    token = _recovered_time.set(phases)
    try:
        yield phases
    finally:
        _recovered_time.reset(token)

def cpu_tree(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)((cpu_tree(v) for v in obj))
    return obj

def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            torch.save(cpu_tree(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)

def rng_state(generator=None):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None, generator=generator.get_state() if generator is not None else None)

def restore_rng(state, generator=None):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(state['cuda'])
    if generator is not None and state['generator'] is not None:
        generator.set_state(state['generator'])

class EpochRecovery:
    """Save at safe epoch boundaries; optimizer and mask RNG are part of state."""

    def __init__(self, model, phase='mean', config=None):
        folder = getattr(model, '_study_artifact_dir', None)
        self.path = Path(folder) / 'recovery' / (phase + '.pt') if folder else None
        self.started = time.perf_counter()
        self.elapsed_before = 0.0
        self.model = model
        self.enabled = bool(getattr(model, '_study_resume', False))
        self.interval = int(getattr(model, '_study_recovery_interval', 5))
        self.config = asdict(config or model.cfg) if is_dataclass(config or model.cfg) else vars(config or model.cfg)
        self.selection = dict(base_mean=getattr(model, '_study_base_mean_selection', False), fixed_epoch=getattr(model, '_study_fixed_epochs', False))
        self.payload = None
        if self.path and self.enabled and self.path.is_file():
            self.payload = torch.load(self.path, map_location='cpu', weights_only=False)
            self.elapsed_before = self.payload.get('elapsed_seconds', 0.0)
            model._study_prior_training_seconds = self.elapsed_before
            phases = _recovered_time.get()
            if phases is not None:
                phases[str(self.path)] = self.elapsed_before
            if self.payload['config'] != self.config or self.payload.get('selection', dict(base_mean=False, fixed_epoch=False)) != self.selection:
                raise ValueError('Epoch recovery configuration mismatch')
            model.load_state_dict(self.payload['model'])
            for name, p in model.named_parameters():
                p.requires_grad_(self.payload['requires_grad'][name])
            model._step = self.payload['local'].get('step_count', 0)

    def restore(self, optimizer, generator):
        if self.payload is None:
            return None
        if optimizer is not None:
            optimizer.load_state_dict(self.payload['optimizer'])
        restore_rng(self.payload['rng'], generator)
        print('[RESUME] optimizer recovery at epoch ' + str(self.payload['local']['epoch']), flush=True)
        return self.payload['local']

    def save(self, model, optimizer, generator, state, force=False):
        if not self.path or (not force and state['epoch'] % self.interval):
            return
        warm_root = self.path.parent.parent / 'warm_start'
        warm_prior = sum((seconds for name, seconds in (_recovered_time.get() or {}).items() if warm_root in Path(name).parents)) if self.path.name == 'baseline.pt' else 0.0
        atomic_save(dict(config=self.config, selection=self.selection, model=model.state_dict(), optimizer=optimizer.state_dict() if optimizer is not None else None, rng=rng_state(generator), requires_grad={n: p.requires_grad for n, p in model.named_parameters()}, local=state, elapsed_seconds=self.elapsed_before + warm_prior + time.perf_counter() - self.started), self.path)
_recovered_time=ContextVar('study_recovered_training_time',default=None)
