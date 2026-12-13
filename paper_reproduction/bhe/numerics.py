from __future__ import annotations
import math
import torch
import torch.nn.functional as F

def unit(x):
    return F.normalize(x, p=2, dim=-1, eps=1e-08)

def bounded_residual(base, cosine, gain, lo, hi):
    c = cosine.clamp(-1, 1)
    g = gain.clamp(0, 1)
    return base + g * c * torch.where(c >= 0, hi - base, base - lo)
