"""Target-excluded reliability coupling with an exact decoder-only null.

The six features contain only TRAIN-context support and predictions. Zero
initialization reproduces the former fixed gate without consuming random draws.
"""
import torch


def point_baseline(model, history, users, items):
    if model.bias is None:
        return torch.stack([member.bias(users, items, history.user_counts,
                                       history.item_counts)
                            for member in model.members]).mean(0)
    return model.base(history, users, items)


def reliability(model, history, users, items, base, geometric, decoder):
    if not model.cfg.adaptive_readout or not hasattr(model, 'readout_reliability'):
        return torch.ones_like(base)
    geometric = geometric.mean(0) if geometric.ndim > 1 else geometric
    tau = model.cfg.readout_count_tau
    cu, ci = history.user_counts[users], history.item_counts[items]
    su, si = cu/(cu+tau), ci/(ci+tau)
    dg = ((geometric-base)/model.width).detach()
    dd = ((decoder-base)/model.width).detach()
    features = torch.stack((torch.ones_like(base), su, si, dg, dd, dg*dd), -1).detach()
    return 2*torch.sigmoid(features @ model.readout_reliability)


def combine_views(model, user_signal, item_signal, user_count, item_count):
    """Mix the two directional decoders using available context and disagreement."""
    if not hasattr(model, 'view_readout'):
        return .5 * (user_signal + item_signal), None
    u = user_count.log1p() / 8
    i = item_count.log1p() / 8
    disagreement = (user_signal - item_signal).detach().tanh()
    level = (.5 * (user_signal + item_signal)).detach().tanh()
    w = model.view_readout
    item_weight = torch.sigmoid(w[0] + w[1]*u + w[2]*i + w[3]*u*i + w[4]*disagreement
                                + w[5]*level + w[6]*disagreement*(i-u))
    return .5 * (user_signal + item_signal) + (item_weight - .5)*(item_signal - user_signal), item_weight


def _unadjusted_mean(model, history, state, users, items, geometric):
    cfg = model.cfg
    base = point_baseline(model,history,users,items)
    scale = model.geometry_scale
    if cfg.readout_mode == 'geometric':
        gate = reliability(model,history,users,items,base,geometric,base).clamp(max=1)*scale
        return base+gate*(geometric-base), dict(context_readout_gate=gate,
                            geometric_residual=(geometric-base)/model.width)
    if cfg.wide_context_readout:
        du,di=model.wide_user_decoder,model.wide_item_decoder
        zu,zi=history.wide_user_code,history.wide_item_code
    else:
        du,di=getattr(model,'user_decoder',None),getattr(model,'item_decoder',None)
        if du is None:du,di=model.context_user_decoder,model.context_item_decoder
        zu,zi=state['zu'],state['zi']
    from .aggregation import pair_dot
    chunk=getattr(cfg,'pair_dot_chunk',32768)
    cu, ci = history.user_counts[users], history.item_counts[items]
    user_signal = pair_dot(zu,du.weight,users,items,chunk)
    item_signal = pair_dot(zi,di.weight,items,users,chunk)
    signal, item_weight = combine_views(model, user_signal, item_signal, cu, ci)
    views = {} if item_weight is None else {'item_view_weight': item_weight}
    if cfg.conditional_response:
        views['decoder_view_difference'] = (item_signal-user_signal).tanh()
    decoder=base+model.width*signal
    anchor=decoder.clamp(model.lo,model.hi)
    if cfg.readout_mode == 'decoder':
        if geometric is not None:
            anchor = anchor.expand_as(geometric)
        return anchor, dict(context_readout_gate=torch.ones_like(signal), decoder_mean=decoder, **views)
    tau=cfg.readout_count_tau
    support=((cu/(cu+tau)*ci/(ci+tau)).sqrt()
             if cfg.readout_count_adaptive else torch.ones_like(signal))
    gain=reliability(model,history,users,items,base,geometric,decoder)
    gate=(cfg.readout_weight*support*gain).clamp(0,1)
    if cfg.readout_mode == 'residual':
        correction=torch.tanh((geometric-base)/model.half)
        slack=torch.where(correction>=0,model.hi-anchor,anchor-model.lo)
        return anchor+scale*gate*slack*correction, dict(
            context_readout_gate=scale*gate,decoder_mean=decoder,geometric_residual=correction,
            readout_reliability=gain, **views)
    coupled=((1-gate)*geometric+gate*decoder).clamp(model.lo,model.hi)
    return anchor+scale*(coupled-anchor), dict(context_readout_gate=gate,
                            decoder_mean=decoder,readout_reliability=gain, **views)


def context_mean(model, history, state, users, items, geometric):
    mean, diagnostics = _unadjusted_mean(model, history, state, users, items, geometric)
    strength = model.cfg.support_readout_strength
    if not strength:
        return mean, diagnostics

    # Counts and rating statistics come from the same masked history used by
    # the encoders. Use each ensemble member's own prediction as a feature.
    cu = history.user_counts[users]
    ci = history.item_counts[items]
    tau = model.cfg.readout_count_tau
    su = cu / (cu + tau)
    si = ci / (ci + tau)
    position = (mean - model.mid) / model.half
    weights = model.support_readout
    offset = (weights[0] + weights[1] * su + weights[2] * si
              + weights[3] * su * si + weights[4] * history.user_features[users, 1]
              + weights[5] * history.item_features[items, 1])
    adjustment = strength * torch.tanh(offset + position.detach() * (weights[6] + weights[7] * si))
    slack = torch.where(adjustment >= 0, model.hi - mean, mean - model.lo)
    correction = adjustment * slack
    return mean + correction, {**diagnostics, 'support_readout_shift': correction}
