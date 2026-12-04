"""Linear-memory evaluation of a scalar-input, scalar-output ReLU layer."""

import torch


def _active_ranges(x, slopes, offsets, positive):
    sign = slopes > 0 if positive else slopes < 0
    units = sign.nonzero(as_tuple=True)[0]
    knots, order = (-offsets[units]/slopes[units]).sort()
    units = units[order]
    # ReLU's derivative at exactly zero is zero on either side.
    bins = torch.searchsorted(knots, x, right=not positive)
    return units, bins


def _prefix(values):
    return torch.cat((values.new_zeros(1), values.cumsum(0)))


class _ScalarReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, slopes, offsets, weights):
        x, a, b, w = (value.double() for value in (inputs, slopes, offsets, weights))
        positive, plus = _active_ranges(x, a, b, True)
        negative, minus = _active_ranges(x, a, b, False)
        constant = (a == 0) & (b > 0)
        ap = _prefix((w*a)[positive])
        an = _prefix((w*a)[negative])
        bp = _prefix((w*b)[positive])
        bn = _prefix((w*b)[negative])
        slope = ap[plus] + an[-1] - an[minus]
        offset = bp[plus] + bn[-1] - bn[minus] + (w[constant]*b[constant]).sum()
        ctx.save_for_backward(x, a, b, w, positive, negative, plus, minus, constant, slope)
        return (slope*x + offset).to(inputs.dtype)

    @staticmethod
    def backward(ctx, gradient):
        x, a, b, w, positive, negative, plus, minus, constant, slope = ctx.saved_tensors
        derivative = gradient.double()
        weighted = derivative*x
        sum_gradient = torch.zeros_like(a)
        sum_weighted = torch.zeros_like(a)
        for values, result in ((derivative, sum_gradient), (weighted, sum_weighted)):
            # Each bin count denotes the set of active units. Prefix/suffix
            # sums aggregate derivatives without an observations × units tensor.
            upper = values.new_zeros(len(positive)+1).index_add_(0, plus, values)
            lower = values.new_zeros(len(negative)+1).index_add_(0, minus, values)
            result[positive] = upper[1:].flip(0).cumsum(0).flip(0)
            result[negative] = lower[:-1].cumsum(0)
            result[constant] = values.sum()
        derivatives = (slope*derivative, w*sum_weighted, w*sum_gradient,
                       a*sum_weighted+b*sum_gradient)
        return tuple(value.to(gradient.dtype) for value in derivatives)


def scalar_relu(inputs, slopes, offsets, weights):
    return _ScalarReLU.apply(inputs, slopes, offsets, weights)
