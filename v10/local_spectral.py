"""Target-excluded neighborhood corrections to the spectral regressions."""

import numpy as np


def without_target(codes, counts, norm, projection, signals, rows, indices):
    remaining = np.sqrt(np.maximum(counts[rows]-1, 1)).astype(np.float32)
    values = codes[rows]*(norm[rows]/remaining)[:, None]
    contribution = sum(signal[indices, None]*basis for signal, basis in zip(signals, projection, strict=True))
    values -= contribution/remaining[:, None]
    values[counts[rows] < 2] = 0.
    return values


class ResidualNeighbors:
    """Reuse a compact TRAIN index, building leave-target-out codes per column."""

    def __init__(self, owners, targets, signals, codes, projection, decoder):
        self.owners = owners
        self.signals = signals
        self.codes, self.decoder = codes, decoder
        self.projection = projection.reshape(len(signals), len(decoder), -1)
        self.counts = np.bincount(owners, minlength=len(codes))
        self.norm = np.sqrt(np.maximum(self.counts, 1)).astype(np.float32)
        self.indices = np.lexsort((owners, targets))
        self.offsets = np.searchsorted(targets[self.indices], np.arange(len(decoder)+1))

    def predict(self, owners, targets):
        output = np.zeros(len(owners), np.float32)
        if not len(output):
            return output
        offsets = np.argsort(targets, kind='stable')
        columns, starts = np.unique(targets[offsets], return_index=True)
        ends = np.r_[starts[1:], len(offsets)]
        for target, start, end in zip(columns, starts, ends, strict=True):
            complete = self.indices[self.offsets[target]:self.offsets[target+1]]
            if not len(complete):
                continue
            # A popular target may have many observations in a larger dataset.
            # Keep inference memory bounded and the subset ordering deterministic.
            index = complete
            if len(complete) > 4096:
                selected = np.linspace(0, len(complete)-1, 4096, dtype=np.int64)
                index = complete[selected]
            rows = self.owners[index]
            all_rows = self.owners[complete]
            values = without_target(self.codes, self.counts, self.norm, self.projection[:, target],
                                    self.signals, rows, index)
            residual = self.signals[0][index] - values @ self.decoder[target]
            neighbors = values/(np.linalg.norm(values, axis=1, keepdims=True)+.01)
            for begin in range(start, end, 64):
                selected = offsets[begin:min(begin+64, end)]
                query = owners[selected]
                query_values = self.codes[query].copy()
                match = np.searchsorted(all_rows, query).clip(0, len(all_rows)-1)
                seen = all_rows[match] == query
                if seen.any():
                    query_values[seen] = without_target(self.codes, self.counts, self.norm,
                                                       self.projection[:, target], self.signals,
                                                       query[seen], complete[match[seen]])
                query_values /= np.linalg.norm(query_values, axis=1, keepdims=True)+.01
                weight = np.maximum(query_values @ neighbors.T-.15, 0.)**3
                weight[query[:, None] == rows] = 0.
                output[selected] = (weight @ residual)/(weight.sum(1)+.10)
        return output
