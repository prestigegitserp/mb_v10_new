"""Overlap-conditioned, signed and exposure-weighted rating residuals."""
import numpy as np
from scipy.sparse import csr_matrix

class CoRatingDirection:
    """All moments use TRAIN co-ratings. Query memory is bounded by one column."""

    def __init__(self, matrix):
        self.ratings = matrix.tocsc()
        observed, squares = (matrix.copy(), matrix.copy())
        observed.data.fill(1.0)
        squares.data **= 2
        count = np.asarray(observed.sum(axis=1)).ravel().clip(1.0)
        size = matrix.shape[0]
        self.weights = np.empty((2, size, size), np.float16)
        for start in range(0, size, 128):
            rows = slice(start, min(start + 128, size))
            both = (observed[rows] @ observed.T).toarray()
            denominator = both.clip(1.0)
            left = (matrix[rows] @ observed.T).toarray()
            right = (observed[rows] @ matrix.T).toarray()
            left_var = (squares[rows] @ observed.T).toarray() - left ** 2 / denominator
            right_var = (observed[rows] @ squares.T).toarray() - right ** 2 / denominator
            cov = (matrix[rows] @ matrix.T).toarray() - left * right / denominator
            corr = (cov / np.sqrt(left_var.clip(0.0) * right_var.clip(0.0) + 0.04)).clip(-1.0, 1.0)
            corr[both < 2.0] = 0.0
            shrunk = corr * both / (both + 20.0)
            exposure = both / np.sqrt(count[rows, None] * count[None])
            self.weights[0, rows] = shrunk * np.abs(shrunk)
            self.weights[1, rows] = (0.25 * exposure + 0.75 * shrunk.clip(0.0)) ** 2

    def predict(self, owners, targets):
        out = np.zeros((len(owners), 2), np.float32)
        if not len(owners):
            return out
        order = np.argsort(targets, kind='stable')
        columns, starts = np.unique(targets[order], return_index=True)
        ends = np.r_[starts[1:], len(order)]
        bank = self.ratings
        for col, start, end in zip(columns, starts, ends, strict=True):
            sl = slice(bank.indptr[col], bank.indptr[col + 1])
            neighbors, values = (bank.indices[sl], bank.data[sl])
            if not len(values):
                continue
            for offset in range(start, end, 64):
                selected = order[offset:min(offset + 64, end)]
                rows = owners[selected]
                weights = self.weights[:, rows[:, None], neighbors[None]].astype(np.float32)
                weights[:, rows[:, None] == neighbors[None]] = 0.0
                shifted = weights @ values / (0.2 + np.abs(weights).sum(2))
                out[selected] = shifted.T
        return out

def build_directions(users, items, residual, shape):
    matrix = csr_matrix((residual.astype(np.float32), (users, items)), shape=shape)
    return (CoRatingDirection(matrix), CoRatingDirection(matrix.T.tocsr()))
