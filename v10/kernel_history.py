"""Target-excluded kernel ridge on explicit ratings and observation masks."""

import numpy as np
from scipy.linalg import cholesky, solve, solve_triangular
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


class KernelHistoryDirection:
    def __init__(self, residual, *, exposure, ridge, landmarks):
        self.residual = residual
        self.ratings = residual.tocsc()
        self.exposure2 = exposure**2
        self.ridge, self.landmarks = ridge, landmarks
        self.observed = residual.copy()
        self.observed.data.fill(1.)
        degree = np.diff(residual.indptr).astype(np.float32)
        energy = np.asarray(residual.multiply(residual).sum(1)).ravel()
        self.norm2 = energy+self.exposure2*degree+8.
        self.gram = None
        size = residual.shape[0]
        if size**2*4 <= 160*1024**2:
            self.gram = np.empty((size, size), dtype=np.float32)
            cols = np.arange(size)
            for start in range(0, size, 128):
                rows = cols[start:start+128]
                self.gram[rows] = self._products(rows, cols, cached=False)
        self.weights = {}

    def _products(self, rows, cols, *, cached=True):
        if cached and self.gram is not None:
            return self.gram[np.ix_(rows, cols)]
        product = (self.residual[rows] @ self.residual[cols].T).toarray()
        product += self.exposure2*(self.observed[rows] @ self.observed[cols].T).toarray()
        return product+8.*(rows[:, None] == cols)

    def _kernel(self, rows, cols, a, b, observed):
        row_scale = (self.norm2[rows]-a*a-self.exposure2*observed).clip(1.e-4)**-.5
        col_scale = (self.norm2[cols]-b*b-self.exposure2).clip(1.e-4)**-.5
        product = self._products(rows, cols)-a[:, None]*b-self.exposure2*observed[:, None]
        similarity = product*row_scale[:, None]*col_scale
        return .10+similarity+np.square(similarity)

    def _fit_target(self, column, rows, ratings):
        observed = np.ones(len(rows), dtype=np.float32)
        if len(rows) <= self.landmarks:
            gram = self._kernel(rows, rows, ratings, ratings, observed)
            gram.flat[::len(gram)+1] += self.ridge
            return rows, ratings, solve(gram, ratings, assume_a='pos', check_finite=False)
        rng = np.random.default_rng(np.random.SeedSequence([6143, column]))
        indices = np.sort(rng.choice(len(rows), self.landmarks, replace=False))
        support, target = rows[indices], ratings[indices]
        cross = self._kernel(rows, support, ratings, target, observed)
        gram = cross[indices].copy()
        gram.flat[::len(gram)+1] += .0005
        lower = cholesky(gram, lower=True, check_finite=False)
        whitened = solve_triangular(lower, cross.T, lower=True, check_finite=False)
        normal = whitened@whitened.T
        normal.flat[::len(normal)+1] += self.ridge
        # All observed response labels enter this Nyström solve.
        coeff = solve(normal, whitened@ratings, assume_a='pos', check_finite=False)
        alpha = solve_triangular(lower, coeff, lower=True, trans='T', check_finite=False)
        return support, target, alpha

    def predict(self, owners, targets):
        result = np.zeros(len(owners), dtype=np.float32)
        order = np.argsort(targets, kind='stable')
        columns, starts = np.unique(targets[order], return_index=True)
        with threadpool_limits(limits=1, user_api='blas'):
            for column, start, end in zip(columns, starts, np.r_[starts[1:], len(order)], strict=True):
                where = slice(self.ratings.indptr[column], self.ratings.indptr[column+1])
                rows, ratings = self.ratings.indices[where], self.ratings.data[where]
                if not len(rows):
                    continue
                if column not in self.weights:
                    self.weights[column] = self._fit_target(column, rows, ratings)
                cols, b, alpha = self.weights[column]
                for head in range(start, end, 256):
                    take = order[head:min(head+256, end)]
                    query = owners[take]
                    pos = np.searchsorted(rows, query).clip(max=len(rows)-1)
                    observed = (rows[pos] == query).astype(np.float32)
                    result[take] = self._kernel(query, cols, ratings[pos]*observed, b, observed)@alpha
        return result

    def summary(self):
        counts = np.diff(self.ratings.indptr)[np.array(sorted(self.weights), dtype=np.int64)]
        return dict(ridge=self.ridge, exposure_multiplier=self.exposure2**.5, max_landmarks=self.landmarks,
                    fitted_targets=len(counts), observed_fit_labels=int(counts.sum()),
                    exact_targets=int((counts <= self.landmarks).sum()),
                    approximated_targets=int((counts > self.landmarks).sum()),
                    mean_landmarks=float(np.minimum(counts, self.landmarks).mean()) if len(counts) else 0.)


def build_kernel_directions(users, items, residual, shape, **settings):
    matrix = csr_matrix((residual.astype(np.float32), (users, items)), shape=shape)
    return KernelHistoryDirection(matrix, **settings), KernelHistoryDirection(matrix.T.tocsr(), **settings)
