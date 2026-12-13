"""Observed-entry alternating ridge for the factor view of a masked context."""
import numpy as np
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits

def _group(rows, size):
    order = np.argsort(rows, kind='stable')
    offsets = np.searchsorted(rows[order], np.arange(size + 1))
    return (order, offsets, np.diff(offsets))

def _update(counterpart, factors, group, residual, penalty, eye):
    order, offsets, counts = group
    solution = np.zeros((len(counts), factors.shape[1]), dtype=np.float32)
    for row in np.flatnonzero(counts):
        idx = order[offsets[row]:offsets[row + 1]]
        x = factors[counterpart[idx]]
        solution[row] = solve(x.T @ x + penalty[row] * eye, x.T @ residual[idx], assume_a='pos', check_finite=False)
    return solution

def fit_factor_history(users, items, residual, shape, rank, ridge, iterations):
    nu, ni = shape
    ug, ig = (_group(users, nu), _group(items, ni))
    degree_u, degree_i = (ug[2], ig[2])
    u_penalty = (ridge * (1 + degree_u / 500.0) ** 0.2).astype(np.float32)
    i_penalty = (ridge * (1 + degree_i / 500.0) ** 0.2).astype(np.float32)
    normalized = residual / np.maximum(degree_u[users] * degree_i[items], 1) ** 0.2
    matrix = csr_matrix((normalized.astype(np.float32), (users, items)), shape=shape)
    eye = np.eye(rank, dtype=np.float32)
    trace = []
    with threadpool_limits(limits=1, user_api='blas'):
        _, singular, vectors = randomized_svd(matrix, n_components=rank, n_iter=3, random_state=4891)
        item = np.ascontiguousarray(vectors.T * np.sqrt(singular))
        for _ in range(iterations):
            user = _update(items, item, ug, residual, u_penalty, eye)
            item = _update(users, user, ig, residual, i_penalty, eye)
            sse = 0.0
            for start in range(0, len(users), 32768):
                idx = slice(start, start + 32768)
                error = residual[idx] - np.einsum('ij,ij->i', user[users[idx]], item[items[idx]])
                sse += error.astype(np.float64) @ error
            penalty = u_penalty @ np.square(user).sum(1) + i_penalty @ np.square(item).sum(1)
            trace.append((np.sqrt(sse / len(users)), (sse + penalty) / len(users)))
    return (user, item, np.array(trace))
